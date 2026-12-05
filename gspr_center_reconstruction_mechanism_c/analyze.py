"""Read sealed receipts, retain paired counts and publish the research decisions."""
from collections import Counter, defaultdict
import csv
import io
import json

from gspr_evidential_geometry_cooperation.summaries import pr_curve
from gspr_joint_degradation_diagnostics.common import checked_complete, config as scoring_config
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial
from scorw_diagnostics.core import text

from .common import WEATHER, digest, identity, read, variants, write
from .spatial import distribution, ratio


def csv_file(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if not keys:
        keys = ["status"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text(path, stream.getvalue())


def add_dicts(values):
    result = Counter()
    for item in values:
        result.update(item)
    return dict(result)


def merge_ratio(rows):
    totals = add_dicts({k: r[k] for k in ("numerator", "denominator")} for r in rows)
    n, d = totals.get("numerator", 0), totals.get("denominator", 0)
    values = [r["ratio"] for r in rows if r["ratio"] is not None]
    return dict(
        micro=ratio(n, d),
        equal_weight=distribution(values),
        zero_denominator=len(rows) - len(values),
        zero_overlap=sum(v == 0 for v in values),
        targets_or_frames=len(rows),
    )


def rollup(rows):
    """Retain sums/denominators and only summarize field types with known semantics."""
    keys = sorted(set().union(*(x.keys() for x in rows)))
    result = {}
    for k in keys:
        values = [r[k] for r in rows if r.get(k) is not None]
        if not values:
            result[k] = None
        elif isinstance(values[0], dict) and {"numerator", "denominator", "ratio"} <= values[0].keys():
            result[k] = merge_ratio(values)
        elif isinstance(values[0], dict) and {"n", "sum", "q"} <= values[0].keys():
            n, total = sum(x["n"] for x in values), sum(x["sum"] for x in values)
            maximum = max((x["max"] for x in values if x["max"] is not None), default=None)
            result[k] = dict(
                n=n,
                sum=total,
                mean=total / n if n else None,
                max=maximum,
                distribution_of_sample_means=distribution(
                    [x["mean"] for x in values if x["mean"] is not None]
                ),
            )
        elif isinstance(values[0], dict):
            result[k] = rollup(values)
        elif isinstance(values[0], (int, float)):
            result[k] = sum(values)
    return result


def anchor_group(n):
    return "0" if not n else "1" if n == 1 else "2–3" if n <= 3 else "4+"


def strata(rows, name, base):
    totals = defaultdict(Counter)
    for row in rows:
        a = {str(p["object_id"]) for p in row["arms"][base]["prediction"]["matches"]["0.7"]["pairs"]}
        b = {str(p["object_id"]) for p in row["arms"][name]["prediction"]["matches"]["0.7"]["pairs"]}
        for t in row["truth"]:
            oid = str(t["id"])
            labels = [
                "all",
                "points_" + str(t["point_group"]),
                "anchors_" + anchor_group(t.get("anchors", 0)),
            ]
            labels.extend(k for k in ("peer_only", "locally_missing", "peer_new", "ego_reliable") if t[k])
            for k in labels:
                totals[k].update(
                    gt=1,
                    base_tp=int(oid in a),
                    tp=int(oid in b),
                    recovered=int(oid in b - a),
                    lost=int(oid in a - b),
                    source_anchors=t.get("anchors", 0),
                    unique_cells=t.get("anchor_unique_cells", 0),
                )
    return [
        dict(stratum=k, **n, net=n["recovered"] - n["lost"], recall=n["tp"] / n["gt"])
        for k, n in sorted(totals.items())
    ]


def publish_scope(folder, rows, task, variant, smoke, cfg, request):
    base = task + "-0"
    context = dict(
        source=request["code"],
        weight=request["weight"]["sha"],
        frame_sha256=identity(request["frames"]),
        contract=identity(request),
        variant=variant,
        task=task,
    )
    parity, execution, scores, scenes, stratified, mechanism, controls = {}, [], [], [], [], {}, []
    for w in WEATHER:
        inputs = [r["weather"][w] for r in rows]
        before = [r["historical"] for r in inputs]
        original = [r["arms"][base]["prediction"] for r in inputs]
        ref = count_scores(before, True)
        now = count_scores(original, True)
        diff = {q: 100 * (now[q]["ap"] - ref[q]["ap"]) if ref[q]["ap"] is not None else None for q in ref}
        if any(d is not None and abs(d) > cfg["baseline_ap_tolerance_pp"] for d in diff.values()):
            raise ValueError(f"Historical AP parity failed: {variant}/{w} {diff}")
        if not smoke and ref["0.7"]["GT"] != cfg["targets_per_weather"]:
            raise ValueError("Unexpected ground-truth denominator")
        parity[w] = dict(
            n=len(inputs),
            historical=ref,
            reproduced=now,
            delta_pp=diff,
            max_per_frame={k: max(r["parity"][k] for r in inputs) for k in ("boxes", "scores")},
            cache_checks=sum(r["cache_parity"] is not None for r in inputs),
            maximum_cache_error={
                k: max(
                    (
                        r["cache_parity"][k]
                        for r in inputs
                        if r["cache_parity"] is not None and k in r["cache_parity"]
                    ),
                    default=None,
                )
                for k in ("boxes", "scores", "psm", "rm")
            },
            slot_input_sha256=identity([r["slot_sha"] for r in inputs]),
            peak_allocated_bytes=max((r.get("peak_bytes", 0) for r in inputs), default=0),
            state_frozen_verified=True,
            atol=cfg["baseline_atol"],
            rtol=cfg["baseline_rtol"],
        )
        names = list(inputs[0]["arms"])
        predictions = [
            dict(frame=r["frame"], arms={k: v["prediction"] for k, v in r["weather"][w]["arms"].items()})
            for r in rows
        ]
        comparison = {n: {n: 1, base: -1} for n in names if n != base}
        if task == "C2":
            comparison.update(
                interaction={"C2-3": 1, "C2-2": -1, "C2-1": -1, base: 1},
                normalization_with_spatial={"C2-3": 1, "C2-2": -1},
                spatial_with_normalization={"C2-3": 1, "C2-1": -1},
            )
            if "C2-S0" in names:
                comparison["safety_normalization"] = {"C2-S1": 1, "C2-S0": -1}
        pairs = factorial(predictions, comparison, scoring_config(), True)
        mechanism[w] = {}
        for label, item in pairs.items():
            controls.append(dict(weather=w, arm=label, **item))
            scenes.extend(
                dict(weather=w, arm=label, scene=k, ap70_delta_pp=d) for k, d in item["scene_pp"].items()
            )
        for name in names:
            active = [r["arms"][name] for r in inputs]
            changed = add_dicts(
                {k: v for k, v in p.get("changes", {}).items() if k != "residual_max"} for p in active
            )
            execution.append(
                dict(
                    weather=w,
                    arm=name,
                    frames=len(active),
                    executions=sum(not x.get("empty", False) for x in active),
                    changed_frames=sum(any(v > 0 for v in x.get("changes", {}).values()) for x in active),
                    valid_intervention=(name == base or bool(sum(changed.values()))),
                    actual_hidden_write=bool(changed.get("written_grid_changed")),
                    finite=all(p.get("arrays_finite", True) for p in active),
                    max_residual_change=max(
                        (p.get("changes", {}).get("residual_max", 0) for p in active), default=0
                    ),
                    **changed,
                )
            )
            frames = [p["prediction"] for p in active]
            m = count_scores(frames, True)
            achieved = pr_curve([p["matches"]["0.7"] for p in frames], now["0.7"]["FP"], now["0.7"]["TP"])
            targets = strata(inputs, name, base)
            paired = next(r for r in targets if r["stratum"] == "all")
            fps = add_dicts({k: p.get("extra_fp", {}).get(k, 0) for k in ("new", "removed")} for p in active)
            extra = sum(len(p.get("fp_overlap_indices", [])) for p in active)
            for q, value in m.items():
                scores.append(
                    dict(
                        weather=w,
                        arm=name,
                        threshold=q,
                        **value,
                        ap_delta_pp=100 * (value["ap"] - now[q]["ap"]) if value["ap"] is not None else None,
                        recovered=paired["recovered"] if q == "0.7" else None,
                        lost=paired["lost"] if q == "0.7" else None,
                        net_recovery=paired["net"] if q == "0.7" else None,
                        net_fp=value["FP"] - now[q]["FP"],
                        new_fp=fps["new"] if q == "0.7" else None,
                        removed_fp=fps["removed"] if q == "0.7" else None,
                        new_fp_spatial_overlap=extra if q == "0.7" else None,
                        equal_fp_recall=achieved["equal_fp_budget_recall"] if q == "0.7" else None,
                        equal_recall_fp=achieved["equal_recall_fp"] if q == "0.7" else None,
                        fp_budget=achieved["baseline_fp"] if q == "0.7" else None,
                        tp_at_reference_recall=achieved["baseline_tp"] if q == "0.7" else None,
                        oracle_foreground=name == "C1-O",
                        deployable=name != "C1-O",
                    )
                )
            stratified.extend(dict(weather=w, arm=name, **r) for r in targets)
            raw = [p["mechanism"] for p in active]
            all_targets = [
                dict(t, anchor_group=anchor_group(gt.get("anchors", 0)))
                for row, p in zip(inputs, raw, strict=True)
                for gt, t in zip(row["truth"], p.get("targets", []))
            ]
            mechanism[w][name] = dict(
                frame_metrics=rollup([{k: v for k, v in x.items() if k != "targets"} for x in raw]),
                targets=rollup(all_targets),
                anchor_strata={
                    g: rollup([t for t in all_targets if t["anchor_group"] == g])
                    for g in ("0", "1", "2–3", "4+")
                },
                target_records=len(all_targets),
            )
            if task == "C4" and name == base:
                mechanism[w][name]["feedback"] = rollup([r["feedback"] for r in inputs if r.get("feedback")])
    files = dict(
        BASELINE_PARITY_REPORT=dict(parity=parity, **context),
        INTERVENTION_EXECUTION_REPORT=dict(entries=execution, **context),
        METRICS=dict(
            scores=scores, strata=stratified, scene=scenes, contrasts=controls, mechanism=mechanism, **context
        ),
    )
    if smoke:
        weather_coverage = {
            w: dict(
                frames=len(rows),
                multicar=sum(len(r["weather"][w]["roster"]) > 1 for r in rows),
                sparse_targets=sum(0 < t["points"] <= 20 for r in rows for t in r["weather"][w]["truth"]),
            )
            for w in WEATHER
        }
        if not any(r["multicar"] for r in weather_coverage.values()) or not any(
            r["sparse_targets"] for r in weather_coverage.values()
        ):
            raise ValueError("Fixed smoke frames lack multi-car or sparse target coverage")
        files["SMOKE_TEST_REPORT"] = dict(
            status="passed_baseline_and_finite",
            frames=len(rows),
            coverage=execution,
            weather_coverage=weather_coverage,
            **context,
        )
    for name, value in files.items():
        write(folder / (name + ".json"), value)
    return [name + ".json" for name in files]


def scopes(task_folder, task):
    data = []
    for v in variants(task):
        f = task_folder / v
        checked_complete(f)
        r = read(f / "METRICS.json")
        data.append(r)
    return data


def flatten(data, name):
    return [dict(variant=r["variant"], **row) for r in data for row in r[name]]


def mechanism_rows(data):
    return {(d["variant"], w, a): r for d in data for w, m in d["mechanism"].items() for a, r in m.items()}


def trial_files(task, data):
    mechanics = mechanism_rows(data)
    report = {f"{v}/{w}/{a}": row for (v, w, a), row in mechanics.items()}
    scores, strata_rows = flatten(data, "scores"), flatten(data, "strata")
    if task == "C1":
        return {
            "C1_AP_COMPARISON.csv": scores,
            "C1_FOREGROUND_THRESHOLD_REPORT.json": report,
            "C1_BACKGROUND_VOTE_REPORT.json": {k: v["frame_metrics"] for k, v in report.items()},
            "C1_ANCHOR_RETENTION_REPORT.json": {
                k: dict(counts=v["frame_metrics"].get("counts"), anchor_strata=v["anchor_strata"])
                for k, v in report.items()
            },
            "C1_TARGET_STRATIFIED_COMPARISON.csv": strata_rows,
            "C1_ORACLE_FOREGROUND_REPORT.json": dict(
                oracle_foreground=True, deployable=False, rows=[r for r in scores if r["arm"] == "C1-O"]
            ),
        }
    if task == "C2":
        return {
            "C2_FACTORIAL_AP_COMPARISON.csv": scores
            + [
                dict(
                    kind="contrast",
                    **{
                        k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                        for k, v in r.items()
                    },
                )
                for r in flatten(data, "contrasts")
            ],
            "C2_VOTE_MASS_DISTRIBUTION.json": {
                k: dict(mass=v["frame_metrics"].get("mass"), zero_mass=v["frame_metrics"].get("zero_mass"))
                for k, v in report.items()
            },
            "C2_STAGEWISE_ATTENUATION_REPORT.json": report,
            "C2_RESIDUAL_CLIPPING_REPORT.json": {
                k: {
                    n: x
                    for n, x in v["frame_metrics"].items()
                    if n in ("clipped", "local_zero", "tiny_bound", "clipped_removed")
                }
                for k, v in report.items()
            },
            "C2_ANCHOR_STRATIFIED_REPORT.csv": [
                dict(
                    variant=v,
                    weather=w,
                    arm=a,
                    anchor_stratum=g,
                    gt=values.get("anchors"),
                    active_foreground=values.get("active_foreground"),
                    self_landed_mass=values.get("self_landed_mass"),
                    center_mass=values.get("center_mass"),
                    clipped_cells=values.get("clip", {}).get("micro", {}).get("numerator"),
                    clip_denominator=values.get("clip", {}).get("micro", {}).get("denominator"),
                    final_norm=values.get("stages", {}).get("delta", {}).get("sum"),
                )
                for (v, w, a), r in mechanics.items()
                for g, values in r["anchor_strata"].items()
            ],
            "C2_FOREGROUND_CONTROL_COMPARISON.csv": [r for r in scores if r["arm"] in ("C2-S0", "C2-S1")]
            + [
                dict(
                    kind="matched_safety_contrast",
                    **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()},
                )
                for r in flatten(data, "contrasts")
                if r["arm"] == "safety_normalization"
            ],
            "C2_TARGET_STRATIFIED_COMPARISON.csv": strata_rows,
        }
    if task == "C4":
        return {
            "C4_AP_COMPARISON.csv": scores,
            "C4_TARGET_STRATIFIED_COMPARISON.csv": strata_rows,
            "C4_PROTECTION_CONFLICT_REPORT.json": report,
            "C4_FEEDBACK_AMPLITUDE_REPORT.json": {
                k: v["feedback"] for k, v in report.items() if "feedback" in v
            },
            "C4_PEER_OBSERVATION_UTILIZATION.json": {
                k: dict(feedback=v.get("feedback"), writes=v["frame_metrics"].get("groups"))
                for k, v in report.items()
            },
        }
    overlap_rows, errors = [], []
    for (v, w, a), r in mechanics.items():
        for metric, value in r["targets"].get("metrics", {}).items():
            overlap_rows.append(
                dict(
                    variant=v,
                    weather=w,
                    metric=metric,
                    **value["micro"],
                    zero_denominator=value["zero_denominator"],
                    zero_overlap=value["zero_overlap"],
                    target_mean=value["equal_weight"]["mean"],
                    quantiles=json.dumps(value["equal_weight"]["q"]),
                    target_records=value["targets_or_frames"],
                )
            )
        for metric, value in r["targets"].get("errors", {}).items():
            errors.append(dict(variant=v, weather=w, region=metric, **value))
    return {
        "C3_TEACHER_ALIGNMENT_REPORT.json": report,
        "C3_SUPERVISION_OVERLAP.csv": overlap_rows,
        "C3_TEACHER_ERROR_BEFORE_AFTER.csv": errors,
        "C3_SUPPORT_WEIGHT_AUDIT.json": {
            k: {n: x for n, x in v["targets"].items() if n not in ("errors", "metrics")}
            for k, v in report.items()
        },
        "C3_FOOTPRINT_SUPERVISION_REPORT.json": {
            k: dict(
                footprint=v["targets"].get("feature_valid_footprint"),
                missing=v["targets"].get("metrics", {}).get("missing_footprint_to_own_final"),
            )
            for k, v in report.items()
        },
    }


def teacher_domains(task_folder, data):
    results = {}
    for d in data:
        v = d["variant"]
        packed = read(task_folder / v / "TRAIN_TEACHER_RECEIPTS.json")
        results[v] = dict(
            train_pairs=len(packed["frames"]),
            scope=packed["scope"],
            exact_preflight_pairs=sum(r["exact_preflight_pair"] for r in packed["frames"]),
            train=rollup([t for r in packed["frames"] for t in r["targets"]]),
            validation={w: m["C3-0"]["targets"] for w, m in d["mechanism"].items()},
        )
    return results


def task_reports(task_folder, task):
    data = scopes(task_folder, task)
    files = trial_files(task, data)
    if task == "C3":
        files["C3_TRAIN_VAL_COMPARISON.json"] = teacher_domains(task_folder, data)
    for report in ("BASELINE_PARITY_REPORT", "INTERVENTION_EXECUTION_REPORT"):
        files[report + ".json"] = {v: read(task_folder / v / (report + ".json")) for v in variants(task)}
    for name, value in files.items():
        if name.endswith(".csv"):
            csv_file(task_folder / name, value)
        else:
            write(task_folder / name, value)
    write(
        task_folder / "REPORT_INDEX.json",
        dict(
            identity={
                d["variant"]: {
                    k: d[k] for k in ("variant", "task", "source", "weight", "frame_sha256", "contract")
                }
                for d in data
            },
            outputs={n: digest(task_folder / n) for n in files},
        ),
    )
    return data
