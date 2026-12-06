"""Paired detection, mechanism summaries and historical fairness."""
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path

from gspr_context_propagation_a7.evaluate import paired_false_positives
from gspr_evidential_geometry_cooperation.summaries import pr_curve
from gspr_joint_degradation_diagnostics.common import config as score_config
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial
from scorw_diagnostics.core import text

from .common import GROUPS, WEATHER, checked, digest, identity, read, require, setup_at, write
from .receipts import scope_frames


def matched_input(rows, teacher):
    keys = ("input_sha", "counts", "ramp") + (("pair_sha",) if teacher else ())
    return [tuple(r[k] for k in keys) for r in rows]


def fairness(root, stage, variants):
    setup = setup_at(root)
    reports = {}
    for v in variants:
        folder = root / stage / v
        if not checked(folder):
            raise ValueError(f"Missing completed {stage}/{v}")
        req = read(folder / "CONTRACT.json")["request"]
        if req != dict(source=setup["source"], setup=identity(setup), variant=v, stage=stage):
            raise ValueError(f"Mismatched {stage} contract: {v}")
        row = read(folder / "TRAINING_LOSS_REPORT.json")
        updates = 4 if stage == "smoke" else 1010
        epochs = 2 if stage == "smoke" else 6
        if [e["epoch"] for e in row["epochs"]] != list(range(1, epochs + 1)) or any(
            e["counts"]["steps"] != updates
            or e["learning_rates"] != [0.0002, 0.002]
            or e["ramp"] != setup["activation_ramp"][e["epoch"] - 1]
            for e in row["epochs"]
        ):
            raise ValueError(f"Actual steps, ramp or learning rates differ: {v}")
        reports[v] = row
    if (
        len({identity(matched_input(x["epochs"], True)) for x in reports.values()}) != 1
        or len({x["initial"]["og_vote"] for x in reports.values()}) != 1
    ):
        raise ValueError("Student tensors, labels, weather, teacher pairs or shared initialization differ")
    old_refs = {}
    if stage == "train":
        for v, ref in setup["historic"].items():
            p = Path(ref["train"]) / "TRAINING_LOSS_REPORT.json"
            require(p, ref["summary_sha"])
            old = read(p)
            old_refs[v] = {
                "student_match": all(
                    matched_input(x["epochs"], False) == matched_input(old["epochs"], False)
                    for x in reports.values()
                ),
                "teacher_match": all(
                    matched_input(x["epochs"], True) == matched_input(old["epochs"], True)
                    for x in reports.values()
                )
                if v == "M2"
                else None,
                "shared_vote_init_match": all(
                    x["initial"]["og_vote"] == old["initial"]["og_vote"] for x in reports.values()
                )
                if v == "M2"
                else None,
                "weight": setup["parents"][v]["sha"],
                "contract_verified": True,
            }
    audit = dict(
        source=setup["source"],
        contract=identity(setup),
        stage=stage,
        variants=list(variants),
        status="verified" if len(variants) == 4 else "partial",
        student={v: [r["input_sha"] for r in row["epochs"]] for v, row in reports.items()},
        teacher={v: [r["pair_sha"] for r in row["epochs"]] for v, row in reports.items()},
        initial={v: row["initial"] for v, row in reports.items()},
        historical=old_refs,
        r3_geometry_initial=reports.get("R3", {}).get("geometry_initial"),
    )
    write(
        root
        / stage
        / (
            "TRAINING_FAIRNESS_AUDIT.json"
            if len(variants) == 4
            else "FAIRNESS_" + "_".join(variants) + ".json"
        ),
        audit,
    )
    return audit


def sum_tree(dest, value):
    """Sum scalar counters and record total counts for every reported norm."""
    for k, x in value.items():
        if isinstance(x, dict):
            sum_tree(dest.setdefault(k, {}), x)
        elif isinstance(x, (int, float)):
            dest[k] = dest.get(k, 0) + x


def means(tree):
    out = {k: means(x) if isinstance(x, dict) else x for k, x in tree.items()}
    if {"n", "sum"} <= out.keys():
        out["mean"] = out["sum"] / out["n"] if out["n"] else None
    if {"numerator", "denominator"} <= out.keys():
        out["ratio"] = out["numerator"] / out["denominator"] if out["denominator"] else None
    return out


def anchor_bin(n):
    return "0" if n == 0 else "1" if n == 1 else "2–3" if n <= 3 else "4+"


def match_ids(p):
    return {str(x["object_id"]) for x in p["matches"]["0.7"]["pairs"]}


def accumulate_diagnostic(dest, raw, targets):
    teacher = raw.get("teacher", [])
    for k, value in raw.items():
        if k not in ("teacher", "target"):
            sum_tree(dest, {k: value})
    groups = dest.setdefault("bins", {})
    for i, item in enumerate(raw.get("target", [])):
        t = targets[i]
        b = anchor_bin(t["ego_anchor_count"])
        get = groups.setdefault(b, {})
        sum_tree(get, {k: x for k, x in item.items() if k not in ("distance_m", "transform")})
        get["targets"] = get.get("targets", 0) + 1
        dist = "<30m" if item["distance_m"] < 30 else "30–60m" if item["distance_m"] < 60 else "60m+"
        geo = item.get("transform")
        if geo:
            per = dest.setdefault("geometry", {}).setdefault(b + "/" + dist, {})
            sum_tree(per, geo | {"targets": 1})
        if teacher:
            stats = teacher[i]
            reduced = {
                "overlap": {
                    k: {n: v for n, v in a.items() if n in ("numerator", "denominator")}
                    for k, a in stats["metrics"].items()
                },
                "error": stats["errors"].get("original", {}),
                "effective_targets": int(stats["counts"]["eligible"] > 0),
                "eligible": stats["counts"]["eligible"],
                "targets": 1,
            }
            # Per-target means are carried as sums, with effective target counts.
            sum_tree(dest.setdefault("teacher", {}), reduced)


def choose_scopes(root, setup, scope):
    history = setup["historic"]
    for v in ("M0", "M2"):
        row = history[v]["scopes"][scope]
        folder = Path(row["path"])
        require(folder / "RESULT_INDEX.json", row["index"])
        if read(folder / "CONTRACT.json")["id"] != row["contract"]:
            raise ValueError(f"Historical scope changed: {v}/{scope}")
        yield v, scope_frames(folder, v, setup["m03_source"], row["weight"])
    for v in GROUPS:
        folder = root / "evaluation" / v / scope
        p = root / "train" / v / "epochs" / f"{int(scope[-1]):02d}" / "EPOCH.json"
        if read(folder / "CONTRACT.json")["request"]["setup"] != identity(setup):
            raise ValueError(f"New evaluation scope contract changed: {v}/{scope}")
        yield v, scope_frames(folder, v, setup["source"], read(p)["hashes"]["weights.pth"])


POLICY = {
    "R0-M2": ("R0", "M2"),
    "R1-R0": ("R1", "R0"),
    "R2-R0": ("R2", "R0"),
    "R2-R1": ("R2", "R1"),
    "R3-R2": ("R3", "R2"),
    **{f"{v}-M0": (v, "M0") for v in GROUPS},
}


def inspect_scope(root, setup, scope):
    frames = {w: [] for w in WEATHER}
    totals = defaultdict(Counter)
    measures = defaultdict(dict)
    related = defaultdict(Counter)
    timing = defaultdict(Counter)
    groups, inputs = zip(*choose_scopes(root, setup, scope), strict=True)
    for aligned in zip(*inputs, strict=True):
        key = aligned[0]["key"]
        if any(r["key"]["frame"] != key["frame"] or r["key"]["assets"] != key["assets"] for r in aligned):
            raise ValueError("Paired reports use different evaluated sensor inputs")
        for w in WEATHER:
            packed = {v: r["payload"]["weather"][w] for v, r in zip(groups, aligned, strict=True)}
            baseline = packed["R0"]
            for v, row in packed.items():
                if any(row[k] != baseline[k] for k in ("fixed_ids", "roster", "slot_sha")):
                    raise ValueError(f"Scoring roster or slot identity mismatch: {key['frame']}/{w}/{v}")
                if v in GROUPS and row["truth"] != baseline["truth"]:
                    raise ValueError("Target strata differ between trained variants")
            predictions = {v: r["arms"]["base"]["prediction"] for v, r in packed.items()}
            keep = {}
            for v, row in packed.items():
                pred = predictions[v]
                keep[v] = {"matches": pred["matches"]}
                if v not in GROUPS:
                    continue
                orig = row["original_protocol"]
                keep[v + "_O*"] = {"matches": orig["matches"]}
                keep[v + "_O"] = {
                    "matches": {q: dict(m, gt=0) if orig["none"] else m for q, m in orig["matches"].items()}
                }
                keep.update(
                    {
                        v + "_" + k: {"matches": arm["prediction"]["matches"]}
                        for k, arm in row["arms"].items()
                        if k != "base"
                    }
                )
                arm = row["arms"]["base"]
                mech = arm["mechanism"]
                sum_tree(measures[w, v], mech["counts"])
                if "diagnostic" in mech:
                    accumulate_diagnostic(
                        measures[w, v].setdefault("stages", {}), mech["diagnostic"], row["truth"]
                    )
                timing[w, v].update(count=1, seconds=pred["forward_seconds"])
                timing[w, v]["peak_bytes"] = max(timing[w, v]["peak_bytes"], arm["peak_bytes"])
            truth = baseline["truth"]
            for contrast, (a, b) in POLICY.items():
                hp, hb = match_ids(predictions[a]), match_ids(predictions[b])
                fp = paired_false_positives(predictions[b], predictions[a])
                residual = set(packed[a]["arms"]["base"]["mechanism"].get("fp_on_residual_indices", []))
                related[w, contrast].update(
                    new_fp=fp["new"],
                    removed_fp=fp["removed"],
                    new_on_residual=len(residual & set(fp["new_indices"])),
                )
                for t in truth:
                    labels = [
                        "all",
                        "anchors_" + anchor_bin(t["ego_anchor_count"]),
                        "points_" + t["point_group"],
                    ]
                    labels.extend(
                        n for n in ("locally_missing", "peer_only", "peer_new", "ego_reliable") if t[n]
                    )
                    oid = t["id"]
                    for label in labels:
                        totals[w, contrast, label].update(
                            gt=1,
                            tp=int(oid in hp),
                            base_tp=int(oid in hb),
                            recovered=int(oid in hp - hb),
                            lost=int(oid in hb - hp),
                        )
            frames[w].append(dict(frame=key["frame"], arms=keep))
    scores, scenes, strata = [], [], []
    factors, curves, controls = {}, {}, {}
    for w, rows in frames.items():
        if len(rows) != (
            setup["config"]["validation_frames"] if scope == "full6" else setup["config"]["pilot_frames"]
        ):
            raise ValueError("Unexpected evaluation frame count")
        f = factorial(rows, {k: {v: 1, b: -1} for k, (v, b) in POLICY.items()}, score_config(), True)
        factors[w] = f
        for name, e in f.items():
            e.update(related[w, name])
            scenes.extend(
                dict(scope=scope, weather=w, contrast=name, scene=s, delta_pp=x)
                for s, x in e["scene_pp"].items()
            )
        if scope == "pilot6":
            names = [
                n
                for n in rows[0]["arms"]
                if n.endswith(("no_reconstruction", "no_geometry", "zero_geometry"))
            ]
            controls[w] = factorial(rows, {n: {n: 1, n[:2]: -1} for n in names}, score_config(), True)
        curves[w] = {}
        for v in groups:
            for policy in ("F", "O", "O*") if v in GROUPS else ("F",):
                suffix = "" if policy == "F" else "_" + policy
                values = [row["arms"][v + suffix] for row in rows]
                evaluated = count_scores(values, True)
                reference = count_scores([row["arms"]["R0" + suffix] for row in rows], True)["0.7"]
                curves[w][v + suffix] = pr_curve(
                    [p["matches"]["0.7"] for p in values],
                    reference["FP"],
                    int(-(-reference["TP"] * evaluated["0.7"]["GT"] // max(1, reference["GT"]))),
                )
                for q, s in evaluated.items():
                    scores.append(
                        dict(
                            scope=scope,
                            weather=w,
                            variant=v,
                            protocol=policy,
                            iou=q,
                            **s,
                            precision=s["TP"] / (s["TP"] + s["FP"]) if s["TP"] + s["FP"] else None,
                            recall=s["TP"] / s["GT"] if s["GT"] else None,
                        )
                    )
        for name, (v, base) in POLICY.items():
            refs = count_scores([row["arms"][base] for row in rows], True)["0.7"]
            c = pr_curve([r["arms"][v]["matches"]["0.7"] for r in rows], refs["FP"], refs["TP"])
            factors[w][name].update(
                equal_fp_budget_recall=c["equal_fp_budget_recall"],
                equal_recall_fp=c["equal_recall_fp"],
                reference_tp=refs["TP"],
                reference_fp=refs["FP"],
            )
    for (w, e, label), row in sorted(totals.items()):
        strata.append(
            dict(
                scope=scope,
                weather=w,
                contrast=e,
                stratum=label,
                **row,
                net=row["recovered"] - row["lost"],
                recall=row["tp"] / row["gt"],
            )
        )
    for (w, v), m in measures.items():
        m["timing"] = dict(timing[w, v])
        m["timing"]["mean_seconds"] = m["timing"]["seconds"] / m["timing"]["count"]
    return (
        scores,
        scenes,
        strata,
        factors,
        curves,
        controls,
        {w: {v: means(measures[w, v]) for v in GROUPS} for w in WEATHER},
    )


def summarize(root, setup, measures, contrasts, switches, fair, strata):
    lines = ["# R0–R3 中心投票幅度与位移转换匹配训练", "", "主比较使用第 6 轮和完整 829 帧固定晴天真值。点估计合并帧，区间按场景等权配对重采样。", ""]
    result = {}
    r0 = {w: contrasts["full6"][w]["R0-M2"]["pooled_pp"] for w in WEATHER}
    mx = fair["historical"]["M2"]
    matched_m2 = mx["student_match"] and mx["teacher_match"] and mx["shared_vote_init_match"]
    reproduced = matched_m2 and all(abs(x) <= 0.05 for x in r0.values())
    lines.extend(
        [
            f"四组训练配对审计 {fair['status']}。历史 M2 的训练输入、晴天配对和共享初始化一致为 {matched_m2}。",
            f"R0 相对历史 M2 的晴、雾、雪 AP70 差（百分点）为 {list(r0.values())}。" f"按预设 0.05 个百分点容差判断，独立复现为 {reproduced}。",
            "",
        ]
    )
    histories = fair["historical"]["M0"]
    lines.extend([f"历史 M0 的输入匹配为 {histories['student_match']}。它是同协议的历史外部参考。", ""])
    for w in WEATHER:
        lines += [f"## {w}", ""]
        m = measures["full6"][w]

        def metric(v, k):
            return m[v]["stages"].get(k, {})

        def sparse(v):
            return sum(
                metric(v, "bins").get(k, {}).get("stages", {}).get("delta", {}).get("sum", 0)
                for k in ("1", "2–3")
            )

        def background(v):
            return metric(v, "stages").get("delta", {}).get("outside", {}).get("sum")

        result[w] = {}
        for label, e in contrasts["full6"][w].items():
            local = next(
                (
                    s["net"]
                    for s in strata
                    if s["scope"] == "full6"
                    and s["weather"] == w
                    and s["contrast"] == label
                    and s["stratum"] == "locally_missing"
                ),
                None,
            )
            a, b = POLICY[label]
            value = e["pooled_pp"]
            conditions = dict(
                ap70_pp=value,
                interval=e["scene_paired_interval95_pp"],
                local_missing_net=local,
                net_fp=e["net_fp"],
                net_recovery=e["net_recovery"],
                fp_budget=e["fp_budget_pass"],
                historical_comparable=histories["student_match"]
                if b == "M0"
                else matched_m2
                if b == "M2"
                else True,
                conflict_clean=None,
            )
            if a in GROUPS and b in GROUPS:
                conditions.update(
                    sparse_residual_before=sparse(b),
                    sparse_residual_after=sparse(a),
                    background_before=background(b),
                    background_after=background(a),
                )
            result[w][label] = conditions
            lines.append(
                f"- {label} 的 AP70 变化为 {value:+.3f} 个百分点，区间 {conditions['interval']}。"
                f"净检出 {e['net_recovery']:+d}，净误检 {e['net_fp']:+d}，局部缺失目标净变化 {local}。"
            )
        for v in GROUPS:
            a = metric(v, "teacher")
            error = a.get("error", {})
            grades = a.get("overlap", {}).get("supervision_to_relative_0.05", {})
            m0 = m[v]
            denom = m0.get("center_errors", 0)
            lines.append(
                f"- {v} 的稀疏目标写回范数累计 {sparse(v):.3f}，框外累计 {background(v)}，"
                f"正锚点中心误差 {m0.get('center_error_sum_m',0)/denom if denom else None} 米。"
                f"教师监督格中相对写回达到 5% 的格数与分母为 "
                f"{grades.get('numerator')} / {grades.get('denominator')}，"
                f"原监督格误差累计 {error.get('before_sum')} → {error.get('after_sum')}。"
            )
        for label, e in switches[w].items():
            lines.append(f"- 180 帧开关 {label} 相对同一组完整权重为 {e['pooled_pp']:+.3f} 个百分点。")
        lines.append("")
    plans = {}
    for v, label in (("R1", "R1-R0"), ("R2", "R2-R0"), ("R3", "R3-R2")):
        clean = result["clean"][f"{v}-M0"]
        for w in ("fog", "snow"):
            a = result[w][label]
            m0 = result[w][v + "-M0"]
            improved = a["ap70_pp"] > 0 and a["fp_budget"] and (a["local_missing_net"] or 0) > 0
            stable = a["interval"] and a["interval"][0] > 0
            external = m0["historical_comparable"] and m0["ap70_pp"] > 0 and m0["fp_budget"]
            grade = (
                "优先复验"
                if improved and stable and external and a["ap70_pp"] >= 2 and clean["ap70_pp"] >= -0.5
                else "值得复验"
                if improved and external and a["ap70_pp"] >= 1 and clean["ap70_pp"] >= -0.5
                else "幅度修复信号"
                if improved
                else "证据有限"
            )
            plans[w, v] = grade
            lines.append(f"- {w} {v} 的筛选为 {grade}。历史 M0 可匹配且被超过为 {external}。")
    lines += [
        "",
        "R2 同时更改聚合和置信度支撑。R3 额外增加参数，位移条件的独立贡献需等容量匹配训练。",
        "开关仅作冻结归因。框外残差和误检的空间重合只说明关联。扩大晴天监督和加入跨车回注、多源投票仍需独立验证。",
        "本轮保持原晴天教师与单车投票来源，不启动 20 轮或新版 M3。",
    ]
    write(
        root / "RESEARCH_DECISION.json",
        dict(
            source=setup["source"],
            contract=identity(setup),
            historical=fair["historical"],
            r0_m2_reproduced=reproduced,
            r0_reference_tolerance_pp=0.05,
            r0_m2=r0,
            comparisons=result,
            budget={w: {v: plans[w, v] for v in GROUPS[1:]} for w in ("fog", "snow")},
            primary="full6/F",
            next_controls=[
                "matched_capacity_without_geometry",
                "missing_footprint_teacher",
                "peer_reinjection_separate",
            ],
        ),
    )
    text(root / "FINAL_REPORT.md", "\n".join(lines) + "\n")


def report(root):
    from gspr_stage2_supervision_validation.preflight import boot_cpu

    setup = setup_at(root)
    boot_cpu(setup["history"]["paths"]["runtime"])
    fair = fairness(root, "train", GROUPS)
    files = []

    def json_report(name, value):
        write(root / name, value)
        files.append(name)

    def csv_report(name, value):
        columns = list(dict.fromkeys(k for r in value for k in r))
        stream = io.StringIO()
        if columns:
            writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(value)
        text(root / name, stream.getvalue())
        files.append(name)

    stats, contrasts, switches = {}, {}, {}
    historical, all_scenes, all_strata = [], [], []
    for key, tab in (
        ("pilot3", "PILOT_AP_COMPARISON_EPOCH3.csv"),
        ("pilot6", "PILOT_AP_COMPARISON_EPOCH6.csv"),
        ("full6", "FULL_VAL_AP_COMPARISON_EPOCH6.csv"),
    ):
        scores, scenes, strata, contrasts[key], curves, controls, stats[key] = inspect_scope(root, setup, key)
        csv_report(tab, scores)
        json_report(f"PR_CURVES_{key}.json", curves)
        for row in scores:
            if row["protocol"] != "F":
                continue
            ref = next(
                s
                for s in scores
                if all(s[k] == row[k] for k in ("weather", "iou", "protocol")) and s["variant"] == "M0"
            )
            hist = next(
                s
                for s in scores
                if all(s[k] == row[k] for k in ("weather", "iou", "protocol")) and s["variant"] == "M2"
            )
            historical.append(
                row
                | dict(
                    m0_ap=ref["ap"],
                    m2_ap=hist["ap"],
                    vs_m0_pp=100 * (row["ap"] - ref["ap"]),
                    vs_m2_pp=100 * (row["ap"] - hist["ap"]),
                    m0_training_match=fair["historical"]["M0"]["student_match"],
                    m2_training_match=fair["historical"]["M2"]["student_match"],
                )
            )
        all_scenes += scenes
        all_strata += strata
        if key == "pilot6":
            switches = controls
    csv_report("HISTORICAL_M0_M2_COMPARISON.csv", historical)
    csv_report("SCENE_COMPARISON.csv", all_scenes)
    csv_report("TARGET_STRATIFIED_COMPARISON.csv", all_strata)
    json_report("R0_R3_CONTRAST_REPORT.json", contrasts)
    json_report("MODULE_SWITCH_DIAGNOSTICS.json", switches)

    def map_stats(func):
        return {s: {w: {v: func(stats[s][w][v]) for v in GROUPS} for w in WEATHER} for s in stats}

    def stages(m):
        return m.get("stages", {})

    def grid(m, k):
        return stages(m).get("stages", {}).get(k)

    def prefixes(m, *p):
        return {k: v for k, v in m.items() if k.startswith(p)}

    json_report(
        "VOTE_MASS_REPORT.json",
        map_stats(lambda m: dict(mass=grid(m, "mass"), total_landed=stages(m).get("mass_landed"))),
    )
    json_report(
        "SOURCE_CONFIDENCE_REPORT.json",
        map_stats(lambda m: dict(source_confidence=grid(m, "source_confidence"), support=grid(m, "support"))),
    )
    json_report("STAGEWISE_AMPLITUDE_REPORT.json", map_stats(stages))
    json_report(
        "BACKGROUND_RESIDUAL_REPORT.json",
        map_stats(
            lambda m: dict(
                outside=stages(m).get("outside_mass"),
                background=stages(m).get("background_mass"),
                total_mass=stages(m).get("mass_landed"),
                area_m2=stages(m).get("background_area_m2"),
                residual=(grid(m, "delta") or {}).get("outside"),
                residual_per_square_meter=(
                    (grid(m, "delta") or {}).get("outside", {}).get("sum", 0)
                    / stages(m)["background_area_m2"]
                    if stages(m).get("background_area_m2")
                    else None
                ),
                low_background=stages(m).get("low_background_overlap_residual"),
            )
        ),
    )
    json_report(
        "RESIDUAL_CLIPPING_REPORT.json",
        map_stats(lambda m: prefixes(stages(m), "clip", "local_zero", "relative_write")),
    )
    json_report(
        "CENTER_OFFSET_REPORT.json",
        map_stats(
            lambda m: prefixes(m, "center_", "zero_offset", "target_centers", "dispersion", "outside")
            | dict(
                center_mae_m=m.get("center_error_sum_m", 0) / m["center_errors"]
                if m.get("center_errors")
                else None,
                zero_offset_mae_m=m.get("zero_offset_error_sum_m", 0) / m["center_errors"]
                if m.get("center_errors")
                else None,
                target_vote_mae_m=m.get("centroid_error_m", 0) / m["target_centers"]
                if m.get("target_centers")
                else None,
                vote_out_of_grid=stages(m).get("out_of_grid"),
                anchor_stratified={
                    k: prefixes(b, "targets", "center_error", "zero_offset_error")
                    for k, b in stages(m).get("bins", {}).items()
                },
            )
        ),
    )
    json_report(
        "FOREGROUND_REPORT.json",
        map_stats(
            lambda m: prefixes(m, "fg_", "known_anchors")
            | dict(
                precision=m.get("fg_tp", 0) / m["fg_predicted"] if m.get("fg_predicted") else None,
                recall=m.get("fg_tp", 0) / m["fg_actual"] if m.get("fg_actual") else None,
            )
            | prefixes(stages(m), "positive_retained", "background_retained", "added_only_retained")
        ),
    )
    json_report("GEOMETRY_TRANSFORM_REPORT.json", map_stats(lambda m: stages(m).get("geometry", {})))
    train = {v: read(root / "train" / v / "TRAINING_LOSS_REPORT.json") for v in GROUPS}
    json_report(
        "TEACHER_SUPERVISION_REPORT.json",
        dict(
            validation=map_stats(lambda m: stages(m).get("teacher", {})),
            train={v: [r["stats"] for r in x["epochs"]] for v, x in train.items()},
        ),
    )
    csv_report(
        "TEACHER_ERROR_BEFORE_AFTER.csv",
        [
            dict(scope=s, weather=w, variant=v, **stages(stats[s][w][v]).get("teacher", {}).get("error", {}))
            for s in stats
            for w in WEATHER
            for v in GROUPS
        ],
    )
    anchor = []
    for s in stats:
        for w in WEATHER:
            for v in GROUPS:
                for b, m in stages(stats[s][w][v]).get("bins", {}).items():
                    for k, obj in m.get("stages", {}).items():
                        anchor.append(
                            dict(
                                scope=s,
                                weather=w,
                                variant=v,
                                stratum=b,
                                stage=k,
                                targets=m["targets"],
                                vote_mass=m["self_vote_mass"],
                                **obj,
                            )
                        )
    csv_report("ANCHOR_STRATIFIED_REPORT.csv", anchor)
    json_report(
        "COMPLEXITY_REPORT.json",
        dict(
            validation=map_stats(lambda m: m["timing"]),
            training={
                v: dict(
                    parameters=x["new_parameters"],
                    geometry_parameters=4288 if v == "R3" else 0,
                    epochs=[
                        dict(seconds=e["seconds"], peak_bytes=e["peak_allocated_bytes"]) for e in x["epochs"]
                    ],
                )
                for v, x in train.items()
            },
            perception_network="original three-scale AttFuse",
            changed_communication=False,
            wire_bytes_measured=False,
        ),
    )
    for name in (
        "MODULE_ACTIVATION_REPORT.json",
        "GRADIENT_CHECK.json",
        "TRAINING_STATUS.json",
        "TRAINING_LOSS_REPORT.json",
    ):
        json_report(name, {v: read(root / "train" / v / name) for v in GROUPS})
    summarize(root, setup, stats, contrasts, switches, fair, all_strata)
    files += ["RESEARCH_DECISION.json", "FINAL_REPORT.md"]
    write(
        root / "REPORT_INDEX.json",
        dict(
            source=setup["source"],
            contract=identity(setup),
            data=dict(fixed=setup["history"]["fixed"], train_manifest=setup["train_manifest_sha"]),
            checkpoint={
                v: read(root / "train" / v / "epochs/06/EPOCH.json")["hashes"]["weights.pth"] for v in GROUPS
            },
            outputs={name: digest(root / name) for name in files},
        ),
    )
    print(f"PASS combined reports at {root}", flush=True)
