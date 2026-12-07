"""Bind matched training and scored frame receipts to the final attribution reports."""
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path

import numpy as np

from gspr_center_reconstruction_r0r3.analyze import anchor_bin, match_ids, matched_input
from gspr_center_reconstruction_r0r3.receipts import scope_frames
from gspr_context_propagation_a7.evaluate import paired_false_positives
from gspr_evidential_geometry_cooperation.summaries import pr_curve
from gspr_joint_degradation_diagnostics.common import config as score_config
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial
from scorw_diagnostics.core import text

from .common import GROUPS, WEATHER, checked, digest, identity, read, require, setup_at, write


CONTRASTS = {
    "R4-M0": ("R4", "M0"),
    "R5-R4": ("R5", "R4"),
    "R2-R5": ("R2", "R5"),
    "R2_off-R5": ("R2_off", "R5"),
    "R2-R2_off": ("R2", "R2_off"),
    "R2_off-M0": ("R2_off", "M0"),
    "R2-M0": ("R2", "M0"),
    "R6-R2": ("R6", "R2"),
    "R6-R6_off": ("R6", "R6_off"),
    "R6_off-R2_off": ("R6_off", "R2_off"),
    **{f"DR2_{k}-D0": (f"DR2_{k}", "D0") for k in ("D2", "D3", "D4")},
    **{f"R6_{k}-R6": (f"R6_{k}", "R6") for k in ("D2", "D4")},
}


def training_audit(root, setup, stage, variants):
    reports = {}
    for variant in variants:
        folder = root / stage / variant
        if not checked(folder) or read(folder / "CONTRACT.json")["request"] != dict(
            source=setup["source"], setup=identity(setup), variant=variant, stage=stage
        ):
            raise ValueError(f"Invalid matched training contract: {folder}")
        data = read(folder / "TRAINING_LOSS_REPORT.json")
        count, epochs = (4, 2) if stage == "smoke" else (1010, 6)
        if [r["epoch"] for r in data["epochs"]] != list(range(1, epochs + 1)) or any(
            r["counts"]["steps"] != count
            or r["counts"]["frames"] != count * 8
            or r["ramp"] != setup["activation_ramp"][r["epoch"] - 1]
            or r["learning_rates"] != [0.0002, 0.002]
            for r in data["epochs"]
        ):
            raise ValueError(f"Matched updates, ramp or effective learning rate differ: {folder}")
        reports[variant] = data
    common = len({identity(matched_input(x["epochs"], True)) for x in reports.values()}) == 1
    geometry = len({x["initial"]["geometry"] for x in reports.values()}) == 1
    history = {}
    if stage == "train":
        for v, ref in setup["refs"].items():
            path = Path(ref["train"]) / "TRAINING_LOSS_REPORT.json"
            require(path, ref["summary_sha"])
            old = read(path)
            history[v] = {
                "student_match": all(
                    matched_input(x["epochs"], False) == matched_input(old["epochs"], False)
                    for x in reports.values()
                ),
                "pair_match": all(
                    matched_input(x["epochs"], True) == matched_input(old["epochs"], True)
                    for x in reports.values()
                )
                if v == "R2"
                else None,
                "full_vote_initialization": reports["R6"]["full_initial"] == old["initial"]["og_vote"]
                if v == "R2" and "R6" in reports
                else None,
                "weight": ref["weight"],
            }
    if (
        not common
        or not geometry
        or any(
            not row["student_match"] or row["pair_match"] is False or row["full_vote_initialization"] is False
            for row in history.values()
        )
    ):
        raise ValueError("Matched batch/teacher hashes or module initialization differ")
    return dict(
        status="verified" if tuple(variants) == GROUPS else "partial",
        source=setup["source"],
        contract=identity(setup),
        stage=stage,
        variants=list(variants),
        historical=history,
        matched_data=common,
        matched_geometry_initialization=geometry,
        initializations={
            v: dict(geometry=x["initial"]["geometry"], full=x["full_initial"]) for v, x in reports.items()
        },
        s1=setup["s1"],
        sampler=setup["sampling"],
        optimizer=setup["optimizer"],
        epochs={
            v: [
                dict(
                    epoch=e["epoch"],
                    counts=e["counts"],
                    ramp=e["ramp"],
                    student_sha=e["input_sha"],
                    teacher_pair_sha=e["pair_sha"],
                    rates=e["learning_rates"],
                )
                for e in x["epochs"]
            ]
            for v, x in reports.items()
        },
    )


def collect_audits(root):
    setup = setup_at(root)
    for stage, name in (
        ("smoke", "SHARED_INITIALIZATION_AUDIT.json"),
        ("train", "TRAINING_FAIRNESS_AUDIT.json"),
    ):
        ready = [v for v in GROUPS if (root / stage / v / "COMPLETE.json").is_file()]
        if ready:
            write(root / name, training_audit(root, setup, stage, ready))
    folders = {v: root / "smoke" / v for v in GROUPS}
    folders["D-R2"] = root / "accept/D-R2"
    for name in ("BASELINE_EQUIVALENCE_REPORT.json", "SMOKE_TEST_REPORT.json", "GRADIENT_CHECK.json"):
        observed = {
            v: read(path / name)
            for v, path in folders.items()
            if (path / "COMPLETE.json").is_file() and (path / name).is_file()
        }
        if observed:
            write(
                root / ("GRADIENT_PATH_REPORT.json" if name == "GRADIENT_CHECK.json" else name),
                dict(source=setup["source"], contract=identity(setup), groups=observed),
            )
    resources = {p.stem: read(p) for p in sorted((root / "resources").glob("*.json"))}
    write(root / "GPU_RESOURCE_REPORT.json", resources)


def scope_sources(root, setup, scope):
    for v, ref in setup["refs"].items():
        row = ref["scopes"][scope]
        path = Path(row["path"])
        require(path / "RESULT_INDEX.json", row["index"])
        if read(path / "CONTRACT.json")["id"] != row["contract"]:
            raise ValueError(f"Historical receipt contract changed: {path}")
        yield v, scope_frames(path, v, ref["source"], row["weight"])
    for v in (*GROUPS, *(("D-R2",) if scope != "pilot3" else ())):
        folder = root / "evaluation" / v / scope
        path = root / "train" / v / "epochs" / f"{int(scope[-1]):02d}" / "EPOCH.json"
        req = read(folder / "CONTRACT.json")["request"]
        if (
            req["setup"] != identity(setup)
            or req["scope"] != scope
            or req["fixed"] != setup["history"]["fixed"]
        ):
            raise ValueError(f"New scope is bound to another run or fixed truth: {folder}")
        weight = setup["refs"]["R2"]["weight"] if v == "D-R2" else read(path)["hashes"]["weights.pth"]
        yield v, scope_frames(folder, v, setup["source"], weight)


def arm_name(variant, switch):
    if switch == "base":
        return "D0" if variant == "D-R2" else variant
    if switch == "D1":
        return "R2_off" if variant == "D-R2" else "R6_off"
    return ("DR2" if variant == "D-R2" else variant) + "_" + switch


def strata_names(t):
    return ["all", "anchors_" + anchor_bin(t["ego_anchor_count"]), "points_" + t["point_group"]] + [
        name for name in ("locally_missing", "peer_only", "peer_new", "ego_reliable") if t[name]
    ]


def ratio(num, den):
    return dict(numerator=num, denominator=den, value=num / den if den else None)


def paired(frame, truth, arms, totals, effects, rows, packed):
    hits = {name: match_ids(arm) for name, arm in arms.items()}
    for label, (a, b) in CONTRASTS.items():
        if a not in arms or b not in arms:
            continue
        fp = paired_false_positives(arms[b], arms[a])
        new, old = hits[a] - hits[b], hits[b] - hits[a]
        effects[label].update(new_fp=fp["new"], removed_fp=fp["removed"], recovered=len(new), lost=len(old))
        recovered, lost = sorted(new), sorted(old)
        rows.append(
            dict(
                frame=frame,
                contrast=label,
                recovered=recovered,
                lost=lost,
                new_fp=fp["new"],
                removed_fp=fp["removed"],
                new_fp_indices=fp["new_indices"],
            )
        )
        if a in ("R6", "D0") and a in packed:
            residual = set(packed[a].get("model_mechanism", {}).get("fp_on_residual_indices", ()))
            effects[label]["new_fp_on_residual"] += len(residual.intersection(fp["new_indices"]))
        for target in truth:
            oid = target["id"]
            for name in strata_names(target):
                totals[label, name].update(
                    gt=1,
                    tp=int(oid in hits[a]),
                    base_tp=int(oid in hits[b]),
                    recovered=int(oid in new),
                    lost=int(oid in old),
                )


def summarize_content(rows):
    output = {}
    for key, samples in sorted(rows.items()):
        n = sum(x["n"] for x in samples)
        total = sum(x["sum"] for x in samples)
        frame_means = [x["mean"] for x in samples if x["n"]]
        medians = [x["median"] for x in samples if x["n"]]
        output[key] = dict(
            n=n,
            sum=total,
            mean=total / n if n else None,
            frames=len(frame_means),
            median_of_frame_medians=float(np.median(medians)) if medians else None,
            frame_mean_quantiles=dict(
                zip(
                    ("p05", "p25", "p50", "p75", "p95", "p99"),
                    np.quantile(frame_means, [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).tolist(),
                    strict=True,
                )
            )
            if frame_means
            else {},
        )
    return output


def append_measure(dest, row, truth, frame, collect_rows):
    dest["frames"] += 1
    dest["empty"] += int(row["empty"])
    dest["geometry"].update(row.get("geometry", {}))
    dest["mechanism"].update(row.get("model_mechanism", {}).get("counts", {}))
    residue = dict(row.get("residual", {}))
    if "gain" in residue:
        dest["gains"].append(residue.pop("gain"))
    dest["residual"].update(residue)
    dest["teacher"].update(row.get("teacher_counts", {}))
    for name, arm in row["arms"].items():
        dest["switch"][name].update(
            frames=1,
            changed_cells=arm["changed"],
            changed_frames=int(arm["changed"] > 0),
            fixed_gate_frames=int(row.get("fixed_reference_gate", False)),
        )
        for k, count in arm.get("head_change", {}).items():
            dest["switch"][name].update(
                {k + "_n": count["n"], k + "_changed": count["changed"], k + "_abs_sum": count["sum"]}
            )
            key = k + "_max"
            dest["switch"][name][key] = max(dest["switch"][name][key], count["max"])
    for region, stats in row.get("refine", {}).get("regions", {}).items():
        for name, value in stats.items():
            dest["content"][region + "/" + name].append(value)
    for target in row.get("refine", {}).get("target", ()):
        dst = dest["target_content"][anchor_bin(target["anchors"])]
        dst["relative_content"].append(target["content"])
        for name, value in target["differences"].items():
            dst[name + "_write_difference"].append(value)
    for i, target in enumerate(row.get("teacher", ())):
        if not target["final"]:
            continue
        info = {k: v for k, v in target.items() if not isinstance(v, list)}
        collect_rows.append(
            dict(
                scene=frame[0],
                frame=frame[1],
                target=truth[i]["id"],
                point_group=truth[i]["point_group"],
                ego_anchors=truth[i]["ego_anchor_count"],
                **info,
            )
        )


def new_measures():
    return dict(
        frames=0,
        empty=0,
        geometry=Counter(),
        mechanism=Counter(),
        residual=Counter(),
        gains=[],
        teacher=Counter(),
        switch=defaultdict(Counter),
        content=defaultdict(list),
        target_content=defaultdict(lambda: defaultdict(list)),
        common_teacher={"old": Counter(), "added": Counter()},
    )


def common_teacher(r2, r6, summary):
    if not r2 or not r6:
        return
    for before, after in zip(r2, r6, strict=True):
        for tag in summary:
            cells = set(before[tag + "_region"]) & set(after[tag + "_region"])
            if not cells:
                continue
            counts = summary[tag]
            counts.update(grids=len(cells), targets=1)
            for group, row in (("R2", before), ("R6", after)):
                indices = [i for i, cell in enumerate(row["region"]) if cell in cells]
                for stage in ("before", "after"):
                    counts[f"{group}_{stage}"] += sum(row[f"{stage}_by_cell"][i] for i in indices)


def finish_measures(raw):
    raw["content"] = summarize_content(raw["content"])
    raw["target_content"] = {k: summarize_content(v) for k, v in raw["target_content"].items()}
    geom = raw["geometry"]
    teacher = raw["teacher"]
    raw["teacher_rates"] = {
        "own_vote_support": ratio(teacher["own_supported"], teacher["final"]),
        "any_vote_support": ratio(teacher["scene_supported"], teacher["final"]),
        "teacher_before": ratio(teacher["error_before"], teacher["final"]),
        "teacher_after": ratio(teacher["error_after"], teacher["final"]),
        **{
            f"relative_at_least_{t}": ratio(teacher[f"effective_{t}"], teacher["final"])
            for t in (0.001, 0.01, 0.05)
        },
        **{
            f"own_relative_at_least_{t}": ratio(teacher[f"own_effective_{t}"], teacher["own_supported"])
            for t in (0.001, 0.01, 0.05)
        },
    }
    for subset, denominator in (("old", "original"), ("new", "added")):
        raw["teacher_rates"][subset + "_region"] = {
            "own_vote_support": ratio(teacher[subset + "_own_supported"], teacher[denominator]),
            "any_vote_support": ratio(teacher[subset + "_scene_supported"], teacher[denominator]),
            **{
                f"own_relative_at_least_{t}": ratio(
                    teacher[f"{subset}_own_effective_{t}"], teacher[subset + "_own_supported"]
                )
                for t in (0.001, 0.01, 0.05)
            },
        }
    for row in raw["common_teacher"].values():
        for group in ("R2", "R6"):
            for stage in ("before", "after"):
                row[f"{group}_{stage}_mean"] = ratio(row[f"{group}_{stage}"], row["grids"])["value"]
    raw["foreground"] = dict(
        precision=ratio(geom["fg_tp"], geom["fg_predictions"]), recall=ratio(geom["fg_tp"], geom["fg_positive"])
    )
    raw["offset"] = dict(
        error_m=ratio(geom["center_error_sum_m"], geom["center_errors"]),
        zero_offset_m=ratio(geom["zero_offset_error_sum_m"], geom["center_errors"]),
    )
    return raw


def inspect_scope(root, setup, scope, pairs_path):
    frames = {w: [] for w in WEATHER}
    effects = defaultdict(lambda: defaultdict(Counter))
    strata = defaultdict(lambda: defaultdict(Counter))
    stats = defaultdict(new_measures)
    coverage = defaultdict(list)
    labels, inputs = zip(*scope_sources(root, setup, scope), strict=True)
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    temp = pairs_path.with_suffix(".jsonl.partial")
    import json

    with temp.open("w", encoding="utf8", newline="\n") as details:
        for frame_rows in zip(*inputs, strict=True):
            key = frame_rows[0]["key"]
            if any(
                r["key"]["frame"] != key["frame"] or r["key"]["assets"] != key["assets"] for r in frame_rows
            ):
                raise ValueError("Paired scores have different frame or asset identities")
            for w in WEATHER:
                packed = {v: r["payload"]["weather"][w] for v, r in zip(labels, frame_rows, strict=True)}
                physical_truth = packed["R2"]["truth"]
                predicted, current = {}, {}
                for v, row in packed.items():
                    if any(row[k] != packed["R2"][k] for k in ("slot_sha", "fixed_ids", "roster")):
                        raise ValueError(f"Evaluation inputs changed: {key['frame']} {v}/{w}")
                    raw_truth = [{k: x[k] for k in x if k != "ego_anchor_count"} for x in row["truth"]]
                    if raw_truth != [{k: x[k] for k in x if k != "ego_anchor_count"} for x in physical_truth]:
                        raise ValueError(f"Pre-intervention strata changed: {key['frame']} {v}/{w}")
                    historical = v in ("R2", "M0")
                    for switch, arm in row["arms"].items():
                        if historical and switch != "base":
                            continue
                        name = arm_name(v, switch)
                        predicted[name] = arm["prediction"]
                    if not historical:
                        current[arm_name(v, "base")] = row
                        append_measure(stats[w, v], row, physical_truth, key["frame"], coverage[w, v])
                if "D-R2" in packed:
                    common_teacher(
                        packed["D-R2"].get("teacher_expanded_audit"),
                        packed["R6"].get("teacher"),
                        stats[w, "R6"]["common_teacher"],
                    )
                # The independently scored arm must also preserve the historical AP and counts.
                rows = []
                paired(key["frame"], physical_truth, predicted, strata[w], effects[w], rows, current)
                for row in rows:
                    details.write(json.dumps(dict(weather=w, **row), ensure_ascii=False) + "\n")
                matches = {
                    k: dict(
                        matches={
                            q: {n: m[n] for n in ("score", "gt", "tp", "fp")} for q, m in arm["matches"].items()
                        }
                    )
                    for k, arm in predicted.items()
                }
                frames[w].append(dict(frame=key["frame"], arms=matches))
    temp.replace(pairs_path)
    scores, per_scene, per_stratum, comparisons, curves = [], [], [], {}, {}
    for w, data in frames.items():
        expected = setup["config"]["validation_frames" if scope == "full6" else "pilot_frames"]
        if len(data) != expected:
            raise ValueError(f"Wrong frame count {scope}/{w}")
        names = list(data[0]["arms"])
        if any(set(row["arms"]) != set(names) for row in data):
            raise ValueError(f"An arm is missing frames: {scope}/{w}")
        values = {name: [r["arms"][name] for r in data] for name in names}
        all_scores = {name: count_scores(rows, True) for name, rows in values.items()}
        if "D0" in names:
            for q, d0 in all_scores["D0"].items():
                old = all_scores["R2"][q]
                if (
                    any(d0[k] != old[k] for k in ("GT", "TP", "FP", "FN"))
                    or abs(100 * (d0["ap"] - old["ap"])) > setup["config"]["equivalence_ap_pp"]
                ):
                    raise ValueError(f"D0 did not reproduce historical R2 AP/counts: {scope}/{w}/{q}")
        policy = {k: {a: 1, b: -1} for k, (a, b) in CONTRASTS.items() if a in names and b in names}
        comparisons[w] = factorial(data, policy, score_config(), True)
        curves[w] = {}
        ref = all_scores["M0"]["0.7"]
        for name, item in all_scores.items():
            curves[w][name] = pr_curve([p["matches"]["0.7"] for p in values[name]], ref["FP"], ref["TP"])
            for q, m in item.items():
                target_count = setup["config"]["validation_targets" if scope == "full6" else "pilot_targets"]
                if m["GT"] != target_count:
                    raise ValueError(f"Wrong fixed truth: {scope}/{w}/{name}")
                scores.append(
                    dict(
                        scope=scope,
                        weather=w,
                        variant=name,
                        protocol="F",
                        iou=q,
                        frames=len(data),
                        **m,
                        precision=ratio(m["TP"], m["TP"] + m["FP"])["value"],
                        recall=m["TP"] / m["GT"],
                    )
                )
        for k, result in comparisons[w].items():
            a, b = CONTRASTS[k]
            ref = all_scores[b]["0.7"]
            curve = pr_curve([p["matches"]["0.7"] for p in values[a]], ref["FP"], ref["TP"])
            base_curve = pr_curve([p["matches"]["0.7"] for p in values[b]], ref["FP"], ref["TP"])
            result.update(
                effects[w][k],
                reference_fp=ref["FP"],
                reference_tp=ref["TP"],
                equal_fp_budget_recall=curve["equal_fp_budget_recall"],
                base_equal_fp_budget_recall=base_curve["equal_fp_budget_recall"],
                equal_recall_fp=curve["equal_recall_fp"],
                base_equal_recall_fp=base_curve["equal_recall_fp"],
                local_missing=dict(strata[w][k, "locally_missing"]),
            )
            per_scene.extend(
                dict(scope=scope, weather=w, contrast=k, scene=s, ap70_pp=x)
                for s, x in result["scene_pp"].items()
            )
        for (contrast, name), row in strata[w].items():
            if row["gt"]:
                per_stratum.append(
                    dict(
                        scope=scope,
                        weather=w,
                        contrast=contrast,
                        stratum=name,
                        **row,
                        net=row["recovered"] - row["lost"],
                        recall=row["tp"] / row["gt"],
                        baseline_recall=row["base_tp"] / row["gt"],
                    )
                )
    mechanisms = {w: {v: finish_measures(m) for (ww, v), m in stats.items() if ww == w} for w in WEATHER}
    cover = [
        dict(scope=scope, weather=w, variant=v, **record)
        for (w, v), rows in coverage.items()
        for record in rows
    ]
    return scores, per_scene, per_stratum, comparisons, curves, mechanisms, cover


def numbers(within):
    x, interval = within["pooled_pp"], within["scene_paired_interval95_pp"]
    ci = f"[{interval[0]:+.3f}, {interval[1]:+.3f}]" if interval is not None else "样本不足"
    local = within["local_missing"]
    return (
        f"{x:+.3f} pp，场景配对区间 {ci}，净检出 {within['net_recovery']:+d}，"
        f"净误检 {within['net_fp']:+d}，局部缺失净变化 "
        f"{local.get('recovered', 0)-local.get('lost', 0):+d}"
    )


def signal(row):
    interval = row["scene_paired_interval95_pp"]
    local = row["local_missing"]
    budget_gain = row["equal_fp_budget_recall"]
    comparison = row["base_equal_fp_budget_recall"]
    return bool(
        row["pooled_pp"] > 0
        and interval is not None
        and interval[0] > 0
        and row["fp_budget_pass"]
        and (budget_gain is not None and comparison is not None and budget_gain >= comparison)
        and local.get("recovered", 0) > local.get("lost", 0)
    )


def mechanism_decision(scope, extra, diagnostic, improved):
    content = diagnostic["content"].get("allowed/relative_content", {})
    cosine = diagnostic["content"].get("allowed/cosine", {}).get("mean")
    median = content.get("frame_mean_quantiles", {}).get("p50")
    usable = content.get("frames", 0) >= extra["expand_min_active_frames"]
    magnitude = diagnostic["residual"]
    comparable = median is not None and cosine is not None
    detection = any(
        abs(scope[k]["pooled_pp"]) >= extra["expand_ap_pp"]
        for k in ("DR2_D2-D0", "DR2_D3-D0", "DR2_D4-D0")
        if k in scope
    )
    changed = diagnostic["switch"].get("D2", {}).get("changed_frames", 0)
    relative = diagnostic["teacher_rates"]["relative_at_least_0.05"]["value"]
    status = "证据不足"
    if usable and comparable:
        if median >= extra["expand_content_ratio"]:
            status = "内容改变重建并影响检测" if detection else "特征内容变化明显，检测变化有限"
        elif not detection and cosine >= 0.99:
            status = "允许写回区主要表现为零输入输出与原门控"
        elif not detection and relative is not None and relative <= 0.05:
            status = "监督区的实际写回普遍较弱，检测变化有限"
    return dict(
        status=status,
        reference_held=True,
        paired_pilot=scope,
        input_response_median_frame_mean=median,
        cosine_mean=cosine,
        changed_frames=changed,
        relative_ge_5pct_on_supervision=relative,
        residual=magnitude,
        detection_magnitude_flag=detection,
        robust_full_switch=improved,
    )


def final_decision(setup, scopes, stats):
    lines = [
        "# 中心投票重构的收益归因与晴天监督修复",
        "",
        "主结果为第 6 轮、829 个验证帧、每种天气 6224 个固定晴天真值。AP70 按官方方法逐帧累计。",
        "区间使用按场景等权的配对重采样。各表同时列出固定误检预算下的召回率。以下差值单位为百分点（pp）。",
        "",
        "## 冻结干预和训练对照",
        "",
    ]
    decisions = {}
    for w in WEATHER:
        full, pilot = scopes["full6"][w], scopes["pilot6"][w]
        r2, r6 = stats["full6"][w]["D-R2"], stats["full6"][w]["R6"]
        m2, m6 = stats["pilot6"][w]["D-R2"], stats["pilot6"][w]["R6"]
        root_gain = full["R2-M0"]["pooled_pp"]
        left = full["R2_off-M0"]["pooled_pp"]
        residual_signal = signal(full["R6-R6_off"])
        retained = left / root_gain if root_gain > 0 else None
        dr_names = ("DR2_D2-D0", "DR2_D3-D0", "DR2_D4-D0")
        stage = full if all(k in full for k in dr_names) else pilot
        mechanism = mechanism_decision(stage, setup["config"], m2, signal(full["R2-R2_off"]))
        rt2, rt6 = r2["teacher_rates"], r6["teacher_rates"]
        own = "own_relative_at_least_0.05"
        r2_content = m2["content"].get("allowed/relative_content", {}).get("mean")
        r6_content = m6["content"].get("allowed/relative_content", {}).get("mean")
        partition = r6["teacher"]
        same_old_counts = (
            partition["original"] == r2["teacher"]["original"]
            and partition["supervised_targets"] == r2["teacher"]["supervised_targets"]
        )
        common = r6["common_teacher"]["added"]
        pass_clean = scopes["full6"]["clean"]["R6-R2"]["pooled_pp"] >= -0.5
        go = residual_signal and signal(full["R6-R2"]) and pass_clean
        r5_signal = signal(full["R5-R4"]) or signal(full["R2_off-R5"])
        preferred = (
            "R6 作为跨车复验候选"
            if go
            else "优先复验 R2 训练与关闭写回的路线"
            if signal(full["R2_off-R5"])
            else "优先复验 R5 的直接监督"
            if signal(full["R5-R4"])
            else "优先复验 R4 的几何辅助监督"
            if signal(full["R4-M0"])
            else "暂以匹配基线为起点"
        )
        decisions[w] = dict(
            retained_fraction_of_r2_ap_gain=retained,
            specific_refine_diagnostic=mechanism,
            r2_content_scope="full6" if stage is full else "pilot6",
            positive_supported_contrasts=[k for k in CONTRASTS if k in full and signal(full[k])],
            supervision=dict(
                actual_candidates=dict(partition),
                historical_region_counts_equal=same_old_counts,
                r2=rt2,
                r6=rt6,
                matched_added_grids=dict(common),
            ),
            allowable_content_means=dict(r2=r2_content, r6=r6_content),
            candidate_for_followup=preferred,
            single_seed=True,
            clean_r6_drop_no_more_than_half_pp=pass_clean,
            mechanism_has_extra_diagnostic=r5_signal,
        )
        lines += [
            f"### {w}",
            "",
            f"- R2 对 M0 为 {numbers(full['R2-M0'])}。关闭写回后对 M0 为 "
            f"{numbers(full['R2_off-M0'])}。正收益保留比例为 {retained:.1%}。"
            if retained is not None
            else f"- R2 对 M0 为 {numbers(full['R2-M0'])}。关闭写回后对 M0 为 {numbers(full['R2_off-M0'])}。",
            f"- R2 完整减关闭写回为 {numbers(full['R2-R2_off'])}。" f"R6 完整减关闭写回为 {numbers(full['R6-R6_off'])}。",
            f"- R4 对 M0、R5 对 R4 分别为 {numbers(full['R4-M0'])} 和 {numbers(full['R5-R4'])}。",
            f"- R2 对 R5、R2 关闭写回对 R5 分别为 {numbers(full['R2-R5'])} 和 {numbers(full['R2_off-R5'])}。",
            f"- R6 对 R2、两者都关闭写回后的差分别为 {numbers(full['R6-R2'])} 和 " f"{numbers(full['R6_off-R2_off'])}。",
            f"- R2 输入干预按 {decisions[w]['r2_content_scope']} 评测，结果为"
            f"「{mechanism['status']}」。零输入改变了 {mechanism['changed_frames']} 个 Pilot 帧的写回张量。"
            f"允许写回区的相对内容变化格加权均值在 R2/R6 上分别为 {r2_content} / {r6_content}。",
            f"- R6 原监督格 {partition['original']}，新增 {partition['added']}，其中中心附近 "
            f"{partition['center_added']}。有自身投票支撑且达到参考幅度 5% 的格数/自身支撑格数，"
            f"R2 为 {rt2[own]['numerator']}/{rt2[own]['denominator']}，"
            f"R6 为 {rt6[own]['numerator']}/{rt6[own]['denominator']}。",
            f"- 合法监督格上的误差均值，R2 从 {rt2['teacher_before']['value']} 到 {rt2['teacher_after']['value']}，"
            f"R6 从 {rt6['teacher_before']['value']} 到 {rt6['teacher_after']['value']}。"
            "同一组的前后误差对应同一批监督格。跨组读数可受监督区域差异影响。",
            f"- 两组都符合保护规则的新增候选中，共有 {common['grids']} 个格可直接比对，"
            f"写回后误差均值为 R2 {common['R2_after_mean']}、R6 {common['R6_after_mean']}。",
            f"- 后续选择为「{preferred}」。",
            "",
        ]
    lines += [
        "## 证据边界",
        "",
        "冻结开关只检验既有模型在推理时对写回的依赖。训练对照检验加入不同损失与路径后学到的模型差异。",
        "真实输入与零输入的向量差、余弦及固定参考下的门控结果共同构成内容证据。" "框外残差和新增误检的空间重合只用于记录关联。",
        "缺失区域的教师误差、投票支撑与残差幅度需和检测对照一起解读。"
        "继续去偏置或调整权重前，结合各天气的实际写回、裁剪、固定误检预算和场景区间。"
        "单种子结果仍需独立重复，多车写回与通信效果需要另外实测。",
    ]
    return dict(primary="full6/F/AP70", source=setup["source"], weather=decisions), "\n".join(lines) + "\n"


def report(root):
    from gspr_stage2_supervision_validation.preflight import boot_cpu

    setup = setup_at(root)
    collect_audits(root)
    fair = training_audit(root, setup, "train", GROUPS)
    boot_cpu(setup["history"]["paths"]["runtime"])
    files = {}

    def emit(name, data, table=False):
        if table:
            fields = list(dict.fromkeys(k for r in data for k in r))
            buf = io.StringIO()
            if fields:
                writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
            text(root / name, buf.getvalue())
        elif isinstance(data, str):
            text(root / name, data)
        else:
            write(root / name, data)
        files[name] = digest(root / name)

    scores, scenes, strata, cover, stats, contrasts = [], [], [], [], {}, {}
    for scope, name in (
        ("pilot3", "PILOT_AP_COMPARISON_EPOCH3.csv"),
        ("pilot6", "PILOT_AP_COMPARISON_EPOCH6.csv"),
        ("full6", "FULL_VAL_AP_COMPARISON_EPOCH6.csv"),
    ):
        pair_name = f"paired/{scope}.jsonl"
        rows, scene_rows, stratum_rows, contrasts[scope], curves, stats[scope], teacher_rows = inspect_scope(
            root, setup, scope, root / pair_name
        )
        files[pair_name] = digest(root / pair_name)
        scores.extend(rows)
        scenes.extend(scene_rows)
        strata.extend(stratum_rows)
        cover.extend(teacher_rows)
        emit(name, rows, True)
        emit(f"PR_CURVES_{scope}.json", curves)

    def report_scores(name, variants, full=False):
        emit(
            name, [r for r in scores if r["variant"] in variants and (not full or r["scope"] == "full6")], True
        )

    def diagnostics(variants, select):
        return {
            scope: {w: {v: select(m) for v, m in row.items() if v in variants} for w, row in block.items()}
            for scope, block in stats.items()
        }

    report_scores("DR2_FULL_SWITCH_AP_COMPARISON.csv", ("M0", "R2", "D0", "R2_off", "R4", "R5"), True)
    report_scores("DR2_BIAS_DIAGNOSTIC_AP.csv", ("D0", "DR2_D2", "DR2_D3", "DR2_D4"))
    report_scores("R6_FULL_SWITCH_AP_COMPARISON.csv", ("R6", "R6_off", "R2", "R2_off"), True)
    emit("ATTRIBUTION_CONTRAST_REPORT.json", contrasts)
    emit("SCENE_COMPARISON.csv", scenes, True)
    emit("TARGET_STRATIFIED_COMPARISON.csv", strata, True)
    emit(
        "DR2_TARGET_STRATIFIED_REPORT.csv", [r for r in strata if r["contrast"].startswith(("R2", "DR2"))], True
    )
    hist = {
        (r["scope"], r["weather"], r["iou"], r["variant"]): r for r in scores if r["variant"] in ("M0", "R2")
    }
    history_rows = []
    for row in scores:
        key = (row["scope"], row["weather"], row["iou"])
        history_rows.append(
            row | {f"vs_{v}_pp": 100 * (row["ap"] - hist[(*key, v)]["ap"]) for v in ("M0", "R2")}
        )
    emit("HISTORICAL_M0_R2_COMPARISON.csv", history_rows, True)
    emit(
        "DR2_ZERO_INPUT_REPORT.json",
        diagnostics(
            ("D-R2",),
            lambda x: dict(
                fixed_reference_gate=x["switch"].get("D2"),
                content=x["content"],
                expansion=read(root / "evaluation/D-R2/BIAS_EXPANSION_DECISION.json"),
            ),
        ),
    )
    emit(
        "DR2_CONTENT_SENSITIVITY_REPORT.json",
        diagnostics(
            ("D-R2",),
            lambda x: dict(
                regions=x["content"],
                anchors=x["target_content"],
                execution=x["switch"],
            ),
        ),
    )
    emit(
        "DR2_BIAS_REMOVAL_REPORT.json",
        diagnostics(
            ("D-R2",),
            lambda x: dict(
                execution={k: x["switch"].get(k) for k in ("D3", "D4")},
                regions={k: v for k, v in x["content"].items() if "/D3_" in k or "/D4_" in k},
            ),
        ),
    )
    emit(
        "R6_REFINE_CONTENT_REPORT.json",
        diagnostics(
            ("R6", "D-R2"),
            lambda x: dict(
                regions=x["content"],
                anchors=x["target_content"],
                execution=x["switch"],
            ),
        ),
    )
    emit("FOREGROUND_REPORT.json", diagnostics(GROUPS, lambda x: x["foreground"] | dict(counts=x["geometry"])))
    emit("CENTER_OFFSET_REPORT.json", diagnostics(GROUPS, lambda x: x["offset"]))
    emit("R6_SUPERVISION_EXPANSION_REPORT.json", diagnostics(("R6", "R5", "D-R2"), lambda x: x["teacher"]))
    emit("R6_SUPERVISION_COVERAGE_REPORT.csv", cover, True)
    emit(
        "R6_TEACHER_ERROR_BEFORE_AFTER.csv",
        [
            {
                k: r[k]
                for k in (
                    "variant",
                    "scope",
                    "weather",
                    "scene",
                    "frame",
                    "target",
                    "final",
                    "original",
                    "added",
                    "weight",
                    "error_before",
                    "error_after",
                    "old_error_before",
                    "old_error_after",
                    "new_error_before",
                    "new_error_after",
                )
            }
            for r in cover
        ],
        True,
    )
    emit("R6_MATCHED_TEACHER_GRID_REPORT.json", diagnostics(("R6",), lambda x: x["common_teacher"]))
    emit("R6_OWN_VOTE_COVERAGE_REPORT.json", diagnostics(("R6", "D-R2"), lambda x: x["teacher_rates"]))
    emit(
        "R6_RESIDUAL_AMPLITUDE_REPORT.json",
        diagnostics(
            ("R6", "D-R2"),
            lambda x: dict(
                scale=x["residual"],
                gain=[min(x["gains"]), max(x["gains"])] if x["gains"] else [],
                ratios=x["teacher_rates"],
                mechanism=x["mechanism"],
            ),
        ),
    )
    emit(
        "R6_BACKGROUND_RESIDUAL_REPORT.json",
        diagnostics(
            ("R6", "D-R2"),
            lambda x: dict(
                mechanism={k: v for k, v in x["mechanism"].items() if "background" in k},
                refine={k: v for k, v in x["content"].items() if k.startswith("background")},
            ),
        ),
    )
    trained_weights = {}
    for name in (
        "TRAINING_LOSS_REPORT.json",
        "MODULE_ACTIVATION_REPORT.json",
        "GRADIENT_CHECK.json",
        "PARAMETER_UPDATE_REPORT.json",
    ):
        emit(name, {v: read(root / "train" / v / name) for v in GROUPS})
    for v in GROUPS:
        folder = root / "train" / v
        trained_weights[v] = {}
        for epoch in (3, 6):
            e = folder / "epochs" / f"{epoch:02d}"
            trained_weights[v][f"epoch{epoch}"] = dict(
                sha=read(e / "EPOCH.json")["hashes"]["weights.pth"], path=str(e / "weights.pth")
            )
    emit("CHECKPOINT_IDENTITY.json", read(root / "preflight/CHECKPOINT_IDENTITY.json") | trained_weights)
    decision, markdown = final_decision(setup, contrasts, stats)
    emit("RESEARCH_DECISION.json", decision | dict(training_fairness=fair["status"]))
    emit("FINAL_REPORT.md", markdown)
    for name in (
        "RUN_CONTRACT.json",
        "SOURCE_SHA256.json",
        "TRAINING_FAIRNESS_AUDIT.json",
        "SHARED_INITIALIZATION_AUDIT.json",
        "BASELINE_EQUIVALENCE_REPORT.json",
        "SMOKE_TEST_REPORT.json",
        "GRADIENT_PATH_REPORT.json",
        "GPU_RESOURCE_REPORT.json",
    ):
        files[name] = digest(root / name)
    receipt_indexes = {}
    for p in sorted((root / "evaluation").glob("*/*/RESULT_INDEX.json")):
        receipt_indexes[p.relative_to(root).as_posix()] = digest(p)
        contract = p.parent / "CONTRACT.json"
        files[contract.relative_to(root).as_posix()] = digest(contract)
    epoch_receipts = {
        p.relative_to(root).as_posix(): digest(p) for p in sorted(root.glob("train/*/epochs/*/EPOCH.json"))
    }
    write(
        root / "REPORT_INDEX.json",
        dict(
            source=setup["source"],
            contract=identity(setup),
            historical=setup["refs"],
            data=dict(fixed=setup["history"]["fixed"], train_manifest=setup["train_manifest_sha"]),
            weights=trained_weights,
            outputs=files,
            receipt_indexes=receipt_indexes,
            epoch_receipts=epoch_receipts,
            mutable_state="RUN_STATUS.json",
        ),
    )
    print(f"PASS combined reports at {root}", flush=True)
