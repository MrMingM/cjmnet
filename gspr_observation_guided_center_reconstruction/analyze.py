"""Read only sealed checkpoints and indexed predictions. Compare groups on exactly the same frames."""
from collections import Counter, defaultdict

import numpy as np

from gspr_context_propagation_a7.evaluate import paired_false_positives
from gspr_evidential_geometry_cooperation.summaries import pr_curve
from gspr_joint_degradation_diagnostics.common import checked_complete, config as scoring_config, tabulate
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial
from scorw_diagnostics.core import text

from .common import GROUPS, WEATHER, checked, identity, read, require, source_id, write

FACTORS = {
    "M1-M0": {"M1": 1, "M0": -1},
    "M2-M0": {"M2": 1, "M0": -1},
    "M3-M0": {"M3": 1, "M0": -1},
    "M3-M1": {"M3": 1, "M1": -1},
    "M3-M2": {"M3": 1, "M2": -1},
    "joint_contrast": {"M3": 1, "M1": -1, "M2": -1, "M0": 1},
}


def fairness(root, stage, variants):
    reports = {}
    for v in variants:
        f = root / stage / v
        if not checked(f):
            raise ValueError(f"Missing completed {stage}/{v}")
        receipt = read(f / "CONTRACT.json")["request"]
        if receipt["source"] != source_id() or receipt["setup"] != identity(
            read(root / "preflight/RUN_CONTRACT.json")
        ):
            raise ValueError("Mismatched source or calibrated settings in sealed " + stage + "/" + v)
        reports[v] = read(f / "TRAINING_LOSS_REPORT.json")
    epoch_inputs = {v: [(r["input_sha"], r["counts"]) for r in t["epochs"]] for v, t in reports.items()}
    if len({identity(x) for x in epoch_inputs.values()}) != 1:
        raise ValueError(
            f"Student frames, weather, effective slots or optimizer counts differ across {stage}"
        )
    for module in ("og_vote", "og_feedback"):
        if len({t["initial"][module] for t in reports.values() if module in t["initial"]}) > 1:
            raise ValueError(f"Unmatched initialization of {module}")
    pairs = {v: [r["pair_sha"] for r in t["epochs"]] for v, t in reports.items() if v in ("M2", "M3")}
    if len({identity(v) for v in pairs.values()}) > 1:
        raise ValueError("Teacher references or common training targets differ between M2 and M3")
    row = dict(
        stage=stage,
        variants=list(variants),
        status="verified" if len(variants) == 4 else "partial",
        student=epoch_inputs,
        teacher=pairs,
        initial={v: t["initial"] for v, t in reports.items()},
    )
    write(
        root
        / stage
        / (
            "TRAINING_FAIRNESS_AUDIT.json"
            if len(variants) == 4
            else "FAIRNESS_" + "_".join(variants) + ".json"
        ),
        row,
    )
    return row


def ratio(n, d):
    return n / d if d else None


def load_scope(root, v, scope):
    folder = root / "evaluation" / v / scope
    checked_complete(folder)
    request = read(folder / "CONTRACT.json")
    if request["request"]["code"] != source_id() or request["request"]["variant"] != v:
        raise ValueError("Evaluation identity mismatch")
    index = read(folder / "RESULT_INDEX.json")
    if len(index) != len(request["request"]["frames"]):
        raise ValueError("Prediction index length mismatch")
    for i, key in enumerate(request["request"]["frames"], 1):
        name = f"{i:04d}.json"
        path = folder / "frames" / name
        require(path, index[name])
        row = read(path)
        if (
            row["key"]["contract"] != request["id"]
            or row["key"]["frame"] != key
            or row["payload"]["frame"] != key
            or identity(row["payload"]) != row["sha"]
        ):
            raise ValueError("Cached frame belongs to another contract")
        yield row


def evaluation(root, scope):
    from .evaluate import SWITCHES

    ap_rows, scenes, strata = [], [], []
    factors, curves, switches, measures = {}, {}, {}, {}
    frames = {w: [] for w in WEATHER}
    accum = defaultdict(Counter)
    groups = defaultdict(Counter)
    for idx, aligned in enumerate(zip(*(load_scope(root, v, scope) for v in GROUPS), strict=True)):
        keys = [r["key"] for r in aligned]
        if any(k["frame"] != keys[0]["frame"] or k["assets"] != keys[0]["assets"] for k in keys):
            raise ValueError("Unmatched evaluation assets across groups")
        for w in WEATHER:
            variants = [r["payload"]["weather"][w] for r in aligned]
            reference = variants[0]
            arms = {}
            ego_centers = variants[2]["arms"]["base"]["mechanism"].get("target_centers", {})
            multi_centers = variants[3]["arms"]["base"]["mechanism"].get("target_centers", {})
            for oid in ego_centers.keys() & multi_centers.keys():
                if multi_centers[oid]["sources"] > 1:
                    accum[w, "M3"].update(
                        paired_multi_targets=1,
                        paired_M2_error_m=ego_centers[oid]["center_error_m"],
                        paired_M3_error_m=multi_centers[oid]["center_error_m"],
                    )
            for v, row in zip(GROUPS, variants, strict=True):
                if any(row[k] != reference[k] for k in ("truth", "roster", "slot_sha", "fixed_ids")):
                    raise ValueError("Pre-intervention target bins, roster or physical input differ")
                observed = row["arms"]["base"]
                p = observed["prediction"]
                a = accum[w, v]
                a.update(observed["mechanism"]["counts"])
                a.update(frames=1, seconds=p["forward_seconds"])
                a["peak_bytes"] = max(a["peak_bytes"], observed["peak_bytes"])
                arms[v] = {"matches": p["matches"]}
                original = row["original_protocol"]
                arms[v + "_O*"] = {"matches": original["matches"]}
                arms[v + "_O"] = {
                    "matches": {
                        q: dict(m, gt=0) if original["none"] else m for q, m in original["matches"].items()
                    }
                }
                ref = reference["arms"]["base"]["prediction"]
                hit = {s["object_id"] for s in p["matches"]["0.7"]["pairs"]}
                base = {s["object_id"] for s in ref["matches"]["0.7"]["pairs"]}
                # FPs have no matched target. Attribute nearby unmatched centers separately and keep background.
                phit = {s["prediction_index"] for s in p["matches"]["0.7"]["pairs"]}
                fps = [b for j, b in enumerate(p["boxes"]) if j not in phit]
                assigned = Counter()
                for b in fps:
                    if row["truth"]:
                        center = np.asarray(b).mean(0)[:2]
                        d = np.linalg.norm(
                            np.asarray([t["center_xy"] for t in row["truth"]]) - center, axis=1
                        )
                        if d.min() <= 3:
                            assigned[int(np.argmin(d))] += 1
                            continue
                    groups[w, v, "fp_background"].update(fp=1)
                for it, t in enumerate(row["truth"]):
                    for group in ["all", "points_" + t["point_group"]] + [
                        k for k in ("ego_reliable", "peer_only", "peer_new", "locally_missing") if t[k]
                    ]:
                        counted = groups[w, v, group]
                        target = t["id"]
                        counted.update(
                            gt=1,
                            tp=int(target in hit),
                            base_tp=int(target in base),
                            recovered=int(target in hit - base),
                            lost=int(target in base - hit),
                            fp=assigned[it],
                        )
                if v in ("M2", "M3"):
                    extra = paired_false_positives(ref, p)
                    aligned_fp = set(observed["mechanism"].get("fp_on_residual_indices", []))
                    a.update(
                        extra_fps_vs_M0=extra["new"],
                        extra_fps_on_reconstruction=len(set(extra["new_indices"]) & aligned_fp),
                    )
                for name, control in row["arms"].items():
                    if name != "base":
                        arms[v + "_" + name] = {"matches": control["prediction"]["matches"]}
            frames[w].append(dict(frame=keys[0]["frame"], arms=arms))
    for w in WEATHER:
        rows = frames[w]
        if len(rows) != (829 if scope == "full6" else 180):
            raise ValueError("Evaluation coverage mismatch")
        factors[w] = factorial(rows, FACTORS, scoring_config(), True)
        curves[w], switches[w], measures[w] = {}, {}, {}
        for v in GROUPS:
            a = accum[w, v]
            measures[w][v] = dict(
                a,
                center_mae_m=ratio(a["center_error_sum_m"], a["center_errors"]),
                zero_offset_mae_m=ratio(a["zero_offset_error_sum_m"], a["center_errors"]),
                target_vote_error_m=ratio(a["centroid_error_m"], a["target_centers"]),
                paired_multisource_error_change_m=ratio(
                    a["paired_M3_error_m"] - a["paired_M2_error_m"], a["paired_multi_targets"]
                ),
                dispersion_m=ratio(a["dispersion_sum_m"], a["center_errors"]),
                fg_precision=ratio(a["fg_tp"], a["fg_predicted"]),
                fg_recall=ratio(a["fg_tp"], a["fg_actual"]),
                outside_vote_fraction=ratio(a["outside_fixed_box_votes"], a["anchors"]),
                strong_protected_fraction=ratio(a["strong_cells"] - a["strong_modified"], a["strong_cells"]),
                reconstruction_coverage=ratio(a["reconstructed_cells"], a["grid_cells"]),
                mean_inference_s=a["seconds"] / a["frames"],
            )
            for protocol, key in (("F", v), ("O", v + "_O"), ("O*", v + "_O*")):
                predictions = [r["arms"][key] for r in rows]
                metrics = count_scores(predictions, True)
                baseline_key = "M0" if protocol == "F" else "M0_" + protocol
                reference = count_scores([r["arms"][baseline_key] for r in rows], True)["0.7"]
                need = int(np.ceil(reference["TP"] * metrics["0.7"]["GT"] / max(reference["GT"], 1)))
                curves[w][key] = pr_curve([p["matches"]["0.7"] for p in predictions], reference["FP"], need)
                for q, m in metrics.items():
                    ap_rows.append(
                        dict(
                            scope=scope,
                            weather=w,
                            variant=v,
                            protocol=protocol,
                            iou=q,
                            **m,
                            precision=ratio(m["TP"], m["TP"] + m["FP"]),
                            recall=ratio(m["TP"], m["GT"]),
                        )
                    )
            if scope == "pilot6":
                policy = {n: {v + "_" + n: 1, v: -1} for n in SWITCHES[v]}
                switches[w][v] = factorial(rows, policy, scoring_config(), True)
        for label, r in factors[w].items():
            scenes.extend(
                dict(scope=scope, weather=w, contrast=label, scene=s, ap70_delta_pp=x)
                for s, x in r["scene_pp"].items()
            )
    for (w, v, g), c in groups.items():
        strata.append(
            dict(
                scope=scope,
                weather=w,
                variant=v,
                stratum=g,
                **{k: c[k] for k in ("gt", "tp", "base_tp", "recovered", "lost", "fp")},
                recall=ratio(c["tp"], c["gt"]),
            )
        )
    return ap_rows, scenes, strata, factors, curves, switches, measures


def report(root):
    from gspr_stage2_supervision_validation.preflight import boot_cpu

    boot_cpu(read(root / "historical/PREFLIGHT.json")["paths"]["runtime"])
    fair = fairness(root, "train", GROUPS)
    write(root / "TRAINING_FAIRNESS_AUDIT.json", fair)
    all_scenes, all_strata = [], []
    factors, measures, results, controls = {}, {}, {}, {}
    for scope, name in (
        ("pilot3", "PILOT_AP_COMPARISON_EPOCH3.csv"),
        ("pilot6", "PILOT_AP_COMPARISON_EPOCH6.csv"),
        ("full6", "FULL_VAL_AP_COMPARISON_EPOCH6.csv"),
    ):
        rows, scenes, strata, factors[scope], curves, switch, measures[scope] = evaluation(root, scope)
        results[scope] = rows
        tabulate(root / name, rows)
        write(root / f"PR_CURVES_{scope}.json", curves)
        if scope == "pilot6":
            controls = switch
        all_scenes.extend(scenes)
        all_strata.extend(strata)
    tabulate(root / "SCENE_COMPARISON.csv", all_scenes)
    tabulate(root / "TARGET_STRATIFIED_COMPARISON.csv", all_strata)
    write(root / "MODULE_SWITCH_DIAGNOSTICS.json", controls)
    write(root / "M0_M3_FACTORIAL_REPORT.json", factors)
    families = {
        "ANCHOR_FOREGROUND_REPORT": ("fg_", "known_anchors"),
        "CENTER_OFFSET_REPORT": ("center_", "zero_offset", "target_vote", "paired_"),
        "VOTE_CONSISTENCY_REPORT": (
            "outside",
            "positive_votes",
            "dispersion",
            "wrong_target",
            "target_centers",
            "anchors",
            "total_vote",
            "extra_fp",
        ),
        "RECONSTRUCTION_COVERAGE_REPORT": (
            "reconstruct",
            "strong",
            "unsupported",
            "background_grid",
            "target_grid",
            "fp_on_residual",
            "extra_fp",
            "supported_cells",
        ),
        "COOPERATIVE_FEEDBACK_REPORT": (
            "feedback",
            "contributing",
            "ego_empty",
            "peer_new",
            "shared_feature",
        ),
    }
    for name, fields in families.items():
        write(
            root / (name + ".json"),
            {
                s: {
                    w: {
                        v: {k: x for k, x in item.items() if k.startswith(fields)}
                        for v, item in groups.items()
                    }
                    for w, groups in weather.items()
                }
                for s, weather in measures.items()
            },
        )
    train = {v: read(root / "train" / v / "TRAINING_LOSS_REPORT.json") for v in GROUPS}
    write(
        root / "TEACHER_SUPERVISION_REPORT.json",
        {v: [r["stats"] for r in train[v]["epochs"]] for v in ("M2", "M3")},
    )
    complexity = {}
    for w, variants in measures["full6"].items():
        complexity[w] = {}
        for v, m in variants.items():
            peers = m.get("voting_oq_u_bytes", 0) or m.get("feedback_q_bytes", 0)
            cells = m.get("grid_cells", 0)
            area = read(root / "preflight/RUN_CONTRACT.json")["config"]
            hw = area["height"] * area["width"]
            vote_sources = (
                (m.get("voting_oq_u_bytes", 0) // (3 * hw * 4) + m["frames"]) if v in ("M2", "M3") else 0
            )
            complexity[w][v] = dict(
                wire_bytes_measured=False,
                reuse_shared_first_scale=True,
                extra_anchor_messages=0,
                shared_feature_bytes=m.get("shared_feature_bytes", 0),
                additional_evidence_bytes=peers,
                learned_macs_estimate=vote_sources * hw * (67 * 32 * 9 + 32 * 3)
                + m.get("anchors", 0) * 64 * 64
                + cells * (64 * 9 + 64 * 64)
                + (hw * m["frames"] * 64 * 64 if v in ("M1", "M3") else 0),
                estimate_scope="new learned convolutions only; one multiply-accumulate per weight per spatial application",
                parameters_added=train[v]["new_parameters"],
                evaluation_peak_bytes=m["peak_bytes"],
                mean_inference_s=m["mean_inference_s"],
                train_epochs=[
                    dict(seconds=r["seconds"], peak_bytes=r["peak_allocated_bytes"])
                    for r in train[v]["epochs"]
                ],
            )
    write(root / "COMPLEXITY_COMMUNICATION_REPORT.json", complexity)
    decisions = {}
    lines = [
        "# M0–M3 第一阶段正式方法实验",
        "",
        "四组共用同一逐车天气配方和第六轮主权重。下表使用完整验证集、固定晴天真值和官方逐帧累计平均精度。",
        "",
        "| 天气 | M0 AP70 | M1−M0 | M2−M0 | M3−M0 | M3−M1 | M3−M2 | 联合差值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w in WEATHER:
        f = factors["full6"][w]
        base = next(
            r["ap"]
            for r in results["full6"]
            if r["weather"] == w and r["variant"] == "M0" and r["protocol"] == "F" and r["iou"] == "0.7"
        )
        lines.append(
            "| " + " | ".join([w, f"{100*base:.3f}%"] + [f'{f[k]["pooled_pp"]:+.3f}' for k in FACTORS]) + " |"
        )
        decisions[w] = {}
        for v in GROUPS[1:]:
            m = measures["full6"][w][v]
            effect = f[v + "-M0"]
            subset = next(
                (
                    r
                    for r in all_strata
                    if (r["scope"], r["weather"], r["variant"], r["stratum"])
                    == ("full6", w, v, "locally_missing")
                ),
                dict(recovered=0, lost=0),
            )
            net = subset["recovered"] - subset["lost"]
            center = m["center_mae_m"]
            center_better = center is not None and center < m["zero_offset_mae_m"]
            peer = next(
                (
                    r
                    for r in all_strata
                    if (r["scope"], r["weather"], r["variant"], r["stratum"]) == ("full6", w, v, "peer_only")
                ),
                dict(recovered=0, lost=0),
            )
            support = peer["recovered"] > peer["lost"] if v == "M1" else center_better and net > 0
            joint_conflict = v == "M3" and min(f["M3-M1"]["pooled_pp"], f["M3-M2"]["pooled_pp"]) < -0.5
            grade = (
                "暂停直接叠加"
                if joint_conflict
                else "优先复验"
                if effect["pooled_pp"] >= 2 and effect["stable_positive"] and support
                else "值得复验"
                if effect["pooled_pp"] >= 1 and support
                else "收益有限"
                if effect["pooled_pp"] < 0.5
                else "证据待补"
            )
            decisions[w][v] = dict(
                screen=grade,
                locally_missing_net=net,
                peer_only_net=peer["recovered"] - peer["lost"],
                center_better_than_zero_offset=center_better,
                net_fp=effect["net_fp"],
                fp_budget=effect["fp_budget_pass"],
                new_fp_on_residual=m.get("extra_fps_on_reconstruction", 0),
            )
    for w in WEATHER:
        lines.extend(["", f"## {w}", ""])
        for v, d in decisions[w].items():
            m = measures["full6"][w][v]
            lines.append(
                f'- {v} {d["screen"]}。局部缺失目标净多检出 {d["locally_missing_net"]} 个，仅邻车有观测的目标净多检出 {d["peer_only_net"]} 个，总误检变化 {d["net_fp"]:+d} 个。'
            )
            if v in ("M2", "M3"):
                lines.append(
                    f'  正锚点中心误差 {m["center_mae_m"]} 米，原地投票误差 {m["zero_offset_mae_m"]} 米。落在重建位置的新增误检 {d["new_fp_on_residual"]} 个。'
                )
        lines.append(
            f'- 180 帧开关对照中，M1 去掉逐来源约束的 AP70 变化为 {controls[w]["M1"]["plain"]["pooled_pp"]:+.3f} 个百分点。'
        )
    lines.extend(
        [
            "",
            "M3 同时改变浅层回注和真实锚点来源。M2 与 M3 的训练监督覆盖也可能不同，详见教师报告。背景重建与误检空间重叠只用于定位关联。",
            "推断特征只写回深层输入。观测证据在写回前由真实槽位计算并停止门控梯度。训练梯度、参数更新、有效覆盖以及模块关闭等价性见各组验收记录。",
            "完整验证集包含试跑子集。单种子六轮用于资源筛选，晴天监督、需求门控和多来源投票的独立贡献仍待匹配训练。后续对照为普通注意力回注、等容量局部卷积、无教师和等权教师。",
        ]
    )
    for w in WEATHER:
        metrics = measures["full6"][w]["M3"]
        change = metrics["paired_multisource_error_change_m"]
        if change is not None:
            lines.append(
                f'- {w} 中 M2 和 M3 均可投票、M3 确有多车锚点的 {metrics["paired_multi_targets"]} 个目标，M3 的中心定位误差相对 M2 变化 {change:+.3f} 米。'
            )
    snow = factors["pilot6"]["snow"]["M3-M0"]["pooled_pp"]
    lines.append(
        f"在历史同一 180 帧上，本轮 M3 相对 M0 的雪天收益为 {snow:+.3f} 个百分点。历史 T1、T2 相对 T0 分别为 +0.741、+0.889 个百分点。训练配方、初始化和轮次不同。"
    )
    priority = [
        v
        for v in GROUPS[1:]
        if any(decisions[w][v]["screen"] == "优先复验" for w in ("fog", "snow"))
        and not any(decisions[w][v]["screen"] == "暂停直接叠加" for w in ("fog", "snow"))
    ]
    lines.append("按预设标准进入二十轮预算讨论的组为 " + ("、".join(priority) if priority else "无") + "。核对晴天损失、误检和时延后再决定投入。")
    write(
        root / "RESEARCH_DECISION.json",
        dict(
            by_weather=decisions,
            twenty_epoch_candidates=priority,
            twenty_epochs_auto=False,
            seed_count=1,
            primary="full6/F",
            next_controls=["plain_feedback", "ordinary_local_conv", "no_teacher", "equal_teacher_weight"],
        ),
    )
    text(root / "FINAL_REPORT.md", "\n".join(lines) + "\n")
