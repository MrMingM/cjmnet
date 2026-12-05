"""Describe frozen evidence using spatial, detection, and cross-scene checks together."""
from scorw_diagnostics.core import text

from .analyze import csv_file, flatten, mechanism_rows, scopes, teacher_domains
from .common import TASKS, digest, read, require, write


def proportion(item, key):
    return item.get(key, {}).get("micro", {}).get("ratio")


def evidence(task, data, folder):
    by_arm = mechanism_rows(data)
    observations = []
    if task == "C3":
        domain = teacher_domains(folder, data)
        for (v, w, a), r in by_arm.items():
            target = r["targets"]
            m = target.get("metrics", {})
            errors = target.get("errors", {}).get("original", {})
            coverage = proportion(m, "supervision_to_own_final")
            actual = proportion(m, "supervision_to_final")
            overlap = proportion(m, "missing_footprint_to_own_final")
            if not target.get("counts", {}).get("eligible"):
                continue
            observations.append(
                dict(
                    variant=v,
                    weather=w,
                    eligible=target["counts"]["eligible"],
                    effective_own=coverage,
                    total_final=actual,
                    candidate_dense=overlap,
                    error_before=errors.get("before_sum"),
                    error_after=errors.get("after_sum"),
                    weighted_error_before=errors.get("before_weighted"),
                    weighted_error_after=errors.get("after_weighted"),
                    weighted_error_targets=errors.get("weighted_targets"),
                    improved_targets=errors.get("improved"),
                    worsened_targets=errors.get("worsened"),
                    no_residual_error=errors.get("before_sum_outside_residual"),
                    residual_without_intersection=target.get("nonzero_but_zero_intersection"),
                    no_vehicle_observation=target.get("no_vehicle_observation"),
                    train_pairs=domain[v]["train_pairs"],
                    train_exact_preflight_pairs=domain[v]["exact_preflight_pairs"],
                    train_own=proportion(domain[v]["train"].get("metrics", {}), "supervision_to_own_final"),
                )
            )
        informative = [r for r in observations if r["effective_own"] is not None]
        supported = [r for r in informative if r["effective_own"] < 0.5]
        status = (
            "SUPPORTED"
            if supported and len(supported) == len(informative)
            else "PARTIALLY_SUPPORTED"
            if supported
            else "NOT_SUPPORTED"
            if informative
            else "INCONCLUSIVE"
        )
        return dict(
            status=status,
            measurements=observations,
            interpretation="0.5 is an exploratory overlap reference. Frozen errors quantify where the residual acts; they do not measure historical gradient allocation.",
        )
    for d in data:
        v = d["variant"]
        execution = read(folder / v / "INTERVENTION_EXECUTION_REPORT.json")["entries"]
        changes = {(r["weather"], r["arm"]): r for r in execution}
        outcomes = {(r["weather"], r["arm"]): r for r in d["scores"] if r["threshold"] == "0.7"}
        effects = {(r["weather"], r["arm"]): r for r in d["contrasts"]}
        for (w, a), rec in changes.items():
            if a in (task + "-0", "C2-S0", "C2-S1"):
                continue
            baseline = by_arm[v, w, task + "-0"]["frame_metrics"]
            mm = by_arm[v, w, a]
            step = mm["frame_metrics"]
            scores = outcomes[w, a]
            contrast = effects[w, a]
            sparse = [
                r
                for r in d["strata"]
                if r["weather"] == w and r["arm"] == a and r["stratum"] in ("anchors_1", "anchors_2–3")
            ]
            local = next(
                (
                    r["net"]
                    for r in d["strata"]
                    if r["weather"] == w and r["arm"] == a and r["stratum"] == "locally_missing"
                ),
                None,
            )
            peer = next(
                (
                    r["net"]
                    for r in d["strata"]
                    if r["weather"] == w and r["arm"] == a and r["stratum"] == "peer_only"
                ),
                None,
            )
            extra = {}
            if task == "C1":
                orig = proportion(baseline, "outside_weight")
                current = proportion(step, "outside_weight")
                retention = proportion(step.get("counts", {}), "foreground")
                by_anchor = mm["anchor_strata"]
                sparse_targets = [by_anchor[k] for k in ("1", "2–3")]
                sparse_retained = sum(t.get("retained", 0) for t in sparse_targets)
                sparse_anchors = sum(t.get("anchors", 0) for t in sparse_targets)
                lost_sparse = sum(t.get("lost_votes", 0) for t in sparse_targets)
                moved = orig is not None and current is not None and orig - current >= 0.05
                extra = dict(
                    outside_before=orig,
                    outside_after=current,
                    foreground_retained=retention,
                    sparse_anchor_retention=sparse_retained / sparse_anchors if sparse_anchors else None,
                    sparse_anchor_denominator=sparse_anchors,
                    sparse_lost_votes=lost_sparse,
                    background_residual=step.get("background_residual", {}).get("micro", {}).get("numerator"),
                    original_background_residual=baseline.get("background_residual", {})
                    .get("micro", {})
                    .get("numerator"),
                )
                attribution = (
                    retention is not None
                    and retention >= 0.8
                    and (not sparse_anchors or sparse_retained / sparse_anchors >= 0.8)
                )
            elif task == "C2":
                before = by_arm[v, w, task + "-0"]["anchor_strata"]
                after = mm["anchor_strata"]
                target_norm = lambda group: sum(
                    group[k].get("stages", {}).get("delta", {}).get("sum", 0) for k in ("1", "2–3")
                )
                db, da = target_norm(before), target_norm(after)
                moved = da > db * 1.1 and da > 0
                attribution = sum(r["net"] for r in sparse) > 0
                extra = dict(
                    sparse_residual_before=db,
                    sparse_residual_after=da,
                    background_before=baseline.get("stages", {})
                    .get("delta", {})
                    .get("background", {})
                    .get("sum"),
                    background_after=step.get("stages", {}).get("delta", {}).get("background", {}).get("sum"),
                    local_zero=proportion(baseline, "local_zero"),
                    clip_frequency=proportion(baseline, "clipped"),
                )
            else:
                names = ("peer_strong_ego_empty", "peer_strong_ego_weak")
                conflict = by_arm[v, w, task + "-0"].get("feedback", {})
                cells = sum(conflict.get(k, {}).get("cells", 0) for k in names)
                supported = sum(
                    conflict.get(k, {}).get("support", {}).get("micro", {}).get("numerator", 0) for k in names
                )
                weak = sum(
                    conflict.get(k, {}).get("near_zero", {}).get("micro", {}).get("numerator", 0)
                    for k in names
                )
                changed = sum(step.get("groups", {}).get(k, {}).get("written", 0) for k in names)
                moved = bool(supported and changed)
                attribution = (local or 0) > 0 or (peer or 0) > 0
                extra = dict(
                    conflict_cells=cells,
                    conflict_with_support=supported,
                    conflict_weak_feedback=weak,
                    written=changed,
                )
            observations.append(
                dict(
                    variant=v,
                    weather=w,
                    arm=a,
                    changed=rec["valid_intervention"],
                    write_changed=rec["actual_hidden_write"],
                    mechanism=moved,
                    attribution=attribution,
                    ap70_delta_pp=scores["ap_delta_pp"],
                    interval=contrast["scene_paired_interval95_pp"],
                    budget=contrast["fp_budget_pass"],
                    net_fp=scores["net_fp"],
                    net_recovery=scores["net_recovery"],
                    local_missing_net=local,
                    peer_only_net=peer,
                    oracle=a == "C1-O",
                    **extra,
                )
            )
    arms = [r for r in observations if r["changed"] and not r["oracle"]]
    direct = [
        r
        for r in arms
        if r["mechanism"]
        and r["attribution"]
        and r["budget"]
        and r["ap70_delta_pp"] is not None
        and r["ap70_delta_pp"] > 0
        and r["interval"]
        and r["interval"][0] > 0
    ]
    limited = [
        r
        for r in observations
        if r["changed"] and r["mechanism"] and (r["ap70_delta_pp"] or 0) > 0 and r["budget"]
    ]
    coverage = [r for r in arms if r["mechanism"]]
    status = (
        "SUPPORTED"
        if direct
        else "PARTIALLY_SUPPORTED"
        if limited
        else "NOT_SUPPORTED"
        if coverage
        else "INCONCLUSIVE"
        if arms
        else "INVALID"
    )
    return dict(
        status=status,
        measurements=observations,
        primary_supported_arms=direct,
        interpretation="Frozen 180-frame diagnosis. Each contrast is paired by scene. No deployment threshold or training recipe was selected.",
    )


LABELS = {
    "C1": "背景投票和稀疏目标锚点保留",
    "C2": "聚合分母、支撑幅度和残差裁剪",
    "C3": "晴天教师监督与实际写回的重合",
    "C4": "邻车保护与实际回注",
}


def summary(root, settings):
    out = root / "summary"
    decisions, scenes, rows = {}, [], []
    status = read(root / "RUN_STATUS.json").get("tasks", {}) if (root / "RUN_STATUS.json").is_file() else {}
    for task in TASKS:
        folder = root / task
        if not (folder / "REPORT_INDEX.json").is_file():
            failure = status.get("run-" + task, status.get("smoke-" + task, {}))
            decisions[task] = dict(
                status="INVALID" if failure.get("state") == "stopped" else "INCONCLUSIVE",
                stage=failure,
                reason="No verified completed task report",
            )
            continue
        index = read(folder / "REPORT_INDEX.json")
        for name, sha in index["outputs"].items():
            require(folder / name, sha)
        data = scopes(folder, task)
        if any(
            d["source"] != settings["diagnostic_source"]
            or d["weight"] != settings["checkpoint"][d["variant"]]["sha"]
            or d["frame_sha256"] != settings["frame_sha256"]
            for d in data
        ):
            raise ValueError(f"Summary provenance differs for {task}")
        decisions[task] = evidence(task, data, folder)
        scenes.extend(dict(task=task, **row) for row in flatten(data, "scene"))
        for r in decisions[task]["measurements"]:
            rows.append(
                dict(
                    task=task,
                    decision=decisions[task]["status"],
                    **{k: (" / ".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()},
                )
            )
    lines = ["# C1–C4 中心投票冻结机制诊断", "", "检测对照使用原 180 帧和原第六轮权重。场景区间采用六场景等权重配对重采样。", ""]
    for task, d in decisions.items():
        lines.extend([f"## {task} {LABELS[task]}", "", f"判定为 `{d['status']}`。", ""])
        m = d.get("measurements", [])
        if not m:
            lines.extend([d.get("reason", "没有有效比较。"), ""])
            continue
        for r in m:
            tag = f"{r['variant']} {r['weather']} {r.get('arm','')}".strip()
            if task == "C3":
                sentence = (
                    f"有效监督格 {r['eligible']} 个，目标自己的投票支撑范围与最终写回同时覆盖其中 "
                    f"{r['effective_own']}，任何实际残差覆盖 {r['total_final']}。候选框内缺失区覆盖 {r['candidate_dense']}。"
                    f"教师误差累计 {r['error_before']} → {r['error_after']}。仍有观测但交集为零的目标 "
                    f"{r['residual_without_intersection']} 个。训练校准域对应覆盖 {r['train_own']}。"
                )
            else:
                delta = f"{r['ap70_delta_pp']:+.3f} 个百分点" if r["ap70_delta_pp"] is not None else "无有效分母"
                sentence = (
                    f"AP70 变化 {delta}，场景区间 {r['interval']}，"
                    f"净检出变化 {r['net_recovery']}，净误检变化 {r['net_fp']}，"
                    f"局部缺失目标净变化 {r['local_missing_net']}，仅邻车可见目标净变化 {r['peer_only_net']}。"
                )
                if task == "C1":
                    sentence += (
                        f" 框外票权占比 {r['outside_before']} → {r['outside_after']}，"
                        f"稀疏锚点保留率 {r['sparse_anchor_retention']}，失去有效票的稀疏目标 {r['sparse_lost_votes']} 个。"
                    )
                elif task == "C2":
                    sentence += (
                        f" 稀疏目标残差 {r['sparse_residual_before']} → {r['sparse_residual_after']}，"
                        f"背景残差 {r['background_before']} → {r['background_after']}，基线裁剪比例 {r['clip_frequency']}。"
                    )
                else:
                    sentence += (
                        f" 保护冲突格 {r['conflict_cells']} 个，具投票支撑 {r['conflict_with_support']} 个，"
                        f"弱回注 {r['conflict_weak_feedback']} 个，实际放开后写回 {r['written']} 个。"
                    )
            lines.append(f"- {tag}。{sentence}")
        lines.append("")
    lines.extend(
        [
            "## 后续训练的问题",
            "",
            "场景区间、实际改动和误检预算同时满足的冻结对照可进入独立匹配训练。" "理想前景筛选只提供离线参考。教师误差的变化用于筛选监督位置，历史梯度分配仍待独立对照。",
            "",
        ]
    )
    text(out / "FINAL_REPORT.md", "\n".join(lines))
    text(out / "C1_C4_MECHANISM_RESULTS.md", "\n".join(lines))
    csv_file(out / "C1_C4_MECHANISM_SUMMARY.csv", rows)
    csv_file(out / "SCENE_COMPARISON.csv", scenes)
    write(out / "RESEARCH_DECISION.json", dict(contract=settings["diagnostic_source"], decisions=decisions))
    files = [
        "FINAL_REPORT.md",
        "C1_C4_MECHANISM_RESULTS.md",
        "C1_C4_MECHANISM_SUMMARY.csv",
        "SCENE_COMPARISON.csv",
        "RESEARCH_DECISION.json",
    ]
    for task in TASKS:
        if (root / task / "REPORT_INDEX.json").is_file():
            files.append("../" + task + "/REPORT_INDEX.json")
    write(
        out / "REPORT_INDEX.json",
        dict(
            source=settings["diagnostic_source"],
            run_contract_sha256=digest(root / "preflight/RUN_CONTRACT.json"),
            outputs={name: digest(out / name) for name in files},
        ),
    )
