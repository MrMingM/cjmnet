"""Publish independent ELGA/MECC evidence and a reasoned first-stage research decision."""
from pathlib import Path

from scorw_diagnostics.core import text
from gspr_center_reconstruction_r0r3.receipts import scope_frames
from gspr_joint_degradation_diagnostics.common import checked_complete

from .common import TASKS, WEATHER, csv_report, digest, identity, read, require, setup_at, write


def full_frames(root, setup, task):
    folder = root / "full" / task
    req = read(folder / "CONTRACT.json")["request"]
    if (
        req["frames"] != setup["frames"]
        or req["setup"] != identity(setup)
        or req["fixed"] != setup["history"]["fixed"]
        or req["scope"] != "full"
        or req["shard_positions"] != list(range(829))
    ):
        raise ValueError(f"Stale or incomplete {task} evaluation")
    return scope_frames(folder, task, setup["source"], setup["refs"]["R4" if task == "H3" else "M1"]["weight"])


def run_one(root, task):
    setup = setup_at(root)
    if (root / f"{task}_INDEX.json").is_file():
        verify_reports(root, setup, task)
        print(f"PASS existing bound {task} analysis", flush=True)
        return
    exp = setup["experiment"]
    from gspr_joint_degradation_diagnostics.scoring import count_scores
    from gspr_stage2_supervision_validation.preflight import boot_cpu
    from .h2_merge import compact

    boot_cpu(setup["history"]["paths"]["runtime"])
    scores = {w: [] for w in WEATHER}
    maxima = {w: dict(scores=0.0, boxes=0.0) for w in WEATHER}

    def with_scores():
        for frame in full_frames(root, setup, task):
            for w, row in frame["payload"]["weather"].items():
                scores[w].append(compact(row["prediction"]))
                for key, value in row["parity"].items():
                    maxima[w][key] = max(maxima[w][key], value)
            yield frame

    if task == "H1":
        from .h1_coverage import coverage_rows

        coverage_rows(root, with_scores(), exp)
    elif task == "H3":
        from .h3_discrimination import run

        run(root, with_scores(), exp)
    else:
        raise ValueError(f"{task} does not have a standalone summary")
    output = {w: dict(parity=maxima[w], F=count_scores(scores[w], True)) for w in WEATHER}
    if any(row["F"]["0.7"]["GT"] != 6224 or len(scores[w]) != 829 for w, row in output.items()):
        raise ValueError(f"Incomplete F parity scoring in {task}")
    write(root / ("H3_R4_BASELINE_PARITY.json" if task == "H3" else "H1_M1_BASELINE_PARITY.json"), output)
    publish_index(root, setup, task)
    print(f"PASS {task} analysis", flush=True)


def publish_index(root, setup, task):
    names = sorted(
        p
        for p in root.glob(task + "_*.?*")
        if p.name != task + "_INDEX.json" and not p.name.endswith(".partial")
    )
    if not names:
        raise ValueError(f"No reports for {task}")
    ids = ("H2-A", "H2-B") if task == "H2" else (task,)
    write(
        root / f"{task}_INDEX.json",
        dict(
            setup=identity(setup),
            source=setup["source"],
            inputs={t: digest(root / "full" / t / "RESULT_INDEX.json") for t in ids},
            outputs={p.name: digest(p) for p in names},
        ),
    )


def verify_reports(root, setup, task):
    index = read(root / f"{task}_INDEX.json")
    if index["source"] != setup["source"] or index["setup"] != identity(setup):
        raise ValueError(f"Stale {task} summary")
    for t, h in index["inputs"].items():
        require(root / "full" / t / "RESULT_INDEX.json", h)
    for n, h in index["outputs"].items():
        if Path(n).name != n or not n.startswith(task + "_"):
            raise ValueError("Invalid result index member")
        require(root / n, h)
    return index


def merge_h2(root):
    setup = setup_at(root)
    if (root / "H2_INDEX.json").is_file():
        verify_reports(root, setup, "H2")
        print("PASS existing bound H2 merge", flush=True)
        return
    from gspr_stage2_supervision_validation.preflight import boot_cpu
    from .h2_merge import run

    boot_cpu(setup["history"]["paths"]["runtime"])
    run(root)
    publish_index(root, setup, "H2")


def common_audits(root):
    setup = setup_at(root)
    smoke, parity, traces = {}, {}, {}
    for task in TASKS:
        for phase in ("smoke", "full"):
            folder = root / phase / task
            if not (folder / "COMPLETE.json").is_file():
                continue
            checked_complete(folder)
            req = read(folder / "CONTRACT.json")["request"]
            if req["setup"] != identity(setup):
                raise ValueError("Common audits would mix different contracts")
            c = read(folder / "COHORT.json")
            target = dict(scope=phase, source_labels=c["source_labels"], weather=c["weather"])
            traces[f"{phase}/{task}"] = target
            parity[f"{phase}/{task}"] = c["parity"]
            if phase == "smoke":
                smoke[task] = c
    if smoke:
        write(root / "SMOKE_TEST_REPORT.json", smoke)
    if parity:
        write(root / "BASELINE_PARITY_REPORT.json", parity)
        write(root / "PHYSICAL_TRACE_AUDIT.json", traces)
    gpu = {p.stem: read(p) for p in sorted((root / "resources").glob("*.json"))}
    write(root / "GPU_RESOURCE_REPORT.json", gpu)


def local_change(contrast):
    count = contrast.get("local", {})
    return count.get("recovered", 0) - count.get("lost", 0)


def direct(contrast):
    a, b = contrast.get("equal_fp_recall"), contrast.get("base_equal_fp_recall")
    return (
        contrast["pooled_pp"] > 0
        and contrast["positive_scenes"] >= 3
        and local_change(contrast) > 0
        and (a is not None and b is not None and a > b)
    )


def decisions(h1, h2, h3, h2_audit, label_audit, geometry, exp):
    elga = {}
    mecc = {}
    for w in ("fog", "snow"):
        rows = [x for x in h1["missed_m0"] if x["weather"] == w and x["radius_cells"] == 1]
        modes = {x["mode"]: x for x in rows}
        oracle = modes.get("A", {})
        strict = modes.get("C", {})
        n = oracle.get("den", 0)
        signal = oracle.get("new_coverage") or 0.0
        retained = strict.get("strict_on_physical_novel", 0) / max(1, oracle.get("newly", 0))
        gain = [h2[w][k] for k in ("oracle_correct_radius", "oracle_identity")]
        budget = h2_audit[w]["match-identity-left"].get("matched", 0)
        budget_range = h2_audit[w]["match-near-left"].get("matched", 0)
        ideal = all(direct(x) for x in gain)
        gain_budget = h2[w]["budget_identity"]["pooled_pp"]
        range_budget = h2[w]["budget_near"]["pooled_pp"]
        available = n >= 30 and min(budget, budget_range) >= 20
        elga[w] = dict(
            h1_denom=n,
            h1_new_coverage=signal,
            strict_retained_new_ratio=retained,
            h2_oracle_both_directions=ideal,
            h2_budget_sites=budget,
            h2_range_budget_sites=budget_range,
            h2_identity_budget_pp=gain_budget,
            h2_range_budget_pp=range_budget,
            h2_deploy=h2[w]["deploy_radius"]["pooled_pp"],
            h2_interaction=h2[w]["interaction"]["pooled_pp"],
            status=(
                "SUPPORTED"
                if available
                and signal * 100 >= exp["h1_attention_pp"]
                and retained >= 0.25
                and ideal
                and gain_budget > 0
                and range_budget > 0
                and min(x["pooled_pp"] for x in gain) >= exp["h2_attention_pp"]
                else "PARTIALLY_SUPPORTED"
                if n >= 30 and signal * 100 >= exp["h1_attention_pp"]
                else "NOT_SUPPORTED"
                if available and not ideal and signal * 100 < exp["h1_attention_pp"]
                else "INCONCLUSIVE"
            ),
        )
        score = h3[w]["0.7/consensus"]
        controls = [h3[w]["0.7/" + k] for k in ("Z0", "Z1")]
        scene = score["intervals"]["auroc"]
        candidate_count = sum(
            r["count"] for r in label_audit["counts"] if r["weather"] == w and r["iou"] == "0.7"
        )
        effect = score["auc"]
        ll = score["logloss_relative"]
        useful = (
            effect is not None
            and ll is not None
            and effect >= exp["h3_attention_auc"]
            and ll >= exp["h3_attention_logloss"]
        )
        valid = score["both_scored"] >= 100 and scene["n"] >= 4
        peer = geometry[w]["peer"]
        paired = geometry[w]["matched_pairs"]
        peer_credible = peer.get("positive", 0) >= 100 and (peer.get("reduction_m") or 0) > 0 and paired >= 20
        correct_geometry = all(
            x["auc"] is not None and x["auc"] > 0 and x["intervals"]["auroc"]["positive_scenes"] >= 3
            for x in controls
        )
        mecc[w] = dict(
            samples=score["both_scored"],
            candidate_count=candidate_count,
            auc_gain=effect,
            logloss_relative=ll,
            positive_scenes=scene["positive_scenes"],
            better_than_geometry_controls=correct_geometry,
            scene_interval=scene["interval95"],
            peer_credible=peer_credible,
            peer_matched_pairs=paired,
            ego_error_m=geometry[w]["ego"].get("error_m"),
            peer_error_m=peer.get("error_m"),
            peer_no_offset_m=peer.get("zero_m"),
            missed_support=geometry[w]["missed"],
            status=(
                "SUPPORTED"
                if valid and useful and correct_geometry and peer_credible and scene["positive_scenes"] >= 4
                else "PARTIALLY_SUPPORTED"
                if valid and (effect or 0) > 0 and (ll or 0) > 0
                else "NOT_SUPPORTED"
                if valid and peer_credible
                else "INCONCLUSIVE"
            ),
        )
    return dict(ELGA=elga, MECC=mecc)


def graph_summary(root):
    setup = setup_at(root)
    common_audits(root)
    indexes = {t: verify_reports(root, setup, t) for t in ("H1", "H2", "H3")}
    h1 = read(root / "H1_NEW_COVERAGE_REPORT.json")
    h2 = read(root / "H2_INTERVENTION_AUDIT.json")
    h3 = read(root / "H3_LOSO_AUDIT.json")["comparisons"]
    lab = read(root / "H3_CANDIDATE_LABEL_AUDIT.json")
    dec = decisions(
        h1,
        h2["comparisons"],
        h3,
        h2["by_arm"],
        lab,
        read(root / "H3_GEOMETRY_SUPPORT_SUMMARY.json"),
        setup["experiment"],
    )
    out_rows = [dict(direction=k, weather=w, **r) for k, rows in dec.items() for w, r in rows.items()]
    csv_report(root / "H1_H2_H3_SUMMARY.csv", out_rows)
    write(
        root / "RESEARCH_DECISION.json",
        dict(
            source=setup["source"],
            contract=identity(setup),
            by_weather=dec,
            interpretation=dict(
                ELGA="information, deployable association and frozen detector are separate",
                MECC="generalization, discrimination on candidate boxes and offline missed center support are separate",
            ),
            hit_thresholds=setup["experiment"],
        ),
    )
    h1_text = (root / "H1_FINAL_REPORT.md").read_text("utf8")
    h2_text = (root / "H2_FINAL_REPORT.md").read_text("utf8")
    h3_text = (root / "H3_FINAL_REPORT.md").read_text("utf8")
    elga = ["# ELGA 可行性", "", "829 帧的物理覆盖、普通邻域和真值关联分别评估。", ""]
    mecc = ["# MECC 可行性", "", "使用冻结 R4 的已有检测候选。另在真值中心离线统计漏检支持。", ""]
    for w, x in dec["ELGA"].items():
        elga.extend(
            [
                f"- {w} 判定 **{x['status']}**。M0 漏检缺失格 {x['h1_denom']} 个，3×3 新增物理覆盖 "
                f"{100*x['h1_new_coverage']:.2f}%。严格预测候选保留新增计数的比例 {x['strict_retained_new_ratio']:.3f}。",
                f"- {w} 普通全图邻域差 {x['h2_deploy']:+.3f} 个百分点，"
                f"真值查询的窗口与身份交互项 {x['h2_interaction']:+.3f}。"
                f"按来源、质量和幅度配对后，正确身份与普通邻域差 {x['h2_identity_budget_pp']:+.3f}，"
                f"正确身份下扩大窗口差 {x['h2_range_budget_pp']:+.3f} 个百分点。",
            ]
        )
    for w, x in dec["MECC"].items():
        mecc.append(
            f"- {w} 判定 **{x['status']}**。未见场景有 {x['samples']} 个计分候选，"
            f"相对邻车支持组 AUROC 变化 {x['auc_gain']}，对数损失相对改善 {x['logloss_relative']}。"
            f"两项几何破坏对照共同被超过 {x['better_than_geometry_controls']}。"
            f"可比自车—邻车配对 {x['peer_matched_pairs']}，"
            f"全体正锚点平均误差自车 {x['ego_error_m']} 米、邻车 {x['peer_error_m']} 米，"
            f"邻车原地参考 {x['peer_no_offset_m']} 米。"
            f"漏检目标具多车中心支撑 {x['missed_support'].get('multi_support',0)} / {x['missed_support'].get('n',0)}，"
            f"在真值中心附近有中心峰 {x['missed_support'].get('peak',0)} / {x['missed_support'].get('n',0)}。"
        )
        if (x["auc_gain"] or 0) > 0 and x["status"] in ("SUPPORTED", "PARTIALLY_SUPPORTED"):
            mecc.append(f"- {w} 当前证据首先落在已有候选的误检判别。漏检真值位置的空间峰仍需独立检测验证。")
    elga += ["", "详细分层、质量筛选和排序见 H1 报告。H2 的真值查询使用冻结 M1，结果限于该投影、门控与候选预算。", "", h1_text, "", h2_text]
    mecc += ["", "邻车与自车的可比距离、点数及匹配目标记录位于 H3 几何泛化报告。" "已有候选的判别结论和漏检真值中心的离线支持分别解释。", "", h3_text]
    text(root / "ELGA_FEASIBILITY_REPORT.md", "\n".join(elga) + "\n")
    text(root / "MECC_FEASIBILITY_REPORT.md", "\n".join(mecc) + "\n")
    text(
        root / "FINAL_REPORT.md",
        "# ELGA 与 MECC 第一阶段证据\n\n"
        + "\n".join(f"- {r['direction']} {r['weather']} **{r['status']}**" for r in out_rows)
        + "\n\n完整证据分别见 ELGA_FEASIBILITY_REPORT.md 与 MECC_FEASIBILITY_REPORT.md。\n",
    )
    pub = {
        p.name: digest(p)
        for p in root.iterdir()
        if p.is_file()
        and p.suffix in (".json", ".md", ".csv", ".gz")
        and p.name not in ("REPORT_INDEX.json", "RUN_STATUS.json")
    }
    write(
        root / "REPORT_INDEX.json",
        dict(
            source=setup["source"],
            contract=identity(setup),
            outputs=pub,
            checkpoint={k: x["weight"] for k, x in setup["refs"].items()},
            cohort=identity(setup["frames"]),
            receipts={t: dict(inputs=i["inputs"], outputs=i["outputs"]) for t, i in indexes.items()},
            facility={"summary": "paired full runs", "raw_frames": "full/<task>/frames"},
        ),
    )
    print("PASS ELGA/MECC final reports", flush=True)
