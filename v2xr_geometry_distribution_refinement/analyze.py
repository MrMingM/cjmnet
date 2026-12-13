"""Report paired effects, availability and prespecified decisions from sealed records."""
from collections import Counter, defaultdict
import csv
import math
import os

import numpy as np

from gspr_joint_degradation_diagnostics.scoring import count_scores

from .common import HERE, JOBS, WEATHER, digest, identity, read, write
from .geometry_quality import quality
from .historical import stage, training_audit
from .interventions import arms
from .offline import ATTRIBUTES, Audit
from .source_lineage import checked_training, provenance, runs
from .target_iou_analysis import compare

DIAGNOSTICS = {
    "single": "SINGLE_GEOMETRY_ACCURACY.csv", "calibration": "DISTRIBUTION_CALIBRATION.csv",
    "peaks": "MULTIMODALITY_REPORT.csv", "cooperative": "COOPERATIVE_GEOMETRY_ACCURACY.csv",
    "entropy": "ENTROPY_ERROR_TRANSITION.csv",
}
CORE = [
    ("G0", "H0"), ("G1", "H0"), ("G2", "H1"), ("G3", "H2"), ("H1", "H2"),
    ("H0", "H3"), ("G3", "H3"), ("H3-AttentionOff", "H3"),
    ("H2-SpectrumOff", "H2"), ("H2-CollapseBeforeFusion", "H2"),
]
COMPARISONS = list(dict.fromkeys(CORE + [("G0", job) for job in JOBS]
                   + [(f"{job}-{arm}", job) for job in JOBS for arm in arms(job, "full") if arm != "Full"]))
HISTORY = ("G0", "G1", "G2", "G3")


def write_csv(path, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8", newline="") as stream:
        if cols:
            writer = csv.DictWriter(stream, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        else:
            stream.write("status\nno_completed_observations\n")
    os.replace(tmp, path)


def fields_to_means(accumulator, key, fields):
    values, counts = accumulator[key]
    for name, v in fields.items():
        if v is not None:
            values[name] += v
            counts[name] += 1


def means(groups):
    return [dict(key, **{k:float(v/counts[k]) for k,v in sums.items()}, **{f"{k}_n":n for k,n in counts.items()})
            for key,(sums,counts) in groups.items()]


def geom_tables(target, g, keys, axes, result):
    from v2xr_geometry_ambiguity_resolution.geometry_diagnostics import records

    for kind, item in records(target, axes):
        if kind == "single":
            base = dict(keys, attribute=item["attribute"], role="ego" if item["vehicle"] == 0 else "peer")
            counts = ("0", "1–4", "5–20", "21+")[
                int(np.searchsorted([1,5,21], item["points"], side="right"))]
            span = ("0–20", "20–40", "40–60", "60+")[
                int(np.searchsorted([20,40,60], item["distance"], side="right"))]
            for group in (base | dict(stratification="all"),
                          base | dict(stratification="joint", modality=item["modality"], points=counts, distance_m=span)):
                key = tuple(group.items())
                fields_to_means(result["single"], key, {k:item[k] for k in ("error","error_bins","entropy","ce","truth_probability","overconfident")})
                fields_to_means(result["calibration"], key, {k:item[k] for k in ("covered_50","covered_80","covered_90","truth_probability","ce")})
                fields_to_means(result["peaks"], key, dict(single_peak=item["peaks"] == 1, multiple_peaks=item["peaks"] >= 2,
                    no_significant_peak=item["peaks"] == 0, near_uniform=item["nearly_uniform"]))
        else:
            main = dict(keys, attribute=item["attribute"], compared_to=item["compared_to"])
            strata = ("sources", "ego_target_observation", "radar_homogeneous", "heterogeneous", "ego_input_support",
                      "target_observing_vehicles", "target_contributors")
            for s in (main | dict(stratification="all"), main | dict(stratification="joint", **{k:item[k] for k in strata})):
                k = tuple(s.items())
                fields_to_means(result["cooperative"], k, {a:item[a] for a in ("error_delta","error_bins_delta",
                    "entropy_delta","truth_probability_delta","before_overconfident","after_overconfident")})
                diff = item["entropy_delta"]
                err = item["error_delta"]
                fields_to_means(result["entropy"], k, dict(entropy_down_error_down=diff < 0 and err < 0,
                    entropy_down_error_up=diff < 0 and err > 0, entropy_up_error_down=diff > 0 and err < 0,
                    entropy_up_error_up=diff > 0 and err > 0, ties=diff == 0 or err == 0))



def fixed_scores(rows, arm):
    return count_scores([{"matches": r["arms"][arm]["fixed"]} for r in rows], True)


def summarize_pair(rows, info, left, right, weather, cfg, outputs):
    pair = dict(weather=weather, base=left, variant=right)
    stages, delta = {}, {}
    pooled = [fixed_scores(rows, arm) for arm in (left, right)]
    overall = [scores["0.7"] for scores in pooled]
    for threshold in ("0.3", "0.5", "0.7"):
        a, b = (scores[threshold]["ap"] for scores in pooled)
        label = threshold[-1] + "0"
        delta.update({f"base_ap{label}": a, f"variant_ap{label}": b, f"delta_ap{label}_pp": 100*(b-a)})
    for row in rows:
        stages.setdefault(row["frame"][0], []).append(row)
    if len(stages) != 6:
        raise ValueError("Expected all six scenes in paired evaluation")
    equal = []
    for scene, subset in sorted(stages.items()):
        a, b = (fixed_scores(subset, label)["0.7"] for label in (left, right))
        effect = 100 * (b["ap"] - a["ap"])
        equal.append(effect)
        outputs["scenes"].append(dict(pair, scene=scene, frames=len(subset), targets=a["GT"],
                                      delta_pp=effect, base_fp=a["FP"], variant_fp=b["FP"],
                                      base_tp=a["TP"], variant_tp=b["TP"],
                                      historical_focus=any(scene.endswith(s) for s in ("19:20:09", "19:30:57"))))
    draws = np.random.default_rng(cfg["seed"]).choice(equal, size=(10000, 6), replace=True)
    low, high = np.quantile(draws.mean(1), [.025, .975])
    outputs["scene_draws"][(left, right, weather)] = (equal, draws.mean(1))
    transitions, observations, detail = compare(rows, info["fixed_gt"], left, right)
    outputs["transitions"].extend(dict(pair, **r) for r in transitions)
    outputs["observations"].extend(dict(pair, **r) for r in observations)
    outputs["detection"].append(dict(pair, **delta, pooled_delta_pp=delta["delta_ap70_pp"],
        scene_equal_delta_pp=float(np.mean(equal)), scene_bootstrap_low_pp=float(low),
        scene_bootstrap_high_pp=float(high), frames=len(rows),
        **{f"{name}_{k}": s[k] for name,s in zip(("base","variant"),overall,strict=True)
           for k in ("GT","TP","FP","FN")}, **detail))


def geometry_summary(geometry, grids):
    result = {}
    for item in geometry:
        metrics = []
        local = np.asarray(item["local"]).sum(1) > 0
        for d, grid in enumerate(grids):
            truth = item["truth"][d]
            ego = quality(item["raw"][d][0], truth, grid, d == 4)["error"] if local[0] else None
            supported = np.count_nonzero(item["alpha"]) > 0
            coop = quality(item["coop"][d], truth, grid, d == 4)["error"] if supported else None
            metrics.append((ego, coop))
        result[str(item["id"])] = metrics
    return result


def summarize_geometry_pair(rows, weather, left, right):
    result = []
    pairs = [(r["geometry"].get(left, {}), r["geometry"].get(right, {})) for r in rows]
    for d, name in enumerate(ATTRIBUTES):
        for i, mode in enumerate(("observed_ego", "supported_cooperative")):
            a, b = [], []
            for x, y in pairs:
                for key in x.keys() & y.keys():
                    p, q = x[key][d][i], y[key][d][i]
                    if p is not None and q is not None:
                        a.append(p)
                        b.append(q)
            result.append(dict(weather=weather, base=left, variant=right, attribute=name, mode=mode,
                               n=len(a), applicability="measured" if a else "no_pairable_geometry",
                               base_mae=float(np.mean(a)) if a else None,
                               variant_mae=float(np.mean(b)) if b else None,
                               delta_mae=float(np.mean(b)-np.mean(a)) if a else None))
    return result


def summarize_frames(root, info, contract, fairness, group_runs):
    from v2xr_conditional_task_utility.evaluate import payload

    cfg = contract["config"]
    outputs = {key: [] for key in ("ap", "scenes", "detection", "transitions", "observations", "attention", "embed",
                                  "geometry_pairs", "availability")}
    outputs["scene_draws"] = {}
    linked = {}
    geom = {k:defaultdict(lambda:(Counter(),Counter())) for k in DIAGNOSTICS}
    axes = [np.linspace(-w,w,17) for w in cfg["range_half_widths"]] + [np.arange(12)*math.pi/12]
    audit = Audit(axes)
    for weather in WEATHER:
        indexed = {}
        for job in (*JOBS, *HISTORY):
            old = fairness["historical"].get(job)
            group_root, group_contract = group_runs.get(job, (root, contract))
            for epoch, scope in ((0,"initial"), (3,"pilot"), (6,"full")) if old is None else ((6,"full"),):
                try:
                    item = stage(group_root, job, epoch, scope, weather, info, group_contract, old)
                except (OSError, KeyError, ValueError) as exc:
                    if old is None:
                        raise
                    old.setdefault("evaluation_errors", {})[weather] = str(exc)
                    continue
                if item is None:
                    continue
                folder, mark, metrics = item
                paired = old is None or old["matched"]
                if old is None:
                    if {r["arm"] for r in metrics["scores"]} != set(arms(job, scope)):
                        raise ValueError(f"Missing required H evaluation arms: {folder}")
                    linked[folder.relative_to(group_root).as_posix()] = digest(folder / "COMPLETE.json")
                elif not paired and job != "G3":
                    continue
                if paired:
                    outputs["ap"].extend(r | dict(job=job, epoch=epoch) for r in metrics["scores"]
                                         if old is None or r["arm"] == "Full")
                if scope != "full":
                    continue
                print(f"REPORT {job}/{weather}: reading sealed frames", flush=True)
                for i in range(829):
                    frame = payload(folder / "frames" / f"{i:04d}.json.gz")["data"]
                    if not paired:
                        for g in frame["arms"]["Full"].get("geometry", []):
                            audit.consume(job, weather, frame["frame"][0], g)
                        continue
                    common = {k:frame[k] for k in ("index","frame","targets","input","roster")}
                    target = indexed.setdefault(i, common | {"arms": {}, "geometry": {}})
                    if common != {k:target[k] for k in common}:
                        raise ValueError(f"Paired evaluation input/target mismatch {weather} {i}")
                    probe_arm = "GeometryDiagnostics" if job == "H0" else "Full"
                    shared_geo = geometry_summary(frame["arms"][probe_arm].get("geometry", []), axes)
                    for name, v in frame["arms"].items():
                        if old is not None and name != "Full":
                            continue
                        label = job if name == "Full" else f"{job}-{name}"
                        keys = dict(job=job, arm=name, weather=weather)
                        if old is None or job == "G3":
                            for g in v.get("geometry", []):
                                geom_tables(g, name, keys, axes, geom)
                                if name == "Full" and job in ("G3", "H2", "H3"):
                                    audit.consume(job, weather, frame["frame"][0], g)
                        if v["attention"]:
                            outputs["attention"].append(dict(keys, index=i, scene=frame["frame"][0],
                                                             delta_mean_l1=v["attention"][0]))
                        if v["response"] is not None:
                            outputs["embed"].append(dict(keys, index=i, scene=frame["frame"][0], **v["response"]))
                        target["arms"][label] = {k:v[k] for k in ("boxes", "scores", "fixed", "max_iou", "pre_nms_max_iou")}
                        # Geometry heads run before all downstream writes. Only these two
                        # interventions change the upstream aggregation input or roster.
                        target["geometry"][label] = (
                            geometry_summary(v.get("geometry", []), axes)
                            if name in ("CollapseBeforeFusion", "NoCrossResolve") else shared_geo)
        for left, right in COMPARISONS:
            values = [r for _,r in sorted(indexed.items()) if left in r["arms"] and right in r["arms"]]
            if len(values) == 829 and fairness["paired_train"]:
                summarize_pair(values, info, left, right, weather, cfg, outputs)
                outputs["geometry_pairs"].extend(summarize_geometry_pair(values, weather, left, right))
                status = "paired"
            else:
                historical = fairness["historical"].get(left)
                status = historical["detail"] if historical and not historical["matched"] else "missing_or_unmatched_evidence"
                if historical and weather in historical.get("evaluation_errors", {}):
                    status = historical["evaluation_errors"][weather]
            outputs["availability"].append(dict(base=left, variant=right, weather=weather, status=status))
    for left, right in COMPARISONS:
        fog, snow = (outputs["scene_draws"].get((left, right, w)) for w in WEATHER[1:])
        if fog is not None and snow is not None:
            # Both draws reuse the same paired, sorted six-scene roster and random indices.
            draws = (fog[1] + snow[1]) * .5
            low, high = np.quantile(draws, [.025, .975])
            a,b = [r["pooled_delta_pp"] for r in outputs["detection"]
                   if (r["base"],r["variant"]) == (left,right) and r["weather"] in WEATHER[1:]]
            outputs["detection"].append(dict(base=left, variant=right, weather="fog_snow_mean",
                pooled_delta_pp=(a+b)*.5, scene_equal_delta_pp=float(np.mean([fog[0],snow[0]])),
                scene_bootstrap_low_pp=float(low), scene_bootstrap_high_pp=float(high)))
    for job in JOBS:
        for name in arms(job, "full"):
            if job in ("H0", "H3") or name in ("GeoOff", "EmbedOff"):
                outputs["embed"].append(dict(job=job, arm=name, status="not_applicable"))
            if job == "H0" or name in ("GeoOff", "AttentionOff", "NoCrossResolve"):
                outputs["attention"].append(dict(job=job, arm=name, status="not_applicable"))
    tables = {
        "FULL_VAL_AP_COMPARISON.csv": [r for r in outputs["ap"] if r["scope"] == "full"],
        "STAGE_VAL_AP_COMPARISON.csv": [r for r in outputs["ap"] if r["scope"] != "full"],
        "SCENE_COMPARISON.csv": outputs["scenes"], "TARGET_IOU_TRANSITION.csv": outputs["transitions"],
        "TARGET_OBSERVATION_STRATIFIED.csv": outputs["observations"],
        "RADAR_ONLY_TARGET_REPORT.csv": [r for r in outputs["observations"]
            if (r["stratum"],r["value"]) == ("modality","radar_only") or r["stratum"] == "radar_only_vehicle_count"],
        "DETECTION_COMPARISON.csv": outputs["detection"],
        "FROZEN_INTERVENTION_REPORT.csv": [r for r in outputs["detection"] if "-" in r["base"]],
        "ATTENTION_CHANGE_REPORT.csv": outputs["attention"], "GEO_EMBED_RESPONSE.csv": outputs["embed"],
        "PAIRED_GEOMETRY_ACCURACY.csv": outputs["geometry_pairs"],
        "COMPARISON_AVAILABILITY.csv": outputs["availability"],
    }
    for label, name in DIAGNOSTICS.items():
        tables[name] = means(geom[label])
    tables.update(audit.tables())
    return tables, linked

def decision(tables, cfg, complete):
    rows = {(r["base"],r["variant"],r["weather"]):r for r in tables["DETECTION_COMPARISON.csv"]}
    def comparison(a, b, w="fog_snow_mean"):
        return rows.get((a,b,w), {})
    def gain(a,b,w="fog_snow_mean"):
        return comparison(a,b,w).get("pooled_delta_pp")
    def positive(x):
        return x is not None and x > 0

    safety = {}
    for job in JOBS:
        clean, fog, snow, average = (gain("G0",job,w) for w in (*WEATHER, "fog_snow_mean"))
        safety[job] = None if any(v is None for v in (clean,fog,snow,average)) else (
            clean >= -cfg["clean_risk_pp"] and min(fog,snow) >= -cfg["weather_risk_pp"]
            and average >= cfg["weather_gain_pp"])
    distribution = gain("H1","H2")
    spectrum = gain("H2-SpectrumOff","H2")
    collapse = gain("H2-CollapseBeforeFusion","H2")
    h3_vs_g3 = [comparison("G3","H3",w) for w in WEATHER[1:]]
    h3_fewer_fp = (sum(r["variant_FP"] for r in h3_vs_g3) < sum(r["base_FP"] for r in h3_vs_g3)
                   if all(h3_vs_g3) else None)
    h0_scene = comparison("G0","H0").get("scene_bootstrap_low_pp")
    h3_scene = comparison("G3","H3").get("scene_equal_delta_pp")
    checks = {
        "H0_independent_gain": None if h0_scene is None else bool(safety["H0"] and h0_scene > 0),
        "H2_exceeds_H1_gate": None if distribution is None else distribution >= cfg["distribution_gain_pp"],
        "H2_spectrum_frozen_positive": None if spectrum is None else positive(spectrum),
        "H2_collapse_frozen_positive": None if collapse is None else positive(collapse),
        "H3_fewer_adverse_weather_false_positives": h3_fewer_fp,
        "H3_attention_stable_candidate": None if h3_scene is None or gain("H0","H3") is None else
            bool(h3_fewer_fp and h3_scene > 0 and positive(gain("G3","H3"))
                 and positive(gain("H0","H3")) and positive(gain("H3-AttentionOff","H3"))),
    }
    candidates = {
        "H0": checks["H0_independent_gain"],
        "H1": positive(gain("G2","H1")),
        "H2": all(checks[k] for k in ("H2_exceeds_H1_gate","H2_spectrum_frozen_positive","H2_collapse_frozen_positive")),
        "H3": checks["H3_attention_stable_candidate"],
    }
    eligible = [job for job in JOBS if complete and candidates[job] and safety[job]]
    complete_core = all(gain(a,b) is not None for a,b in CORE)
    offline = tables["ATTRIBUTE_WEIGHTING_OFFLINE.csv"]
    shortlist = []
    for job in ("G3", "H2", "H3"):
        for attr in ATTRIBUTES:
            for label in ("entropy_0.5","entropy_1.0","variance_0.5","variance_1.0"):
                q = [r for r in offline if r["job"] == job and r["attribute"] == attr
                     and r["candidate"] == label and r["subset"] == "strict_true_multi"
                     and r["weather"] in WEATHER[1:]]
                pooled = [r for r in q if r["stratum"] == "all"]
                scenes = [r for r in q if r["stratum"] == "scene"]
                coverage = len(scenes) == 12 and len(pooled) == 2
                if pooled:
                    shortlist.append(dict(job=job, attribute=attr, candidate=label, full_scene_coverage=coverage,
                                          pools={r["weather"]: dict(mae_delta=r["error_delta"], n=r["mae_n"],
                                                new_wrong_confidence=r["newly_overconfident"],
                                                wrong_confidence_delta=r["overconfident_delta"]) for r in pooled},
                                          improved_scenes=sum(r["error_delta"] < 0 for r in scenes),
                                          worsened_scenes=sum(r["error_delta"] > 0 for r in scenes)))
    stable = [r for r in shortlist if r["full_scene_coverage"] and r["improved_scenes"] > r["worsened_scenes"]
              and all(v["mae_delta"] < 0 and v["wrong_confidence_delta"] <= 0 for v in r["pools"].values())]
    patterns = {(r["attribute"], r["candidate"]) for r in stable if r["job"] == "H2"} & {
        (r["attribute"], r["candidate"]) for r in stable if r["job"] == "H3"}
    audited_h = {r["job"] for r in shortlist if r["full_scene_coverage"]}
    followup = ("worth_independent_validation" if patterns else "insufficient_consistent_evidence"
                if {"H2","H3"} <= audited_h else "pending")
    return dict(status="complete" if complete else "incomplete", complete_core_comparisons=complete_core,
                safety_and_weather_gate=safety, checks=checks,
                adverse_weather_ap70_delta_pp={f"{b} vs {a}": gain(a,b) for a,b in COMPARISONS},
                recommended_20_epoch_candidate=max(eligible, key=lambda j: gain("G0",j)) if eligible and complete_core else None,
                offline_reweighting=dict(status="exploratory" if offline else "pending", strict_multi=shortlist,
                                         followup=followup, consistent_attributes=sorted({a for a,_ in patterns}),
                                         deployable_formula_selected=False),
                automatic_formal_training=False)


def markdown(root, tables, outcome):
    def pp(v):
        return "待核验" if v is None else f"{v:+.3f}"
    results = ["# H0–H3 实验结果", "",
               "主指标为固定晴天真值口径下的雾雪平均 AP70，表中差值单位为百分点。"
               "本轮为六轮单随机种子短筛，场景区间来自六个配对场景的重采样。", "",
               f"四组结果归档状态为 `{outcome['status']}`。", "",
               "| 对比 | 雾雪 AP70 差值 |", "|---|---:|"]
    results.extend(f"| {name} | {pp(delta)} |" for name,delta in outcome["adverse_weather_ap70_delta_pp"].items())
    results += ["", "公平性、配对可用性及完整成绩分别见 MATCHED_TRAINING_AUDIT.json、COMPARISON_AVAILABILITY.csv 和 FULL_VAL_AP_COMPARISON.csv。",
                f"建议的二十轮候选为 {outcome['recommended_20_epoch_candidate'] or '待证据齐全并达到门槛'}。",
                "筛选要求相对 G0 雾雪平均至少提高 1.0 个百分点，晴天至多下降 0.5，任一恶劣天气至多下降 1.0。"]
    mechanism = ["# H 系列机制分析", "",
        "H0 与 G0 的配对差值用于判断完整几何监督的独立检测价值。H0 与 G1 的差值反映五属性及跨车监督相对轻量方案的整体影响。",
        "H2 与 H1 的差值包含压缩造成的训练监督和推理变化，筛选门槛为 +0.5 个百分点。"
        "同权重提前压缩及冻结置零概率谱用于解释该差值。概率谱置零属于冻结输入干预。",
        "无跨车消歧开关沿用历史定义，同时关闭几何注意力并将嵌入改为自车来源。",
        "框外误检按未匹配预测框中心是否在任意固定真值框之外计数。响应能量与框外误检一同报告，不能据此确定具体杂波位置的因果关系。",
        "角度误差用弧度，按 180 度周期计算。长度和宽度属性使用对数空间。目标配对误差见 PAIRED_GEOMETRY_ACCURACY.csv。",
        "", "| 判定 | 状态 |", "|---|---|"]
    mechanism.extend(f"| {k} | {'待核验' if v is None else '达到' if v else '未达到'} |"
                     for k,v in outcome["checks"].items())
    mechanism += ["", "重点场景的检测变化", "",
                  "| 天气 | 场景 | 对比 | AP70 差值 | 误检数变化 |", "|---|---|---|---:|---:|"]
    mechanism.extend(f"| {r['weather']} | {r['scene']} | {r['variant']} 相对 {r['base']} | "
                     f"{pp(r['delta_pp'])} | {r['variant_fp']-r['base_fp']:+d} |"
                     for r in tables["SCENE_COMPARISON.csv"] if r["historical_focus"]
                     and (r["base"],r["variant"]) in (("G3","H3"), ("G3","H2"), ("G2","H1"), ("H1","H2")))
    offline = ["# 属性不确定度审计", "",
        "本审计在已有验证记录上探索属性级来源可靠性。它不改变训练，也不推导检测平均精度。",
        "分别查看全部实际来源和至少两辆车有同目标框内回波的子集。严格子集重新归一化真实来源。",
        "连续属性的不确定度来自概率方差。朝向使用倍角圆周合力，修正因子限于 1 至 1 加预设强度。",
        "熵和方差的强度固定为 0.5 与 1.0。事后最佳单车使用真值，仅供比较。",
        "排序以同目标车辆对为单位，平局单独计数。风险曲线同等不确定度样本一起保留。",
        "误差、真值桶概率、覆盖率、权重变化及错误自信同时报告。实验场景没有独立留出，本轮不选择部署公式。",
        "若同一候选在 H2、H3 的同一属性上均降低雾、雪误差，改善场景多于恶化场景，且错误自信比例不增加，则建议在独立数据上继续核验。",
        f"继续核验判断为 {outcome['offline_reweighting']['followup']}。",
        "", "| 模型 | 属性 | 候选 | 雾误差变化 | 雪误差变化 | 改善／恶化场景 |", "|---|---|---|---:|---:|---:|"]
    for row in outcome["offline_reweighting"]["strict_multi"]:
        deltas = [row["pools"].get(w, {}).get("mae_delta") for w in WEATHER[1:]]
        f = lambda v: "缺失" if v is None else f"{v:+.6f}"
        offline.append(f"| {row['job']} | {row['attribute']} | {row['candidate']} | {f(deltas[0])} | "
                       f"{f(deltas[1])} | {row['improved_scenes']}／{row['worsened_scenes']} |")
    for name, lines in (("H_SERIES_RESULTS.md",results),("H_SERIES_MECHANISM_ANALYSIS.md",mechanism),
                        ("ATTRIBUTE_UNCERTAINTY_AUDIT.md",offline)):
        dest = root / name
        temp = dest.with_suffix(".partial")
        temp.write_text("\n".join(lines)+"\n", encoding="utf8", newline="\n")
        os.replace(temp, dest)
        yield name


def report(root, info, contract):
    group_runs = runs(root, contract)
    origins = provenance(group_runs)
    training = {kind: {} for kind in ("smoke", "train")}
    for kind, jobs in training.items():
        for job in JOBS:
            group_root, group_contract = group_runs[job]
            folder = group_root / kind / job
            if checked_training(folder, group_contract, kind, job):
                rows = read(folder / "TRAINING_HISTORY.json")
                expected = 2 if kind == "smoke" else 6
                if [r["epoch"] for r in rows] != list(range(1,expected+1)) or any(
                        r["updates"] != (4 if kind == "smoke" else 1010) or r["batch_size"] != 8 for r in rows):
                    raise ValueError(f"Incomplete training history: {folder}")
                jobs[job] = rows
    fairness = training_audit(root, contract, training)
    fairness["group_origins"] = origins
    tables, index = summarize_frames(root, info, contract, fairness, group_runs)
    expected = {f"evaluation/{job}/{epoch:02d}/{scope}/{weather}" for job in JOBS
                for epoch,scope in ((0,"initial"),(3,"pilot"),(6,"full")) for weather in WEATHER}
    complete = (set(index) == expected and fairness["groups"] == fairness["smoke_groups"] == len(JOBS)
                and fairness["paired_train"])
    outcome = decision(tables, contract["config"], complete)
    for name, rows in tables.items():
        write_csv(root / name, rows)
    objects = dict(TRAINING_HISTORY=training["train"], MATCHED_TRAINING_AUDIT=fairness, RESEARCH_DECISION=outcome,
                   SMOKE_TEST_REPORT={j:[r["smoke"] for r in rows] for j,rows in training["smoke"].items()},
                   GRADIENT_PATH_REPORT={j:[{k: r["smoke"][k] for k in ("gradient_paths", "after_embedding_update")
                                            if k in r["smoke"]} for r in rows] for j,rows in training["smoke"].items()})
    names = list(tables) + list(markdown(root, tables, outcome))
    for key, value in objects.items():
        name = key + ".json"
        write(root / name, value)
        names.append(name)
    analysis_manifest = read(HERE / "SOURCE_SHA256.json")
    write(root / "ANALYSIS_SOURCE_SHA256.json", analysis_manifest)
    names.append("ANALYSIS_SOURCE_SHA256.json")
    names.extend(read(root / "preflight" / "COMPLETE.json")["outputs"])
    write(root / "REPORT_INDEX.json", dict(files={name:digest(root/name) for name in names}, evaluation=index,
          source=contract["source"], analysis_source=identity(analysis_manifest),
          group_origins=origins, evidence_complete=complete,
          core_comparisons_complete=outcome["complete_core_comparisons"], missing_evaluation=sorted(expected-index.keys()),
          missing_training=sorted(set(JOBS)-training["train"].keys()), missing_smoke=sorted(set(JOBS)-training["smoke"].keys())))
    print(f"H reports written. All four groups complete: {complete}", flush=True)
