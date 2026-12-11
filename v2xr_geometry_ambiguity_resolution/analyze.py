"""Produce matched detection, localization and distribution reports from sealed records."""
from collections import Counter, defaultdict
import csv
import math
import os

import numpy as np

from v2xr_conditional_task_utility.analyze import score
from v2xr_conditional_task_utility.evaluate import payload

from .common import JOBS, WEATHER, checked, digest, read, write
from .distributions import NAMES
from .geometry_diagnostics import records
from .target_iou_analysis import compare

DIAGNOSTICS = {
    "single": "SINGLE_GEOMETRY_ACCURACY.csv", "calibration": "DISTRIBUTION_CALIBRATION.csv",
    "peaks": "MULTIMODALITY_REPORT.csv", "cooperative": "COOPERATIVE_GEOMETRY_ACCURACY.csv",
    "entropy": "ENTROPY_ERROR_TRANSITION.csv",
}
COMPARISONS = [("G0", "G1"), ("G0", "G2"), ("G0", "G3"), ("G1", "G3"), ("G2", "G3"),
               ("G3-GeoOff", "G3"), ("G3-NoCrossResolve", "G3"), ("G3-CollapseBeforeFusion", "G3"),
               ("G3-AttentionOff", "G3"), ("G3-EmbedOff", "G3"), ("G2-GeoOff", "G2")]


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


def summarize_frames(root, info, cfg, epoch):
    ap, scenes, transitions, observations, tracking, attention, embed = [], [], [], [], [], [], []
    linked = {}
    geom = {k:defaultdict(lambda:(Counter(),Counter())) for k in DIAGNOSTICS}
    axes = [np.linspace(-w,w,17) for w in cfg["range_half_widths"]] + [np.arange(12)*math.pi/12]
    for weather in WEATHER:
        indexed = {}
        for job in JOBS:
            for number, scope in ((0, "initial"), (3, "pilot"), (epoch, "full")):
                folder = root / "evaluation" / job / f"{number:02d}" / scope / weather
                mark = checked(folder)
                if mark is None:
                    continue
                path = folder / "METRICS.json"
                linked[str(path.relative_to(root))] = mark["outputs"]["METRICS.json"]
                ap.extend(r | dict(job=job, epoch=number) for r in read(path)["scores"])
                if scope != "full":
                    continue
                for i in range(len(info["validation_keys"])):
                    frame = payload(folder / "frames" / f"{i:04d}.json.gz")["data"]
                    common = {k:frame[k] for k in ("index","frame","targets","input","roster")}
                    pair = indexed.setdefault(i, common | {"arms":{}})
                    if common != {k:pair[k] for k in common}:
                        raise ValueError(f"Paired evaluation input/target mismatch {weather} {i}")
                    for arm, v in frame["arms"].items():
                        label = job if arm == "Full" else f"{job}-{arm}"
                        keys = dict(job=job, arm=arm, weather=weather)
                        for g in v.get("geometry", []):
                            geom_tables(g, arm, keys, axes, geom)
                        if v["attention"]:
                            attention.append(dict(keys, index=i, scene=frame["frame"][0], delta_mean_l1=v["attention"][0]))
                        if v["response"] is not None:
                            stats = (v["contributions"] or [{}])[0]
                            embed.append(dict(keys, index=i, scene=frame["frame"][0], **v["response"],
                                              supported_cells=stats.get("supported_cells"),
                                              multi_source=stats.get("multi_source"), dominated=stats.get("dominated")))
                        pair["arms"][label] = {k:v[k] for k in ("boxes","scores","fixed","max_iou","pre_nms_max_iou")}
        for left, right in COMPARISONS:
            values = [r for i,r in sorted(indexed.items()) if left in r["arms"] and right in r["arms"]]
            if not values:
                continue
            if len(values) != len(info["validation_keys"]):
                raise ValueError(f"Incomplete full paired cohort {weather}, {left} vs {right}")
            pair = dict(weather=weather, base=left, variant=right)
            stats = [score(values, arm) for arm in (left, right)]
            equal = []
            for scene in sorted({r["frame"][0] for r in values}):
                subset = [r for r in values if r["frame"][0] == scene]
                a,b = (score(subset, given) for given in (left,right))
                effect = 100 * (b["ap"] - a["ap"]) if a["ap"] is not None and b["ap"] is not None else None
                if effect is not None:
                    equal.append(effect)
                scenes.append(dict(pair, scene=scene, frames=len(subset), targets=a["GT"], delta_pp=effect))
            bootstrap = np.random.default_rng(cfg["seed"]).choice(equal, size=(10000,len(equal)), replace=True).mean(1)
            interval = np.quantile(bootstrap, [.025,.975])
            trans, obs, detail = compare(values, info["fixed_gt"], left, right)
            transitions.extend(dict(pair, **r) for r in trans)
            observations.extend(dict(pair, **r) for r in obs)
            same, observed, pre_only = 0, 0, [0,0]
            for row in values:
                a, b = (row["arms"][k] for k in (left, right))
                na,nb = len(a["boxes"]),len(b["boxes"])
                common = min(na,nb)
                observed += max(na,nb)
                if common:
                    a_box,b_box = (np.asarray(z["boxes"])[:common] for z in (a,b))
                    a_s,b_s = (np.asarray(z["scores"])[:common] for z in (a,b))
                    same += int((np.max(np.abs(a_box-b_box),axis=(1,2)) <= 1e-4).astype(bool).dot(
                            (np.abs(a_s-b_s) <= 1e-5).astype(np.int64)))
                for j, z in enumerate((a,b)):
                    pre_only[j] += sum(v >= .7 and z["max_iou"][k] < .7 for k,v in z["pre_nms_max_iou"].items())
            tracking.append(dict(pair, pooled_delta_pp=100 * (stats[1]["ap"]-stats[0]["ap"]),
                scene_equal_delta_pp=float(np.mean(equal)), scene_bootstrap_low_pp=float(interval[0]),
                scene_bootstrap_high_pp=float(interval[1]), scene_count=len(equal), frames=len(values),
                unmatched_pre_nms_base=pre_only[0], unmatched_pre_nms_variant=pre_only[1],
                ranked_prediction_change_fraction=(1-same/observed if observed else None),
                **{f"{key}_{k}":s[k] for key,s in zip(("base","variant"),stats,strict=True) for k in ("GT","TP","FP","FN")},
                **detail))
    result = {
        "FULL_VAL_AP_COMPARISON.csv":[r for r in ap if r["scope"] == "full"],
        "STAGE_VAL_AP_COMPARISON.csv":[r for r in ap if r["scope"] != "full"],
        "SCENE_COMPARISON.csv":scenes, "TARGET_IOU_TRANSITION.csv":transitions,
        "TARGET_OBSERVATION_STRATIFIED.csv":observations,
        "RADAR_ONLY_TARGET_REPORT.csv":[r for r in observations
            if (r["stratum"],r["value"]) == ("modality","radar_only") or r["stratum"] == "radar_only_vehicle_count"],
        "DETECTION_COMPARISON.csv":tracking,
        "FROZEN_INTERVENTION_REPORT.csv":[r for r in tracking if "-" in r["base"]],
        "ATTENTION_CHANGE_REPORT.csv":attention, "GEO_EMBED_RESPONSE.csv":embed,
    }
    for label, name in DIAGNOSTICS.items():
        result[name] = means(geom[label])
    return result, linked


def training_reports(root):
    result = dict()
    for stage in ("smoke","train"):
        result[stage] = {}
        for job in JOBS:
            folder = root / stage / job
            if checked(folder):
                result[stage][job] = read(folder/"TRAINING_HISTORY.json")
    train, smoke = result["train"], result["smoke"]
    data = {j:[e["input_sha"] for e in rows] for j,rows in train.items()}
    equal_data = len({tuple(v) for v in data.values()}) <= 1
    equal_initial = len({tuple(sorted(rows[0]["smoke"]["initial"]["native_outputs"].items())) for rows in smoke.values()}) <= 1
    if not equal_data or not equal_initial:
        raise ValueError("G experiment groups have inconsistent data streams or initial native predictions")
    proof = dict(paired_train=equal_data, paired_smoke_initial=equal_initial, groups=len(data), smoke_groups=len(smoke))
    return result, proof


def decision(compare_rows, geometry, cfg, fairness, formal):
    def take(a,b,w):
        return next((x["pooled_delta_pp"] for x in compare_rows if (x["base"],x["variant"],x["weather"])==(a,b,w)), None)
    def weather(a,b):
        both = [take(a,b,w) for w in WEATHER[1:]]
        return sum(both)/2 if all(v is not None for v in both) else None
    compare = {f"{b}_vs_{a}":weather(a,b) for a,b in COMPARISONS}
    extract = [r for r in geometry if (r["job"],r["arm"],r["stratification"],r["compared_to"])==
               ("G3","Full","joint","ego_raw") and r["target_contributors"] >= 2 and r["ego_target_observation"]
               and r["weather"] in WEATHER[1:] and r["attribute"] in NAMES[:2]]
    n = sum(r["error_delta_n"] for r in extract)
    location = sum(r["error_delta"]*r["error_delta_n"] for r in extract)/n if n else None
    checks = dict(paired_complete=fairness["groups"] == fairness["smoke_groups"] == len(JOBS),
                  G3_over_G0=(compare["G3_vs_G0"] or 0) >= cfg["weather_gain_pp"],
                  G3_over_G2=(compare["G3_vs_G2"] or 0) >= cfg["distribution_gain_pp"],
                  G3_over_G1=(compare["G3_vs_G1"] or 0) > 0,
                  geo_off=(compare["G3_vs_G3-GeoOff"] or 0)>0,
                  cross_resolve=(compare["G3_vs_G3-NoCrossResolve"] or 0)>0,
                  intact_distribution=(compare["G3_vs_G3-CollapseBeforeFusion"] or 0)>0,
                  real_localization=location is not None and location < 0,
                  no_clean_regression=(take("G0","G3","clean") if take("G0","G3","clean") is not None else -1e6) >= -cfg["clean_risk_pp"],
                  no_single_weather_regression=all((take("G0","G3",w) if take("G0","G3",w) is not None else -1e6)
                                                    >= -cfg["weather_risk_pp"] for w in WEATHER[1:]))
    return dict(continue_G3=all(checks.values()) and not formal, checks=checks, weather_delta_pp=compare,
                multi_source_mean_center_component_error_delta_m=location,
                multi_source_center_attribute_observations=n, automatic_formal_training=False)


def write_markdown(path, tables, evidence):
    def pp(v):
        return "待核验" if v is None else f"{v:+.3f} 个百分点"
    deltas = evidence["weather_delta_pp"]
    lines = ["# G0–G3 观测锚定的几何分布与跨车协同", "",
             "主指标采用固定晴天真值下雾雪两种天气的平均 AP70。百分点均由未四舍五入的 AP 计算。", "",
             "| 比较 | 雾雪平均 AP70 差值 |", "|---|---:|"]
    lines.extend(f"| {k.replace('_vs_', ' 相对 ')} | {pp(v)} |" for k,v in deltas.items())
    c = evidence["checks"]
    loc = evidence["multi_source_mean_center_component_error_delta_m"]
    valid = evidence["multi_source_center_attribute_observations"]
    lines += ["", "## 机制和归因", "",
              "- 辅助监督用 G1 相对 G0 判断。显式融合同时参考 G3 相对 G1 和同权重整体关闭通路的变化。",
              "- 完整分布的信息价值同时参考 G3 相对 G2 和同权重提前压缩的变化。",
              "- 稀疏度、模态、距离与误差的关系见单车几何和概率覆盖表。两个相邻桶只计为一个显著峰，多峰比例仍需要结合误差与真值概率解读。",
              "- 分别关闭注意力和几何嵌入的结果见冻结对照。两条路径的差值可能存在交互。",
              "- 最大重叠度转移区分新增候选与粗框精修。检测配对表单列新增漏检恢复、丢失检出、误检增减和等误检预算召回。",
              "- 雷达单模态子集按真实框内观测重新统计。跨车模态互补分层与单车或多车雷达分层见目标观测表。",
              f"- 多来源且自车有目标观测时，雾雪中心分量平均绝对误差变化为 {loc if loc is not None else '待核验'} 米，含 {valid} 个属性观测。",
              "- 如整体增益弱，结合目标关联排除量、单车概率校准、聚合误差变化和冻结开关判断失效环节。归一化熵降低可以同时发生在定位变差的样本上。",
              f"- 短筛进入正式阶段判定为 {'满足' if evidence['continue_G3'] else '证据不足或不满足'}。20 轮训练需要单独启动。",
              "", "## 研究边界", "",
              "分布是各几何属性的边缘分布。场景等权 AP70 及六场景配对重采样区间与合并帧 AP70 分开报告。"
              "框内雷达点用于观察分层，点的反射来源未核验。"]
    primary = [r for r in tables["DETECTION_COMPARISON.csv"] if r["base"] == "G0" and r["variant"] == "G3"]
    if primary:
        lines += ["", "## G3 相对 G0 的固定权重检测变化", "",
                  "| 天气 | AP70 差值 | 新增／丢失检出 | 新增／消除误检 | 无重叠→IoU≥0.7 | 0.3–0.5→IoU≥0.7 | 0.5–0.7→IoU≥0.7 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in primary:
            w = r["weather"]
            moves = {t["source_band"]:t["targets"] for t in tables["TARGET_IOU_TRANSITION.csv"]
                     if (t["weather"],t["base"],t["variant"],t["destination_band"]) == (w,"G0","G3",4)}
            lines.append(f"| {w} | {pp(r['pooled_delta_pp'])} | {r['new_tp']}／{r['lost_tp']} | "
                         f"{r['added_fp']}／{r['removed_fp']} | {moves[0]} | {moves[2]} | {moves[3]} |")
        radar = [r for r in tables["RADAR_ONLY_TARGET_REPORT.csv"]
                 if (r["base"],r["variant"],r["stratum"]) == ("G0","G3","modality")]
        for r in radar:
            lines.append(f"- {r['weather']}全车仅雷达观测 {r['targets']} 个目标，G0 检出 {r['base_tp']} 个，G3 检出 {r['other_tp']} 个。")
    for name in ("DETECTION_COMPARISON.csv","TARGET_IOU_TRANSITION.csv","DISTRIBUTION_CALIBRATION.csv",
                 "COOPERATIVE_GEOMETRY_ACCURACY.csv","FROZEN_INTERVENTION_REPORT.csv"):
        lines.append(f"- [{name}]({name})")
    tmp = path.with_suffix(".partial")
    tmp.write_text("\n".join(lines)+"\n", encoding="utf8", newline="\n")
    os.replace(tmp,path)


def report(root, info, contract, formal=False):
    cfg = contract["config"]
    tables, index = summarize_frames(root,info,cfg,20 if formal else 6)
    training, fairness = training_reports(root)
    evidence = decision(tables["DETECTION_COMPARISON.csv"], tables["COOPERATIVE_GEOMETRY_ACCURACY.csv"],
                        cfg,fairness,formal)
    files = []
    for name, rows in tables.items():
        write_csv(root/name,rows)
        files.append(name)
    values = dict(TRAINING_HISTORY=training["train"], SMOKE_TEST_REPORT={
        job:[r["smoke"] for r in rows] for job,rows in training["smoke"].items()},
        GRADIENT_PATH_REPORT={job:[r["smoke"]["gradient_paths"] for r in rows] for job,rows in training["smoke"].items()},
        MEMORY_RUNTIME_REPORT={stage:{job:[r["memory"] for r in rows] for job,rows in jobs.items()}
                               for stage,jobs in training.items()},
        SENSOR_COORDINATE_AUDIT={job:[r["sensor"] for r in rows] for job,rows in training["train"].items()},
        TRAIN_TARGET_SUPPORT_REPORT={job:[r["association"] for r in rows] for job,rows in training["train"].items()},
        MATCHED_TRAINING_AUDIT=fairness, RESEARCH_DECISION=evidence)
    for key,value in values.items():
        name = key+".json"
        write(root/name,value)
        files.append(name)
    write_markdown(root/"RESULTS.md",tables,evidence)
    files.append("RESULTS.md")
    for key in ("RUN_CONTRACT","CHECKPOINT_IDENTITY","SOURCE_SHA256","SHARED_INITIALIZATION_AUDIT",
                "TARGET_ASSOCIATION_AUDIT","DISTRIBUTION_SUPPORT_AUDIT"):
        if (root/(key+".json")).is_file():
            files.append(key+".json")
    completed_full = {(r["job"],r["weather"],r["arm"]) for r in tables["FULL_VAL_AP_COMPARISON.csv"]}
    from .interventions import arms
    expected = {(j,w,a) for j in JOBS for w in WEATHER for a in arms(j,"full")}
    write(root/"REPORT_INDEX.json", dict(files={name:digest(root/name) for name in files}, evaluation=index,
        source=contract["source"], scopes=sorted({r["scope"] for r in tables["STAGE_VAL_AP_COMPARISON.csv"]}),
        evidence_complete=fairness["groups"] == fairness["smoke_groups"] == 4 and completed_full == expected))
    print(f"PASS reports committed {root} train_groups={fairness['groups']}", flush=True)
