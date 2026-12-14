"""Fixed decision rules and paired scene interaction estimates."""
import os

import numpy as np


def factorial(cohorts, scorer, cfg):
    result, effects = [], {}
    jobs = ("I0", "I1", "I2", "I3")
    signs = np.array([1, -1, -1, 1])
    for weather, rows in cohorts.items():
        scenes = sorted({r["frame"][0] for r in rows})
        if len(scenes) != 6:
            raise ValueError("Factorial report requires all six validation scenes")
        overall = [scorer(rows, job) for job in jobs]
        scene_scores = [[scorer([r for r in rows if r["frame"][0] == s], job) for job in jobs] for s in scenes]
        for threshold in ("0.3", "0.5", "0.7"):
            estimates = np.asarray([r[threshold]["ap"] for r in overall])
            matrix = np.asarray([[r[threshold]["ap"] for r in group] for group in scene_scores])
            if not np.isfinite(estimates).all() or not np.isfinite(matrix).all():
                raise ValueError("Missing factorial AP")
            values = 100 * matrix @ signs
            effect = float(100 * estimates @ signs)
            effects[weather,threshold] = (effect, values, estimates, matrix, scenes)
    for threshold in ("0.3","0.5","0.7"):
        fog, snow = effects.get(("fog",threshold)), effects.get(("snow",threshold))
        if fog is not None and snow is not None:
            if fog[4] != snow[4]:
                raise ValueError("Adverse-weather scene roster differs")
            effects["fog_snow_mean",threshold] = tuple((a+b)*.5 for a,b in zip(fog[:4],snow[:4],strict=True)) + (fog[4],)
    for (weather,q), (effect,values,estimates,matrix,scenes) in effects.items():
        draws = np.random.default_rng(cfg["seed"]).choice(values, (cfg["bootstrap_samples"],6), replace=True)
        lo, hi = np.quantile(draws.mean(1), [.025,.975])
        result.append(dict(weather=weather, iou=q, scope="summary", interaction_pp=effect,
                           scene_equal_pp=float(values.mean()), lower_pp=float(lo), upper_pp=float(hi),
                           **dict(zip(jobs,estimates.tolist(),strict=True))))
        result.extend(dict(weather=weather, iou=q, scope="scene", scene=s, interaction_pp=float(v),
                           **dict(zip(jobs,ap.tolist(),strict=True)))
                      for s,v,ap in zip(scenes,values,matrix,strict=True))
    return result


def warmup_audit(root, training, protocol):
    if "I0" not in training:
        return {}
    import torch

    report, reference = {}, None
    for job, history in training.items():
        hash0 = training["I0"][0]["common_parameters"]
        row = history[0]
        identical = row["common_parameters"] == hash0
        record = dict(common_parameters=row["common_parameters"], same_hash_as_i0=identical,
                      actual_epoch1_path=row["input_sha"],
                      mean_loss_delta={name: row["loss"][name]-value for name,value in training["I0"][0]["loss"].items()})
        if identical:
            record.update(max_abs=0., tensors_above_tolerance=[], within_tolerance=True)
        else:
            def load(name):
                data = torch.load(root/"train"/name/"epochs/01/weights.pth", map_location="cpu", weights_only=True)
                return {k:v for k,v in data.items() if not k.startswith("attribute_weights.")}
            if reference is None:
                reference = load("I0")
            other = load(job)
            if reference.keys() != other.keys():
                raise ValueError("I0 and variant common state keys differ")
            maximum, different = 0., []
            for key, left in reference.items():
                right = other[key]
                if left.is_floating_point():
                    maximum = max(maximum,float((left.float()-right.float()).abs().max()))
                    tol = protocol["warmup_value_atol"]
                    same = torch.allclose(left,right,atol=tol,rtol=tol)
                else:
                    same = torch.equal(left,right)
                if not same:
                    different.append(key)
            record.update(max_abs=maximum, tensors_above_tolerance=different, within_tolerance=not different,
                          attribution="torch_state_diff_measured_cause_not_established")
        report[job] = record
    return report


def decision(tables, protocol, complete, fairness):
    rows = {(r["base"],r["variant"],r["weather"]):r for r in tables["DETECTION_COMPARISON.csv"]}
    def gain(a,b,w="fog_snow_mean"):
        return rows.get((a,b,w),{}).get("pooled_delta_pp")
    def positive(v):
        return v is not None and v > 0

    sparse = tables["GEOMETRY_GATE_SPARSE_TARGET_REPORT.csv"]
    must_protect = {("radar_only_vehicle_count","single"), ("points_all_cars","1-4")}
    def protected(a,b):
        chosen = [r for r in sparse if (r["base"],r["variant"]) == (a,b)
                  and r["weather"] in ("fog","snow") and (r["stratum"],r["value"]) in must_protect]
        return bool(chosen) and all(r["recall_delta_pp"] >= -protocol["sparse_recall_risk_pp"] for r in chosen)

    attributes = tables["ATTRIBUTE_POOLING_ACCURACY.csv"]
    improves = {r["attribute"] for r in attributes if r["job"] == "I1" and r["arm"] == "Full"
                and r["subset"] == "strict_true_multi" and r["stratum"] == "all"
                and r["weather"] in ("fog","snow") and r["mae_delta"] < 0
                and r["attribute"] in ("offset_x","offset_y","axis")}
    diversity = [r["cross_attribute_l1"] for r in tables["ATTRIBUTE_WEIGHT_DIVERSITY.csv"]
                 if r["job"] == "I1" and r["arm"] == "Full" and r["weather"] in ("fog","snow")
                 and r["subset"] == "strict_true_multi" and r["stratum"] == "all"]
    distinct = len(diversity) == 2 and all(v > protocol["distinct_weight_l1"] for v in diversity)
    a = gain("I0","I1")
    gate = gain("I0","I2")
    adverse = [rows.get(("I0","I2",w)) for w in ("fog","snow")]
    fp = sum(r["variant_FP"]-r["base_FP"] for r in adverse) if all(adverse) else None
    recall = all(r["other_recall_at_budget"] >= r["base_recall_at_budget"] for r in adverse) if all(adverse) else None
    uniform = gain("I2-UniformEnergyMatched","I2")
    a_scene = rows.get(("I0","I1","fog_snow_mean"),{}).get("scene_equal_delta_pp")
    a_pass = (a is not None and a >= protocol["attribute_gain_pp"] and positive(gain("I1-SharedGamma","I1"))
              and bool(improves) and distinct and a_scene is not None and a_scene >= 0 and protected("I0","I1"))
    b_pass = (gate is not None and gate >= 0 and fp is not None and fp < 0 and recall
              and positive(uniform) and protected("I0","I2"))
    i3 = gain("I0","I3")
    clean,fog,snow = (gain("I0","I3",w) for w in ("clean","fog","snow"))
    i3_scene = rows.get(("I0","I3","fog_snow_mean"),{}).get("scene_equal_delta_pp")
    combined = (i3 is not None and i3 >= protocol["combined_gain_pp"]
                and all(v is not None for v in (clean,fog,snow))
                and clean >= -protocol["clean_risk_pp"] and min(fog,snow) >= -protocol["adverse_risk_pp"]
                and positive(gain("G0","I3")) and a_pass and b_pass
                and positive(i3_scene))
    interaction = next((r for r in tables["FACTORIAL_INTERACTION_REPORT.csv"]
                        if (r["weather"],r["iou"],r["scope"]) == ("fog_snow_mean","0.7","summary")),None)
    warm = len(fairness["first_epoch"]) == 4 and all(
        v["within_tolerance"] for v in fairness["first_epoch"].values())
    candidate = ("I3" if combined else "I1" if a_pass else "I2" if b_pass else None) if complete and warm else None
    return dict(status="complete" if complete else "pending_or_partial", warmup_compatible=warm,
                module_a=dict(gain_pp=a, frozen_gain_pp=gain("I1-SharedGamma","I1"), geometry=sorted(improves),
                              distinct=distinct, scene_equal=a_scene, sparse_protected=protected("I0","I1"),
                              result=("pending" if not complete else "supported" if a_pass else
                                      "geometry_only_or_partial" if improves and distinct else "not_supported")),
                module_b=dict(gain_pp=gate, adverse_fp_change=fp, recall_maintained=recall,
                              sparse_protected=protected("I0","I2"), energy_matched_gain_pp=uniform,
                              result="pending" if not complete else "supported" if b_pass else "not_supported"),
                combined=dict(gain_pp=i3, gate_pass=bool(combined) if complete else None,
                              scene_equal=i3_scene),
                interaction_ap70=interaction, positive_interaction_supported=(
                    interaction["lower_pp"] > 0 if interaction and complete else None),
                candidate=candidate, formal20_gate_pass=candidate is not None, automatic_formal_training=False)


def markdown(root, tables, outcome):
    def number(v):
        return "待核验" if v is None else f"{v:+.3f}"

    summary = ["# I0–I3 实验结果", "",
               f"归档与机制核验状态为 `{outcome['status']}`。本轮为六轮单种子短筛。",
               "AP30、AP50、AP70 主口径使用固定晴天真值，场景区间为六场景配对重采样。", "",
               "| 对照 | 雾雪 AP70 差值（百分点） | 六场景等权差值 | 95% 区间 |", "|---|---:|---:|---:|"]
    for r in tables["DETECTION_COMPARISON.csv"]:
        if r["weather"] == "fog_snow_mean":
            summary.append(f"| {r['variant']} − {r['base']} | {number(r['pooled_delta_pp'])} | "
                           f"{number(r['scene_equal_delta_pp'])} | [{number(r['scene_bootstrap_low_pp'])},"
                           f" {number(r['scene_bootstrap_high_pp'])}] |")
    summary += ["", f"达到预设筛选的候选组为 {outcome['candidate'] or '暂无'}。",
                "正式全量表、分阶段结果及初始核验见 FULL_VAL_AP_COMPARISON.csv、"
                "STAGE_VAL_AP_COMPARISON.csv、MATCHED_TRAINING_AUDIT.json。"]

    a,b = (outcome[k] for k in ("module_a","module_b"))
    interaction = outcome["interaction_ap70"] or {}
    detail = ["# I 系列机制分析", "",
              f"属性级融合判定为 `{a['result']}`，同权重相对共享融合差值 {number(a['frozen_gain_pp'])} 个百分点。",
              f"聚焦门控判定为 `{b['result']}`，雾雪误检净变化 {b['adverse_fp_change']}，"
              f"相对等能量缩放差值 {number(b['energy_matched_gain_pp'])} 个百分点。",
              "门控按全部可唯一关联的官方正锚格统计。框内外同时报告总能量和每格平均能量。",
              "等能量冻结评测使用同一帧、同一描述符。该对照检验空间选择性的推理贡献。",
              "SharedGamma 在 I3 同时改变用于聚焦核的中心分布。组合开关用于追踪依赖。",
              f"雾雪 AP70 交互项为 {number(interaction.get('interaction_pp'))} 个百分点，"
              f"六场景配对区间 [{number(interaction.get('lower_pp'))}, {number(interaction.get('upper_pp'))}]。",
              "", "| 天气 | 历史场景 | 对照 | AP70 差值 | 误检变化 |", "|---|---|---|---:|---:|"]
    for r in tables["SCENE_COMPARISON.csv"]:
        if r["historical_focus"] and r["base"] in ("I0","G3"):
            detail.append(f"| {r['weather']} | {r['scene']} | {r['variant']} − {r['base']} | "
                          f"{number(r['delta_pp'])} | {r['variant_fp']-r['base_fp']:+d} |")
    detail += ["", "完整权重、排序、误差、聚焦响应和稀疏目标证据在同目录的 CSV 中。"
               "事后最优来源与随机来源参考只用于离线诊断。"]
    for name,lines in (("I_SERIES_RESULTS.md",summary),("I_SERIES_MECHANISM_ANALYSIS.md",detail)):
        dest = root / name
        temp = dest.with_suffix(".partial")
        temp.write_text("\n".join(lines)+"\n", encoding="utf8", newline="\n")
        os.replace(temp,dest)
        yield name
