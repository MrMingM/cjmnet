"""D3. Test geometry coverage, paired shifts, independent error information and complement."""
from collections import defaultdict
import math

import numpy as np

from hgr_diagnostics.common import (ADVERSE, CFG, GEOMETRIES, LAYERS, WEATHERS, iter_pairs, read_json,
                                    stage_main, write_csv, write_json, write_text)
from hgr_diagnostics.probe import run_probes
from hgr_diagnostics.spatial import GRID_KEYS, bin_name, collaboration, grid_quality, grid_view
from hgr_diagnostics.statistics import (block_id, correlate, cosine_gap, describe, geometry_gap,
                                        paired_interval, ratio)

KEYS = GRID_KEYS + GEOMETRIES + LAYERS + ("geometry_valid", "roi", "roi_pillars", "roi_centers", "gt_ids", "matches",
                                        "best_iou", "match_iou", "prediction", "confidence")


def change_metrics(frame, block, weather, clean, row, cidx, widx):
    common = (cidx >= 0) & (widx >= 0)
    a, b = cidx[common], widx[common]
    features = {layer: cosine_gap(clean[layer][a], row[layer][b]) for layer in LAYERS}
    output, correlations = [], []
    scope = dict(weather=weather, scene=frame["key"][0], timestamp=frame["key"][1], block=block)
    def add(name, valid, gaps, support):
        output.append(dict(**scope, descriptor=name, total=int(support), pairs=int(valid.sum()),
                           gap_sum=float(gaps.sum()), gap_l2_sum=float(np.square(gaps).sum())))

    for name, diff in features.items():
        add(name, np.ones(len(a), dtype=bool), diff, len(a))
    for i, name in enumerate(GEOMETRIES):
        valid = clean["geometry_valid"][a, i] & row["geometry_valid"][b, i]
        distance = geometry_gap(name, clean[name][a[valid]], row[name][b[valid]])
        add(name, valid, distance, len(a))
        scale = row["quality"][b[valid], 5]
        density = row["count"][b[valid]]
        groups = np.digitize(scale, [20, 40, 60, 100])*4 + np.digitize(density, [6, 16, 32])
        for layer in LAYERS:
            gaps = features[layer][valid]
            for group in np.unique(groups):
                idx = groups == group
                x, y = distance[idx].astype(float), gaps[idx].astype(float)
                correlations.append(dict(**scope, descriptor=name, layer=layer, density_range_bin=int(group),
                    n=len(x), sx=float(x.sum()), sy=float(y.sum()), sxx=float(x@x), syy=float(y@y), sxy=float(x@y)))
    return output, correlations


def complement_metrics(frame, block, weather, clean, row, ci, wi, known_source):
    raw, natural, _ = grid_view(row)
    count, prior = grid_quality(row, wi, known_source)
    support, _ = collaboration(raw, natural, count, prior, known_source, CFG["prior_threshold"])
    nx = row["grid"][0]
    scope = dict(weather=weather, scene=frame["key"][0], timestamp=frame["key"][1], block=block)
    comparisons = []
    for i, g in enumerate(GEOMETRIES):
        clean_ok = (ci >= 0) & clean["geometry_valid"][np.maximum(ci, 0), i]
        weather_ok = (wi >= 0) & row["geometry_valid"][np.maximum(wi, 0), i]
        ego_cells = np.flatnonzero(clean_ok[0])
        eligible = clean_ok[1:] & weather_ok[1:] & support[1:] & clean_ok[0]
        cars, cells = np.nonzero(eligible)
        cars = cars + 1
        reference = clean[g][ci[0, cells]]
        clean_gap = geometry_gap(g, reference, clean[g][ci[cars, cells]])
        partner_gap = geometry_gap(g, reference, row[g][wi[cars, cells]])
        ego_valid = weather_ok[0, cells]
        ego_gap = geometry_gap(g, reference[ego_valid], row[g][wi[0, cells[ego_valid]]])
        # View angle and range differ even with the same geometry in the scene.
        center = (np.column_stack((cells % nx, cells // nx))+.5)*row["steps"][:2] + row["bounds"][:2]
        v0, v1 = center-row["origins"][0, :2], center-row["origins"][cars, :2]
        n0, n1 = np.linalg.norm(v0, axis=1), np.linalg.norm(v1, axis=1)
        angle = np.degrees(np.arccos(np.clip((v0*v1).sum(1)/np.maximum(n0*n1, 1e-9), -1, 1)))
        angle_group = np.digitize(angle, [15, 30, 60, 90])
        range_group = np.digitize(np.abs(n0-n1), [10, 25, 50])
        ego_delta = np.zeros(len(cells))
        ego_delta[ego_valid] = ego_gap
        for a, d in sorted(set(zip(angle_group, range_group))):
            mask = (angle_group == a) & (range_group == d)
            both = mask & ego_valid
            missing = mask & ~ego_valid
            for group_name, active in (("paired", both), ("weather_ego_unknown", missing)):
                comparisons.append(dict(**scope, descriptor=g, comparison=group_name, angle_bin=int(a),
                    range_difference_bin=int(d), clean_ego_available=len(ego_cells), n=int(active.sum()),
                    natural_view_gap=float(clean_gap[active].sum()), partner_gap=float(partner_gap[active].sum()),
                    weather_ego_gap=float(ego_delta[active].sum()) if group_name == "paired" else None,
                    gain=float((ego_delta[active]-partner_gap[active]).sum()) if group_name == "paired" else None,
                    closer=int((partner_gap[active] < ego_delta[active]).sum()) if group_name == "paired" else None))
        combined_cells = np.unique(cells)
        comparisons.append(dict(**scope, descriptor=g, comparison="availability", angle_bin=-1, range_difference_bin=-1,
            clean_ego_available=len(ego_cells), n=len(combined_cells),
            available_without_weather_ego=int((~weather_ok[0, combined_cells]).sum())))
        if not len(combined_cells):
            continue
        mapped = np.searchsorted(combined_cells, cells)
        p = prior[cars, cells].clip(min=1e-6)
        features = row[g][wi[cars, cells]]
        weights = np.bincount(mapped, weights=p, minlength=len(combined_cells))
        combined = np.zeros((len(combined_cells), features.shape[1]), dtype=np.float64)
        np.add.at(combined, mapped, p[:, None]*features)
        ref = clean[g][ci[0, combined_cells]]
        valid = weather_ok[0, combined_cells]
        use_ego = combined[valid].copy()
        usable_ego = row[g][wi[0, combined_cells[valid]]]
        ego_prior = prior[0, combined_cells[valid]].clip(min=1e-6)
        use_ego += usable_ego*ego_prior[:, None]
        use_ego /= (weights[valid]+ego_prior)[:, None]
        peer = combined / weights[:, None]
        peer_gap = geometry_gap(g, ref, peer)
        original = geometry_gap(g, ref[valid], usable_ego)
        natural_average = np.bincount(mapped, weights=p*clean_gap, minlength=len(combined_cells))/weights
        for name, gap, natural, ego_err in (
            ("partner_mix_matched", peer_gap[valid], natural_average[valid], original),
            ("partner_mix_ego_unknown", peer_gap[~valid], natural_average[~valid], None),
            ("all_car_mix_matched", geometry_gap(g, ref[valid], use_ego), natural_average[valid], original),
        ):
            comparisons.append(dict(**scope, descriptor=g, comparison=name, angle_bin=-1, range_difference_bin=-1,
                clean_ego_available=len(ego_cells), n=len(gap), natural_view_gap=float(natural.sum()),
                partner_gap=float(gap.sum()), weather_ego_gap=float(ego_err.sum()) if ego_err is not None else None,
                gain=float((ego_err-gap).sum()) if ego_err is not None else None,
                closer=int((gap < ego_err).sum()) if ego_err is not None else None))
    return comparisons


def roi_features(frame, weather, row, clean):
    roi, pillar = row["roi_pillars"].T
    # Use the same ego observation window for C0 through C3.
    ego = row["coords"][pillar, 0] == 0
    roi, pillar = roi[ego], pillar[ego]
    order = np.argsort(roi, kind="stable")
    roi, pillar = roi[order], pillar[order]
    total = len(row["roi"])
    counts = np.bincount(roi, minlength=total)
    offsets = np.r_[0, np.cumsum(counts)]
    gt = len(row["gt_ids"])
    matched = {int(j): i for i, j in enumerate(row["matches"][2]) if j >= 0}
    for i, support in enumerate(row["roi"]):
        indices = pillar[offsets[i]:offsets[i+1]]
        values = [float(np.linalg.norm(row["roi_centers"][i, :2])), float(len(row["car"])-1),
                  *np.log1p(support[0, [0, 2]]).tolist(), *np.log1p(support[1:, [0, 2]].sum(0)).tolist(),
                  float((support[1:, 2] > 0).sum()), float(len(indices))]
        geometry_gain, coverage = {}, []
        for col, name in enumerate(GEOMETRIES):
            valid = indices[row["geometry_valid"][indices, col]]
            coverage.append(len(valid)/max(len(indices), 1))
            geometry_gain[name] = (row[name][valid].mean(0) if len(valid) else
                                   np.zeros(row[name].shape[1], dtype=np.float32))
        values.append(float((row["count"][indices] >= CFG["minimum_geometry_points"]).sum()/max(len(indices), 1)))
        quality = row["quality"][indices, :5].mean(0) if len(indices) else np.zeros(5)
        features = [row[layer][indices].mean(0) if len(indices) else np.zeros(64)
                    for layer in ("base", "pooled", "residual", "enhanced")]
        target = i < gt
        hit = int(row["matches"][2, i] >= 0 if target else i-gt in matched)
        best_iou = float(row["best_iou"][i] if target else row["match_iou"][matched[i-gt]] if hit else 0)
        center_error = None
        if target and hit:
            prediction = row["prediction"][row["matches"][2, i]].mean(0)
            center_error = float(np.linalg.norm(prediction[:2] - row["roi_centers"][i, :2]))
        clean_gaps = {}
        if target:
            keys = row["cell"][indices]
            cr, cp = clean["roi_pillars"].T
            crows = cp[(cr == i) & (clean["coords"][cp, 0] == 0)]
            _, wi, ci = np.intersect1d(keys, clean["cell"][crows], assume_unique=True, return_indices=True)
            a, b = indices[wi], crows[ci]
            for k, name in enumerate(GEOMETRIES):
                valid = row["geometry_valid"][a, k] & clean["geometry_valid"][b, k]
                clean_gaps[f"{name}_paired_gap"] = float(geometry_gap(name, row[name][a[valid]],
                    clean[name][b[valid]]).mean()) if valid.any() else None
        record = dict(scene=frame["key"][0], timestamp=frame["key"][1], weather=weather,
            kind="target" if target else "prediction", object_id=str(row["gt_ids"][i]) if target else None,
            prediction_index=i-gt if not target else int(row["matches"][2, i]),
            error=1-hit, best_iou=best_iou, matched_center_error_m=center_error,
            distance_m=values[0], ego_network=int(support[0, 2]), ego_raw=int(support[0, 0]),
            available_geometry=coverage, **clean_gaps)
        yield record, np.concatenate((values, quality, *features, *geometry_gain.values()))


def selected_methods():
    controls = {"C0": 9, "C1": 14, "C2": 270, "C3": 422}
    base = list(range(270))
    for i, g in enumerate(GEOMETRIES):
        start = 270+i*8
        size = 8 if i < 3 else 128
        controls[f"C3_{g}"] = base + list(range(start, start+size))
    return controls


def analyze(root, manifest, dest):
    coverage, changes, complements, meta, features = [], [], [], [], []
    moments = defaultdict(lambda: np.zeros(6, dtype=float))
    offsets = {}
    for frame, rows in iter_pairs(root, manifest, keys=KEYS):
        block = block_id(frame, offsets)
        clean = rows["clean"]
        _, _, ci = grid_view(clean)
        for weather, row in rows.items():
            verified = manifest["source_labels"][weather]["verified"]
            for scope, present in (("all_cars", np.ones(len(row["count"]), dtype=bool)), ("ego", row["coords"][:, 0] == 0)):
                physical = present & (row["observation_state"] != 3)
                for i, name in enumerate(GEOMETRIES):
                    coverage.append(dict(weather=weather, scene=frame["key"][0], timestamp=frame["key"][1], block=block,
                        scope=scope, descriptor=name, physical=int(physical.sum()),
                        valid=int((physical & row["geometry_valid"][:, i]).sum()), network=int(present.sum()),
                        no_direct_geometry=int((physical & ~row["geometry_valid"][:, i]).sum())))
            if weather != "clean":
                _, _, wi = grid_view(row)
                shifts, correlation = change_metrics(frame, block, weather, clean, row, ci, wi)
                changes.extend(shifts)
                for r in correlation:
                    key = tuple(r[k] for k in ("weather", "descriptor", "layer", "density_range_bin"))
                    moments[key] += np.asarray([r[k] for k in ("n", "sx", "sy", "sxx", "syy", "sxy")])
                complements.extend(complement_metrics(frame, block, weather, clean, row, ci, wi, verified))
            for record, feature in roi_features(frame, weather, row, clean):
                meta.append(dict(row_index=len(meta), **record))
                features.append(feature)
        if frame["index"] % 40 == 0:
            print(f"D3 paired frames {frame['index']+1}/{manifest['frames']}", flush=True)
    matrix = np.asarray(features)
    if matrix.shape[1] != selected_methods()["C3"] or not np.isfinite(matrix).all():
        raise ValueError("Invalid diagnostic feature matrix")
    folds, predictions, comparisons = run_probes(meta, matrix, selected_methods())
    aggregate = summarize(coverage, changes, complements, moments, comparisons, manifest)
    outcomes = outcome_links(meta)
    aggregate["outcome_associations"] = outcomes
    for name, rows in (("coverage", coverage), ("paired_changes", changes), ("multicar", complements),
                       ("feature_associations", aggregate["associations"]), ("probe_folds", folds),
                       ("probe_predictions", predictions), ("per_object", meta), ("object_associations", outcomes)):
        write_csv(dest / f"{name}.csv", rows)
    np.savez_compressed(dest / "probe_features.npz", x=matrix, columns=np.asarray(list(selected_methods())))
    write_json(dest / "D3.json", aggregate)
    bins = read_json(root / "train_bins.json")
    lines = ["# D3 第一层几何监督", "",
             "第一层距离直方图使用原 A1 的有效近邻。每柱至少需要 3 个有效点，覆盖率按实际有观测的柱计算。"
             "未达到条件的柱以未知状态保存。G3 直接给每条有效边赋两端可信度几何平均，避开对原注意力重复加权。"
             "探针只读取天气侧信息，同一场景的所有帧在留出评估时都移出拟合数据。", "",
             "训练集距离分箱占比（水平、绝对高度差）", "", str(bins["proportions"]), "",
             "| 天气 | C3 对 C2 同天气漏检识别面积差 | G1 自车有效覆盖率 | G1 多车组合几何接近度增量 |",
             "|---|---:|---:|---:|"]
    for weather in ADVERSE:
        row = next(r for r in comparisons if (r["train_weather"], r["test_weather"], r["task"], r["method"])
                   == (weather, weather, "target", "C3"))
        cov = aggregate["coverage"][weather]["g1"]
        comp = aggregate["multicar"][weather]["g1"]["gain"]
        lines.append(f"| {weather} | {describe(row['pr_auc'])} | {describe(cov)} | {describe(comp)} |")
    lines += ["", "| 描述或特征 | Fog 同车同柱的差异 | Snow 同车同柱的差异 |",
              "|---|---:|---:|"]
    for key in GEOMETRIES + LAYERS:
        lines.append(f"| {key} | {describe(aggregate['paired_shifts']['fog'][key])} | "
                     f"{describe(aggregate['paired_shifts']['snow'][key])} |")
    lines += ["", "| 天气 | 可用晴天自车几何柱中有协作车描述（G1） | 其中天气自车无有效描述（G1） |",
              "|---|---:|---:|"]
    for w in ADVERSE:
        report = aggregate["multicar"][w]["g1"]
        lines.append(f"| {w} | {describe(report['eligible_partner_fraction'])} | "
                     f"{describe(report['partner_only_fraction_of_covered'])} |")
    lines += ["", "跨天气、逐场景、误检、定位和各描述的结果见原始统计。多车比较记录同场景晴天的视角差、"
              "车间距离差，自车无几何描述时单独汇总。", "", f"候选优先级记录：{aggregate['priorities']}"]
    write_text(dest / "D3_REPORT.md", "\n".join(lines) + "\n")
    return ("coverage.csv", "paired_changes.csv", "multicar.csv", "feature_associations.csv", "probe_folds.csv",
            "probe_predictions.csv", "per_object.csv", "object_associations.csv", "probe_features.npz", "D3.json", "D3_REPORT.md")


def outcome_links(meta):
    groups = defaultdict(list)
    for r in meta:
        if r["kind"] == "target" and r["weather"] in ADVERSE:
            distance = bin_name(r["distance_m"], (20, 40, 60, 100))
            density = bin_name(r["ego_network"], (1, 3, 6, 16, 32))
            groups[r["weather"], distance, density].append(r)
    output = []
    for (w, distance, density), rows in sorted(groups.items()):
        for g in GEOMETRIES:
            key = f"{g}_paired_gap"
            observed = [r for r in rows if r[key] is not None]
            misses = [r[key] for r in observed if r["error"]]
            hits = [r[key] for r in observed if not r["error"]]
            x = np.asarray([r[key] for r in observed if not r["error"]])
            y = np.asarray([r["matched_center_error_m"] for r in observed if not r["error"]])
            output.append(dict(weather=w, distance_bin=distance, points_bin=density, description=g,
                mean_miss_gap=ratio(sum(misses), len(misses)), mean_hit_gap=ratio(sum(hits), len(hits)),
                localization_correlation=correlate([[len(x), x.sum(), y.sum(), x@x, y@y, x@y]]),
                miss_count=len(misses), hit_count=len(hits), total=len(rows)))
    return output


def summarize(coverage, changes, complements, moments, comparisons, manifest):
    supported, ranks, result = {}, {}, {}
    result["coverage"] = {w: {g: paired_interval([r for r in coverage if
        (r["weather"], r["scope"], r["descriptor"]) == (w, "ego", g)], "valid", "physical")
        for g in GEOMETRIES} for w in WEATHERS}
    result["paired_shifts"] = {w: {g: paired_interval([r for r in changes if
        (r["weather"], r["descriptor"]) == (w, g)], "gap_sum", "pairs")
        for g in GEOMETRIES + LAYERS} for w in ADVERSE}
    result["multicar"] = {}
    for w in ADVERSE:
        result["multicar"][w] = {}
        for g in GEOMETRIES:
            rows = [r for r in complements if (r["weather"], r["descriptor"], r["comparison"]) == (w, g, "all_car_mix_matched")]
            result["multicar"][w][g] = {k: paired_interval(rows, k, "n")
                for k in ("gain", "closer", "weather_ego_gap", "natural_view_gap", "partner_gap")}
            avail = [r for r in complements if (r["weather"], r["descriptor"], r["comparison"]) == (w, g, "availability")]
            result["multicar"][w][g]["eligible_partner_fraction"] = paired_interval(avail, "n", "clean_ego_available")
            result["multicar"][w][g]["partner_only_fraction_of_covered"] = paired_interval(avail, "available_without_weather_ego", "n")
    result["associations"] = [dict(weather=w, descriptor=g, layer=l, density_range_bin=b,
        n=int(values[0]), correlation=correlate([values]))
        for (w, g, l, b), values in sorted(moments.items())]
    for g in (*GEOMETRIES, "all"):
        label = "C3" if g == "all" else f"C3_{g}"
        rows = [r["pr_auc"] for r in comparisons if r["method"] == label and r["task"] == "target"
                and r["train_weather"] in ADVERSE and r["test_weather"] in ADVERSE]
        geom = "g1" if g == "all" else g
        coverage_min = min(result["coverage"][w][geom]["estimate"] or 0 for w in ADVERSE)
        low = [r["low"] for r in rows]
        hi = [r["high"] for r in rows]
        reliable_gain = len(rows) == 4 and all(r["clusters"] == CFG["scenes"] for r in rows)
        verified_support = all(manifest["source_labels"][w]["verified"] for w in ADVERSE)
        gains = [result["multicar"][w][geom]["gain"]["low"] for w in ADVERSE]
        if (reliable_gain and all(x is not None and x > CFG["min_pr_gain"] for x in low)
                and coverage_min >= CFG["minimum_geometry_coverage"]):
            supported[g] = "supported"
        elif reliable_gain and all(x is not None and x <= CFG["min_pr_gain"] for x in hi):
            supported[g] = "unsupported"
        else:
            supported[g] = "insufficient"
        ranks[g] = dict(descriptor=g, minimum_coverage=coverage_min,
                         minimum_lower_probe_gain=min(low) if low and all(x is not None for x in low) else None,
                         positive_verified_multicar_gain=verified_support and all(x is not None and x > 0 for x in gains),
                         verdict=supported[g])
    priority = sorted((r for g, r in ranks.items() if g != "all"), key=lambda r: (
        r["verdict"] == "supported", r["positive_verified_multicar_gain"],
        r["minimum_lower_probe_gain"] if r["minimum_lower_probe_gain"] is not None else -math.inf,
        r["minimum_coverage"]), reverse=True)
    result.update(priorities=priority, comparisons=comparisons, verdicts=supported,
                  recommended=next((r["descriptor"] for r in priority if r["verdict"] == "supported"
                                    and r["positive_verified_multicar_gain"]), None))
    return result


if __name__ == "__main__":
    stage_main("D3", analyze)
