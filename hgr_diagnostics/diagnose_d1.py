"""D1. Identify measured cross-vehicle support in regions and target boxes."""
from collections import defaultdict

import numpy as np

from hgr_diagnostics.common import CFG, WEATHERS, iter_pairs, stage_main, write_csv, write_json, write_text
from hgr_diagnostics.spatial import GRID_KEYS, bin_name, collaboration, grid_quality, grid_view, region_categories
from hgr_diagnostics.statistics import block_id, describe, paired_interval, ratio

KEYS = GRID_KEYS + ("roi", "roi_pillars", "roi_centers", "gt_ids", "matches", "match_iou", "best_iou", "confidence")


def target_records(frame, block, weather, clean, row, verified):
    n = len(row["gt_ids"])
    nr = row["roi"][:n]
    cr = clean["roi"][:n]
    if nr.shape != cr.shape:
        raise ValueError("Paired target/car layout differs")
    prior = np.zeros(nr.shape[:2], dtype=np.float32)
    roi, pillar = row["roi_pillars"].T
    keep = roi < n
    roi, pillar = roi[keep], pillar[keep]
    agent = row["coords"][pillar, 0]
    np.add.at(prior, (roi, agent), row["quality"][pillar, 2])
    seen = np.zeros_like(prior)
    np.add.at(seen, (roi, agent), 1)
    prior /= np.maximum(seen, 1)
    raw, natural, count = np.moveaxis(nr[..., :3], -1, 0)
    support, unknown = collaboration(raw[:, 1:], natural[:, 1:],
        nr[:, 1:, 3] if verified else count[:, 1:], prior[:, 1:], verified, CFG["prior_threshold"])
    observed_later = natural[:, 0] if verified else raw[:, 0]
    damage = (cr[:, 0, 0] > 0) & (observed_later < CFG["retained_fraction"]*cr[:, 0, 0])
    for i, obj in enumerate(row["gt_ids"]):
        potential = bool(damage[i] and support[i].any())
        match = int(row["matches"][2, i])
        state = ("C" if raw[i, 0] == 0 else "B") if potential else (
            "U" if damage[i] and unknown[i].any() else
            ("D" if cr[i, 1:, 0].any() else "no_usable_peer_reference") if damage[i] else
            "E" if not raw[i].any() and not cr[i, :, 0].any() else
            "A" if cr[i, 0, 0] > 0 and support[i].any() else "other")
        center = row["roi_centers"][i, :3]
        distance = float(np.linalg.norm(center[:2]))
        yield dict(weather=weather, scene=frame["key"][0], timestamp=frame["key"][1], block=block, object_id=str(obj),
                   distance_m=distance, distance_bin=bin_name(distance, (20, 40, 60, 100)),
                   ego_points_bin=bin_name(count[i, 0], (1, 3, 6, 16)),
                   available_collaborators=len(row["car"])-1, supporting_collaborators=int(support[i].sum()),
                   uncertain_collaborators=int(unknown[i].sum()), state=state,
                   clean_ego_raw=int(cr[i, 0, 0]), ego_raw=int(raw[i, 0]), ego_network=int(count[i, 0]),
                   ego_natural=int(natural[i, 0]) if verified else None,
                   clean_ego_unobserved=int(cr[i, 0, 0] == 0), damaged=int(damage[i]),
                   ego_empty_neighbor_observed=int(raw[i, 0] == 0 and raw[i, 1:].any()),
                   all_vehicles_no_raw=int(not raw[i].any()),
                   all_vehicles_no_network=int(not count[i].any()),
                   all_vehicles_no_usable=int(not (nr[i, :, 3] if verified else count[i]).any()),
                   potential=int(potential), hit=int(match >= 0), miss=int(match < 0),
                   uncovered_potential=int(potential and match < 0),
                   clean_hit=int(clean["matches"][2, i] >= 0),
                   recovered_observed_weather=int(potential and match >= 0),
                   best_bev_iou=float(row["best_iou"][i]), matched_bev_iou=float(row["match_iou"][i]),
                   matched_score=float(row["confidence"][match]) if match >= 0 else None,
                   target_xyz=center.tolist(), cars=row["car"].tolist(),
                   raw_by_car=raw[i].tolist(), effective_by_car=count[i].tolist(), clean_raw_by_car=cr[i, :, 0].tolist(),
                   support_by_car=support[i].astype(int).tolist(), quality_source="pcd_label" if verified else "gspr_proxy",
                   one=1)


def run(root, manifest, dest):
    region, targets = [], []
    offsets = {}
    for frame, rows in iter_pairs(root, manifest, keys=KEYS):
        block = block_id(frame, offsets)
        clean = rows["clean"]
        cr, _, _ = grid_view(clean)
        for weather, row in rows.items():
            verified = manifest["source_labels"][weather]["verified"]
            raw, natural, index = grid_view(row)
            methods = [("source", verified, CFG["prior_threshold"])]
            methods += [(f"p={value:g}", False, value) for value in CFG["prior_sensitivity"]]
            for definition, use_source, threshold in methods:
                count, quality = grid_quality(row, index, use_source)
                states = region_categories(cr, raw, natural, count, quality, use_source, threshold)
                region.append(dict(weather=weather, scene=frame["key"][0], timestamp=frame["key"][1],
                    block=block, definition=definition, source_verified=use_source, cells=raw.shape[1],
                    **{key: int(mask.sum()) for key, mask in states.items()}))
            targets.extend(target_records(frame, block, weather, clean, row, verified))
    strata = defaultdict(list)
    dimensions = ("state", "distance_bin", "ego_points_bin", "available_collaborators", "supporting_collaborators")
    for row in targets:
        for key in dimensions:
            strata[row["weather"], key, row[key]].append(row)
    groups = []
    for (w, key, value), items in sorted(strata.items()):
        groups.append(dict(weather=w, dimension=key, value=value, targets=len(items),
                           recall=ratio(sum(r["hit"] for r in items), len(items)),
                           miss_rate=ratio(sum(r["miss"] for r in items), len(items)),
                           potential=sum(r["potential"] for r in items),
                           uncovered=sum(r["uncovered_potential"] for r in items)))
    summary, cases = {}, []
    for weather in WEATHERS:
        selected = [r for r in targets if r["weather"] == weather]
        regional = [r for r in region if r["weather"] == weather and r["definition"] == "source"]
        potential = paired_interval(selected, "potential", "damaged")
        misses = paired_interval(selected, "uncovered_potential", "miss")
        region_support = paired_interval(regional, "potential", "degraded")
        verified = manifest["source_labels"][weather]["verified"]
        low, high = misses["low"], misses["high"]
        threshold = CFG["minimum_usable_miss_fraction"]
        verdict = ("supported" if verified and low is not None and low >= threshold else
                   "unsupported" if verified and high is not None and high < threshold else "insufficient")
        summary[weather] = dict(source_verified=verified, verdict=verdict, targets=len(selected),
            region_supported_of_degraded=region_support,
            region_supported_of_observed=paired_interval(regional, "potential", "observed_union"),
            potential_of_degraded_targets=potential,
            potential_of_all_targets=paired_interval(selected, "potential", "one"), potential_of_misses=misses,
            counts={key: sum(r[key] for r in selected) for key in ("damaged", "potential", "hit", "miss",
                    "uncovered_potential", "all_vehicles_no_raw", "all_vehicles_no_network", "all_vehicles_no_usable",
                    "clean_ego_unobserved", "ego_empty_neighbor_observed", "recovered_observed_weather")},
            kinds={key: sum(r[key] for r in regional) for key in
                   ("A", "B", "C", "D", "E", "unknown_neighbor", "no_usable_peer_reference", "other")},
            sensitivity={name: paired_interval([r for r in region if r["weather"] == weather and r["definition"] == name],
                                               "potential", "degraded") for name in {r["definition"] for r in region}})
        for kind in ("B", "C", "D", "U"):
            for outcome in (0, 1):
                candidates = [r for r in selected if r["state"] == kind and r["hit"] == outcome]
                candidates.sort(key=lambda r: (r["scene"], r["timestamp"], r["object_id"]))
                cases.extend(candidates[:3])
    write_csv(dest / "regions_per_frame.csv", region)
    write_csv(dest / "target_strata.csv", groups)
    write_csv(dest / "targets.csv", targets)
    write_json(dest / "cases.json", cases)
    write_json(dest / "D1.json", summary)
    lines = ["# D1 跨车互补观测", "",
             "区域为同一自车坐标网格内的柱体。没有直接点的格子保留未知含义。"
             "点来源可核验时，协作车需要同格有保留点、足够比例的原始回波，并有网络可用点。"
             "否则用 GSPR 的可信先验作代理，并报告阈值敏感性。", "",
             "| 天气 | 退化格有补偿依据 | 退化目标有补偿依据 | 漏检中有补偿依据 | 目标数 / 漏检有依据 |",
             "|---|---:|---:|---:|---:|"]
    for weather, row in summary.items():
        counts = row["counts"]
        lines.append(f"| {weather} | {describe(row['region_supported_of_degraded'])} | "
                     f"{describe(row['potential_of_degraded_targets'])} | {describe(row['potential_of_misses'])} | "
                     f"{row['targets']} / {counts['uncovered_potential']} |")
    lines += ["", "| 天气 | 目标状态 | 目标数 | 召回率 | 漏检中有补偿依据的目标数 |",
              "|---|---|---:|---:|---:|"]
    for entry in groups:
        if entry["dimension"] == "state":
            lines.append(f"| {entry['weather']} | {entry['value']} | {entry['targets']} | "
                         f"{entry['recall']:.2%} | {entry['uncovered']} |")
    lines += ["", "区间按同场景连续 16 帧重采样。5% 是本轮预先设定的漏检覆盖门槛，结论限于数据支撑。"
              "逐类召回、分层、三档阈值和按固定顺序选取的成功及失败案例见同目录。"]
    write_text(dest / "D1_REPORT.md", "\n".join(lines) + "\n")
    return ("regions_per_frame.csv", "target_strata.csv", "targets.csv", "cases.json", "D1.json", "D1_REPORT.md")


if __name__ == "__main__":
    stage_main("D1", run)
