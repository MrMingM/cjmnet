"""D2. Matched-volume masking with independent physical reference labels."""
from collections import defaultdict

import numpy as np

from hgr_diagnostics.common import ADVERSE, CFG, iter_pairs, stage_main, write_csv, write_json, write_text
from hgr_diagnostics.spatial import GRID_KEYS, collaboration, grid_quality, grid_view
from hgr_diagnostics.statistics import (block_id, cosine_gap, curve, describe, geometry_gap,
                                        paired_interval, ratio, score_hist)

KEYS = GRID_KEYS + ("geometry_valid", "g1", "enhanced")
METHODS = ("M0", "M1", "M2", "M3", "M4", "M5")


def rankings(n, distance, quality, present, random_score):
    nscale = np.log1p(n)/np.log(33)
    # Sparse cells near the sensor are penalized more than equally sparse distant cells.
    sparse = (1 - nscale) * (1 - .5 * np.clip(distance/150, 0, 1))
    r, u, p = quality[:, :3].T
    scores = {
        "M0": random_score,
        "M1": 1 - nscale,
        "M2": sparse,
        "M3": 1-r,
        "M4": 1-p,
        "M5": .5*sparse + .25*(1-r) + .25*u,
    }
    for method in METHODS[1:]:
        # Same explicit occupancy rule for every deterministic method. Never impute r/u.
        scores[method] = np.where(present, .95*scores[method], 1.)
    return scores


def frame_labels(frame, weather, clean, row, verified):
    clean_raw, _, ci = grid_view(clean)
    raw, natural, wi = grid_view(row)
    count, prior = grid_quality(row, wi, verified)
    support, _ = collaboration(raw, natural, count, prior, verified, CFG["prior_threshold"])
    supported = support.sum(0)[None] > support
    agent, cell = np.nonzero(clean_raw)
    cidx, widx = ci[agent, cell], wi[agent, cell]
    ccount, wcount = clean_raw[agent, cell], raw[agent, cell]
    use = (natural if verified else raw)[agent, cell]
    present = widx >= 0
    n = np.zeros(len(cell), dtype=np.int32)
    n[present] = row["count"][widx[present]]
    distance = np.linalg.norm(
        (np.column_stack((cell % row["grid"][0], cell // row["grid"][0])) + .5)*row["steps"][:2]
        + row["bounds"][:2] - row["origins"][agent, :2], axis=1)
    quality = np.zeros((len(cell), 3), dtype=np.float32)
    quality[present] = row["quality"][widx[present], :3]
    loss = use < CFG["retained_fraction"]*ccount
    protected = ~loss
    if verified:
        protected &= use >= CFG["min_source_purity"]*wcount
    both = (cidx >= 0) & present
    geom = both.copy()
    geom[both] = clean["geometry_valid"][cidx[both], 0] & row["geometry_valid"][widx[both], 0]
    geometry_label = np.zeros(len(cell), dtype=bool)
    geometry_label[geom] = geometry_gap("g1", clean["g1"][cidx[geom]], row["g1"][widx[geom]]) >= CFG["geometry_damage_tv"]
    encoding = np.zeros(len(cell), dtype=bool)
    encoding[both] = cosine_gap(clean["enhanced"][cidx[both]], row["enhanced"][widx[both]]) >= CFG["feature_change_cosine_distance"]
    valid_all = np.ones(len(cell), dtype=bool)
    loss_sources = {"point_loss": (loss, valid_all), "complementable_loss": (loss & supported[agent, cell], valid_all),
                    "geometry_change": (geometry_label, geom), "encoded_change": (encoding, both)}
    if verified:
        loss_sources["added_echoes"] = ((wcount-use > 0) & (wcount-use >= .2*wcount), valid_all)
    coverage = dict(candidates=len(cell), weather_no_raw=int(np.count_nonzero(wcount == 0)),
                    weather_raw_without_network=int(np.count_nonzero((wcount > 0) & ~present)),
                    weather_no_score=int(np.count_nonzero(~present)), no_raw_loss=int(loss[wcount == 0].sum()),
                    no_score_loss=int(loss[~present].sum()), geometry_valid=int(geom.sum()), both_voxel=int(both.sum()),
                    weather_added_only=int(np.count_nonzero((wcount > 0) & (use == 0))) if verified else None,
                    weather_new_occupied=int(np.count_nonzero((clean_raw == 0) & (raw > 0))),
                    weather_new_cells_with_added_echoes=int(np.count_nonzero((clean_raw == 0) & (raw > natural))) if verified else None)
    rng = np.random.default_rng(np.random.SeedSequence([CFG["seed"], frame["index"], ADVERSE.index(weather)]))
    scores = rankings(n, distance, quality, present, rng.random(len(cell)))
    strata = (np.digitize(distance, [20, 40, 60, 80, 100, 120]) * 33 + n).astype(np.int32)
    return loss_sources, scores, protected, present, strata, coverage, rng.random(len(cell))


def top_budgets(order, positive, protected):
    positives = np.cumsum(positive[order])
    overmask = np.cumsum(protected[order])
    for fraction in CFG["budgets"]:
        k = max(1, int(fraction*len(order))) if len(order) else 0
        yield fraction, k, int(positives[k-1]) if k else 0, int(overmask[k-1]) if k else 0


def stratum_hist(label, score, strata):
    bin_id = np.clip((score * 256).astype(int), 0, 255)
    key = (strata * 2 + label) * 256 + bin_id
    return np.bincount(key, minlength=7*33*2*256).reshape(7*33, 2, 256)


def within_stratum(hist):
    valid = (hist.sum(axis=2) > 0).all(1)
    usable = hist[valid]
    if not len(usable):
        return dict(roc_auc=None, pr_auc=None, rows=0, strata=0)
    weights = usable[:, 1].sum(1)
    values = [curve(h) for h in usable]
    return dict(pr_auc=float(np.average([v["pr_auc"] for v in values], weights=weights)),
                roc_auc=float(np.average([v["roc_auc"] for v in values], weights=weights)),
                rows=int(usable.sum()), strata=len(usable))


def verdict_for(comparison):
    def decision(row):
        low, high = row["low"], row["high"]
        threshold = CFG["min_pr_gain"]
        return ("supported" if low is not None and low > threshold else
                "unsupported" if high is not None and high <= threshold else "insufficient")
    return decision(comparison)


def run(root, manifest, dest):
    scene_hists, strata_hists = {}, {}
    frame_metrics, coverage = [], []
    offsets = {}
    for frame, rows in iter_pairs(root, manifest, keys=KEYS):
        block = block_id(frame, offsets)
        scene, timestamp = frame["key"]
        for weather in ADVERSE:
            verified = manifest["source_labels"][weather]["verified"]
            refs, scores, protected, present, strata, cov, tie = frame_labels(
                frame, weather, rows["clean"], rows[weather], verified)
            ranks_in_frame = {method: np.lexsort((tie, -value)) for method, value in scores.items()}
            coverage.append(dict(weather=weather, scene=scene, timestamp=timestamp, source_verified=verified, **cov))
            for name, (labels, known) in refs.items():
                for scope, valid in (("present", known & present), ("all", known)):
                    if scope == "all" and name in ("geometry_change", "encoded_change"):
                        continue
                    y, reliable = labels[valid], protected[valid]
                    for method, values in scores.items():
                        key = (weather, name, scope, method, scene)
                        hist = score_hist(y, values[valid])
                        if key not in scene_hists:
                            scene_hists[key] = hist
                        else:
                            scene_hists[key] += hist
                        if scope == "present" and name == "point_loss" and method in ("M1", "M2", "M3", "M4", "M5"):
                            skey = (weather, method, scene)
                            table = stratum_hist(y, values[valid], strata[valid])
                            if skey not in strata_hists:
                                strata_hists[skey] = table
                            else:
                                strata_hists[skey] += table
                        if name == "encoded_change":
                            continue
                        total_pos, safe = int(y.sum()), int(reliable.sum())
                        order = ranks_in_frame[method]
                        order = order[valid[order]]
                        for budget, n, tp, masked_reliable in top_budgets(order, labels, protected):
                            frame_metrics.append(dict(weather=weather, scene=scene, timestamp=timestamp, block=block,
                                label=name, scope=scope, method=method, budget=budget, evaluated=len(y), positive=total_pos,
                                protected=safe, selected=n, true_positive=tp, protected_masked=masked_reliable,
                                precision=ratio(tp, n), recall=ratio(tp, total_pos), error_masking=ratio(masked_reliable, safe)))
        if frame["index"] % 50 == 0:
            print(f"D2 paired frames {frame['index']+1}/{manifest['frames']}", flush=True)
    ranks, grouped = [], defaultdict(list)
    for (weather, label, scope, method, scene), hist in sorted(scene_hists.items()):
        grouped[weather, label, scope, method].append(hist)
        ranks.append(dict(weather=weather, label=label, scope=scope, method=method, scene=scene,
                          positives=int(hist[1].sum()), negatives=int(hist[0].sum()), **curve(hist)))
    pooled = [dict(weather=w, label=n, scope=s, method=m, **curve(np.sum(h, axis=0)),
                   positives=int(np.sum(h, axis=0)[1].sum()), negatives=int(np.sum(h, axis=0)[0].sum()))
              for (w, n, s, m), h in sorted(grouped.items())]
    budgets = []
    groups = defaultdict(list)
    for row in frame_metrics:
        groups[tuple(row[k] for k in ("weather", "label", "scope", "method", "budget"))].append(row)
    for (w, label, scope, method, budget), rows in sorted(groups.items()):
        stats = {name: paired_interval(rows, a, b) for name, a, b in (
            ("precision", "true_positive", "selected"), ("recall", "true_positive", "positive"),
            ("error_masking", "protected_masked", "protected"), ("actual_budget", "selected", "evaluated"))}
        budgets.append(dict(weather=w, label=label, scope=scope, method=method, budget=budget, **stats))
    conditioned = [dict(weather=w, method=m, scene=s, **within_stratum(h))
                   for (w, m, s), h in sorted(strata_hists.items())]
    summaries = {}
    for weather in ADVERSE:
        cond = {m: {r["scene"]: r for r in conditioned if r["weather"] == weather and r["method"] == m} for m in METHODS[1:]}
        combined = {}
        for metric in ("roc_auc", "pr_auc"):
            for method in ("M3", "M4", "M5"):
                contrasts = [dict(scene=s, delta=cond[method][s][metric]-b[metric], one=1)
                             for s, b in cond["M2"].items()
                             if b[metric] is not None and cond[method][s][metric] is not None]
                combined[f"{method}_minus_M2_{metric}"] = paired_interval(contrasts, "delta", "one", "scene")
        primary = combined["M5_minus_M2_pr_auc"]
        usable = manifest["source_labels"][weather]["verified"]
        summaries[weather] = dict(verdict=verdict_for(primary) if usable else "insufficient",
                                  source_verified=usable, controlled=combined)
    write_csv(dest / "ranking_by_scene.csv", ranks)
    write_csv(dest / "conditional_ranking.csv", conditioned)
    write_csv(dest / "mask_budget_per_frame.csv", frame_metrics)
    write_csv(dest / "candidate_coverage.csv", coverage)
    write_csv(dest / "ranking_pooled.csv", pooled)
    write_json(dest / "D2.json", dict(weather=summaries, ranking=pooled, budgets=budgets))
    lines = ["# D2 天气退化掩码", "",
             "主比较在晴天有点且当前天气有实际网络柱的区域内进行。点缺失参考来自配对点数与已验收来源，"
             "几何参考使用无质量权重的距离直方图。编码特征变化单独列出。天气无网络点的区域另报，"
             "不为缺测点填造可靠性。", "",
             "| 天气 | 控制点数与距离后 M5 对 M2 的精确率—召回率曲线面积差 | 判断 |",
             "|---|---:|---|"]
    for w, row in summaries.items():
        lines.append(f"| {w} | {describe(row['controlled']['M5_minus_M2_pr_auc'])} | {row['verdict']} |")
    lines += ["", "控制比较在同一场景、同一有效点数和同一距离区间内计算，再比较各场景的差异。"
              "5%、10%、20%、30% 的掩码使用同一候选集合及预算，假遮挡使用配对未见明显点损失的区域作分母。"
              "结果表保存全部方法及天气，随机选择和并列分数处理使用固定种子。"]
    write_text(dest / "D2_REPORT.md", "\n".join(lines) + "\n")
    return ("ranking_by_scene.csv", "conditional_ranking.csv", "mask_budget_per_frame.csv",
            "candidate_coverage.csv", "ranking_pooled.csv", "D2.json", "D2_REPORT.md")


if __name__ == "__main__":
    stage_main("D2", run)
