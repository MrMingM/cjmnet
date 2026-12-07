"""Frozen geometric diagnostics and scene-held-out L2 logistic discrimination."""
from collections import Counter, defaultdict
import csv

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scorw_diagnostics.core import text
from gspr_joint_degradation_diagnostics.common import config as score_config

from .common import WEATHER, csv_report, distance_bin, json_lines, rate, write
from .h3_geometry import ANCHOR_COLUMNS

LEVELS = {
    "H3-0": ("score", "distance", "height", "width", "length", "ego_points", "peer_points", "vehicles"),
    "H3-1": (
        "ego_vote_mass",
        "ego_source_confidence",
        "ego_foreground",
        "ego_anchors",
        "ego_source_points",
        "ego_effective_anchors",
        "ego_peak_mass",
        "ego_center_dispersion",
        "ego_center_error",
        "ego_valid",
    ),
    "H3-2": (
        "peer_foreground",
        "peer_source_confidence",
        "peer_vote_mass",
        "total_vote_mass",
        "peer_anchors",
        "peer_source_points",
        "active_vehicle_count",
        "effective_vehicle_support",
        "max_single_vehicle_mass",
        "valid_anchor_count",
        "effective_anchor_count",
        "peer_valid",
        "peer_added_support",
    ),
    "H3-3": (
        "peer_within_vehicle_dispersion",
        "between_vehicle_center_dispersion",
        "ego_peer_center_distance",
        "center_consensus_error",
        "cross_source_valid",
    ),
}


def design(group, s, feature_sets):
    limit = int(group[-1])
    names = tuple(x for k, v in LEVELS.items() if int(k[-1]) <= limit for x in v)
    values = [s[k] if k in s else feature_sets[k] for k in names]
    return [float(v) if v is not None else np.nan for v in values]


def fit_fold(train_X, train_y, parent_X, ridge):
    train_X = np.asarray(train_X, dtype=float)
    test = np.asarray(parent_X, dtype=float)
    y = np.asarray(train_y, dtype=float)
    if not len(y) or len(np.unique(y)) < 2:
        return None, dict(status="insufficient_classes", train_n=len(y), train_positive=int(y.sum()))
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.0 for c in train_X.T])

    def replace(x):
        absent = ~np.isfinite(x)
        return np.column_stack((np.where(absent, med, x), absent))

    base = replace(train_X)
    location = base.mean(0)
    scale = base.std(0)
    scale[scale < 1e-10] = 1.0
    base = (base - location) / scale
    target = (replace(test) - location) / scale

    def objective(w):
        score = base @ w[1:] + w[0]
        diff = expit(score) - y
        value = (np.logaddexp(0, score) - y * score).mean() + 0.5 * ridge * np.dot(w[1:], w[1:]) / len(y)
        grad = np.r_[diff.mean(), (base.T @ diff + ridge * w[1:]) / len(y)]
        return value, grad

    optimum = minimize(
        objective,
        np.zeros(base.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "ftol": 1e-10, "gtol": 1e-7},
    )
    if not optimum.success or not np.isfinite(optimum.x).all():
        raise ValueError(f"Offline logistic fold failed: {optimum.message}")
    pred = expit(target @ optimum.x[1:] + optimum.x[0])
    return pred, dict(
        status="scored",
        train_n=len(y),
        train_positive=int(y.sum()),
        medians=med.tolist(),
        location=location.tolist(),
        scale=scale.tolist(),
        weights=optimum.x.tolist(),
    )


def metrics(y, s, fp_rate=0.1, required_recall=0.8):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n = int(len(y))
    p = int(y.sum())
    ng = n - p
    out = dict(
        n=n,
        positive=p,
        negative=ng,
        positive_rate=rate(p, n),
        auroc=None,
        auprc=None,
        logloss=None,
        brier=None,
        recall_at_fpr=None,
        fpr_at_recall=None,
    )
    if not n:
        return out
    prob = np.clip(s, 1e-15, 1.0 - 1e-15)
    out.update(
        logloss=float(np.mean(-np.where(y, np.log(prob), np.log1p(-prob)))), brier=float(np.mean((s - y) ** 2))
    )
    if p and ng:
        order = np.argsort(-s, kind="stable")
        end = np.r_[s[order][:-1] != s[order][1:], True]
        tp = np.r_[0, np.cumsum(y[order])[end]]
        fp = np.r_[0, np.cumsum(~y[order])[end]]
        fpr, recall = fp / ng, tp / p
        precision = tp / np.maximum(1, tp + fp)
        out.update(
            auroc=float(np.sum(np.diff(fpr) * (recall[:-1] + recall[1:]) * 0.5)),
            auprc=float(np.sum(np.diff(recall) * precision[1:])),
            recall_at_fpr=float(recall[fpr <= fp_rate].max()),
            fpr_at_recall=float(fpr[recall >= required_recall].min()),
        )
    return out


def loso(samples, features, threshold, exp, metric_fn=metrics):
    scenes = np.asarray([s["scene"] for s in samples])
    y = np.asarray([s["labels"][threshold] == "tp" for s in samples])
    x = np.asarray(features, dtype=float)
    out = np.full(len(samples), np.nan)
    fitted = []
    for scene in sorted(set(scenes)):
        test = scenes == scene
        probs, details = fit_fold(x[~test], y[~test], x[test], exp["h3_l2"])
        details.update(
            held_out_scene=scene,
            test_n=int(test.sum()),
            test_positive=int(y[test].sum()),
            train_scenes=sorted(set(scenes[~test])),
        )
        if probs is not None:
            out[test] = probs
        fitted.append(details)
    valid = np.isfinite(out)

    def evaluate(sel):
        rows = sel & valid
        return metric_fn(y[rows], out[rows], exp["h3_fp_rate"], exp["h3_required_recall"]) | dict(
            total=int(sel.sum()), scored=int(rows.sum()), excluded=int((sel & ~valid).sum())
        )

    performance = evaluate(np.ones(len(y), bool))
    per_scene = {s: evaluate(scenes == s) for s in sorted(set(scenes))}
    return out, performance, per_scene, fitted


def samples_geometry(arr, group, w, filters):
    keep = arr[filters] if filters is not None else arr
    prob, cls, err, zero, _, _, _, reach = keep.T if len(keep) else np.empty((8, 0))
    c = cls > 0
    decision = prob >= 0.5
    decision_tp = int((decision & c).sum())
    base = metrics(c, prob)
    return dict(
        weather=w,
        group=group,
        anchors=len(keep),
        positive=int(c.sum()),
        predicted_positive=int(decision.sum()),
        tp=decision_tp,
        precision=rate(decision_tp, decision.sum()),
        recall=rate(decision_tp, c.sum()),
        auroc=base["auroc"],
        auprc=base["auprc"],
        error_m=float(err[c].mean()) if c.any() else None,
        median_m=float(np.median(err[c])) if c.any() else None,
        p90_m=float(np.quantile(err[c], 0.9)) if c.any() else None,
        zero_m=float(zero[c].mean()) if c.any() else None,
        reduction_m=float((zero[c] - err[c]).mean()) if c.any() else None,
        out_of_range=int((reach[c] == 0).sum()),
        out_of_range_rate=rate((reach[c] == 0).sum(), c.sum()),
    )


def intervals(lhs, rhs):
    cfg = score_config()
    result = {}
    for m in ("auroc", "auprc", "logloss", "brier", "recall_at_fpr", "fpr_at_recall"):
        values = {
            s: lhs[s][m] - rhs[s][m]
            for s in lhs
            if s in rhs and lhs[s][m] is not None and rhs[s][m] is not None
        }
        data = np.array(list(values.values()))
        rng = np.random.default_rng(cfg["seed"])
        draws = rng.integers(len(data), size=(cfg["scene_bootstrap_samples"], len(data))) if len(data) else None
        result[m] = dict(
            scene_differences=values,
            n=len(data),
            mean=float(data.mean()) if len(data) else None,
            positive_scenes=int((data > 0).sum()),
            interval95=np.quantile(data[draws].mean(1), [0.025, 0.975]).tolist() if len(data) else None,
        )
    return result


def gather(root, frames, experiment):
    main = str(experiment["h3_mass_main"])
    models = {k: (k, "real/1", main) for k in LEVELS}
    models |= {k: ("H3-3", k + "/1", main) for k in ("Z0", "Z1", "dedup")}
    models |= {f"radius{r}": ("H3-3", f"real/{r}", main) for r in experiment["h3_radii"] if r != 1}
    models |= {f"floor{f}": ("H3-3", "real/1", str(f)) for f in experiment["h3_mass_minima"] if str(f) != main}
    fit_samples = []
    geo = defaultdict(list)
    excluded = Counter()
    missing = defaultdict(Counter)
    negatives = defaultdict(Counter)
    paired = []
    audit = Counter()
    parity = {w: dict(boxes=0.0, scores=0.0) for w in WEATHER}

    def raw():
        for f in frames:
            s, stamp = f["payload"]["frame"]
            for w, row in f["payload"]["weather"].items():
                results = row["center"]
                audit[w, "frames"] += 1
                for k, d in row["parity"].items():
                    parity[w][k] = max(parity[w][k], d)
                for source, arr in results["geometry"].items():
                    for a in arr:
                        geo[w, source].append(
                            np.asarray(a["anchors"], dtype=np.float32).reshape(-1, len(ANCHOR_COLUMNS))
                        )
                        excluded[w, source] += a["excluded"]
                for target in results["matched_geometry"]:
                    paired.append(
                        dict(
                            scene=s,
                            frame=stamp,
                            weather=w,
                            object_id=target["object_id"],
                            matched=target["matched"],
                            same_distance_bin=target["same_distance_bin"],
                            same_point_bin=target["same_point_bin"],
                            distance_gap=target["distance_gap"],
                            points_ratio=target["points_ratio"],
                            **{f"{k}_{a}": v for k in ("ego", "peer") for a, v in target[k].items()},
                        )
                    )
                for neg, rows in results["negative"].items():
                    for obj in rows:
                        negatives[w, neg].update({k: v for k, v in obj.items() if k != "cav"})
                for c in results["candidates"]:
                    feature_rows = {}
                    for group, (level, b, floor) in models.items():
                        feature_rows[group] = design(level, c, c["statistics"][b]["features"][floor])
                    fit_samples.append(
                        dict(
                            scene=s,
                            frame=stamp,
                            weather=w,
                            candidate=c["candidate"],
                            labels=c["labels"],
                            features=feature_rows,
                        )
                    )
                    for th, label in c["labels"].items():
                        audit[w, th, label] += 1
                    yield dict(kind="prediction", scene=s, frame=stamp, weather=w, **c)
                for m in results["missed"]:
                    for k in (
                        "all",
                        "points/" + m["point_bin"],
                        "distance/" + distance_bin(m["distance"]),
                        "peer_only"
                        if not m["ego_points"] and m["peer_points"]
                        else "all_zero"
                        if not m["points"]
                        else "ego_observed",
                    ):
                        missing[w, s, k].update(
                            n=1, multi_support=int(m["multi_support"]), peak=int(m["with_peak"])
                        )
                    yield dict(kind="offline_missed_gt", scene=s, frame=stamp, weather=w, **m)

    json_lines(root / "H3_CENTER_STATISTICS.jsonl.gz", raw())
    geometry = []
    for (w, kind), arrays in geo.items():
        a = np.concatenate(arrays, axis=0)
        d = samples_geometry(a, kind, w, None)
        geometry.append(d | dict(stratum="all", unknown_excluded=excluded[w, kind]))
        for idx, name, edges in (
            (4, "source_distance", [0, 30, 60, np.inf]),
            (5, "points", [0, 1, 3, 6, 21, 51, np.inf]),
            (6, "quality", [0, 0.2, 0.5, 0.65, 0.8, 1.0001]),
            (0, "foreground", [0, 0.2, 0.5, 0.65, 0.8, 1.0001]),
        ):
            for lo, hi in zip(edges[:-1], edges[1:], strict=True):
                geometry.append(
                    samples_geometry(a, kind, w, (a[:, idx] >= lo) & (a[:, idx] < hi))
                    | dict(stratum=f"{name}/{lo}:{hi}")
                )
    for w in WEATHER:
        for group, paired_only in (("same_target", False), ("matched_distance_points", True)):
            data = [a for a in paired if a["weather"] == w and (not paired_only or a["matched"])]
            if data:
                for src in ("ego", "peer"):
                    values = np.array([a[src + "_error"] for a in data])
                    geometry.append(
                        dict(
                            weather=w,
                            group=src,
                            stratum=group,
                            paired_targets=len(data),
                            unique_targets=len({(x["scene"], x["frame"], x["object_id"]) for x in data}),
                            error_m=float(values.mean()),
                            median_m=float(np.median(values)),
                            p90_m=float(np.quantile(values, 0.9)),
                            zero_m=float(np.mean([a[src + "_zero"] for a in data])),
                        )
                    )
    csv_report(root / "H3_EGO_PEER_GENERALIZATION.csv", geometry)
    csv_report(root / "H3_MATCHED_ANCHOR_GEOMETRY.csv", paired)
    strata = [
        dict(
            weather=w,
            scene=s,
            stratum=k,
            **c,
            multi_support_rate=rate(c["multi_support"], c["n"]),
            center_peak_rate=rate(c["peak"], c["n"]),
        )
        for (w, s, k), c in missing.items()
    ]
    csv_report(root / "H3_MISSED_GT_CENTER_SUPPORT.csv", [x for x in strata if x["stratum"] == "all"])
    csv_report(root / "H3_TARGET_STRATIFIED_REPORT.csv", strata)
    write(root / "H3_R4_BASELINE_PARITY.json", parity)
    write(
        root / "H3_GEOMETRY_SUPPORT_SUMMARY.json",
        {
            w: dict(
                ego=next(
                    (
                        x
                        for x in geometry
                        if x["weather"] == w and x["stratum"] == "all" and x["group"] == "ego"
                    ),
                    {},
                ),
                peer=next(
                    (
                        x
                        for x in geometry
                        if x["weather"] == w and x["stratum"] == "all" and x["group"] == "peer"
                    ),
                    {},
                ),
                matched_pairs=sum(a["weather"] == w and a["matched"] for a in paired),
                missed=sum(
                    (v for (weather, _, group), v in missing.items() if w == weather and group == "all"),
                    Counter(),
                ),
            )
            for w in WEATHER
        },
    )
    labels = [dict(weather=k[0], iou=k[1], label=k[2], count=n) for k, n in audit.items() if len(k) == 3]
    write(
        root / "H3_CANDIDATE_LABEL_AUDIT.json",
        dict(
            counts=labels,
            frames={w: audit[w, "frames"] for w in WEATHER},
            pre_nms=dict(
                status="not_evaluated",
                reason="The historical strict candidate index trace can reject valid frames",
            ),
            primary="native post-NMS candidate list",
            scope="F",
        ),
    )
    write(
        root / "H3_FEATURE_DEFINITIONS.json",
        dict(
            groups=LEVELS,
            controls=models,
            anchor_columns=ANCHOR_COLUMNS,
            radii=experiment["h3_radii"],
            thresholds=experiment["h3_mass_minima"],
            class_weights="unweighted",
            missing="training-fold median with explicit missing indicators",
            dedup="Divide each coincident observation-cell vote by the number of sources at that cell",
            matched_geometry=dict(
                distance_m=experiment["h3_match_distance_m"], point_ratio=experiment["h3_match_point_ratio"]
            ),
            direction_control="Fixed signed right-angle rotations of peer displacement; weights and lengths retained",
        ),
    )
    return fit_samples, models, negatives


def run(root, frames, exp):
    samples, models, negatives = gather(root, frames, exp)
    scores = []
    folds = {}
    comparisons = {}
    scene_rows = []
    geom = []
    by_kind = []
    pred_path = root / "H3_LOSO_PREDICTIONS.csv"
    partial = pred_path.with_suffix(".csv.partial")
    columns = ("scene", "frame", "weather", "candidate", "model", "cohort", "label", "iou", "probability")
    with partial.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        for subset in (*WEATHER, "combined"):
            data = [x for x in samples if subset == "combined" or x["weather"] == subset]
            comparisons[subset] = {}
            for th in ("0.3", "0.5", "0.7"):
                model_names = list(models) if th == "0.7" else list(LEVELS)
                scored = {}
                for name in model_names:
                    probs, perf, per_scene, fit = loso(data, [s["features"][name] for s in data], th, exp)
                    scored[name] = (perf, per_scene)
                    scores.append(dict(weather=subset, iou=th, model=name, **perf))
                    folds[f"{subset}/{th}/{name}"] = fit
                    for sc, m in per_scene.items():
                        scene_rows.append(dict(weather=subset, iou=th, model=name, scene=sc, **m))
                    for s, p in zip(data, probs, strict=True):
                        writer.writerow(
                            {k: s[k] for k in ("scene", "frame", "weather", "candidate")}
                            | dict(
                                model=name,
                                cohort=subset,
                                label=s["labels"][th],
                                iou=th,
                                probability=float(p) if np.isfinite(p) else None,
                            )
                        )
                    if th == "0.7" and name in ("H3-2", "H3-3"):
                        for k in ("background", "localization", "duplicate", "unmatched", "tp"):
                            vals = [
                                p
                                for r, p in zip(data, probs, strict=True)
                                if r["labels"][th] == k and np.isfinite(p)
                            ]
                            by_kind.append(
                                dict(
                                    weather=subset,
                                    model=name,
                                    label=k,
                                    n=len(vals),
                                    mean_probability=float(np.mean(vals)) if vals else None,
                                )
                            )
                compare = {
                    "single": ("H3-1", "H3-0"),
                    "peers": ("H3-2", "H3-1"),
                    "consensus": ("H3-3", "H3-2"),
                    "multi": ("H3-3", "H3-1"),
                }
                if th == "0.7":
                    compare |= {name: ("H3-3", name) for name in models if name not in LEVELS}
                for name, (a, b) in compare.items():
                    x, xs = scored[a]
                    y, ys = scored[b]
                    gain = dict(
                        auc=x["auroc"] - y["auroc"]
                        if x["auroc"] is not None and y["auroc"] is not None
                        else None,
                        logloss_relative=(y["logloss"] - x["logloss"]) / y["logloss"]
                        if y["logloss"] and x["logloss"] is not None
                        else None,
                        both_scored=min(x["scored"], y["scored"]),
                        intervals=intervals(xs, ys),
                    )
                    comparisons[subset][th + "/" + name] = gain
                    if name in ("Z0", "Z1"):
                        geom.append(dict(weather=subset, iou=th, control=name, **gain))
    partial.replace(pred_path)
    for (w, name), z in negatives.items():
        geom.append(
            dict(weather=w, control=name, record="vote_ledger", **z, landed_rate=rate(z["landed"], z["weight"]))
        )
    for name, data in (
        ("H3_DISCRIMINATION_REPORT.csv", scores),
        ("H3_SCENE_COMPARISON.csv", scene_rows),
        ("H3_GEOMETRY_NEGATIVE_CONTROL.csv", geom),
        ("H3_FP_TYPE_DISCRIMINATION.csv", by_kind),
    ):
        csv_report(root / name, data)
    write(root / "H3_LOSO_AUDIT.json", dict(folds=folds, comparisons=comparisons))
    lines = ["# H3 多车中心证据诊断", "", "真假框使用既有 R4 固定输出。比较全部使用未见场景预测。", ""]
    for w, rows in comparisons.items():
        for tag in ("single", "peers", "consensus", "multi", "Z0", "Z1"):
            a = rows["0.7/" + tag]
            lines.append(
                f"- {w} {tag} 的 AUROC 差 {a['auc']}，相对对数损失改善 {a['logloss_relative']}，样本 {a['both_scored']}。"
            )
        by_label = {(x["model"], x["label"]): x for x in by_kind if x["weather"] == w}
        for label in ("background", "localization", "duplicate", "unmatched"):
            a = by_label["H3-2", label]
            b = by_label["H3-3", label]
            if a["n"] and b["n"]:
                lines.append(
                    f"- {w} {label} 共 {a['n']} 个，加入跨车几何后预测真框概率的均值 "
                    f"{a['mean_probability']:.4f} → {b['mean_probability']:.4f}。"
                )
    lines += ["", "漏检目标中心支持使用独立的真值查询，只用于离线潜在覆盖诊断。"]
    text(root / "H3_FINAL_REPORT.md", "\n".join(lines) + "\n")
    return comparisons
