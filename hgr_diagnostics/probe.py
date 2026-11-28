"""Scene-held-out linear probes. Fits never use any rows from the held-out scene."""
import numpy as np

from hgr_diagnostics.statistics import paired_interval, rank_metrics


def fit_predict(x, y, test):
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-6] = 1
    x = (x - mean) / scale
    test = (test - mean) / scale
    center = y.mean(0)
    xx = x.T @ x
    xx.flat[::len(xx)+1] += max(.01*len(x), 1)
    return center + test @ np.linalg.solve(xx, x.T @ (y - center))


def run_probes(metadata, features, methods):
    weather = np.asarray([r["weather"] for r in metadata])
    scene = np.asarray([r["scene"] for r in metadata])
    kind = np.asarray([r["kind"] for r in metadata])
    outcomes = np.asarray([[r["error"], r["best_iou"]] for r in metadata])
    hit = outcomes[:, 0] == 0
    output, rows = [], []
    protocols = (("clean", "clean"), ("fog", "fog"), ("snow", "snow"), ("fog", "snow"), ("snow", "fog"))
    for train_weather, test_weather in protocols:
        for task in ("target", "prediction"):
            for held_out in np.unique(scene):
                train = (scene != held_out) & (weather == train_weather) & (kind == task)
                test = (scene == held_out) & (weather == test_weather) & (kind == task)
                if np.any(scene[train] == held_out):
                    raise ValueError("Scene leakage")
                if not train.any() or not test.any() or np.unique(outcomes[train, 0]).size < 2:
                    for method in methods:
                        rows.append(dict(train_weather=train_weather, test_weather=test_weather,
                            held_out_scene=held_out, task=task, method=method, train=int(train.sum()), test=int(test.sum()),
                            positives=int(outcomes[test, 0].sum()), roc_auc=None, pr_auc=None, iou_mae=None,
                            matched_iou_mae=None, status="insufficient_fold"))
                    continue
                for method, columns in methods.items():
                    x = features[:, :columns] if isinstance(columns, int) else features[:, columns]
                    scores = fit_predict(x[train], outcomes[train], x[test])
                    active_y = outcomes[test, 0].astype(int)
                    error = np.abs(outcomes[test, 1]-scores[:, 1].clip(0., 1.))
                    matched = hit[test]
                    rows.append(dict(train_weather=train_weather, test_weather=test_weather,
                        held_out_scene=held_out, task=task, method=method, train=int(train.sum()), test=int(test.sum()),
                        positives=int(active_y.sum()), **rank_metrics(active_y, scores[:, 0]),
                        iou_mae=float(error.mean()) if task == "target" else None,
                        matched_iou_mae=float(error[matched].mean()) if task == "target" and matched.any() else None,
                        status="complete"))
                    output.extend(dict(method=method, train_weather=train_weather, test_weather=test_weather,
                        held_out_scene=held_out, task=task, row_index=int(i), error_score=float(p), iou_score=float(q))
                        for i, (p, q) in zip(np.flatnonzero(test), scores))
    comparison = []
    baseline = {(r["train_weather"], r["test_weather"], r["task"], r["held_out_scene"]): r
                for r in rows if r["method"] == "C2"}
    for source, target in protocols:
        for task in ("target", "prediction"):
            for method in [m for m in methods if m.startswith("C3")]:
                diffs = {key: [] for key in ("pr_auc", "roc_auc", "iou_mae", "matched_iou_mae")}
                for r in rows:
                    if (r["train_weather"], r["test_weather"], r["task"], r["method"]) != (source, target, task, method):
                        continue
                    base = baseline[source, target, task, r["held_out_scene"]]
                    if base["test"] != r["test"] or base["train"] != r["train"]:
                        raise ValueError("Nonpaired probe comparison")
                    for key, pairs in diffs.items():
                        if r[key] is not None and base[key] is not None:
                            pairs.append(dict(scene=r["held_out_scene"], delta=r[key]-base[key], one=1))
                comparison.append(dict(train_weather=source, test_weather=target, task=task, method=method,
                    **{key: paired_interval(values, "delta", "one", "scene") for key, values in diffs.items()}))
    return rows, output, comparison
