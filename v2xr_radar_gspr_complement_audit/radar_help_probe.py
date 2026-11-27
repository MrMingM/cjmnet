"""Scene-held-out prediction of frozen F0 Radar effects from committed D2 data."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


WEATHERS = ("fog", "snow")
CLASSES = ("both_fail", "harm", "help", "both_success")
VIEWS = ("A", "B", "C", "D")
PAIRS = (("A", "B"), ("A", "C"), ("C", "D"), ("B", "D"))
SEED = 20261114
METRICS = ("help_AP", "help_AUC", "harm_AP", "harm_AUC", "switch_help_AUC",
           "R1_fail_help_AP", "R1_success_harm_AP", "logloss")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def assert_equal(value, expected, detail):
    if value != expected:
        raise ValueError(f"{detail}: {value!r} != {expected!r}")


def load_data(source):
    marker = read(source / "COMPLETE.json")
    assert_equal(marker["status"], "complete", "D2 completion")
    names = ("TARGET_ROWS.jsonl.gz", "TARGET_LEVEL_RESULTS.json", "GSPR_THRESHOLD.json")
    artifacts = {name: digest(source / name) for name in names}
    for name, value in artifacts.items():
        assert_equal(value, marker["artifacts"][name], name)
    contract = digest(source / "CONTRACT.json")
    assert_equal(contract, marker["contract"], "D2 contract")
    threshold = read(source / "GSPR_THRESHOLD.json")["threshold"]
    results = read(source / "TARGET_LEVEL_RESULTS.json")["weather"]
    rows = defaultdict(list)
    with gzip.open(source / names[0], "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["weather"] in WEATHERS:
                rows[row["weather"], row["index"]].append(row)
    keys, features, labels = [], [], []
    cache_hashes = sha256()
    for weather in WEATHERS:
        obs = read(source / f"OBS_validate_{weather}.json")
        d2 = read(source / f"D2_{weather}.json")
        for manifest in (obs, d2):
            assert_equal(manifest["contract"], contract, weather)
        indices = obs["indices"]
        assert_equal(indices, d2["indices"], f"{weather} frame inventory")
        assert_equal(indices, list(range(829)), f"{weather} frame count")
        assert_equal(set(i for w, i in rows if w == weather) - set(indices), set(),
                     f"{weather} extra D2 frames")
        start = len(keys)
        for index in indices:
            path = source / "validate" / weather / f"{index:04d}.npz"
            content = digest(path)
            assert_equal(read(path.with_suffix(".done.json")),
                         {"contract": contract, "sha256": content}, str(path))
            cache_hashes.update(f"{weather}/{index}/{content}\n".encode())
            with np.load(path, allow_pickle=False) as cache:
                meta = json.loads(cache["meta"].item())
                fixed = meta["fixed"]
                matrix = cache["regions"][:len(fixed)].astype(np.float64)
            assert_equal((meta["weather"], meta["index"]), (weather, index), str(path))
            assert_equal(matrix.shape, (len(fixed), 18), str(path))
            mapped = {str(r["object_id"]): r for r in rows[weather, index]}
            ids = [str(g["object_id"]) for g in fixed]
            assert_equal(len(ids), len(set(ids)), f"duplicate cache targets {path}")
            assert_equal(len(mapped), len(rows[weather, index]), f"duplicate D2 targets {path}")
            assert_equal(set(mapped), set(ids), f"fixed target identities {path}")
            for oid, x in zip(ids, matrix):
                row = mapped[oid]
                assert_equal(row["key"], meta["key"], f"{path}/{oid}")
                ev = row["evidence"]
                known = None if not np.isfinite(x[3]) else float(x[3])
                assert_equal((int(x[0]), int(x[9]), x[16], known),
                             (ev["lidar"], ev["radar"], ev["distance"], ev["reliability"]),
                             f"cached evidence {path}/{oid}")
                if not np.isfinite(np.delete(x, slice(3, 8))).all():
                    raise ValueError(f"Unexpected non-finite counts or geometry {path}/{oid}")
                if ((x[2] == 0 and not np.isnan(x[3:8]).all())
                        or (x[2] > 0 and not np.isfinite(x[3:8]).all())):
                    raise ValueError(f"GSPR observation inconsistency {path}/{oid}")
                match = row["matched"]["0.7"]
                outcome = 2 * int(match["R0"] is not None) + int(match["R1"] is not None)
                keys.append((weather, *meta["key"], oid, ev["radar_pair_same"]))
                features.append(x)
                labels.append(outcome)
        y = np.asarray(labels[start:])
        assert_equal(len(y), 6235, f"{weather} fixed count")
        for mode, group in (("R0", (2, 3)), ("R1", (1, 3))):
            assert_equal(int(np.isin(y, group).sum()),
                         results[weather]["modalities"][mode]["F"]["0.7"]["tp"],
                         f"{weather} {mode} exact TP")
    assert_equal({k[1:4] for k in keys if k[0] == "fog"},
                 {k[1:4] for k in keys if k[0] == "snow"}, "cross-weather target IDs")
    return keys, np.asarray(features), np.asarray(labels), threshold, {
        "source": str(source), "source_contract": contract, "source_files": artifacts,
        "observation_cache_manifest": cache_hashes.hexdigest(),
        "f0_sha256": read(source / "CONTRACT.json")["weight"],
        "script_sha256": digest(Path(__file__)), "sklearn": sklearn_version,
        "numpy": np.__version__,
    }


def matrices(x, fit, test):
    # Common nonlinear control terms are built once, then shared by all views.
    base = np.log1p(x[:, [0, 1, 16]])
    scale = StandardScaler().fit(base[fit])
    polynomial = PolynomialFeatures(degree=2, include_bias=False)
    base = polynomial.fit_transform(scale.transform(base))
    scaler = StandardScaler().fit(base[fit])
    base = scaler.transform(base)
    observed = np.isfinite(x[:, 3])
    if not (observed & fit).any():
        raise ValueError("No GSPR statistics in training scenes")
    reliability = x[:, 3:8]
    gscale = StandardScaler().fit(reliability[observed & fit])
    gspr = np.zeros((len(x), 6))
    gspr[observed, :5] = gscale.transform(reliability[observed])
    gspr[:, 5] = observed
    radar = np.log1p(x[:, 9:16])
    radar = StandardScaler().fit(radar[fit]).transform(radar)
    for view in VIEWS:
        blocks = [base]
        if view in ("B", "D"):
            blocks.append(gspr)
        if view in ("C", "D"):
            blocks.append(radar)
        design = np.column_stack(blocks)
        yield view, design[fit], design[test]


def predict(x, y, weather, scenes):
    probabilities, folds = {}, {}
    for target in WEATHERS:
        for origin in WEATHERS:
            name = f"{origin}_to_{target}"
            target_mask = weather == target
            pred = {v: np.full((len(x), 4), np.nan) for v in VIEWS}
            folds[name] = {}
            for scene in sorted(set(scenes[target_mask])):
                fit = (weather == origin) & (scenes != scene)
                test = target_mask & (scenes == scene)
                assert_equal(set(scenes[fit]) & set(scenes[test]), set(), f"{name}/{scene}")
                assert_equal(set(np.unique(y[fit])), set(range(4)), f"{name}/{scene} classes")
                folds[name][scene] = {"n_train": int(fit.sum()), "n_test": int(test.sum()),
                                      "train_scenes": sorted(set(scenes[fit]))}
                for view, train, held_out in matrices(x, fit, test):
                    clf = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, tol=1e-7)
                    clf.fit(train, y[fit])
                    if clf.n_iter_[0] >= clf.max_iter:
                        raise RuntimeError(f"Logistic fit did not converge {name}/{scene}/{view}")
                    assert_equal(clf.classes_.tolist(), list(range(4)), name)
                    pred[view][test] = clf.predict_proba(held_out)
            for v in VIEWS:
                if not np.isfinite(pred[v][target_mask]).all():
                    raise ValueError(f"Missing holdout prediction {name}/{v}")
            probabilities[name] = pred
    return probabilities, folds


def binary(y, score, metric):
    if len(y) == 0 or not y.any() or y.all():
        return None
    return float(metric(y, score))


def metrics(y, p):
    pp = p[np.arange(len(y)), y]
    flip = np.isin(y, (1, 2))
    off_fail = np.isin(y, (0, 2))
    off_success = np.isin(y, (1, 3))
    return {
        "help_AP": binary(y == 2, p[:, 2], average_precision_score),
        "help_AUC": binary(y == 2, p[:, 2], roc_auc_score),
        "harm_AP": binary(y == 1, p[:, 1], average_precision_score),
        "harm_AUC": binary(y == 1, p[:, 1], roc_auc_score),
        "switch_help_AUC": binary(y[flip] == 2,
                                  p[flip, 2] / (p[flip, 1] + p[flip, 2]), roc_auc_score),
        "R1_fail_help_AP": binary(y[off_fail] == 2,
                                   p[off_fail, 2] / (p[off_fail, 0] + p[off_fail, 2]),
                                   average_precision_score),
        "R1_success_harm_AP": binary(y[off_success] == 1,
                                      p[off_success, 1] / (p[off_success, 1] + p[off_success, 3]),
                                      average_precision_score),
        "logloss": float(-np.log(np.clip(pp, 1e-15, 1.)).mean()) if len(pp) else None,
    }


def counts(y):
    return dict(zip(CLASSES, np.bincount(y, minlength=4).tolist()))


def comparisons(pooled, by_scene):
    out = {}
    rng = np.random.default_rng(SEED)
    for old, new in PAIRS:
        table = {}
        for key in METRICS:
            a, b = pooled[old][key], pooled[new][key]
            ds = np.asarray([v[new][key] - v[old][key] for v in by_scene.values()
                             if v[new][key] is not None and v[old][key] is not None])
            interval = None
            if len(ds) >= 4:
                sims = rng.choice(ds, size=(4000, len(ds)), replace=True).mean(axis=1)
                interval = np.quantile(sims, (.025, .975)).tolist()
            table[key] = {"pooled_delta": b - a if a is not None and b is not None else None,
                          "scene_mean_delta": float(ds.mean()) if len(ds) else None,
                          "scene_bootstrap95": interval, "eligible_scenes": len(ds),
                          "scenes_positive_delta": int((ds > 0).sum())}
        out[f"{new}-{old}"] = table
    return out


def evaluate(x, y, weather, scenes, pairs, threshold, predictions):
    observed = np.isfinite(x[:, 3])
    low = (x[:, 0] > 0) & observed & (x[:, 3] < threshold)
    masks = {
        "all": np.ones(len(y), dtype=bool),
        "no_lidar": x[:, 0] == 0, "low_reliability": low,
        "high_reliability": (x[:, 0] > 0) & observed & ~low,
        "lidar_gspr_unknown": (x[:, 0] > 0) & ~observed,
        "gspr_observed": observed & (x[:, 0] > 0),
        "lidar_1_5": (x[:, 0] >= 1) & (x[:, 0] <= 5),
        "lidar_6_20": (x[:, 0] >= 6) & (x[:, 0] <= 20), "lidar_21_plus": x[:, 0] >= 21,
        "radar_observed": x[:, 9] > 0, "radar_empty": x[:, 9] == 0,
        "low_reliability_radar_observed": low & (x[:, 9] > 0),
        "radar_pair_same": pairs,
        "0-30m": x[:, 16] < 30, "30-60m": (x[:, 16] >= 30) & (x[:, 16] < 60),
        "60m_plus": x[:, 16] >= 60,
    }
    report = {}
    for name, pred in predictions.items():
        target = name.split("_to_")[1]
        report[name] = {}
        for group, group_mask in masks.items():
            mask = (weather == target) & group_mask
            pooled = {v: metrics(y[mask], pred[v][mask]) for v in VIEWS}
            local = {}
            for scene in sorted(set(scenes[mask])):
                sub = mask & (scenes == scene)
                local[str(scene)] = {"counts": counts(y[sub]),
                                     "metrics": {v: metrics(y[sub], pred[v][sub]) for v in VIEWS}}
            contrast = comparisons(pooled, {s: v["metrics"] for s, v in local.items()})
            report[name][group] = {"counts": counts(y[mask]), "metrics": pooled,
                                   "contrasts": contrast, "scenes": local}
    return report


def fmt(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def render(result):
    data = result["experiments"]
    lines = [
        "# D2 · 雷达何时帮到实际检测",
        "",
        "同一份冻结 F0 权重的离线诊断，使用固定晴天真值和 0.7 框重叠门槛。开雷达匹配、关雷达漏检记为帮助，反向记为伤害，其余分为两边都成功和两边都失败。拟合只用了统计判别器。",
        "",
        "雾天与雪天各 829 帧、6,235 个目标，来自同样的 6 个场景。每折用 5 个场景拟合，留出完整的第 6 个场景测试。跨天气验证也排除了同一场景的另一种天气。这里的拟合和测试来自既有验证集的不同场景，结论限于本轮离线验证。",
        "",
        "A 用激光雷达点数、覆盖和距离，所有模型共享同样的二阶控制项。B 加入 GSPR 可靠性均值与分位数、不确定性均值和可用性标记。C 加入雷达点数、密度、分散、偏移、近邻背景、重叠及独有覆盖。D 加入两组统计。未观测的 GSPR 由可用性标记区分。各折标准化只使用拟合场景。",
        "",
        "AP 表示对该结果类别的平均精度，等比例随机排序的参照是该类的比例。AUC 衡量正例排在负例前的能力。四类损失越小越好。伤害与帮助之间的 AUC 只在开关结果不同的目标上计算。",
        "",
        "| 拟合 → 测试 | 两边失败 | 伤害 | 帮助 | 两边成功 |",
        "|---|---:|---:|---:|---:|",
    ]
    for w in WEATHERS:
        c = data[f"{w}_to_{w}"]["all"]["counts"]
        lines.append(f"| {w} | " + " | ".join(str(c[k]) for k in CLASSES) + " |")
    lines.extend(("", "## 整体留出结果", "",
                  "| 拟合 → 测试 | 输入 | 帮助 AP / AUC | 伤害 AP / AUC | 帮助与伤害的 AUC | 四类损失 |",
                  "|---|---|---|---|---:|---:|"))
    for name, groups in data.items():
        for view, v in groups["all"]["metrics"].items():
            lines.append(f"| {name} | {view} | {fmt(v['help_AP'])} / {fmt(v['help_AUC'])} | "
                         f"{fmt(v['harm_AP'])} / {fmt(v['harm_AUC'])} | "
                         f"{fmt(v['switch_help_AUC'])} | {fmt(v['logloss'])} |")
    lines.extend(("", "## 加入 GSPR 后的帮助预测变化", "",
                  "点估计汇总全部留出目标。区间重采样有可计算指标的整场景，围绕各场景等权平均的差值。只有 6 个场景，区间用于描述已测场景间的波动。",
                  "",
                  "| 拟合 → 测试 | 子组 | 帮助 / 伤害 / 总数 | 对照 | 合并帮助 AP 变化 | 场景平均变化及 95% 区间 | 场景数 |",
                  "|---|---|---|---|---:|---|---:|"))
    for name, groups in data.items():
        strata = ("all", "no_lidar", "low_reliability", "high_reliability",
                  "low_reliability_radar_observed", "radar_pair_same")
        if name.split("_to_")[0] != name.split("_to_")[1]:
            strata = ("all", "low_reliability")
        for group in strata:
            g = groups[group]
            c = g["counts"]
            for pair in ("B-A", "D-C"):
                diff = g["contrasts"][pair]["help_AP"]
                ci = diff["scene_bootstrap95"]
                interval = "—" if ci is None else "[" + ", ".join(fmt(v, True) for v in ci) + "]"
                lines.append(f"| {name} | {group} | {c['help']} / {c['harm']} / {sum(c.values())} | {pair} | "
                             f"{fmt(diff['pooled_delta'], True)} | {fmt(diff['scene_mean_delta'], True)} "
                             f"{interval} | {diff['eligible_scenes']} |")
    lines.extend(("", "机器可读结果保留了四类计数、每个场景、距离与点数分组、条件帮助和伤害指标，以及逐目标留出概率。分组低可靠阈值沿用历史训练场景确定的 "
                  f"{result['gspr_threshold']:.6f}。无点分组中的 B−A 和 D−C 可受到其他样本上联合拟合的影响，无法解释为无点处有 GSPR 读数。",
                  "",
                  "框内证据来自固定真值框。该分析衡量已知目标的开关结果能否被区分。部署时的候选框位置、误检控制和实际检测 AP 需要独立验证。",
                  ""))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("Output must be independent from the frozen D2 directory")
    if (args.out / "COMPLETE.json").exists():
        raise FileExistsError(f"Completed run already exists in {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    keys, x, y, threshold, provenance = load_data(args.source)
    weather = np.array([k[0] for k in keys])
    scenes = np.array([k[1] for k in keys])
    pairs = np.array([k[4] for k in keys], dtype=bool)
    assert_equal(len(set(scenes)), 6, "formal scene count")
    print(f"VERIFIED_D2 n={len(y)} scenes={len(set(scenes))}", flush=True)
    predictions, folds = predict(x, y, weather, scenes)
    print("COMPLETE_SCENE_HOLDOUT", flush=True)
    result = {"status": "complete", "fixed_iou": .7, "classes": CLASSES,
              "gspr_threshold": threshold, "provenance": provenance, "folds": folds,
              "experiments": evaluate(x, y, weather, scenes, pairs, threshold, predictions)}
    names = ("RESULTS.json", "RESULTS.md", "HELD_OUT_PREDICTIONS.csv.gz")
    (args.out / names[0]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / names[1]).write_text(render(result), encoding="utf-8")
    with gzip.open(args.out / names[2], "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fit_weather", "weather", "scene", "timestamp", "object_id",
                         "radar_pair_same", "outcome"] + [f"{v}_{k}" for v in VIEWS for k in CLASSES])
        for name, pred in predictions.items():
            origin, target = name.split("_to_")
            for i in np.flatnonzero(weather == target):
                writer.writerow([origin, *keys[i], CLASSES[y[i]],
                                 *(p for v in VIEWS for p in pred[v][i])])
    (args.out / "COMPLETE.json").write_text(
        json.dumps({name: digest(args.out / name) for name in names}, indent=2) + "\n", encoding="utf-8")
    print("COMPLETE_D2_RADAR_HELP", flush=True)


if __name__ == "__main__":
    main()
