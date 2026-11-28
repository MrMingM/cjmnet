"""Paired scene/block intervals and tie-aware diagnostic ranking scores."""
from collections import defaultdict
import math

import numpy as np

from hgr_diagnostics.common import CFG


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def paired_interval(rows, numerator, denominator, cluster="block"):
    groups = defaultdict(lambda: [0., 0.])
    for row in rows:
        value = groups[row[cluster]]
        value[0] += row[numerator]
        value[1] += row[denominator]
    groups = np.asarray(list(groups.values()), dtype=float).reshape(-1, 2)
    point = ratio(*groups.sum(0))
    result = dict(estimate=point, low=None, high=None, clusters=len(groups), rows=len(rows))
    if point is None or len(groups) < 2:
        return result
    rng = np.random.default_rng(CFG["seed"])
    samples = groups[rng.integers(len(groups), size=(CFG["bootstrap_repeats"], len(groups)))].sum(1)
    samples = samples[samples[:, 1] > 0]
    if len(samples) >= CFG["bootstrap_repeats"] * .9:
        result.update(zip(("low", "high"), np.quantile(samples[:, 0]/samples[:, 1], [.025, .975]).tolist()))
    return result


def score_hist(labels, scores, bins=4096):
    indices = np.clip((scores * bins).astype(int), 0, bins-1)
    return np.vstack([np.bincount(indices[labels == i], minlength=bins) for i in (0, 1)])


def curve(scores):
    """Rank metrics with all equal scores grouped. PR AUC uses average precision."""
    negative, positive = np.asarray(scores, dtype=float)
    n, p = negative.sum(), positive.sum()
    if n <= 0 or p <= 0:
        return dict(roc_auc=None, pr_auc=None)
    auc = np.dot(positive, np.cumsum(negative)-negative/2)/(n*p)
    cumulative_tp = np.cumsum(positive[::-1])
    total = cumulative_tp + np.cumsum(negative[::-1])
    ap = np.dot(positive[::-1]/p, cumulative_tp/np.maximum(total, 1))
    return dict(roc_auc=float(auc), pr_auc=float(ap))


def rank_metrics(labels, scores):
    values, inverse = np.unique(scores, return_inverse=True)
    return curve(np.vstack([np.bincount(inverse[labels == i], minlength=len(values)) for i in (0, 1)]))


def cosine_gap(x, y):
    norm = np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1)
    dot = (x*y).sum(-1)
    out = 1 - np.divide(dot, norm, out=np.zeros_like(norm), where=norm > 1e-12).clip(-1, 1)
    return np.where((np.linalg.norm(x, axis=-1) <= 1e-12) & (np.linalg.norm(y, axis=-1) <= 1e-12), 0, out)


def geometry_gap(name, a, b):
    if name == "g4":
        return cosine_gap(a, b)
    return np.abs(a-b).sum(-1)/4


def describe(value):
    if value["estimate"] is None:
        return "证据不足"
    estimate = f'{value["estimate"]:.4f}'
    if value["low"] is None:
        return estimate + f'（{value["clusters"]} 个统计单元）'
    return estimate + f' [{value["low"]:.4f}, {value["high"]:.4f}]'


def block_id(frame, scene_offsets):
    scene = frame["key"][0]
    start = scene_offsets.setdefault(scene, frame["index"])
    return f'{scene}/{(frame["index"] - start) // CFG["block_frames"]:03d}'


def correlate(rows):
    total = np.sum(rows, axis=0, dtype=float)
    n, sx, sy, sxx, syy, sxy = total
    if n < 3:
        return None
    product = (n*sxx-sx*sx)*(n*syy-sy*sy)
    return float(np.clip((n*sxy-sx*sy)/math.sqrt(product), -1, 1)) if product > 0 else None
