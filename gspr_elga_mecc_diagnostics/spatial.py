"""Native coarse cells, clipped square windows and objectively labelled missing queries."""
from collections import Counter

import numpy as np

from .common import distance_bin, hits, point_bin


def cell_centers(cells, cfg):
    y, x = np.divmod(np.asarray(cells, dtype=int), cfg["width"])
    return (np.stack((x, y), axis=-1) + 0.5) * cfg["step_xy"] + cfg["origin_xy"]


def world_cell(xy, cfg):
    xy = np.floor((np.asarray(xy) - cfg["origin_xy"]) / cfg["step_xy"]).astype(int)
    x, y = np.moveaxis(xy, -1, 0)
    return np.where((x >= 0) & (x < cfg["width"]) & (y >= 0) & (y < cfg["height"]), y * cfg["width"] + x, -1)


def offsets(radius):
    return sorted(
        ((dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)),
        key=lambda p: (p[0] ** 2 + p[1] ** 2, p[1], p[0]),
    )


def neighbor(cells, dx, dy, cfg):
    y, x = cells // cfg["width"], cells % cfg["width"]
    x, y = x + dx, y + dy
    valid = (x >= 0) & (x < cfg["width"]) & (y >= 0) & (y < cfg["height"])
    result = y * cfg["width"] + x
    return result.masked_fill(~valid, -1) if hasattr(result, "masked_fill") else np.where(valid, result, -1)


def classify(owner, count, retained, noise, target, background):
    if owner == -2:
        return "unclear"
    if owner >= 0:
        return "same" if owner == target else "other"
    if background:
        return "background"
    if count and noise and not retained:
        return "noise"
    return "empty" if not count else "unclear"


def queries(boxes, ids, clean, weather, m0, m1):
    rows = []
    stats = Counter()
    ego = weather[0]
    target_by_cell = {}
    p0, p1 = hits(m0), hits(m1)
    for t, (oid, b) in enumerate(zip(ids, boxes, strict=True)):
        c, w = clean[0]["sites"][t], ego["sites"][t]
        missing = np.setdiff1d(c, w, assume_unique=True)
        stats["all_targets"] += 1
        if not len(c):
            stats["no_clean_ego_reference"] += 1
        peers = [int(p["points"][t]) for p in weather[1:]]
        ego_points = int(ego["points"][t])
        total = ego_points + sum(peers)
        if len(missing):
            stats["targets_with_missing"] += 1
        meta = dict(
            id=oid,
            target=t,
            ego_points=ego_points,
            peer_points=sum(peers),
            points=total,
            point_bin=point_bin(total),
            distance_m=float(np.linalg.norm(b[:2])),
            distance_bin=distance_bin(np.linalg.norm(b[:2])),
            size=b[3:6].tolist(),
            m0_miss=oid not in p0,
            m1_miss=oid not in p1,
            local=bool(len(missing) and ego_points),
            peer_only=not ego_points and bool(sum(peers)),
            all_zero=not total,
            other_near=bool(
                ((np.linalg.norm(boxes[:, :2] - b[:2], axis=1) < 5) & (np.arange(len(boxes)) != t)).any()
            ),
            clean_cells=int(len(c)),
            missing=int(len(missing)),
        )
        rows.append(meta)
        for cell in missing:
            target_by_cell.setdefault(int(cell), []).append(t)
    out = []
    for cell, ts in sorted(target_by_cell.items()):
        for t in ts:
            uncertain = len(ts) > 1 or clean[0]["owner"][cell] != t or ego["owner"][cell] == -2
            category = classify(
                ego["owner"][cell],
                ego["count"][cell],
                ego["retained"][cell],
                ego["added"][cell],
                t,
                ego["background"][cell],
            )
            if uncertain:
                category = "unclear"
            stats["query_" + category] += 1
            out.append(dict(cell=cell, target=t, category=category, usable=not uncertain))
    return rows, out, dict(stats)
