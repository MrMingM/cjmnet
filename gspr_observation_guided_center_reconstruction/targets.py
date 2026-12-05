"""Offline labels from actual voxel slots. Training labels use 1=retained, 0=added."""
import numpy as np


def traceable_slots(features, physical_points, fallback=False):
    """Input-only physical identity. Ambiguous identical XYZI arrivals cannot supply anchors."""
    mask = np.arange(features["voxel_features"].shape[1])[None, :] < features["voxel_num_points"][:, None]
    if fallback or not mask.any():
        return np.zeros_like(mask)

    def keys(rows):
        array = np.array(rows, dtype="<f4", order="C", copy=True)
        array[array == 0] = 0
        return array.view("V16").reshape(-1)

    samples = keys(features["voxel_features"][mask])
    unique, counts = np.unique(keys(physical_points), return_counts=True)
    pos = np.searchsorted(unique, samples)
    if (pos >= len(unique)).any() or not np.array_equal(samples, unique[pos]):
        raise ValueError("Valid voxel slot cannot be traced to a physical post-FOV return")
    mask[mask] = counts[pos] == 1
    return mask


def point_membership(points, boxes):
    """Native hwl boxes in an ego frame; test height as well as the rotated footprint."""
    for cx, cy, cz, h, w, length, yaw in np.asarray(boxes).reshape(-1, 7):
        dx, dy = points[:, 0] - cx, points[:, 1] - cy
        c, s = np.cos(yaw), np.sin(yaw)
        yield np.flatnonzero(
            (abs(c * dx + s * dy) <= length / 2 + 1e-5)
            & (abs(-s * dx + c * dy) <= w / 2 + 1e-5)
            & (abs(points[:, 2] - cz) <= h / 2 + 1e-5)
        )


def anchor_targets(features, labels, boxes, excluded, cfg, fallback=False):
    coords = features["voxel_coords"]
    count = np.asarray(features["voxel_num_points"])
    valid = np.arange(labels.shape[1])[None, :] < count[:, None]
    pts, tags = features["voxel_features"][valid], labels[valid]
    fine_y, fine_x = np.repeat(coords[:, -2:], count, axis=0).T
    grid = (fine_y // cfg["stride"]) * cfg["width"] + fine_x // cfg["stride"]
    cell, inverse = np.unique(grid, return_inverse=True)
    owner = np.full(len(pts), -1, dtype=int)
    forbidden = (tags < 0) | fallback
    for indices in point_membership(pts, excluded):
        forbidden[indices] = True
    for i, indices in enumerate(point_membership(pts, boxes)):
        conflict = owner[indices] != -1
        forbidden[indices[conflict]] = True
        owner[indices] = i
    is_target = (owner >= 0) & (tags == 1) & ~forbidden
    minimum, maximum = np.full(len(cell), len(boxes)), np.full(len(cell), -1)
    np.minimum.at(minimum, inverse[is_target], owner[is_target])
    np.maximum.at(maximum, inverse[is_target], owner[is_target])
    bad = np.zeros(len(cell), bool)
    np.logical_or.at(bad, inverse, forbidden)
    assigned = maximum.copy()  # -1 verified negative, -2 ignore
    assigned[bad | ((maximum >= 0) & (minimum != maximum))] = -2
    natural = np.zeros(len(cell), bool)
    np.logical_or.at(natural, inverse, tags == 1)
    return dict(
        cell=cell,
        owner=assigned,
        added_only=~natural & ~bad,
        sites=[np.unique(grid[is_target & (owner == i)]) for i in range(len(boxes))],
        points=np.bincount(owner[is_target], minlength=len(boxes)),
        unknown_slots=int(forbidden.sum()),
        fallback=bool(fallback),
    )


def desired_offsets(cell, target, boxes, cfg):
    y, x = np.divmod(cell, cfg["width"])
    xy = (np.column_stack((x, y)) + 0.5) * np.asarray(cfg["step_xy"]) + cfg["origin_xy"]
    return (boxes[target, :2] - xy).astype(np.float32)


def reference_sites(clean, available, target):
    c = clean["sites"][target]
    w = np.unique(np.concatenate([v["sites"][target] for v in available]))
    missing = np.setdiff1d(c, w, assume_unique=True)
    weight = (np.intersect1d(c, w, assume_unique=True).size / max(1, len(c))) ** 0.5
    return missing, weight
