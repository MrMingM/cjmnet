"""Decode official positive anchors and associate each grid cell with a unique GT."""
import numpy as np

from gspr_observation_guided_center_reconstruction.targets import point_membership


def associate(labels, anchors, boxes):
    pos = np.asarray(labels["pos_equal_one"]) > 0
    neg = np.asarray(labels["neg_equal_one"]) > 0
    y, x, a = np.nonzero(pos)
    base = anchors[y, x, a]
    delta = np.asarray(labels["targets"]).reshape(anchors.shape)[y, x, a]
    decoded = base.copy()
    decoded[:, :2] += delta[:, :2] * np.hypot(base[:, 4], base[:, 5])[:, None]
    decoded[:, 2] += delta[:, 2] * base[:, 3]
    decoded[:, 3:6] *= np.exp(delta[:, 3:6])
    decoded[:, 6] += delta[:, 6]
    # Match all dimensions and the full yaw convention of the official training target.
    diff = decoded[:, None, :] - boxes[None]
    diff[:, :, 6] = (diff[:, :, 6] + np.pi) % (2 * np.pi) - np.pi
    match = np.abs(diff).max(axis=-1) <= 2e-4
    unique = match.sum(1) == 1
    indices = np.full(len(decoded), -1, dtype=np.int64)
    indices[unique] = np.nonzero(match[unique])[1]
    by_anchor = np.full(pos.shape, -2, dtype=np.int64)
    by_anchor[y, x, a] = indices
    owner = by_anchor.max(-1)
    identity_uncertain = (by_anchor == -1).any(-1)
    collision = (by_anchor >= 0).all(-1) & (by_anchor[..., 0] != by_anchor[..., 1])
    boundary = (pos & neg).any(-1) | (~(pos | neg)).any(-1)
    # A resolved positive can have an unlabelled sibling anchor in the official IoU gap.
    invalid = identity_uncertain | collision | (pos & neg).any(-1)
    owner[invalid] = -2
    bg = neg.all(-1) & ~pos.any(-1)
    gy, gx = np.nonzero(owner >= 0)
    target = owner[gy, gx]
    reference = anchors[gy, gx, 0]
    actual = boxes[target]
    values = np.column_stack((actual[:, :2] - reference[:, :2],
                              np.log(actual[:, 5] / reference[:, 5]),
                              np.log(actual[:, 4] / reference[:, 4]), actual[:, 6] % np.pi))
    audit = dict(positive_anchors=int(pos.sum()), positive_cells=len(gy), ignored_identity=int(identity_uncertain.sum()),
                 multi_target_cells=int(collision.sum()), ignored_boundary=int((boundary & (owner < 0)).sum()),
                 same_target_two_anchors=int(((by_anchor >= 0).all(-1) & ~collision & ~invalid).sum()),
                 background_cells=int(bg.sum()))
    return gy, gx, target, values.astype(np.float32), bg, audit


def physical(row, modality):
    data = row[modality]
    valid = np.arange(data["voxel_features"].shape[1])[None] < data["voxel_num_points"][:, None]
    if modality == "lidar":
        valid &= row["labels"] == 1
    points = data["voxel_features"][valid, :3]
    cells = data["voxel_coords"][np.nonzero(valid)[0], -2:] // 2
    order = np.argsort(points[:, 0], kind="stable")
    return points[order], cells[order]


def target_returns(row, boxes, modality):
    points, cells = physical(row, modality)
    for box in boxes:
        radius = np.hypot(box[4], box[5]) / 2 + 1e-4
        l, r = np.searchsorted(points[:, 0], [box[0] - radius, box[0] + radius])
        found = next(point_membership(points[l:r], box[None]))
        yield cells[l:r][found]


def target_footprint(boxes, anchors):
    """Rasterize actual rotated GT footprints on the native anchor centres for offline auditing."""
    xa, ya = anchors[0, :, 0, 0], anchors[:, 0, 0, 1]
    mask = np.zeros(anchors.shape[:2], dtype=bool)
    for cx, cy, _, _, w, length, yaw in boxes:
        radius = np.hypot(w, length) / 2
        lx, rx = np.searchsorted(xa, [cx-radius, cx+radius], side="left")
        ly, ry = np.searchsorted(ya, [cy-radius, cy+radius], side="left")
        dx, dy = xa[None,lx:rx] - cx, ya[ly:ry,None] - cy
        c, s = np.cos(yaw), np.sin(yaw)
        mask[ly:ry,lx:rx] |= (abs(c*dx + s*dy) <= length/2) & (abs(-s*dx + c*dy) <= w/2)
    return mask


def make(labels, anchors, boxes, ids, rows, frame):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    ids = list(map(str, ids))
    if len(ids) != len(boxes) or len(set(ids)) != len(ids) or not np.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
        raise ValueError(f"Native target roster cannot be resolved: {frame}")
    y, x, owner, values, bg, audit = associate(labels, anchors, boxes)
    coords = np.stack((y, x), -1)
    indices = [np.flatnonzero(owner == k) for k in range(len(boxes))]
    # Each marginal training position needs an in-box return within that exact anchor neighborhood.
    local = np.zeros((len(rows), 2, 2, len(y)), dtype=np.int32)
    whole = np.zeros((len(rows), 2, len(boxes)), dtype=np.int32)
    for c, row in enumerate(rows):
        for m, modality in enumerate(("lidar", "radar")):
            for k, returns in enumerate(target_returns(row, boxes, modality)):
                whole[c, m, k] = len(returns)
                ix = indices[k]
                if len(ix) and len(returns):
                    d = np.abs(returns[None] - coords[ix, None]).max(-1)
                    local[c, m, 0, ix] = (d <= 1).sum(1)
                    local[c, m, 1, ix] = (d <= 2).sum(1)
    have = local[:, :, 0].sum(1) > 0
    audit.update(observed_3x3=int(have.sum()), observed_5x5=int((local[:, :, 1].sum(1) > 0).sum()),
                 unsupported_positive_vehicle_cells=int((~have).sum()))
    return dict(y=y, x=x, owner=owner, values=values, background=bg, support=have, local=local, counts=whole,
                footprint=target_footprint(boxes, anchors),
                audit=audit, ids=ids, frame=list(frame), boxes=boxes)


def for_training(item, rows, frame):
    ego = item["ego"]
    boxes = ego["object_bbx_center"][ego["object_bbx_mask"] > 0]
    return make(ego["label_dict"], ego["anchor_box"], boxes, ego["object_ids"], rows, frame)
