"""Offline, target-indexed observations. Use metric grid centers and rotated boxes."""
import numpy as np

from gspr_observation_guided_center_reconstruction.targets import point_membership


def array(tensor):
    return tensor.detach().cpu().numpy()


def flat_norm(tensor, dim=0):
    return array(tensor.norm(dim=dim)).ravel()


def footprint(box, cfg):
    ox, oy = cfg["origin_xy"]
    dx, dy = cfg["step_xy"]
    h, w = cfg["height"], cfg["width"]
    cx, cy = box[:2]
    radius = np.hypot(box[4], box[5]) / 2 + 1e-5
    x0, y0 = np.floor([(cx - radius - ox) / dx, (cy - radius - oy) / dy]).astype(int)
    x1, y1 = np.ceil([(cx + radius - ox) / dx, (cy + radius - oy) / dy]).astype(int)
    yy, xx = np.meshgrid(
        np.arange(max(0, y0), min(h, y1 + 1)), np.arange(max(0, x0), min(w, x1 + 1)), indexing="ij"
    )
    flat = box.copy()
    flat[2] = 0
    p = np.column_stack((ox + (xx.ravel() + 0.5) * dx, oy + (yy.ravel() + 0.5) * dy, np.zeros(xx.size)))
    return (yy.ravel() * w + xx.ravel())[next(point_membership(p, [flat]))]


def center_neighborhood(box, cfg):
    x, y = np.floor((box[:2] - np.asarray(cfg["origin_xy"])) / cfg["step_xy"]).astype(int)
    return np.asarray(
        [
            j * cfg["width"] + i
            for j in range(y - 1, y + 2)
            for i in range(x - 1, x + 2)
            if 0 <= i < cfg["width"] and 0 <= j < cfg["height"]
        ],
        dtype=int,
    )


def owners(cache, labels, width):
    cav, y, x = map(array, cache["indices"])
    cells = y * width + x
    ids, added = np.full(len(x), -2, dtype=int), np.zeros(len(x), dtype=bool)
    for i, info in enumerate(labels):
        take = cav == i
        pos = np.searchsorted(info["cell"], cells[take])
        if (pos >= len(info["cell"])).any() or not np.array_equal(info["cell"][pos], cells[take]):
            raise ValueError("Voting anchors differ from the historical offline slot mapping")
        ids[take] = info["owner"][pos]
        added[take] = info["added_only"][pos]
    return ids, added, cav, cells


def vote_parts(xy, weight, cfg):
    """Positive bilinear corner contributions, following historical edge clipping."""
    h, w = cfg["height"], cfg["width"]
    ends = array(xy)
    x, y = ends.T
    ix, iy = np.floor(ends).astype(int).T
    fx, fy = x - ix, y - iy
    in_grid = (x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5)
    out = []
    for dx, dy, fraction in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        px, py, m = ix + dx, iy + dy, weight * fraction
        valid = in_grid & (px >= 0) & (px < w) & (py >= 0) & (py < h) & (m > 0)
        out.append((np.flatnonzero(valid), py[valid] * w + px[valid], m[valid]))
    return tuple(np.concatenate([part[i] for part in out]) for i in range(3))


def separate_targets(parts, ids):
    anchor, destination, weight = parts
    target = ids[anchor]
    selected = np.flatnonzero(target >= 0)
    selected = selected[np.argsort(target[selected], kind="stable")]
    split = np.flatnonzero(np.diff(target[selected])) + 1
    return {
        int(target[g[0]]): (np.unique(destination[g]), float(weight[g].sum()))
        for g in np.split(selected, split)
        if len(g)
    }


def pool_sites(sites, cfg):
    w, h = cfg["width"], cfg["height"]
    y, x = np.divmod(sites, w)
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = y + dy, x + dx
            hit = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            out.extend((yy[hit] * w + xx[hit]).tolist())
    return np.unique(np.asarray(out, dtype=int))


def ratio(n, d):
    return dict(numerator=float(n), denominator=float(d), ratio=float(n / d) if d else None)


def distribution(values, nonzero=False):
    x = np.asarray(values)
    if nonzero:
        x = x[x > 0]
    return dict(
        n=int(x.size),
        sum=float(x.sum()),
        max=float(x.max()) if x.size else None,
        mean=float(x.mean()) if x.size else None,
        q=np.quantile(x, [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1]).tolist() if x.size else None,
    )
