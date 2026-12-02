"""Conservative rotated-box protection and exact within-read point identities."""
from dataclasses import dataclass

import numpy as np

from .common import array_sha


@dataclass
class Slots:
    features: dict
    ids: np.ndarray


class Geometry:
    def __init__(self, boxes, focus, low, step, grid):
        from scipy.spatial import ConvexHull

        self.low, self.step, self.grid = map(np.asarray, (low, step, grid))
        self.pad = float(np.linalg.norm(self.step[:2]) / 2 + 1e-5)
        self.focus_xy = focus.mean(1)[:, :2]
        def footprints(corners):
            return [b[ConvexHull(b).vertices] for b in corners[:, :, :2]]
        self.all_boxes = footprints(boxes)
        self.focus_boxes = footprints(focus)
        yy, xx = np.indices((self.grid[1], self.grid[0]))
        self.centers = self.xy(yy, xx, 1)
        self.protected = self.protect_xy(self.centers).reshape(self.centers.shape[:2])
        self.center_dist = np.full(self.protected.shape, np.inf)
        for xy in self.focus_xy:
            np.minimum(self.center_dist, np.linalg.norm(self.centers - xy, axis=-1), out=self.center_dist)
        self.boundary = self.boundary_distance(self.centers)

    def xy(self, y, x, stride):
        return self.low[:2] + (np.stack((x, y), axis=-1) * stride + .5) * self.step[:2]

    def protect_xy(self, xy, pad=0.):
        return footprint_distance(xy, self.all_boxes, self.pad + pad) <= self.pad + pad

    def boundary_distance(self, xy):
        return footprint_distance(xy, self.focus_boxes)

    def focus_mask(self, xy, margin):
        return self.boundary_distance(xy) <= margin + 1e-5

    def region(self, inner, outer):
        return (self.center_dist >= inner) & (self.center_dist <= outer) & ~self.protected

    def address(self, points):
        return np.floor((points[:, :3] - self.low.astype(np.float32)) /
                        self.step.astype(np.float32)).astype(np.int64)

    def editable(self, points, region):
        ijk = self.address(points)
        valid = ((ijk >= 0) & (ijk < self.grid)).all(1)
        mask = np.zeros(len(points), bool)
        mask[valid] = region[ijk[valid, 1], ijk[valid, 0]]
        # Also protect raw points in the padded footprint at voxel boundaries.
        indices = np.flatnonzero(mask)
        mask[indices] &= ~self.protect_xy(points[indices, :2])
        return mask


def footprint_distance(xy, polygons, limit=None):
    """Metric distance to the union of convex horizontal projections of rotated boxes."""
    flat = xy.reshape(-1, 2)
    result = np.full(len(flat), np.inf)
    for polygon in polygons:
        candidates = np.arange(len(flat)) if limit is None else np.flatnonzero(
            ((flat >= polygon.min(0) - limit) & (flat <= polygon.max(0) + limit)).all(1))
        x = flat[candidates]
        inside = np.ones(len(x), bool)
        dist2 = np.full(len(x), np.inf)
        for p, q in zip(polygon, np.roll(polygon, -1, axis=0)):
            diff, edge = x - p, q - p
            inside &= edge[0]*diff[:, 1] - edge[1]*diff[:, 0] >= -1e-10
            u = np.clip((diff[:, 0]*edge[0] + diff[:, 1]*edge[1]) / (edge @ edge), 0, 1)
            np.minimum(dist2, ((diff - u[:, None]*edge)**2).sum(1), out=dist2)
        dist2[inside] = 0
        result[candidates] = np.minimum(result[candidates], np.sqrt(dist2))
    return result.reshape(xy.shape[:-1])


def native_slots(pre, tracer, points, ids):
    actual = {key: x.copy() for key, x in pre.preprocess(points).items()}
    vox, coords, counts = tracer.tagged(points)
    valid = np.arange(vox.shape[1])[None, :] < counts[:, None]
    local = vox[:, :, 4][valid].astype(np.int64)
    if (not np.array_equal(coords, actual['voxel_coords']) or not np.array_equal(counts, actual['voxel_num_points'])
            or not np.array_equal(vox[:, :, :4], actual['voxel_features']) or (local < 0).any()
            or (local >= len(points)).any() or len(np.unique(local)) != len(local)
            or not np.array_equal(points[local], actual['voxel_features'][valid])):
        raise ValueError('Native voxel coordinates, features or tagged point identities differ')
    # Independently confirm first-in-cell truncation. Identical XYZI rows can
    # otherwise hide an identity/order swap between four- and five-column runs.
    grid = np.asarray(pre.grid_size)
    index = np.full(tuple(grid[::-1]), -1, dtype=np.int64)
    index[tuple(coords.T)] = np.arange(len(coords))
    xyz = np.floor((points[:, :3] - np.asarray(pre.lidar_range[:3], dtype=np.float32)) /
                   np.asarray(pre.voxel_size, dtype=np.float32)).astype(np.int64)
    inside = ((xyz >= 0) & (xyz < grid)).all(1)
    cells = np.full(len(points), -1, dtype=np.int64)
    cells[inside] = index[tuple(xyz[inside, ::-1].T)]
    ordered = np.flatnonzero(cells >= 0)
    ordered = ordered[np.argsort(cells[ordered], kind='stable')]
    cell_counts = np.bincount(cells[ordered], minlength=len(coords))
    rank = np.arange(len(ordered)) - (cell_counts.cumsum()-cell_counts)[cells[ordered]]
    if not np.array_equal(local, ordered[rank < counts[cells[ordered]]]):
        raise ValueError('Tagged point identities disagree with first-in-cell native slot order')
    tags = np.full(valid.shape, -1, np.int64)
    tags[valid] = ids[local]
    return Slots(actual, tags)


def verify_slots(before, after, protected, region, edited):
    """Reject any protected or far voxel change, including truncation/slot order."""
    def rows(slot):
        coords = slot.features['voxel_coords']
        y, x = coords[:, 1], coords[:, 2]
        mask = protected[y, x]
        return mask, mask | ~region[y, x] if edited else np.ones(len(coords), bool)
    p0, f0 = rows(before)
    p1, f1 = rows(after)
    for name, a, b in [('protected', p0, p1), ('outside intervention', f0, f1)]:
        for key, left in before.features.items():
            if not np.array_equal(left[a], after.features[key][b]):
                raise ValueError(f'Target protection failed: {name} {key} changed')
        if not np.array_equal(before.ids[a], after.ids[b]):
            raise ValueError(f'Target protection failed: {name} native slot IDs/order changed')
    return dict(protected_voxels=int(p0.sum()), protected_slots=int((before.ids[p0] >= 0).sum()),
                protected_slot_sha256=array_sha(before.ids[p0], *(x[p0] for x in before.features.values())))
