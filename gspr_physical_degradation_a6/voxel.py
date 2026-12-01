"""Exact original IDs in native four-feature voxel tensors."""
from dataclasses import dataclass

import numpy as np

from scorw_diagnostics.voxel_trace import project


REASONS = ('removed', 'ego_filter', 'range_filter', 'voxel_boundary', 'voxel_total_limit',
           'voxel_point_limit', 'effective')


@dataclass
class Slots:
    features: dict
    ids: np.ndarray
    source_rows: np.ndarray
    reasons: np.ndarray
    density: np.ndarray

    @property
    def effective(self):
        return self.reasons == REASONS.index('effective')


def voxelize(runtime, points, original_ids, keep, pose, ego_pose):
    projected, ego_keep, range_keep = project(points, pose, ego_pose, runtime.pcd, runtime.pre.lidar_range)
    features = {key: value.copy() for key, value in runtime.pre.preprocess(projected).items()}
    tagged, coords, counts = runtime.tracer.tagged(projected)
    if not np.array_equal(coords, features['voxel_coords']) or not np.array_equal(counts, features['voxel_num_points']) \
            or not np.array_equal(tagged[..., :4], features['voxel_features']):
        raise ValueError('Tagged voxelization differs from native XYZI preprocessing')
    valid = np.arange(tagged.shape[1])[None, :] < counts[:, None]
    local = tagged[..., 4][valid].astype(np.int64)
    if (local < 0).any() or (local >= len(projected)).any() or len(local) != len(np.unique(local)) or \
            not np.array_equal(projected[local], features['voxel_features'][valid]):
        raise ValueError('Invalid/ambiguous native voxel source slot')

    ids = np.full(valid.shape, -1, dtype=np.int64)
    ids[valid] = original_ids[range_keep[local]]
    original_rows = np.flatnonzero(keep)
    source_rows = original_rows[range_keep[local]]
    reasons = np.full(len(keep), REASONS.index('removed'), dtype=np.uint8)
    reasons[original_rows] = REASONS.index('ego_filter')
    reasons[original_rows[ego_keep]] = REASONS.index('range_filter')
    cropped_rows = original_rows[range_keep]
    reasons[cropped_rows] = REASONS.index('voxel_boundary')
    density = np.zeros(len(keep), dtype=np.uint8)

    low = np.asarray(runtime.pre.lidar_range[:3], dtype=np.float32)
    size = np.asarray(runtime.pre.voxel_size, dtype=np.float32)
    grid = runtime.pre.grid_size
    addresses = np.floor((projected[:, :3] - low) / size).astype(np.int64)
    bounded = ((addresses >= 0) & (addresses < grid)).all(axis=1)
    ravel = tuple(grid[::-1])
    index = np.full(ravel, -1, dtype=np.int64)
    actual_coords = tuple(coords.T)
    index[actual_coords] = np.arange(len(coords))
    cells = np.full(len(projected), -1, dtype=np.int64)
    cells[bounded] = index[tuple(addresses[bounded, ::-1].T)]
    in_voxel = cells >= 0
    if not in_voxel[local].all() or not np.array_equal(cells[local], np.repeat(np.arange(len(coords)), counts)):
        raise ValueError('Original IDs disagree with native voxel addresses')
    # Independently check insertion order; duplicate XYZI values cannot hide an ID interchange.
    order = np.flatnonzero(in_voxel)
    order = order[np.argsort(cells[order], kind='stable')]
    cell_sizes = np.bincount(cells[order], minlength=len(coords))
    offsets = np.cumsum(cell_sizes) - cell_sizes
    rank = np.arange(len(order)) - offsets[cells[order]]
    if not np.array_equal(order[rank < counts[cells[order]]], local):
        raise ValueError('Native per-voxel insertion order disagrees with tagged IDs')
    if (bounded & ~in_voxel).any() and len(coords) != runtime.pre.max_voxels:
        raise ValueError('Unexpected dropped voxels below voxel count limit')
    if ((cell_sizes > counts) & (counts != runtime.pre.max_points_per_voxel)).any():
        raise ValueError('Unexpected discarded points below voxel point limit')
    reasons[cropped_rows[bounded & ~in_voxel]] = REASONS.index('voxel_total_limit')
    reasons[cropped_rows[in_voxel]] = REASONS.index('voxel_point_limit')
    density[cropped_rows[in_voxel]] = counts[cells[in_voxel]]
    reasons[source_rows] = REASONS.index('effective')
    return Slots(features, ids, source_rows, reasons, density)


def identical(a, b):
    return len(a) == len(b) and all(np.array_equal(x.ids, y.ids) and all(
        np.array_equal(x.features[k], y.features[k]) for k in ('voxel_coords', 'voxel_num_points'))
        and np.array_equal(x.features['voxel_features'][..., :3], y.features['voxel_features'][..., :3])
        for x, y in zip(a, b))


def reuse_control(a0, slots):
    if not identical(a0, slots):
        raise ValueError('Frozen GSPR requires the exact A0 vehicle, voxel, and point-slot identities')


def flow(slots, base, origins, distance, cfg):
    def counts(mask):
        return {reason: int((mask & (slots.reasons == i)).sum()) for i, reason in enumerate(REASONS)}

    new = slots.effective & ~base.effective
    by_origin = {str(kind): counts(origins == kind) for kind in (0, 1, 2)}
    by_distance = np.searchsorted(cfg['source_distance_edges_m'][1:], distance, side='right')
    return dict(by_origin=by_origin,
                new_effective_by_origin={str(kind): int((new & (origins == kind)).sum()) for kind in (0, 1, 2)},
                refill_from_point_limit_by_origin={str(kind): int((new & (origins == kind) &
                    (base.reasons == REASONS.index('voxel_point_limit'))).sum()) for kind in (0, 1, 2)},
                refill_from_total_limit_by_origin={str(kind): int((new & (origins == kind) &
                    (base.reasons == REASONS.index('voxel_total_limit'))).sum()) for kind in (0, 1, 2)},
                lost_effective_by_origin={str(kind): int((~slots.effective & base.effective &
                    (origins == kind)).sum()) for kind in (0, 1, 2)},
                weather_by_emitted_sensor_distance=[counts((origins == 1) & (by_distance == k))
                                                     for k in range(len(cfg['source_distance_edges_m']))])
