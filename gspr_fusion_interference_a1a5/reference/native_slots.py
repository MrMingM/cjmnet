"""Exact row identities through the official voxelizer."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Slots:
    features: dict
    ids: np.ndarray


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
