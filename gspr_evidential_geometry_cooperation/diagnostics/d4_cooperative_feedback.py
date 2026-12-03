"""Record real and GSPR-inferred complement with source-vehicle coordinates."""
import numpy as np

from .d1_observability import occupancy


def complement_stats(sample, r, minimum):
    observed, reliable, cars = [], [], []
    for scan, slot, source, weight in zip(sample['scans'], sample['slots'], sample['source'], r, strict=True):
        valid = slot.ids >= 0
        xyzi = slot.features['voxel_features'][valid]
        cells = np.repeat(slot.features['voxel_coords'], slot.features['voxel_num_points'], axis=0)[:, 1:]
        distance = np.linalg.norm(xyzi[:, :3].astype(float)-scan.matrix[:3, 3], axis=1)
        retained = source['slots'] == 0
        estimated = weight[valid] >= minimum
        a, b = (set(map(tuple, cells[m].tolist())) for m in (retained, estimated))
        observed.append(a)
        reliable.append(b)
        directions = []
        for label, mask in (('retained', retained), ('estimated', estimated)):
            points = xyzi[mask, :2]
            if len(points) >= 2:
                value, vectors = np.linalg.eigh(np.cov(points, rowvar=False))
                direction = float(np.arctan2(vectors[1, -1], vectors[0, -1]) % np.pi)
                spread = value.tolist()
            else:
                direction, spread = None, None
            directions.append(dict(kind=label, direction_rad_ego=direction, xy_covariance_eigenvalues=spread))
        cars.append(dict(cav=str(scan.cav), source_range_hist=np.histogram(distance, [0, 20, 40, 60, 100, np.inf])[0].tolist(),
                         geometry=directions))
    locations = np.asarray(sorted(set().union(*observed[1:])-observed[0]), dtype=int).reshape(-1, 2)
    return dict(true=occupancy(observed), estimated=occupancy(reliable), vehicles=cars,
        peer_new_location_yx_tiles=np.unique(locations//8, axis=0, return_counts=True)[0].tolist(),
        peer_new_location_counts=np.unique(locations//8, axis=0, return_counts=True)[1].tolist())
