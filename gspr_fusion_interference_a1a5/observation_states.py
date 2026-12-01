"""Physical observations, native slots and conservative per-stride loss proxies."""
import numpy as np


def grid(data, pre):
    nx, ny, nz = map(int, pre.grid_size)
    low = np.asarray(pre.lidar_range[:3], dtype=np.float32)
    step = np.asarray(pre.voxel_size, dtype=np.float32)
    rows = []
    for scan, slots, labels in zip(data['scans'], data['slots'], data['source'], strict=True):
        xyz = np.floor((scan.points[:, :3] - low) / step).astype(int)
        inside = ((xyz >= 0) & (xyz < (nx, ny, nz))).all(axis=1)
        p = xyz[inside, 1] * nx + xyz[inside, 0]
        zyx = np.broadcast_to(slots.features['voxel_coords'][:, None, :], (*slots.ids.shape, 3))[slots.ids >= 0]
        s = zyx[:, 1] * nx + zyx[:, 2]
        counts = {}
        for name, addresses, tags in (('physical', p, labels['physical'][inside]), ('slots', s, labels['slots'])):
            counts[name] = np.bincount(addresses, minlength=nx*ny).reshape(ny, nx)
            for suffix, tag in (('retained', 0), ('added', 1), ('unknown', -1)):
                counts[f'{name}_{suffix}'] = np.bincount(addresses[tags == tag], minlength=nx*ny).reshape(ny, nx)
        rows.append(counts)
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}, low, step


def aggregate(counts, stride):
    a, h, w = counts.shape
    if h % stride or w % stride:
        raise ValueError(f'Grid {h}x{w} does not partition at stride {stride}')
    return counts.reshape(a, h//stride, stride, w//stride, stride).sum(axis=(2, 4)).reshape(a, -1).T


def states(clean, weather, stride, verified, cfg):
    c = aggregate(clean['slots'], stride)
    current = {key: aggregate(value, stride) for key, value in weather.items()}
    p, n = current['physical'], current['slots']
    pre = c >= cfg['clean_min_slots']
    s1 = pre & (p == 0) & (n == 0)
    s2 = pre & (p > 0) & (n > 0) & (p == current['physical_added']) & (n == current['slots_added']) & verified
    usable = current['slots_retained'] if verified else n
    support = (usable >= cfg['peer_min_slots']) & (p > 0)
    if verified:
        support &= current['physical_retained'] >= p * cfg['peer_natural_purity']
        support &= usable >= n * cfg['peer_natural_purity']
    s3 = pre & (usable > 0) & (usable < c * cfg['partial_retained_fraction']) & ~s1 & ~s2
    unclear = (p > 0) & (usable == 0) if verified else (p > 0) & (n == 0)
    s4 = (~pre | unclear) & ~s1 & ~s2 & ~s3
    weather_missing = s1 | s2
    eligible = weather_missing & (support & ~weather_missing).any(axis=1, keepdims=True)
    return dict(S1=s1, S2=s2, S3=s3, S4=s4, missing=weather_missing, eligible=eligible,
                support=support & ~weather_missing, usable=usable, clean=c, **current)


def ordinary(weather, stride, cfg):
    p, n = (aggregate(weather[k], stride) for k in ('physical', 'slots'))
    support = (p > 0) & (n >= cfg['peer_min_slots'])
    weak = (p <= cfg['ordinary_max_physical_points']) & (n <= cfg['ordinary_max_physical_points'])
    return weak, support, n


def distances(shape, stride, low, step, sample):
    yy, xx = np.indices(shape)
    xy = low[:2] + (np.column_stack((xx.ravel(), yy.ravel())) + .5) * step[:2] * stride
    xy_z = np.column_stack((xy, np.full(len(xy), low[2] + .5*step[2])))
    origin = np.array([s.matrix[:3, 3] for s in sample['scans']])
    return np.linalg.norm(xy_z[:, None, :] - origin, axis=2)


def audit(row, extra=None):
    masks = {key: row[key] for key in ('S1', 'S2', 'S3', 'S4', 'missing', 'eligible', 'support')}
    masks.update(S1_eligible=row['S1'] & row['eligible'], S2_eligible=row['S2'] & row['eligible'])
    masks.update(extra or {})
    return {name: dict(source_cells=int(mask.sum()), cells=int(mask.any(axis=1).sum()),
                       by_vehicle=mask.sum(axis=0).tolist()) for name, mask in masks.items()}


def coarse_coverage(fine, coarse, stride, grid_shape, verified):
    """Measure fine evidence that does not activate a coarse intervention."""
    fine_missing = aggregate(fine['missing'].T.reshape(grid_shape), stride) > 0
    fine_eligible = aggregate(fine['eligible'].T.reshape(grid_shape), stride) > 0
    other_support = coarse['support'].sum(axis=1, keepdims=True) > coarse['support']
    partial = fine_missing & coarse['S3'] & other_support
    info = dict(fine_missing_inside=fine_missing, fine_eligible_inside=fine_eligible,
                fine_eligible_but_coarse_ineligible=fine_eligible & ~coarse['eligible'],
                fine_missing_coarse_S3_with_peer_support=partial,
                fine_missing_coarse_S3_one_or_two_usable_slots_with_peer_support=partial & (coarse['usable'] <= 2))
    if verified:
        info['fine_missing_kept_with_retained_physical_points'] = (fine_missing & ~coarse['missing'] &
                                                                  (coarse['physical_retained'] > 0))
    return info


def target_strata(sample, row, low, step, shape):
    """Fixed Clean boxes only for reporting; masks never use this function."""
    h, w = shape
    result = {}
    for entry, box in zip(sample['fixed'], sample['corners'], strict=True):
        hull = box[:4, :2]
        mins = np.maximum(0, np.floor((hull.min(axis=0) - low[:2]) / step[:2]).astype(int))
        maxs = np.minimum((w-1, h-1), np.floor((hull.max(axis=0) - low[:2]) / step[:2]).astype(int))
        xx, yy = np.meshgrid(np.arange(mins[0], maxs[0]+1), np.arange(mins[1], maxs[1]+1))
        cells = np.column_stack((xx.ravel(), yy.ravel()))
        center = low[:2] + (cells + .5) * step[:2]
        edges = np.roll(hull, -1, axis=0) - hull
        delta = center[:, None, :] - hull
        cross = edges[:, 0] * delta[:, :, 1] - edges[:, 1] * delta[:, :, 0]
        # Include touched boundary cells conservatively; do not rely on corner winding.
        half = (np.abs(edges[:, 0])*step[1] + np.abs(edges[:, 1])*step[0]) / 2
        inside = (cross >= -half).all(axis=1) | (cross <= half).all(axis=1)
        ids = (cells[:, 1] * w + cells[:, 0])[inside]
        wanted = row['missing'][ids, 0]
        roots = row['support'][ids, 1:].any(axis=1)
        usable = row['usable'][ids]
        result[str(entry['object_id'])] = dict(ego_missing=bool(wanted.any()),
            ego_missing_peer_support=bool((wanted & roots).any()),
            any_missing_peer_support=bool(row['eligible'][ids].any()),
            all_vehicles_no_usable_observation=bool(len(ids) and not usable.any()),
            all_vehicles_weather_missing=bool(len(ids) and row['missing'][ids].any(axis=0).all() and not usable.any()),
            S1=bool(row['S1'][ids, 0].any()), S2=bool(row['S2'][ids, 0].any()), S3=bool(row['S3'][ids, 0].any()),
            S4=bool(row['S4'][ids, 0].any()), ego_native_slots=int(row['slots'][ids, 0].sum()),
            effective_slots_by_vehicle=row['slots'][ids].sum(axis=0).tolist(), distance_ego_m=float(np.linalg.norm(hull.mean(axis=0))))
    return result
