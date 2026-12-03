"""Separate observable targets from those with no current effective return."""
import numpy as np

from gspr_context_propagation_a7.target_protection import Geometry, Slots, native_slots
from gspr_joint_degradation_diagnostics.v2xr_joint.interventions import belongs, partition, splice
from scorw_diagnostics.point_flow import membership

ZERO_POSE = [0]*6
ARMS = ('all', 'zero', 'positive', 'at_least_3', 'sparse_1_20')


def inside(points, boxes):
    return membership(points, ZERO_POSE, ZERO_POSE, boxes, 1e-5)[0]


def target_stratum(n):
    return ('0', '1–2', '3–5', '6–20', '21–50', '51+')[int(np.searchsorted([1, 3, 6, 21, 51], n, side='right'))]


def masks_for_counts(count):
    n = np.asarray(count)
    return dict(all=np.ones(n.shape, bool), zero=n == 0, positive=n > 0,
                at_least_3=n >= 3, sparse_1_20=(n >= 1) & (n <= 20))


def observability(boxes, scans, slots, raw_labels, slot_labels, reliability, evidence, geo, minimum):
    records = [dict(vehicles=[], distance=float(np.linalg.norm(b.mean(0)))) for b in boxes]
    cells, reliable_cells = [[] for _ in boxes], [[] for _ in boxes]
    for scan, slot, raw_class, labels, r, b in zip(scans, slots, raw_labels, slot_labels, reliability, evidence, strict=True):
        valid = slot.ids >= 0
        points = slot.features['voxel_features'][valid]
        native_cells = np.repeat(slot.features['voxel_coords'], slot.features['voxel_num_points'], axis=0)[:, 1:]
        all_raw = inside(scan.raw, boxes)
        effective = inside(points, boxes)
        for j, (raw, idx) in enumerate(zip(all_raw, effective, strict=True)):
            true = idx[labels[idx] == 0]
            keep = idx[r[valid][idx] >= minimum]
            sites = set(map(tuple, native_cells[true].tolist()))
            estimated = set(map(tuple, native_cells[keep].tolist()))
            cells[j].append(sites)
            reliable_cells[j].append(estimated)
            records[j]['vehicles'].append(dict(cav=str(scan.cav), raw_points=len(raw), raw_retained=int((raw_class[raw] == 0).sum()),
                effective_retained=len(true), reliable_points=len(keep), retained_reliable_points=int((labels[keep] == 0).sum()),
                effective_evidence=float(b[valid][idx].sum()), retained_evidence=float(b[valid][true].sum())))
    for row, sites, estimated in zip(records, cells, reliable_cells, strict=True):
        row.update(complement=occupancy(sites), estimated_complement=occupancy(estimated),
                   effective_retained=sum(v['effective_retained'] for v in row['vehicles']))
        row['point_stratum'] = target_stratum(row['effective_retained'])
        row['ego_retained'] = row['vehicles'][0]['effective_retained']
        row['peer_retained'] = row['effective_retained'] - row['ego_retained']
        row['observing_vehicles'] = sum(v['effective_retained'] > 0 for v in row['vehicles'])
    return records


def occupancy(vehicles):
    ego = vehicles[0] if vehicles else set()
    peer = set().union(*vehicles[1:])
    union = ego | peer
    measurements = sum(map(len, vehicles))
    return dict(ego=len(ego), peer=len(peer), intersection=len(ego & peer), peer_new=len(peer-ego), union=len(union),
                duplicate_fraction=(measurements-len(union))/measurements if measurements else None)


def isolated_region(geo, counted, protected, selected):
    individual = [Geometry(b[None], b[None], geo.low, geo.step, geo.grid).protected for b in counted]
    excluded = [m for m, take in zip(individual, selected, strict=True) if not take]
    other = [b for b in protected if not any(np.array_equal(b, c) for c in counted)]
    if other:
        excluded.append(Geometry(np.asarray(other), np.asarray(other), geo.low, geo.step, geo.grid).protected)
    forbidden = np.logical_or.reduce(excluded) if excluded else np.zeros_like(geo.protected)
    accepted = np.asarray([bool(take and not (mask & forbidden).any()) for mask, take in zip(individual, selected, strict=True)], dtype=bool)
    chosen = [mask for mask, take in zip(individual, accepted, strict=True) if take]
    region = np.logical_or.reduce(chosen) if chosen else np.zeros_like(forbidden)
    return region, accepted


def preserve_unselected(base, candidate, region, maximum):
    a = base.features['voxel_coords']
    b = candidate.features['voxel_coords']
    outside = ~region[a[:, 1], a[:, 2]]
    indices = np.flatnonzero(region[b[:, 1], b[:, 2]])
    use = indices[:max(0, maximum-int(outside.sum()))]
    features = {k: np.concatenate((v[outside], candidate.features[k][use])) for k, v in base.features.items()}
    return Slots(features, np.concatenate((base.ids[outside], candidate.ids[use]))), len(indices)-len(use)


def restricted(dataset, clear, weather, geo, region):
    _, bg, _ = partition(clear, geo, dataset.cfg['radius_m'])
    edited, trims = [], []
    for scan, donor, slots, labels in zip(weather['scans'], clear['scans'], weather['slots'], weather['source'], strict=True):
        if not region.any():
            edited.append(slots)
            trims.append(0)
            continue
        points, ids, _ = splice(scan, donor, geo, (region, bg, ~region), labels['physical'], False, True, False)
        original = ~belongs(geo, scan.points, region)
        current = ~belongs(geo, points, region)
        if not np.array_equal(scan.ids[original], ids[current]) or not np.array_equal(scan.points[original], points[current]):
            raise ValueError('D1 changed raw weather input outside selected target columns')
        candidate = native_slots(dataset.pre, dataset.tracer, points, ids)
        edited_slot, removed = preserve_unselected(slots, candidate, region, dataset.pre.max_voxels)
        edited.append(edited_slot)
        trims.append(removed)
    return edited, trims


def raw_source(scan, source):
    if len(source['raw']) != len(scan.raw):
        raise ValueError('Original projected raw source order differs')
    return source['raw']


def slot_observations(runtime, sample):
    torch = runtime.torch
    collated = sample['pre'].collate_batch([v.features for v in sample['slots']])
    tensors = [collated[name].to(runtime.device) for name in ('voxel_features', 'voxel_num_points', 'voxel_coords')]
    if not len(tensors[0]):
        empty = [np.zeros_like(v.ids, dtype=float) for v in sample['slots']]
        return empty, empty
    with torch.inference_mode():
        output = runtime.model.gspr(*tensors)
        r = output['point_reliability'].cpu().numpy()
        e = output['point_evidence']
        b = (e[..., 0] / (e.sum(-1)+2)).cpu().numpy()
    lengths = np.cumsum([len(v.ids) for v in sample['slots']])[:-1]
    return np.split(r, lengths), np.split(b, lengths)
