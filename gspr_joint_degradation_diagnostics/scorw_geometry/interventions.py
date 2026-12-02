"""Separate optical intensity treatments from restored original ray positions."""
from dataclasses import dataclass

import numpy as np

from gspr_physical_degradation_a6.interventions import physical_intensity
from gspr_physical_degradation_a6.voxel import REASONS, Slots, identical, voxelize
from gspr_context_propagation_a7.common import array_sha

MAIN = ('G0', 'G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'Clean', 'A6a', 'A6d', 'C3', 'C4', 'C5')


@dataclass
class Input:
    points: np.ndarray
    ids: np.ndarray
    origins: np.ndarray
    recovered: np.ndarray
    roundtrip_zero: np.ndarray
    keep: np.ndarray


def restored_intensity(clean, tau, quantize=False):
    power = clean.astype(np.float64)*np.exp(-2*tau.astype(np.float64))
    return (np.rint(255*power)/255 if quantize else power).astype(np.float32)


def assemble(full, target, name, gain, controls=None, effective=None):
    scan = full.cloud
    if name == 'Clean':
        idx = np.arange(len(scan.clean))
        return Input(scan.clean, idx, full.origin, np.array([], dtype=int), np.array([], dtype=bool), np.ones(len(idx), bool))
    original = scan.provenance.original_id
    kind = scan.provenance.origin
    hard = kind == 0
    suffix = name.split('_', 1)[0]
    clean_hard = suffix in ('G2', 'G5', 'G6', 'A6a') or name in ('G3_hard_only', 'G4_hard_only')
    drop_weather = suffix in ('G1', 'G2', 'G3', 'G4', 'G5', 'G6') or name == 'A6b_fixed_slots'
    keep = (kind != 1) if drop_weather else np.ones(len(original), bool)
    if name == 'A6b_fixed_slots':
        if effective is None:
            raise ValueError('Fixed-slot removal requires the exact G0 membership')
        keep &= effective
    points = scan.fog.copy() if clean_hard or suffix in ('A6d', 'C3', 'C4', 'C5') else scan.fog
    if clean_hard:
        points[hard, 3] = scan.clean[original[hard], 3]
    if suffix == 'A6d':
        points[hard, 3] = physical_intensity(scan.fog[hard, 3], scan.provenance.tau[hard], gain)
    if suffix in ('C3', 'C4', 'C5'):
        from .intensity_controls import apply

        distance = np.linalg.norm(scan.fog[hard, :3].astype(float), axis=1)
        points[hard, 3] = apply(controls, suffix, scan.fog[hard, 3], distance)
    missing = np.zeros(len(scan.clean), dtype=bool)
    if suffix in ('G3', 'G5'):
        missing = full.missing & target
    elif suffix in ('G4', 'G6'):
        missing = full.missing
    recovered = np.flatnonzero(missing)
    added = scan.clean[recovered].copy()
    attenuation = restored_intensity(added[:, 3], full.tau[recovered], quantize=name.endswith('_quantized'))
    zero = np.rint(255*scan.clean[recovered, 3].astype(float)*np.exp(-2*full.tau[recovered].astype(float))) == 0
    if suffix not in ('G5', 'G6'):
        added[:, 3] = attenuation
    result = Input(np.concatenate((points, added)), np.r_[original, recovered], np.r_[kind, np.full(len(added), 3, dtype=np.int8)],
                   recovered, zero, np.r_[keep, np.ones(len(added), bool)])
    if np.unique(result.ids[result.keep]).size != result.keep.sum():
        raise ValueError('A restored ray duplicated a retained source identity')
    return result


def voxel_input(runtime, full, value, ego):
    slot = voxelize(runtime, value.points[value.keep], value.ids[value.keep], value.keep, full.cloud.pose, ego)
    return slot, value.origins[slot.source_rows]


def restoration_audit(full, value, current, base, target):
    index = value.recovered
    reasons = current.reasons[-len(index):] if len(index) else current.reasons[:0]
    flow = {key: int((reasons == i).sum()) for i, key in enumerate(REASONS)}
    flow['after_ego_range_filters'] = sum(flow[k] for k in ('voxel_boundary', 'voxel_total_limit', 'voxel_point_limit', 'effective'))
    before_ids, current_ids = base.ids[base.ids >= 0], current.ids[current.ids >= 0]
    new_pillars = len(voxel_keys(current) - voxel_keys(base))
    counts = density_delta(current.features['voxel_num_points'], base.features['voxel_num_points'])
    sha = array_sha(index, full.cloud.clean[index], full.tau[index], full.emitted[index], full.origin[index],
                    value.points[len(full.cloud.fog):])
    return dict(cav=full.cloud.cav, emitted_hard=int((full.emitted & (full.origin == 0)).sum()), replaced=int(full.replaced.sum()),
                no_output=int((~full.emitted).sum()), origin_unknown=int((full.origin == 2).sum()),
                recovered_points=len(index), quantized_zero=int(value.roundtrip_zero.sum()),
                restored_from_replacement=int(full.replaced[index].sum()), restored_from_no_output=int((~full.emitted[index]).sum()),
                restored_inside_gt=int(target[index].sum()), stages=flow, restored_empty_pillars=new_pillars,
                slots_before=len(before_ids), slots_after=len(current_ids),
                previously_effective_points_displaced=int((~np.isin(before_ids, current_ids)).sum()),
                density_after_minus_before=counts, restored_source_and_values_sha256=sha)


def voxel_keys(slot):
    return set(map(tuple, slot.features['voxel_coords'].tolist()))


def density_delta(after, before):
    a, b = [np.bincount(x, minlength=33) for x in (after, before)]
    return (a-b).tolist()


def fixed_background(base, edited, target, origin, maximum):
    def region(slot):
        c = slot.features['voxel_coords']
        return target[c[:, 1], c[:, 2]]
    before = ~region(base)
    affected = np.flatnonzero(region(edited))
    after = affected[:max(0, maximum-int(before.sum()))]
    features = {k: np.concatenate((base.features[k][before], edited.features[k][after])) for k in base.features}
    ids = np.concatenate((base.ids[before], edited.ids[after]))
    if len(np.unique(features['voxel_coords'], axis=0)) != len(ids):
        raise ValueError('Fixed-background auxiliary contains a duplicated pillar')
    which = ids[ids >= 0]
    return (Slots(features, ids, np.array([], dtype=int), np.array([], dtype=np.uint8), np.array([], dtype=np.uint8)),
            origin[which], len(affected)-len(after))


def region_equal(base, other, target):
    def rows(slot):
        c = slot.features['voxel_coords']
        keep = ~target[c[:, 1], c[:, 2]]
        key = np.lexsort((c[keep, 2], c[keep, 1], c[keep, 0]))
        return array_sha(slot.ids[keep][key], *(v[keep][key] for v in slot.features.values()))
    return rows(base) == rows(other)


def require_geometry(a, b):
    if not identical(a, b):
        raise ValueError('An intensity control changed geometry, voxel positions or exact effective source ordering')
