"""Interventions over an invariant three-way partition, with native slot audits."""
from dataclasses import replace

import numpy as np

from gspr_context_propagation_a7.background_interventions import DONOR_ID, clean_restore, verify_raw
from gspr_context_propagation_a7.common import array_sha
from gspr_context_propagation_a7.target_protection import Geometry, native_slots, verify_slots

ARMS = {
    'V0': (False, False, 'none'), 'V1': (True, False, 'none'),
    'V2': (False, False, 'all'), 'V3': (True, False, 'all'),
    'V4': (False, True, 'none'), 'V5': (False, True, 'all'),
    'V6': (False, False, 'peer'), 'V7': (True, False, 'peer'),
}


def partition(clean, geo, radius):
    target = Geometry(clean['corners'], clean['corners'], geo.low, geo.step, geo.grid).protected
    background = geo.region(0, radius)
    if (target & background).any() or (target & ~geo.protected).any():
        raise ValueError('Counted target union and A7 background region overlap or lost protection')
    return target, background, ~(target | background)


def belongs(geo, points, mask):
    xyz = geo.address(points)
    valid = ((xyz >= 0) & (xyz < geo.grid)).all(axis=1)
    inside = np.zeros(len(points), dtype=bool)
    inside[valid] = mask[tuple(xyz[valid, 1::-1].T)]
    return inside


def split_rows(geo, masks, points):
    t, b = belongs(geo, points, masks[0]), belongs(geo, points, masks[1])
    return t, b, ~(t | b)


def splice(scan, clean, geo, masks, tags, denoise, target, background):
    drop = tags == 1 if denoise else np.zeros(len(scan.ids), dtype=bool)
    drop_t = belongs(geo, scan.points, masks[0]) if target else np.zeros_like(drop)
    drop_b = geo.editable(scan.points, masks[1]) if background else np.zeros_like(drop)
    add_t = belongs(geo, clean.points, masks[0]) if target else np.zeros(len(clean.ids), dtype=bool)
    add_b = geo.editable(clean.points, masks[1]) if background else np.zeros(len(clean.ids), dtype=bool)
    if (drop_t & drop_b).any() or (add_t & add_b).any():
        raise ValueError('Restoration attempted to mix target and background rows')
    keep = ~(drop | drop_t | drop_b)
    points = np.concatenate((scan.points[keep], clean.points[add_b], clean.points[add_t]))
    ids = np.concatenate((scan.ids[keep], clean.ids[add_b]+DONOR_ID, clean.ids[add_t]+DONOR_ID))
    if np.unique(ids).size != len(ids):
        raise ValueError('Native V2X-R input row identity was duplicated')
    return points, ids, dict(added_target=int(add_t.sum()), added_background=int(add_b.sum()),
        removed_verified_weather=int(drop.sum()), unknown_retained_after_denoise=int(((tags == -1) & ~drop).sum()),
        clean_background_donor_sha256=array_sha(clean.ids[add_b], clean.points[add_b]),
        clean_target_donor_sha256=array_sha(clean.ids[add_t], clean.points[add_t]),
        removed_weather_outside_restore_sha256=array_sha(scan.ids[drop & ~(drop_t | drop_b)]))


def region_receipts(scan, voxel, geo, masks):
    coords = voxel.features['voxel_coords']
    rows = split_rows(geo, masks, scan.points)
    return {name: dict(points=int(mask.sum()), slots=int((voxel.ids[maskv] >= 0).sum()),
        points_sha256=array_sha(scan.ids[mask], scan.points[mask]),
        slot_sha256=array_sha(voxel.ids[maskv], *(x[maskv] for x in voxel.features.values())))
        for name, mask, maskv in zip(('T', 'B', 'U'), rows, (v[coords[:, 1], coords[:, 2]] for v in masks), strict=True)}


def prepare(dataset, sample, clean, geo, masks, name, smoke):
    denoise, target, where = ARMS[name]
    if denoise and not sample['label_verified']:
        raise ValueError('Verified source labels are required for ideal denoising')
    scans, slots, audit = [], [], []
    for i, (scan, donor, old, label) in enumerate(zip(sample['scans'], clean['scans'], sample['slots'], sample['source'], strict=True)):
        background = where == 'all' or (where == 'peer' and i > 0)
        if denoise or target or background:
            points, ids, changes = splice(scan, donor, geo, masks, label['physical'], denoise, target, background)
            current = replace(scan, points=points, ids=ids)
            native = native_slots(dataset.pre, dataset.tracer, points, ids)
        else:
            current, native, changes = scan, old, {}
        if name == 'V2' and smoke:
            a7_points, a7_ids = clean_restore(scan, donor, geo, masks[1])
            if not np.array_equal(current.ids, a7_ids) or not np.array_equal(current.points, a7_points):
                raise ValueError('V2 failed the historical A7c point/order identity check')
            verify_raw(scan, current.points, current.ids, geo, masks[1], True)
            verify_slots(old, native, geo.protected, masks[1], True)
        scans.append(current)
        slots.append(native)
        audit.append(dict(cav=scan.cav, **changes, regions=region_receipts(current, native, geo, masks)))
    return scans, slots, audit


def check_invariants(audits):
    constraints = [('V0', 'V2', 'T'), ('V0', 'V2', 'U'), ('V0', 'V4', 'B'), ('V0', 'V4', 'U'),
                   ('V4', 'V5', 'T'), ('V2', 'V5', 'B'), ('V0', 'V5', 'U'), ('V1', 'V3', 'T'), ('V1', 'V3', 'U'),
                   ('V0', 'V6', 'T'), ('V0', 'V6', 'U'), ('V1', 'V7', 'T'), ('V1', 'V7', 'U')]
    checked = []
    for a, b, region in constraints:
        if a in audits and b in audits:
            for first, second in zip(audits[a], audits[b], strict=True):
                if first['cav'] != second['cav'] or first['regions'][region] != second['regions'][region]:
                    raise ValueError(f'Native raw/slot invariant changed: {a}/{b}/{region}/{first["cav"]}')
            checked.append(f'{a}/{b}/{region}')
    if 'V2' in audits and 'V3' in audits:
        for a, b in zip(audits['V2'], audits['V3'], strict=True):
            if a['clean_background_donor_sha256'] != b['clean_background_donor_sha256']:
                raise ValueError('V2 and V3 used different clean background donors')
        checked.append('V2/V3/identical_clean_donors')
    return checked
