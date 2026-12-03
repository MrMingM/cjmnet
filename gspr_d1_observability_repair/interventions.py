"""Replace registered donor rows while retaining all protected weather slots."""
from collections import Counter

import numpy as np

from gspr_context_propagation_a7.background_interventions import DONOR_ID
from gspr_context_propagation_a7.common import array_sha
from gspr_context_propagation_a7.target_protection import Slots, native_slots
from gspr_joint_degradation_diagnostics.v2xr_joint.interventions import belongs


def index(slot):
    return {tuple(c): i for i,c in enumerate(slot.features['voxel_coords'])}


def slot_difference(a, b):
    ac, bc = a.features['voxel_coords'], b.features['voxel_coords']
    same_order = bool(np.array_equal(ac, bc))
    if same_order:
        diff = (a.features['voxel_features'] != b.features['voxel_features']).any(axis=(1,2))
        diff |= a.features['voxel_num_points'] != b.features['voxel_num_points']
        return dict(missing_pillars=0, changed_payload_pillars=int(diff.sum()), same_order=True)
    ia, ib = index(a), index(b)
    missing = ia.keys() ^ ib.keys()
    shared = ia.keys() & ib.keys()
    ai = np.fromiter((ia[k] for k in shared),int,count=len(shared))
    bi = np.fromiter((ib[k] for k in shared),int,count=len(shared))
    diff = (a.features['voxel_features'][ai] != b.features['voxel_features'][bi]).any(axis=(1,2))
    diff |= a.features['voxel_num_points'][ai] != b.features['voxel_num_points'][bi]
    return dict(missing_pillars=len(missing), changed_payload_pillars=int(diff.sum()), same_order=False)


def merge(base, donor, removed, maximum):
    """Keep original slot order within each cell. Protect retained columns before allocating vacant cells."""
    n = base.features['voxel_num_points']
    keep = (base.ids >= 0) & ~np.isin(base.ids, removed)
    original, proposed = index(base), index(donor)
    keep_count = keep.sum(1)
    occupied = {cell for cell,i in original.items() if keep_count[i]}
    remaining = maximum-len(occupied)
    if remaining < 0:
        raise ValueError('Original protected-slot capacity exceeded')
    cells = [*occupied, *(cell for cell in proposed if cell not in occupied)][:maximum]
    accepted = set(cells)
    # Keep existing coordinate order even when a protected cell gets extra rows.
    cells = [cell for cell in original if cell in accepted] + [cell for cell in proposed if cell in accepted and cell not in original]
    coords = np.asarray(cells, dtype=base.features['voxel_coords'].dtype).reshape(-1,3)
    xyzi = np.zeros((len(cells), *base.features['voxel_features'].shape[1:]), dtype=base.features['voxel_features'].dtype)
    ids = np.full(xyzi.shape[:2], -1, dtype=base.ids.dtype)
    lengths = np.zeros(len(cells), dtype=n.dtype)
    untouched = [(j, original[cell]) for j,cell in enumerate(cells) if cell not in proposed and cell in original and keep_count[original[cell]] == n[original[cell]]]
    if untouched:
        out_rows, in_rows = np.asarray(untouched).T
        xyzi[out_rows], ids[out_rows], lengths[out_rows] = base.features['voxel_features'][in_rows],base.ids[in_rows],n[in_rows]
    active = set(range(len(cells)))-{j for j,_ in untouched}
    for j in active:
        cell = cells[j]
        i, k = original.get(cell), proposed.get(cell)
        before = int(keep_count[i]) if i is not None else 0
        if before:
            xyzi[j,:before], ids[j,:before] = base.features['voxel_features'][i,keep[i]], base.ids[i,keep[i]]
        extra = min(ids.shape[1]-before, donor.features['voxel_num_points'][k]) if k is not None else 0
        if extra:
            xyzi[j,before:before+extra], ids[j,before:before+extra] = donor.features['voxel_features'][k,:extra], donor.ids[k,:extra]
        lengths[j] = before+extra
    return Slots(dict(voxel_features=xyzi, voxel_coords=coords, voxel_num_points=lengths), ids)


def restricted_rows(cav, geo, mask, owner):
    keep = belongs(geo, cav['scan'].points, mask)
    if owner is None:
        return keep
    result = np.zeros_like(keep)
    by_target = {}
    for cell, targets in owner.items():
        for i in targets:
            by_target.setdefault(i, set()).add(cell)
    for i, cells in by_target.items():
        rows = cav['rows']['physical'][i]
        rows = rows[keep[rows]]
        yx = geo.address(cav['scan'].points[rows])[:,1::-1]
        result[rows] |= np.fromiter((tuple(cell) in cells for cell in yx), bool, count=len(rows))
    return result


def content_sha(points):
    order = np.lexsort(points.T[::-1])
    return array_sha(points[order])


def edit(dataset, geo, clear, weather, masks, targets, ownership=None):
    edited, audit, packed = [], [], []
    for i, (a,b,mask) in enumerate(zip(clear, weather, masks, strict=True)):
        owner = None if ownership is None else ownership[i]
        don = restricted_rows(a, geo, mask, owner)
        drop = restricted_rows(b, geo, mask, owner)
        src, dst, before = a['scan'], b['scan'], b['slot']
        donor, removed = src.points[don], dst.points[drop]
        changed_raw = content_sha(donor) != content_sha(removed)
        if changed_raw:
            _, labels = np.unique(np.concatenate((donor,removed)),axis=0,return_inverse=True)
            delta = np.bincount(labels[:len(donor)],minlength=labels.max()+1)-np.bincount(labels[len(donor):],minlength=labels.max()+1)
            real_added, real_removed = int(delta.clip(min=0).sum()), int((-delta).clip(min=0).sum())
        else:
            real_added, real_removed = 0, 0
        row_ids = src.ids[don]+DONOR_ID
        points = np.concatenate((dst.points[~drop], donor))
        ids = np.concatenate((dst.ids[~drop], row_ids))
        if not np.array_equal(ids[:int((~drop).sum())], dst.ids[~drop]) or not np.array_equal(points[:int((~drop).sum())], dst.points[~drop]):
            raise ValueError('Original raw points outside the replacement were changed')
        old_keep = (before.ids >= 0) & ~np.isin(before.ids, dst.ids[drop])
        if len(donor):
            proposed = native_slots(dataset.pre, dataset.tracer, donor, row_ids)
        else:
            proposed = Slots({k: value[:0] for k,value in before.features.items()}, before.ids[:0])
        after = merge(before, proposed, dst.ids[drop], dataset.pre.max_voxels) if don.any() or drop.any() else before
        live_original = (after.ids >= 0) & (after.ids < DONOR_ID)
        new_order = np.argsort(after.ids[live_original])
        old_order = np.argsort(before.ids[old_keep])
        if (not np.array_equal(after.ids[live_original][new_order], before.ids[old_keep][old_order]) or
                not np.array_equal(after.features['voxel_features'][live_original][new_order], before.features['voxel_features'][old_keep][old_order])):
            raise ValueError('Original protected effective weather slots changed')
        diff = slot_difference(before, after)
        difference = diff['missing_pillars']+diff['changed_payload_pillars']
        added_slots = int((after.ids >= DONOR_ID).sum())
        bg = Counter()
        for label, flag, cav in [('removed',drop,b),('added',don,a)]:
            inside = np.zeros(len(flag),bool)
            for t in targets:
                inside[cav['rows']['physical'][t]] = True
            bg[label] = int((flag & ~inside).sum())
        if owner is not None and any(bg.values()):
            raise ValueError('Target-only S intervention changed points outside selected boxes')
        audit.append(dict(cav=dst.cav, added_points=len(donor), deleted_points=len(removed),
                          added_distinct_multiset_rows=real_added, deleted_distinct_multiset_rows=real_removed,
                          modified_pillars=difference, input_changed=bool(difference or not diff['same_order']), raw_changed=changed_raw,
                          restored_effective_points=added_slots, donor_rows_dropped_capacity=len(donor)-added_slots,
                          cut_donor_pillars=len(index(proposed).keys()-index(after).keys()),
                          outside_target_box_points=bg, protected_slots=int(old_keep.sum()),
                          points_sha256=array_sha(ids, points), slot_order_sha256=array_sha(*after.features.values())))
        packed.append((points, ids))
        edited.append(after)
    return edited, audit, packed
