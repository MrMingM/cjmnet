"""Edit only physical LiDAR rows in the P0-derived local context region."""
import numpy as np

from .common import array_sha
from .target_protection import native_slots, verify_slots

DONOR_ID = 2**32
REPEAT_ID = 2**33


def cell_keys(geometry, points):
    addr = geometry.address(points)
    return addr[:, 1] * geometry.grid[0] + addr[:, 0]


def clean_restore(scan, donor, geometry, region):
    remove = geometry.editable(scan.points, region)
    add = geometry.editable(donor.points, region)
    if scan is donor:
        if not np.array_equal(remove, add):
            raise ValueError('Clean self-splice masks differ')
        return scan.points, scan.ids
    return (np.concatenate((scan.points[~remove], donor.points[add])),
            np.concatenate((scan.ids[~remove], donor.ids[add] + DONOR_ID)))


def quantile_delta(a, b):
    if not len(a) or not len(b):
        return None
    q = np.linspace(0, 1, 21)
    return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean())


def background_control(scan, donor, geometry, region, rng):
    """Match band-wise density distributions and intensity shifts, shuffling locations independently of Clean."""
    eligible = geometry.editable(scan.points, region)
    donor_ok = geometry.editable(donor.points, region)
    ref = np.flatnonzero(eligible)
    source_cell = cell_keys(geometry, scan.points[ref])
    donor_cell = cell_keys(geometry, donor.points[donor_ok])
    edges = [0, 2, 4, 8, 12]
    cells_band = np.searchsorted(edges[1:], geometry.boundary.ravel(), side='right')
    keep = ~eligible
    points = scan.points.copy()
    repeats = []
    for band in range(len(edges)):
        local = cells_band[source_cell] == band
        source = ref[local]
        cells = source_cell[local]
        donor_rows = cells_band[donor_cell] == band
        _, wanted = np.unique(donor_cell[donor_rows], return_counts=True)
        candidates, inverse = np.unique(cells, return_inverse=True)
        if not len(candidates) or not len(wanted):
            continue
        rng.shuffle(wanted)
        counts = np.zeros(len(candidates), dtype=int)
        indices = rng.permutation(len(candidates))
        n = min(len(indices), len(wanted))
        counts[indices[:n]] = wanted[:n]
        if len(wanted) > n:
            np.add.at(counts, rng.integers(len(counts), size=int(wanted[n:].sum())), 1)
        intensity_shift = quantile_delta(points[source, 3], donor.points[donor_ok, 3][donor_rows])
        order = np.argsort(inverse, kind='stable')
        offsets = np.r_[0, np.cumsum(np.bincount(inverse))]
        for i, count in enumerate(counts):
            if not count:
                continue
            pool = source[order[offsets[i]:offsets[i+1]]]
            retained = rng.choice(pool, min(count, len(pool)), replace=False)
            keep[retained] = True
            added = rng.choice(pool, count - len(retained), replace=True)
            points[retained, 3] = np.clip(points[retained, 3] + intensity_shift*rng.choice([-1, 1], len(retained)), 0, 1)
            copies = scan.points[added].copy()
            if len(copies):
                copies[:, 3] = np.clip(copies[:, 3] + intensity_shift*rng.choice([-1, 1], len(copies)), 0, 1)
                repeats.append(copies)
    extra = np.concatenate(repeats) if repeats else points[:0]
    return np.concatenate((points[keep], extra)), np.concatenate((scan.ids[keep], np.arange(len(extra)) + REPEAT_ID))


def verify_raw(scan, points, ids, geometry, region, edit):
    # All dropped rows must be native-editable, and all protected raw IDs (including those
    # absent from the detector) retain their original value or original filter outcome.
    old_editable = geometry.editable(scan.points, region) if edit else np.zeros(len(scan.points), bool)
    new_editable = geometry.editable(points, region) if edit else np.zeros(len(points), bool)
    if (len(ids) != len(points) or len(ids) != len(np.unique(ids)) or
            not np.array_equal(ids[~new_editable], scan.ids[~old_editable]) or
            not np.array_equal(points[~new_editable], scan.points[~old_editable])):
        raise ValueError('Target protection failed: raw XYZI/identity/order outside edit region')
    raw_mask = geometry.protect_xy(scan.raw[:, :2])
    if ((ids[~new_editable] >= DONOR_ID).any() or (ids[new_editable] < 0).any()
            or raw_mask[scan.ids[old_editable]].any()):
        raise ValueError('Target protection failed: an original protected raw row was editable')
    raw_local = scan.raw if scan.raw_local is None else scan.raw_local
    return dict(raw_protected=int(raw_mask.sum()), raw_protected_sha256=array_sha(np.flatnonzero(raw_mask), raw_local[raw_mask]),
                protected_prevoxel_points=int(geometry.protect_xy(scan.points[:, :2]).sum()),
                prevoxel_unchanged_outside_count=int((~old_editable).sum()))


def changed_cells(before, after, geometry):
    """Compare the actual padded native inputs at the same grid cells."""
    n = geometry.protected.size
    def keys(slot):
        coords = slot.features['voxel_coords']
        return coords[:, 1]*geometry.grid[0] + coords[:, 2]
    a, b = keys(before), keys(after)
    union = np.union1d(a, b)
    va, vb = before.features['voxel_features'], after.features['voxel_features']
    left = np.zeros((len(union), *va.shape[1:]), dtype=va.dtype)
    right = np.zeros_like(left)
    ia, ib = np.searchsorted(union, a), np.searchsorted(union, b)
    left[ia], right[ib] = va, vb
    counts_l, counts_r = np.zeros(len(union), int), np.zeros(len(union), int)
    counts_l[ia] = before.features['voxel_num_points']
    counts_r[ib] = after.features['voxel_num_points']
    diff = left - right
    changed = (diff != 0).any((1, 2)) | (counts_l != counts_r)
    mask = np.zeros(n, bool)
    mask[union[changed]] = True
    return mask.reshape(geometry.protected.shape), float((diff.astype(float)**2).sum())


def scope_stats(scan, points, ids, geo, region, old, new, changed, slot_l2sq, edited):
    old_mask, new_mask = geo.editable(scan.points, region), geo.editable(points, region)
    a, b = scan.points[old_mask], points[new_mask]
    n = int(region.sum())
    kc = np.flatnonzero(region)
    m = region.size
    ca = np.bincount(cell_keys(geo, a), minlength=m)[kc]
    cb = np.bincount(cell_keys(geo, b), minlength=m)[kc]
    distance = geo.boundary[changed]
    touched = ids[ids >= DONOR_ID]
    kept = np.isin(scan.ids, ids)
    _, old_idx, new_idx = np.intersect1d(scan.ids, ids, assume_unique=True, return_indices=True)
    modified = np.any(scan.points[old_idx] != points[new_idx], axis=1)
    touched_xy = np.concatenate((scan.points[~kept, :2], points[ids >= DONOR_ID, :2], points[new_idx[modified], :2]))
    raw_boundary = geo.boundary_distance(touched_xy)
    edges = [0, 1, 2, 4, 8, 12]
    return dict(edited_vehicle=bool(edited), region_cells=n, removed=int((~kept).sum()), added=len(touched),
                net_points=len(points)-len(scan.points), changed_voxels=int(changed.sum()),
                old_slots=int((old.ids >= 0).sum()), new_slots=int((new.ids >= 0).sum()), slot_input_l2sq=slot_l2sq,
                intensity_quantile_change=quantile_delta(a[:, 3], b[:, 3]),
                density_before=np.bincount(ca).tolist(), density_after=np.bincount(cb).tolist(),
                density_mean_change=float(np.abs(np.sort(ca)-np.sort(cb)).mean()) if n else 0.,
                boundary_m_min=float(distance.min()) if len(distance) else None,
                boundary_m_max=float(distance.max()) if len(distance) else None,
                edited_raw_position_count=len(raw_boundary),
                edited_raw_boundary_m_quantiles=np.quantile(raw_boundary, [0, .5, .9, 1]).tolist() if len(raw_boundary) else None,
                boundary_m_bin_lower_edges=edges,
                boundary_m_hist=np.bincount(np.searchsorted(edges[1:], distance, side='right'), minlength=len(edges)).tolist())


def prepare(dataset, base, clean, geo, region, owners, rng=None):
    slots, protection, changes, masks = [], [], [], []
    for i, (scan, donor, old) in enumerate(zip(base['scans'], clean['scans'], base['slots'])):
        edit = i in owners
        if edit:
            points, ids = (clean_restore(scan, donor, geo, region) if rng is None
                           else background_control(scan, donor, geo, region, rng))
        else:
            points, ids = scan.points, scan.ids
        raw = verify_raw(scan, points, ids, geo, region, edit)
        new = native_slots(dataset.pre, dataset.tracer, points, ids) if edit else old
        target = verify_slots(old, new, geo.protected, region, edit)
        if edit:
            mask, l2sq = changed_cells(old, new, geo)
            row = scope_stats(scan, points, ids, geo, region, old, new, mask, l2sq, edit)
        else:
            mask = np.zeros_like(region)
            row = dict(edited_vehicle=False, changed_voxels=0, added=0, removed=0, net_points=0)
        slots.append(new)
        protection.append(dict(cav=scan.cav, **raw, **target))
        changes.append(dict(cav=scan.cav, **row))
        masks.append(mask)
    return slots, protection, changes, np.stack(masks)
