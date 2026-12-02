"""Registered feature contrasts and area-normalized false positive diagnostics."""
from base64 import b64decode, b64encode
import zlib

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from gspr_context_propagation_a7.evaluate import overlap_xy
from gspr_fusion_interference_a1a5.observation_states import aggregate


def sampled_pairs(geo, masks, slots, scans, stride, cfg, anchor_xy=None, fused=False):
    h, w = geo.protected.shape
    yy, xx = np.indices((h//stride, w//stride))
    xy = (anchor_xy if anchor_xy is not None else geo.xy(yy, xx, stride)).reshape(-1, 2)
    t = masks[0][::stride, ::stride].ravel()
    # Coarse background samples may not overlap any target or excluded column.
    bg = aggregate(masks[1][None], stride).ravel() == stride*stride
    union = np.zeros((len(slots), h, w), dtype=int)
    for i, s in enumerate(slots):
        coords = s.features['voxel_coords']
        np.add.at(union[i], (coords[:, 1], coords[:, 2]), s.features['voxel_num_points'])
    origins = [v.matrix[:2, 3] for v in scans]
    if fused:
        union, origins = union.sum(axis=0, keepdims=True), origins[:1]
    counts = aggregate(union, stride)
    result = []
    # Same counts, distance bins and deterministic ordering for every arm.
    for i, origin in enumerate(origins):
        distance = np.linalg.norm(xy-origin, axis=1)
        distance_bin = np.searchsorted(cfg['distance_m'][1:], distance, side='right')
        count_bin = np.searchsorted(cfg['point_counts'][1:], counts[:, i], side='right')
        keys = distance_bin * len(cfg['point_counts']) + count_bin
        pairs = []
        for key in np.unique(keys[t]):
            left = np.flatnonzero(t & (keys == key))
            right = np.flatnonzero(bg & (keys == key))
            # Order by distance and point count before selecting from the common bin.
            left = left[np.lexsort((left, counts[left, i], distance[left]))]
            right = right[np.lexsort((right, counts[right, i], distance[right]))]
            n = min(len(left), len(right))
            if n:
                a, b = np.linspace(0, len(left)-1, n, dtype=int), np.linspace(0, len(right)-1, n, dtype=int)
                pairs.extend(zip(left[a], right[b]))
        if len(pairs) > cfg['contrast_pairs_per_vehicle']:
            pairs = [pairs[j] for j in np.linspace(0, len(pairs)-1, cfg['contrast_pairs_per_vehicle'], dtype=int)]
        pair = np.asarray(pairs, dtype=int).reshape(-1, 2)
        result.append(dict(pair=pair, total_target_cells=int(t.sum()), total_background_cells=int(bg.sum()),
                           distance_difference_m=quantiles(np.abs(distance[pair[:, 0]]-distance[pair[:, 1]])),
                           point_count_difference=quantiles(np.abs(counts[pair[:, 0], i]-counts[pair[:, 1], i]))))
    return result


def quantiles(values):
    return np.quantile(values, [0, .1, .5, .9, 1]).tolist() if len(values) else None


def dense_samples(observer, stage, i, cells, w):
    if stage not in ('pillar_vfe', 'gspr_points'):
        return observer.maps[stage][i].reshape(observer.maps[stage].shape[1], -1)[:, cells].T.astype(float)
    n = observer.maps['pillar_vfe'].shape[1] if stage == 'pillar_vfe' else 2
    values = np.zeros((len(cells), n))
    coords = observer.coords
    lookup = {int(y)*w+int(x): k for k, (_, _, y, x) in enumerate(coords) if coords[k, 0] == i}
    for index, site in enumerate(cells):
        if site in lookup:
            row = lookup[site]
            if stage == 'pillar_vfe':
                values[index] = observer.maps[stage][row]
            else:
                values[index] = observer.points[row, observer.point_valid[row]].mean(axis=0)
    return values


def contrast(values, clean, pairs, epsilon, logit=False):
    if not len(pairs):
        return None
    t, b = values[0::2], values[1::2]
    x, y = np.linalg.norm(t, axis=1), np.linalg.norm(b, axis=1)
    denom = x*y
    positive = denom > epsilon
    c = (t*b).sum(axis=1)
    errors = np.linalg.norm(values-clean, axis=1)/(np.linalg.norm(clean, axis=1)+epsilon)
    return dict(target_norm=quantiles(x), background_norm=quantiles(y), norm_difference=float((x-y).mean()),
                norm_ratio=float(x.mean()/(y.mean()+epsilon)), zero_norm_pairs=int((~positive).sum()),
                cosine_distance=float((1-np.clip(c[positive]/denom[positive], -1, 1)).mean()) if positive.any() else None,
                clean_relative_error_target=quantiles(errors[0::2]), clean_relative_error_background=quantiles(errors[1::2]),
                target_anchor_logit_gap=quantiles((t-b).ravel()) if logit else None)


FEATURE_STAGES = ('gspr_points', 'pillar_vfe', 'scatter', 'backbone_0', 'backbone_1', 'backbone_2',
                  'attfusion_0', 'attfusion_1', 'attfusion_2', 'fusion_final', 'head_cls')


def feature_group(tag):
    return 'pillar' if tag in ('gspr_points', 'pillar_vfe', 'scatter') else tag


def feature_width(observer, tag):
    return observer.maps['scatter' if tag in ('gspr_points', 'pillar_vfe') else tag].shape[-1]


def sample_clean(observer, matches):
    return {tag: [dense_samples(observer, tag, i, row['pair'].ravel(), feature_width(observer, tag))
                  for i, row in enumerate(matches[feature_group(tag)])] for tag in FEATURE_STAGES}


def pack_clean(matches, samples):
    return dict(pairs={group: [dict(row, pair=row['pair'].tolist()) for row in rows] for group, rows in matches.items()},
                features={tag: [dict(shape=list(a.shape), data=b64encode(zlib.compress(a.astype('<f8').tobytes(), 1)).decode('ascii'))
                                for a in rows] for tag, rows in samples.items()})


def unpack_clean(payload):
    pairs = {group: [dict(row, pair=np.asarray(row['pair'], dtype=int).reshape(-1, 2)) for row in rows]
             for group, rows in payload['pairs'].items()}
    samples = {tag: [np.frombuffer(zlib.decompress(b64decode(row['data'], validate=True)), dtype='<f8').reshape(row['shape'])
                     for row in rows] for tag, rows in payload['features'].items()}
    return pairs, samples


def feature_summary(candidate, matches, clean_samples, epsilon):
    values = {}
    for tag in FEATURE_STAGES:
        reports = []
        for i, (row, b) in enumerate(zip(matches[feature_group(tag)], clean_samples[tag], strict=True)):
            pairs = row['pair']
            a = dense_samples(candidate, tag, i, pairs.ravel(), feature_width(candidate, tag))
            if a.shape != b.shape:
                raise ValueError(f'Clean feature samples do not align for {tag}')
            reports.append({k: v for k, v in row.items() if k != 'pair'} | dict(vehicle_index=i, pairs=len(pairs),
                           metrics=contrast(a, b, pairs, epsilon, logit=tag == 'head_cls'),
                           target_reliability_uncertainty=[quantiles(a[0::2, k]) for k in range(2)] if tag == 'gspr_points' else None,
                           background_reliability_uncertainty=[quantiles(a[1::2, k]) for k in range(2)] if tag == 'gspr_points' else None))
        values[tag] = reports
    return values


def fp_pairs(base, edited):
    def unmatched(row):
        hits = {p['prediction_index'] for p in row['matches']['0.7']['pairs']}
        return [int(i) for i in np.argsort(-np.asarray(row['scores'])) if i not in hits]

    baseline, candidate = unmatched(base), unmatched(edited)
    baseline_boxes = np.asarray(base['boxes'], dtype=np.float32).reshape(-1, 8, 3)
    candidate_boxes = np.asarray(edited['boxes'], dtype=np.float32).reshape(-1, 8, 3)
    new = []
    for i in candidate:
        overlap = overlap_xy(baseline_boxes[baseline, :4, :2], candidate_boxes[i, :4, :2])
        if len(overlap) and overlap.max() >= .7:
            baseline.pop(int(overlap.argmax()))
        else:
            new.append(i)
    return new, baseline


def boundary_audit(geo, masks, actual, base, edited, new, removed, cfg, radius):
    edges = cfg['boundary_distance_m']
    reports = {}
    region = {'protected_target': geo.protected, 'outer_recovery': geo.center_dist <= radius, 'actual_edit': actual}
    def count(row, indices, distance):
        centers = np.asarray(row['boxes'], dtype=float).reshape(-1, 8, 3)[indices].mean(axis=1)
        cell = geo.address(centers)
        valid = ((cell[:, :2] >= 0) & (cell[:, :2] < geo.grid[:2])).all(axis=1)
        source = distance[cell[valid, 1], cell[valid, 0]]
        return (np.bincount(np.searchsorted(edges[1:], source, side='right'), minlength=len(edges)).tolist(), int((~valid).sum()))

    for name, mask in region.items():
        contour = mask & ~binary_erosion(mask, border_value=0)
        if not contour.any():
            reports[name] = dict(status='no_boundary', new_unregistered=len(new), removed_unregistered=len(removed))
            continue
        d = distance_transform_edt(~contour, sampling=geo.step[:2][::-1])
        area = np.bincount(np.searchsorted(edges[1:], d.ravel(), side='right'), minlength=len(edges))*float(np.prod(geo.step[:2]))
        a, outside_a = count(edited, new, d)
        b, outside_b = count(base, removed, d)
        reports[name] = dict(area_m2=area.tolist(), added=a, removed=b, new_outside_grid=outside_a, removed_outside_grid=outside_b)
    target_new = np.asarray(edited['boxes'], dtype=float).reshape(-1, 8, 3)[new].mean(1)[:, :2]
    target_removed = np.asarray(base['boxes'], dtype=float).reshape(-1, 8, 3)[removed].mean(1)[:, :2]
    near = cfg['near_target_fp_distance_m']
    return dict(by_boundary=reports, near_target_added=int((geo.boundary_distance(target_new) <= near).sum()),
                near_target_removed=int((geo.boundary_distance(target_removed) <= near).sum()))


def competition(row, sample):
    pairs = {str(r['object_id']): r['prediction_index'] for r in row['matches']['0.7']['pairs']}
    positions = {str(ref['object_id']): i for i, ref in enumerate(sample['fixed'])}
    boxes = np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 8, 3)[:, :4, :2]
    scores = np.asarray(row['scores'])
    out = {}
    for oid, item in row['targets'].items():
        witness = item.get('suppression_witness')
        if witness:
            out[oid] = dict(kind='qualifying_minus_suppressor', score_gap=witness['score']-witness['kept_score'])
        if oid in pairs:
            valid = overlap_xy(boxes, sample['corners'][positions[oid], :4, :2]) > .1
            valid[pairs[oid]] = False
            if valid.any():
                out[oid] = dict(kind='accepted_minus_best_overlapping_final', score_gap=float(scores[pairs[oid]]-scores[valid].max()))
    return out
