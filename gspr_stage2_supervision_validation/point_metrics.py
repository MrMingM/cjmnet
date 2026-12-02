"""Binned source discrimination and distributions from the actual valid GSPR slots."""
from base64 import b64decode, b64encode
import zlib

import numpy as np


def bins_for(scores, bins):
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('GSPR reliability or uncertainty is out of bounds')
    return np.minimum((scores.astype(float)*bins).astype(int), bins-1)


def compress(hist):
    return b64encode(zlib.compress(hist.astype('<u8').tobytes(), 1)).decode('ascii')


def expand(packed, bins):
    return np.frombuffer(zlib.decompress(b64decode(packed, validate=True)), dtype='<u8').reshape(4, bins)


def collect(captured, sample, cfg, geometry):
    coords, valid, reliability, uncertainty = captured
    features = [s.features for s in sample['slots']]
    expected = np.concatenate([np.pad(row['voxel_coords'], ((0, 0), (1, 0)), constant_values=i)
                               for i, row in enumerate(features)])
    if not np.array_equal(coords, expected) or not np.array_equal(valid, np.concatenate([s.ids >= 0 for s in sample['slots']])):
        raise ValueError('GSPR point reliability observations differ from exact source slots')
    labels, distances, densities = [], [], []
    for scan, slots, source in zip(sample['scans'], sample['slots'], sample['source'], strict=True):
        vf = slots.features
        mask = slots.ids >= 0
        recorded = source['slots']
        labels.append(np.where(recorded >= 0, 1-recorded, -1))
        xyz = vf['voxel_features'][mask, :3].astype(float)
        distances.append(np.linalg.norm(xyz - scan.matrix[:3, 3], axis=1))
        densities.append(np.repeat(vf['voxel_num_points'], vf['voxel_num_points']))
    labels, distances, densities = map(np.concatenate, (labels, distances, densities))
    score = reliability[valid]
    unsure = uncertainty[valid]
    inside = labels >= 0
    bins = cfg['point_histogram_bins']
    rb, ub = (bins_for(values, bins) for values in (score, unsure))

    def summarize(mask):
        sl = mask & inside
        y = labels[sl]
        packed = np.bincount(np.r_[y*bins+rb[sl], (y+2)*bins+ub[sl]], minlength=4*bins).reshape(4, bins)
        return dict(hist=compress(packed), unknown=int((mask & ~inside).sum()),
                    slots=int(mask.sum()), noise_below_half=int((mask & (labels == 0) & (score < .5)).sum()),
                    retained_at_half=int((mask & (labels == 1) & (score >= .5)).sum()))

    result = {'all': summarize(np.ones(len(labels), dtype=bool))}
    for name, edges, values in (('distance', geometry['distance_m'], distances), ('density', geometry['point_counts'], densities)):
        chosen = np.searchsorted(edges[1:], values, side='right')
        result.update({f'{name}:{edge}': summarize(chosen == i) for i, edge in enumerate(edges)})
    return result


def measures(pos, neg):
    if not pos.sum():
        return dict(auroc=None, auprc=None)
    tp, fp = np.cumsum(pos[::-1], dtype=float), np.cumsum(neg[::-1], dtype=float)
    recall = np.r_[0., tp / tp[-1]]
    auroc = float(np.trapz(recall, np.r_[0., fp / fp[-1]])) if neg.sum() else None
    return dict(auroc=auroc, auprc=float(np.dot(np.diff(recall), tp / np.maximum(tp + fp, 1))))


def merge(rows, bins):
    if not rows:
        return {}
    output = {}
    for group in rows[0]:
        values = [row[group] for row in rows]
        hist = sum((expand(x['hist'], bins) for x in values), start=np.zeros((4, bins), np.uint64))
        added, retained, added_u, retained_u = hist
        totals = {k: sum(v[k] for v in values) for k in ('unknown', 'slots', 'noise_below_half', 'retained_at_half')}
        a, r = int(added.sum()), int(retained.sum())
        output[group] = dict(added_positive=measures(added[::-1], retained[::-1]), retained_positive=measures(retained, added),
            retained=r, added=a, added_of_all_valid_slots=a/totals['slots'] if totals['slots'] else None,
            retained_recall_at_half=totals['retained_at_half']/r if r else None,
            added_suppressed_below_half=totals['noise_below_half']/a if a else None,
            bins=bins, reliability_histogram={'added': added.tolist(), 'retained': retained.tolist()},
            uncertainty_histogram={'added': added_u.tolist(), 'retained': retained_u.tolist()}, **totals)
    return output
