"""Build controls from current weather, a stratified quota and fixed seeds."""
from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass
class Plan:
    mask: np.ndarray
    donor: np.ndarray
    support: np.ndarray


def build(operator, wanted, support, counts, *, preserve_sparse=False):
    mask = wanted.copy()
    donor = np.full(len(mask), -1, dtype=int)
    if operator == 'A3':
        peer = support.copy()
        peer[:, 0] = False
        allowed = mask[:, 0] & peer.any(axis=1)
        donor[allowed] = np.where(peer[allowed], counts[allowed], -1).argmax(axis=1)
        mask[:] = False
        mask[allowed, 0] = True
    else:
        if preserve_sparse:
            competing = (support & mask).sum(axis=1) >= 2
            eligible = competing & ~(support & ~mask).any(axis=1)
            keep = np.where(support[eligible], counts[eligible], -1).argmax(axis=1)
            mask[np.flatnonzero(eligible), keep] = False
        mask &= (support & ~mask).any(axis=1, keepdims=True)
    return Plan(mask, donor, support)


def match(operator, real, physical, distance, norms, support, ordinary, cfg, seed=None):
    """Quotas encode roles and strata. Candidate indices never depend on real locations."""
    if (seed is None) == (ordinary is None):
        raise ValueError('Choose one matching policy: A4 seed or A5 ordinary plan')
    n, a = physical.shape
    bits = 1 << np.arange(a)
    active = real.mask.any(axis=1)
    codes = real.mask @ bits
    desired = Counter()
    pool_stats = dict()
    out = Plan(np.zeros_like(real.mask), np.full(n, -1, dtype=int), support)
    rng = np.random.default_rng(seed) if seed is not None else None
    dist = np.searchsorted(cfg['distance_edges_m'][1:], distance, side='right')
    point_edges = cfg['point_edges']
    count = np.searchsorted(point_edges[1:], physical, side='right')
    match_fields = ['source_distance_bins', 'other_supported_vehicle_count']
    if rng is not None:
        match_fields += ['source_physical_point_bins', 'feature_norm_bin']
    for code in np.unique(codes[active]):
        sources = np.flatnonzero(code & bits)
        changed = np.isin(np.arange(a), sources)
        peers = support & ~changed
        support_count = peers.sum(axis=1)
        current_ok = support_count > 0
        if ordinary is not None:
            current_ok &= ordinary.mask[:, sources].all(axis=1)
        need = np.flatnonzero(codes == code)
        available = np.flatnonzero(current_ok)
        if operator == 'A3':
            # A4 draws from any currently supported peer. A5 uses its fixed
            # largest effective-slot donor (the one attached to its full plan).
            pairs = np.argwhere(peers & current_ok[:, None]) if rng is not None else np.column_stack((available, ordinary.donor[available]))
        else:
            pairs = np.column_stack((available, np.full(len(available), -1)))
        if rng is not None:
            rng.shuffle(pairs)
        else:
            order = np.lexsort((pairs[:, 0], distance[pairs[:, 0]][:, sources].mean(axis=1), physical[pairs[:, 0]][:, sources].sum(axis=1)))
            pairs = pairs[order]

        def rows(indices, donor):
            address = np.ix_(indices, sources)
            columns = [dist[address], support_count[indices]]
            # A5's own eligibility caps physical points. Including this bin in
            # its quota would make S2 cells above that cap impossible to match.
            if rng is not None:
                amplitude = (norms[indices, 0] + norms[indices, donor] if operator == 'A3'
                             else np.sqrt((norms[address]**2).mean(axis=1)))
                feature = np.searchsorted(cfg['feature_norm_edges'][1:], amplitude, side='right')
                columns += [count[address], feature]
            return np.column_stack(columns)

        quota = Counter(map(tuple, rows(need, real.donor[need])))
        desired.update({(int(code), *k): v for k, v in quota.items()})
        strata = rows(pairs[:, 0], pairs[:, 1])
        wanted_strata = np.asarray(list(quota))
        dimensions = np.maximum(strata.max(axis=0, initial=0), wanted_strata.max(axis=0)) + 1
        encode = lambda x: np.ravel_multi_index(x.T, dimensions)
        same = np.isin(encode(strata), encode(wanted_strata))
        for (site, peer), key in zip(pairs[same], map(tuple, strata[same]), strict=True):
            if quota[key] and not out.mask[site].any():
                out.mask[site, sources] = True
                out.donor[site] = peer
                quota[key] -= 1
        missing = sum(quota.values())
        pool_stats[str(code)] = dict(required=int(len(need)), missing=int(missing), candidate_sites=int(len(available)),
                                    shortfalls=[dict(strata=list(map(int, keys)), sites=v) for keys, v in sorted(quota.items()) if v])
    return out, dict(requested_sites=int(active.sum()), sites=int(out.mask.any(axis=1).sum()),
        requested_sources=int(real.mask.sum()), sources=int(out.mask.sum()), exact_strata=len(desired),
        incidental_site_overlap=int((active & out.mask.any(axis=1)).sum()),
        incidental_source_overlap=int((real.mask & out.mask).sum()), by_source_pattern=pool_stats,
        exact_match_fields=match_fields, physical_point_bin_edges=point_edges,
        physical_point_source_bins={key: np.bincount(count[mask], minlength=len(point_edges)).tolist()
                                    for key, mask in [('requested', real.mask), ('matched', out.mask)]})


