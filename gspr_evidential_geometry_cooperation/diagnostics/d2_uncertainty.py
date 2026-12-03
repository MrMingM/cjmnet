"""Register fixed probability families and source/magnitude-matched controls."""
import numpy as np


def slot_tags(sample):
    groups = []
    for slot, source in zip(sample['slots'], sample['source'], strict=True):
        valid = slot.ids >= 0
        group = np.full(valid.shape, -1, dtype=np.int8)
        group[valid] = source['slots']
        groups.append(group)
    return np.concatenate(groups)


def histogram(values, mask):
    if not np.any(mask):
        return None
    subset = values[mask]
    return dict(n=int(len(subset)), mean=float(subset.mean()), quantiles=np.quantile(subset, [.05, .25, .5, .75, .95]).tolist())


def common_bump(r, valid, budget):
    room = 1 - r[valid]
    if budget < 0 or budget > room.sum()+1e-7:
        raise ValueError('Infeasible equal-mass D2 control')
    lo, hi = 0., 1.
    for _ in range(45):
        candidate = (lo+hi)/2.
        if np.minimum(room, candidate).sum() < budget:
            lo = candidate
        else:
            hi = candidate
    delta = np.zeros_like(r)
    delta[valid] = np.minimum(room, (lo+hi)/2.)
    return delta


def groups_distance_density(distance, density, u, r, cfg):
    bins = ['matching_distance_m', 'matching_density', 'matching_uncertainty', 'matching_reliability']
    return np.column_stack([np.searchsorted(cfg[n][1:], x, side='right')
                            for n, x in zip(bins, (distance, density, u, r), strict=True)])


def matched_controls(r, u, valid, labels, distance, density, floor, cfg, seed):
    candidates = np.flatnonzero(valid & (labels == 0) & (u >= cfg['high_uncertainty']))
    noise = np.flatnonzero(valid & (labels == 1))
    other = np.flatnonzero(valid & ~np.isin(np.arange(len(r)), candidates))
    bins = groups_distance_density(distance, density, u, r, cfg)
    rng = np.random.default_rng(seed)
    increments = {name: np.zeros_like(r) for name in ('retained', 'added', 'random')}
    matched, randomized = 0, 0
    for key in np.unique(bins[candidates], axis=0):
        cohort = [values[(bins[values] == key).all(1)] for values in (candidates, noise, other)]
        a, b, c = [rng.permutation(x) for x in cohort]
        n = min(len(a), len(b))
        if not n:
            continue
        a, b = a[:n], b[:n]
        gain = np.minimum(.25*(1-floor)*u[a], np.minimum(1-r[a], 1-r[b]))
        increments['retained'][a], increments['added'][b] = gain, gain
        k = min(n, len(c))
        increments['random'][c[:k]] = np.minimum(1-r[c[:k]], gain[:k])
        matched += n
        randomized += k
    budget = float(increments['retained'].sum())
    exact_random = float(increments['random'].sum())
    missing = max(0., budget-exact_random)
    if missing > 1e-9:
        pool = rng.permutation(other)
        capacity = np.maximum(0., 1-r[pool]-increments['random'][pool])
        before = np.r_[0., np.cumsum(capacity[:-1])]
        if len(pool):
            increments['random'][pool] += np.clip(missing-before, 0, capacity)
    increments['uniform'] = common_bump(r, valid, budget)
    return increments, dict(eligible=len(candidates), exact_matched=matched, unmatched=len(candidates)-matched,
                            randomized_in_same_stratum=randomized, matched_random_weight=exact_random,
                            total_weight={k: float(x.sum()) for k, x in increments.items()},
                            bin_fields=['source_distance', 'effective_density', 'uncertainty', 'original_reliability'])


def diagnostic(adapter, tags, cfg, seed, target_bins=None):
    values = [v.detach().cpu().numpy() for v in (adapter.r, adapter.u, adapter.br, adapter.bn, adapter.valid, adapter.distance())]
    r, u, br, bn, valid, distance = values
    density = np.broadcast_to(valid.sum(1, keepdims=True), valid.shape)
    if not np.allclose((br+bn+u)[valid], 1, rtol=0, atol=2e-7):
        raise ValueError('D2 evidential masses do not sum to one')
    weights, matching = matched_controls(*(x.ravel() for x in (r, u, valid, tags, distance, density)), adapter.floor, cfg, seed)
    groups = {}
    dimensions = [('range', distance, cfg['matching_distance_m']), ('density', density, cfg['matching_density']),
                  ('intensity', adapter.xyz[..., 3].detach().cpu().numpy(), [0, .1, .25, .5, .75])]
    if target_bins is not None:
        dimensions.append(('target_support', target_bins, [0, 1, 3, 6, 21, 51]))
    for k, label in (('retained', 0), ('added', 1), ('unknown', -1)):
        labeled = valid & (tags == label)
        groups[k] = {'all': {n: histogram(x, labeled) for n, x in (('r', r), ('u', u), ('br', br), ('bn', bn))},
                     'high_uncertainty': int((labeled & (u >= cfg['high_uncertainty'])).sum()),
                     'weak_reliable': int((labeled & (r < cfg['reliable_min'])).sum())}
        for name, data, edges in dimensions:
            index = np.searchsorted(edges[1:], data, side='right')
            groups[k][name] = {str(edge): {n: histogram(x, labeled & (index == i) & ((data >= 0) if name == 'target_support' else True))
                                    for n, x in (('r', r), ('u', u), ('br', br), ('bn', bn))} for i, edge in enumerate(edges)}
    if valid.sum() > 1:
        correlation = None if np.std(u[valid]) == 0 or np.std(r[valid]) == 0 else float(np.corrcoef(u[valid], r[valid])[0, 1])
    else:
        correlation = None
    controls = {k: (r + d.reshape(r.shape)).clip(0, 1) for k, d in weights.items()}
    return controls, dict(groups=groups, matching=matching, uncertainty_reliability_correlation=correlation)
