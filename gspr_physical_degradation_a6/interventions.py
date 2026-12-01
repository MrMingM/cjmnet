"""Input-only changes. The physical correction receives Fog intensity and tau."""
import math

import numpy as np

from .common import identity


def cap_optical_depth(maximum):
    return math.log(maximum) / 2


def bounded_gain(tau, maximum):
    # Cap tau before multiplication to avoid overflow even for finite extreme inputs.
    cap = cap_optical_depth(maximum)
    return np.where(tau >= cap, maximum, np.exp(2 * np.minimum(tau, cap)))


def physical_intensity(fog_intensity, tau, maximum):
    return np.clip(fog_intensity * bounded_gain(tau, maximum), 0., 1.)


def uniform_intensity(fog_intensity, gain):
    return np.clip(fog_intensity * gain, 0., 1.)


def intensity_bin_edges(cfg):
    return dict(by_tau=sorted(set(cfg['tau_edges']) | {cap_optical_depth(cfg['gain_max'])}),
                by_sensor_distance_m=cfg['intensity_distance_edges_m'])


def choose_random_deletions(origin, distance, density, effective, cfg, *key):
    """Match deletion counts separately for effective and other source rows per vehicle."""
    rng = np.random.default_rng(int(identity([cfg['seed'], 'C2', *key])[:16], 16))
    range_bin = np.searchsorted(cfg['source_distance_edges_m'][1:], distance, side='right')
    den_bin = np.searchsorted(cfg['density_edges'][1:], density, side='right')
    groups = np.column_stack((effective.astype(np.int64), range_bin, den_bin))
    weather = origin == 1
    chosen = np.zeros(len(origin), dtype=bool)
    records = []
    for group, requested in zip(*np.unique(groups[weather], axis=0, return_counts=True)):
        candidates = np.flatnonzero((~weather) & (groups == group).all(axis=1))
        n = min(int(requested), len(candidates))
        if n:
            chosen[rng.choice(candidates, size=n, replace=False)] = True
        records.append(dict(effective=bool(group[0]), distance_bin=int(group[1]), density_bin=int(group[2]),
                            requested=int(requested), matched=n, shortfall=int(requested) - n))
    return chosen, records


def apply(name, cloud, cfg, *, gain=None, remove=None, original_slots=None):
    fog, source = cloud.fog, cloud.provenance
    if name == 'Clean':
        return cloud.clean, np.arange(len(cloud.clean), dtype=np.int64), np.ones(len(cloud.clean), dtype=bool)
    hard = source.origin == 0
    if name in {'A6a', 'A6c', 'A6a_frozen_gspr'}:
        new = fog.copy()
        new[hard, 3] = cloud.clean[source.original_id[hard], 3]
    elif name in {'A6d', 'A6d_frozen_gspr', 'C1'}:
        new = fog.copy()
        if name == 'C1':
            if gain is None:
                raise ValueError('C1 requires a previously calibrated gain')
            new[hard, 3] = uniform_intensity(fog[hard, 3], gain)
        else:
            new[hard, 3] = physical_intensity(fog[hard, 3], source.tau[hard], cfg['gain_max'])
    elif name in {'A0', 'A6b', 'C2', 'A6b_fixed_slots'}:
        new = fog
    else:
        raise ValueError(f'Unknown intervention {name}')

    keep = np.ones(len(fog), dtype=bool)
    if name in {'A6b', 'A6c', 'A6b_fixed_slots'}:
        keep = source.origin != 1
    if name == 'C2':
        keep = ~remove
    if name == 'A6b_fixed_slots':
        keep &= original_slots
    if not np.array_equal(new[:, :3], fog[:, :3]) or not np.array_equal(new[~hard, 3], fog[~hard, 3]):
        raise ValueError('Intervention altered XYZ or a non-hard intensity')
    if not np.isfinite(new).all() or (new[:, 3] < 0).any() or (new[:, 3] > 1).any():
        raise ValueError(f'Intervention produced invalid XYZI values, nonfinite={np.count_nonzero(~np.isfinite(new))}')
    return new[keep], source.original_id[keep], keep


def intensity_stats(cloud, keep_mask, sensor_distances, cfg, uniform_gain):
    """Use Clean and waveform components for offline measurement only."""
    source = cloud.provenance
    mask = keep_mask & (source.origin == 0)
    fog_input = cloud.fog[mask, 3]
    fog = fog_input.astype(np.float64)
    clean = cloud.clean[source.original_id[mask], 3].astype(np.float64)
    tau, hard, soft = source.tau[mask], source.hard_signal[mask], source.soft_signal[mask]
    maximum = cfg['gain_max']
    physical = physical_intensity(fog_input, tau, maximum).astype(np.float32).astype(np.float64)
    uniform = uniform_intensity(fog_input, uniform_gain).astype(np.float32).astype(np.float64)
    raw = fog * bounded_gain(tau, maximum)
    capped = tau >= cap_optical_depth(maximum)
    before, after, control = fog - clean, physical - clean, uniform - clean
    flags = dict(gain_cap=capped, above_saturation=raw > 1, saturated=physical >= 1,
                 uniform_saturated=uniform >= 1, uncapped_unsaturated=(~capped) & (physical < 1) & (fog > 0),
                 identical_to_uniform=physical == uniform, overcorrected=after > 0,
                 crossed_clean_from_below=(before < 0) & (after > 0), nonfinite=~np.isfinite(physical))
    values = dict(tau_sum=tau, hard_signal_sum=hard, soft_signal_sum=soft,
                  absolute_difference_vs_uniform=abs(physical - uniform))
    for name, error in (('before', before), ('after', after), ('uniform', control)):
        values[f'absolute_error_{name}'] = abs(error)
        values[f'squared_error_{name}'] = error**2
        values[f'signed_error_{name}'] = error
    result = {}
    axes = dict(by_tau=tau, by_sensor_distance_m=sensor_distances[mask])
    for axis, edges in intensity_bin_edges(cfg).items():
        bins = np.searchsorted(edges[1:], axes[axis], side='right')
        counts = np.bincount(bins, minlength=len(edges))
        by_flag = {key: np.bincount(bins, weights=val, minlength=len(edges)) for key, val in flags.items()}
        by_value = {key: np.bincount(bins, weights=val, minlength=len(edges)) for key, val in values.items()}
        result[axis] = [dict(count=int(count), **{key: int(val[i]) for key, val in by_flag.items()},
                             **{key: float(val[i]) for key, val in by_value.items()}) for i, count in enumerate(counts)]
    return result
