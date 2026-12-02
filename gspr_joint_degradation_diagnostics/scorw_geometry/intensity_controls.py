"""Fit lower-saturation intensity controls on independent Train rays only."""
import numpy as np

from gspr_physical_degradation_a6.interventions import physical_intensity
from gspr_physical_degradation_a6.voxel import voxelize

from .provenance import load_full


def metrics(before, corrected):
    return dict(count=len(before), saturated=int((corrected >= 1).sum()),
                absolute_delta_sum=float(np.abs(corrected.astype(float)-before.astype(float)).sum()),
                input_sum=float(before.sum(dtype=float)), output_sum=float(corrected.sum(dtype=float)))


def fit_gain(sites, before_hist, wanted_sum, saturation_budget, maximum):
    weight = before_hist.sum()
    if not weight:
        return None
    steps = np.unique(np.r_[1., np.geomspace(1, maximum, 256), 1/np.maximum(sites[sites > 0], 1/maximum)])
    points = np.clip(sites[None, :]*steps[:, None], 0, 1)
    ratio = (points >= 1) @ before_hist / weight
    movement = (points-sites) @ before_hist
    best = np.lexsort((steps, np.abs(movement-wanted_sum), np.maximum(ratio-saturation_budget, 0)))[0]
    return dict(gain=float(steps[best]), approximate_training_saturation=float(ratio[best]),
                approximate_training_mean_absolute_delta=float(movement[best]/weight),
                mean_amplitude_mismatch=float(abs(movement[best]-wanted_sum)/weight),
                training_count=int(weight))


def quantile_map(sites, source, target):
    source_q = (np.cumsum(source) - .5*source) / source.sum()
    keep = target > 0
    target_q = (np.cumsum(target) - .5*target) / target.sum()
    return np.interp(source_q, target_q[keep], sites[keep]).tolist()


def calibrate(train, runtime, a6_cfg, cfg):
    if train.split != 'train':
        raise ValueError('Strength controls must be calibrated on the Train split')
    bins = cfg['intensity_histogram_bins']
    distance_edges = cfg['control_distance_m']
    hist = np.zeros((len(distance_edges), bins+1), dtype=np.int64)
    corrected_hist = np.zeros(bins+1, dtype=np.int64)
    sums = np.zeros(len(distance_edges))
    clipped = np.zeros(len(distance_edges), dtype=np.int64)
    verified = []
    for frame in train.selection('calibration'):
        active, ego = train.active(frame)
        for cav in active:
            item = train.files(frame, cav, metadata=False, clouds=True)
            record = load_full(item).cloud
            source = record.provenance
            slot = voxelize(runtime, record.fog, source.original_id, np.ones(len(record.fog), dtype=bool), record.pose, ego)
            keep = (source.origin == 0) & slot.effective
            x = record.fog[keep, 3]
            dist = np.linalg.norm(record.fog[keep, :3].astype(float), axis=1)
            r = np.searchsorted(distance_edges[1:], dist, side='right')
            y = physical_intensity(x, source.tau[keep], a6_cfg['gain_max']).astype(np.float32)
            xi, yi = np.rint(x*bins).astype(int), np.rint(y*bins).astype(int)
            hist += np.bincount(r*(bins+1)+xi, minlength=hist.size).reshape(hist.shape)
            corrected_hist += np.bincount(yi, minlength=bins+1)
            sums += np.bincount(r, weights=np.abs(y.astype(float)-x.astype(float)), minlength=len(distance_edges))
            clipped += np.bincount(r[y >= 1], minlength=len(distance_edges))
            verified.append(dict(frame=list(frame), cav=cav, hashes=item.hashes, A0_effective_hard=len(x)))
    sites = np.linspace(0., 1., bins+1)
    total = hist.sum(axis=0)
    if not total.sum():
        raise ValueError('Independent calibration has no effective hard return')
    limit = cfg['intensity_control_saturation_budget']
    c3 = fit_gain(sites, total, sums.sum(), limit, a6_cfg['gain_max'])
    c4 = [fit_gain(sites, h, s, limit, a6_cfg['gain_max']) for h, s in zip(hist, sums, strict=True)]
    return dict(training_manifest_sha256=train.manifest_sha256, calibration_assets=verified, distance_edges_m=distance_edges,
                histogram_intensity=sites.tolist(), baseline_hist_by_distance=hist.tolist(), reference_corrected_hist=corrected_hist.tolist(),
                reference_gain_cap=a6_cfg['gain_max'], reference_sat_by_distance=clipped.tolist(),
                reference_abs_delta_sum_by_distance=sums.tolist(), training_saturation_budget=limit, C3=c3, C4=c4,
                C5=quantile_map(sites, total, corrected_hist),
                description='C3/C4 fit A6d mean absolute input movement under a Train saturation target. C5 matches its marginal Train intensity distribution.')


def apply(control, name, x, distances):
    if name == 'C5':
        return np.where(x > 0, np.interp(x, control['histogram_intensity'], control['C5']), 0.).astype(np.float32)
    gain = control['C3']['gain']
    if name == 'C4':
        by_bin = np.asarray([q['gain'] if q is not None else gain for q in control['C4']])
        gain = by_bin[np.searchsorted(control['distance_edges_m'][1:], distances, side='right')]
    elif name != 'C3':
        raise ValueError(f'Unknown intensity control: {name}')
    return np.clip(x.astype(float)*gain, 0, 1).astype(np.float32)
