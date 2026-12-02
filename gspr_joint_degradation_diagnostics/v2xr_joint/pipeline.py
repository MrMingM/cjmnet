"""Share each paired V2X-R read across all target and background conditions."""
import numpy as np

from gspr_context_propagation_a7.background_interventions import changed_cells
from gspr_context_propagation_a7.common import array_sha
from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.feature_hooks import compare
from gspr_context_propagation_a7.pipeline import assert_equal, geometry, parity, supports
from gspr_context_propagation_a7.propagation_diagnostics import lock_target_reliability, scale_patch, scatter_background
from gspr_fusion_interference_a1a5.dataset_adapter import input_audit

from ..p0_report_audit import trace_note
from ..scoring import matched
from .feature_diagnostics import (boundary_audit, competition, feature_summary, fp_pairs, pack_clean,
                                  quantiles, sample_clean, sampled_pairs, unpack_clean)
from .interventions import ARMS, check_invariants, partition, prepare, split_rows


def point_summary(scans, slots, observer, geo, masks):
    result = []
    for i, (scan, slot) in enumerate(zip(scans, slots, strict=True)):
        coords = slot.features['voxel_coords']
        obs = observer.coords[:, 0] == i
        item = dict(cav=scan.cav, regions={})
        for name, raw, region in zip(('T', 'B', 'U'), split_rows(geo, masks, scan.points), masks, strict=True):
            loc = region[coords[:, 1], coords[:, 2]]
            valid = observer.point_valid[obs][loc]
            point = observer.points[obs][loc][valid]
            item['regions'][name] = dict(physical=int(raw.sum()), effective=int(valid.sum()), eligible_cells=int(region.sum()),
                 occupied_cells=int(loc.sum()), per_occupied_cell=quantiles(slot.features['voxel_num_points'][loc]),
                 raw_intensity=quantiles(scan.points[raw, 3]), effective_intensity=quantiles(slot.features['voxel_features'][loc][valid, 3]),
                 reliability=quantiles(point[:, 0]), uncertainty=quantiles(point[:, 1]))
        result.append(item)
    return result


def pairs_for(observer, sample, geo, masks, cfg):
    result = dict(pillar=sampled_pairs(geo, masks, sample['slots'], sample['scans'], 1, cfg))
    for tag, maps in observer.maps.items():
        if tag not in ('fusion_final', 'head_cls') and not tag.startswith(('attfusion_', 'backbone_')):
            continue
        stride = geo.protected.shape[0] // maps.shape[-2]
        if (maps.shape[-2]*stride, maps.shape[-1]*stride) != geo.protected.shape:
            raise ValueError(f'Feature-grid registration differs for {tag}')
        result[tag] = sampled_pairs(geo, masks, sample['slots'], sample['scans'], stride, cfg,
                                    observer.anchors if tag == 'head_cls' else None, not tag.startswith('backbone_'))
    return result


def path_probe(runtime, dataset, sample, geo, region, observers, slots, changed):
    a, b = observers['V0'], observers['V2']
    if not len(a.coords) or not len(b.coords):
        return dict(skip='At least one of V0 or V2 has no physical voxels'), {}
    output, predictions = {}, {}

    def observe(name, hook, inputs, change):
        row, found = runtime.infer(dataset, sample, inputs, geo, hooks=(hook,), observe=True)
        predictions[name] = row
        value = compare(found, a, geo, runtime.strides, change, dataset.cfg, inputs, slots['V0'])
        output[name] = trace_note({'features': {'A0': value}})
        return found

    output['D1'] = trace_note({'features': {'A0': compare(b, a, geo, runtime.strides, changed, dataset.cfg, slots['V2'], slots['V0'])}})
    hook = lock_target_reliability(runtime, geo, a, b, slots['V0'], slots['V2'])
    d2 = observe('D2', hook, slots['V2'], changed)
    aa, bb = (geo.protected[obs.coords[:, 2], obs.coords[:, 3]] for obs in (a, d2))
    if not np.array_equal(a.points[aa, :, 0], d2.points[bb, :, 0]):
        raise ValueError('D2 failed the protected reliability identity')
    del d2
    delta = (a.maps['scatter'] != b.maps['scatter']).any(1) & region[None]
    d3 = observe('D3', scatter_background(runtime, geo, region, a, b), slots['V0'], delta)
    if not np.array_equal(d3.maps['scatter'][..., geo.protected], a.maps['scatter'][..., geo.protected]):
        raise ValueError('D3 modified target Scatter')
    del d3
    for i, _ in enumerate(runtime.strides):
        for role, owners in [('ego', [0]), ('peer', list(range(1, len(slots['V0']))))]:
            if not owners:
                continue
            for route in ('fusion', 'continuation'):
                if route == 'continuation' and i == len(runtime.strides)-1:
                    continue
                name = f'D4_{route}_{role}_s{i+1}'
                current = observe(name, scale_patch(runtime, geo, i, owners, b, route), slots['V0'], changed)
                invariant = [f'backbone_{k}' for k in range(len(runtime.strides)) if (k != i if route == 'fusion' else k <= i)]
                if any(not np.array_equal(current.maps[t], a.maps[t]) for t in invariant):
                    raise ValueError(f'{name} changed a separate single-car route')
                output[name]['checked_unchanged_layers'] = invariant
                del current
    return output, predictions


def core_arms(task, probe, peer_only):
    if peer_only:
        return ('V0', 'V1', 'V6', 'V7')
    if task == 'p1':
        return ('V0', 'V1', 'V2', 'V3', 'V6', 'V7') if probe else ('V0', 'V1', 'V2', 'V3')
    if task == 'p2':
        return ('V4', 'V5')
    return tuple(ARMS)[:8 if probe else 6]


def frame(runtime, dataset, index, labels, cfg, scoped_weather, probe, smoke, peer_only=False,
          task='v2xr', shared=None):
    clean = dataset.read_labelled(index, 'clean', labels['clean']['verified'])
    geo = geometry(dataset, clean)
    radius = dataset.cfg['radius_m']
    masks = partition(clean, geo, radius)
    result = dict(frame=list(dataset.keys[index]), weather={})
    owner_frame = None
    if task != 'p2':
        clean_row, clean_obs = runtime.infer(dataset, clean, clean['slots'], geo, observe=probe,
                                             fingerprint=smoke, candidate_trace=probe)
        if smoke:
            parity(dataset, runtime, index, 'clean', clean, geo, clean_row)
        clean_row['timing_s'] = {'forward': clean_row.pop('forward_seconds')}
        result['clean'] = clean_row
    for weather in scoped_weather:
        print(f'START {weather} paired conditions {dataset.keys[index]}', flush=True)
        sample = dataset.read_labelled(index, weather, labels[weather]['verified'])
        verify_pair(clean, sample)
        gt = sample['fixed']
        ids = [str(v['object_id']) for v in gt]
        truth = dict(ids=ids, distance_m=np.linalg.norm(sample['corners'].mean(1), axis=1).tolist(),
                     weather_points=np.asarray(supports(sample)).sum(axis=0).tolist())
        names = [n for n in core_arms(task, probe, peer_only) if not ARMS[n][0] or sample['label_verified']]
        arms, observations, slots, audits, effects = {}, {}, {}, {}, {}
        contrasts, boundaries, path_audit, pending = {}, {}, {}, {}
        pairs = clean_samples = change_v2 = None
        partition_audit = dict(cells=[int(m.sum()) for m in masks], sha256=array_sha(*masks))

        def diagnose(name, scans, native, row, obs):
            change = None
            if name != 'V0':
                before, after = (matched(v, ids) for v in (arms['V0'], row))
                new, removed = fp_pairs(arms['V0'], row)
                effects[name] = dict(recovered=len(after-before), lost=len(before-after), net_recovery=len(after)-len(before),
                                     new_fp=len(new), removed_fp=len(removed), net_fp=len(new)-len(removed))
                base = slots.get('V0', sample['slots'])
                change = np.stack([changed_cells(a, b, geo)[0] for a, b in zip(base, native, strict=True)])
                boundaries[name] = boundary_audit(geo, masks, change.any(axis=0), arms['V0'], row, new, removed, cfg, radius)
            if probe:
                contrasts[name] = dict(points=point_summary(scans, native, obs, geo, masks),
                                       layers=feature_summary(obs, pairs, clean_samples, dataset.cfg['feature_eps']),
                                       competitor_score_gaps=competition(row, sample))
            return change

        for name in names:
            print(f'  START {weather}/{name}', flush=True)
            scans, native, audits[name] = prepare(dataset, sample, clean, geo, masks, name, smoke)
            if name in ('V0', 'V2'):
                slots[name] = native
            row, obs = runtime.infer(dataset, sample, native, geo, observe=probe,
                                     fingerprint=smoke, candidate_trace=probe)
            arms[name] = row
            row['timing_s'] = {'forward': row.pop('forward_seconds')}
            if task == 'p2':
                pending[name] = scans, native, row, obs
                continue
            if name == 'V0':
                if smoke:
                    parity(dataset, runtime, index, weather, sample, geo, row)
                if probe:
                    pairs = pairs_for(obs, sample, geo, masks, cfg)
                    clean_samples = sample_clean(clean_obs, pairs)
            change = diagnose(name, scans, native, row, obs)
            if probe and name in ('V0', 'V2'):
                observations[name] = obs
                if name == 'V2':
                    change_v2 = change
            if smoke and name == 'V6' and len(native) == 1:
                assert_equal(arms['V0'], row, 'V6 on a single active vehicle')
        source = input_audit(sample)
        if task == 'p2':
            if owner_frame is None:
                owner_frame, checksum = shared()
                result.update(clean=owner_frame['clean'], shared_p1_frame_sha256=checksum)
            baseline = owner_frame['weather'][weather]
            if (truth != baseline['truth'] or source != baseline['source'] or partition_audit != baseline['partition']):
                raise ValueError(f'P1 and P2 have different same-frame {weather} inputs or target masks')
            for name in ('V0', 'V2'):
                arms[name], audits[name] = baseline['arms'][name], baseline['protection'][name]
                if probe:
                    contrasts[name] = baseline['contrasts'][name]
            effects['V2'], boundaries['V2'] = baseline['effects']['V2'], baseline['boundaries']['V2']
            if probe:
                pairs, clean_samples = unpack_clean(baseline['shared_clean'])
            for name, args in pending.items():
                diagnose(name, *args)
        invariant = check_invariants(audits)
        if probe and 'V2' in observations:
            path_audit, variants = path_probe(runtime, dataset, sample, geo, masks[1], observations, slots, change_v2)
            for n, row in variants.items():
                row['timing_s'] = {'forward': row.pop('forward_seconds')}
                arms[n] = row
        weather_row = dict(frame=result['frame'], truth=truth, arms=arms, effects=effects, protection=audits,
                         source=source, invariant=invariant, contrasts=contrasts, boundaries=boundaries,
                         propagation=path_audit, partition=partition_audit)
        if task == 'p1' and probe and not peer_only:
            weather_row['shared_clean'] = pack_clean(pairs, clean_samples)
        result['weather'][weather] = weather_row
        print(f'PASS {weather} paired conditions {dataset.keys[index]}', flush=True)
    return result
