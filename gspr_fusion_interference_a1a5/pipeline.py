"""Paired A0/opportunity pass followed by batched-in-memory fusion replay."""
from collections import Counter

import numpy as np

from .common import names_for
from .dataset_adapter import input_audit, verify_pair
from .matched_controls import build, match
from .observation_states import audit, coarse_coverage, distances, grid, ordinary, states, target_strata
from .reference.common import array_sha, receipt
from scorw_diagnostics.core import identity, write


def input_pair(dataset, index, weathers, labels):
    inputs = {w: dataset.read_labelled(index, w, labels[w]['verified']) for w in ('clean', *weathers)}
    for w in weathers:
        verify_pair(inputs['clean'], inputs[w])
    return inputs


def capture_record(layers, probe):
    records = []
    for layer in layers:
        info = dict(shape=list(layer.x.shape), before_fusion_sha256=array_sha(layer.x.cpu().numpy()),
                    native_fusion_sha256=array_sha(layer.output.cpu().numpy()))
        if probe:
            count = len(layer.z)
            stride_width = layer.shape[1]
            points = np.unique(np.r_[np.linspace(0, count-1, min(4, count), dtype=int),
                                     layer.norms().max(axis=1).argmax()])
            info['feature_probe'] = dict(yx=np.column_stack((points//stride_width, points%stride_width)).tolist(),
                                         values=layer.z[points.tolist()].cpu().tolist())
        records.append(info)
    return records


def collect_baseline(runtime, dataset, inputs, cfg, smoke, probe):
    by_weather = {}
    clean, low, step = grid(inputs['clean'], dataset.pre)
    for weather, item in inputs.items():
        try:
            row, layers = runtime.baseline(dataset, item, verify_full=smoke)
        except ValueError as exc:
            scene, stamp = dataset.keys[item['index']]
            raise ValueError(f'A0/{weather} {scene}/{stamp}: {exc}') from exc
        footprints = capture_record(layers, probe)
        measured, _low, _step = grid(item, dataset.pre) if weather != 'clean' else (clean, low, step)
        verified = item['label_verified']
        grid_shape = clean['slots'].shape
        native = states(clean, measured, 1, verified, cfg)
        observation = {'1': audit(native)}
        for stride in runtime.strides:
            coarse = states(clean, measured, stride, verified, cfg)
            observation[str(stride)] = audit(coarse, coarse_coverage(native, coarse, stride, grid_shape, verified))
        by_weather[weather] = dict(A0=row, fingerprints=footprints, input=input_audit(item),
            source_verified=verified, input_xyz_sha256=item['input_sha'],
            physical_slot_sha256=item['slot_input_sha256'],
            observation=observation, target_states=target_strata(item, native, low, step, grid_shape[1:]))
        if weather == 'clean' and native['missing'].any():
            raise ValueError('Clean–Clean has a nonempty weather-loss mask')
        if weather == 'clean':
            # An empty actual plan exercises the same production replay as edited runs.
            plans = {i: build('A1', np.zeros(layer.z.shape[:2], dtype=bool),
                     np.zeros(layer.z.shape[:2], dtype=bool), np.zeros(layer.z.shape[:2], dtype=int))
                     for i, layer in enumerate(layers)}
            test = runtime.intervention(dataset, item, 'A1', plans, layers, verify_full=smoke)
            if any(row['tensor_hashes'][k] != v for k, v in test['tensor_hashes'].items()):
                raise ValueError('Clean empty plans altered native outputs')
    return by_weather


def opportunities(rows):
    result = {}
    for weather in rows[0]['weather']:
        counts, missed, per_scene, by_stride = Counter(), Counter(), {}, {}
        for item in rows:
            row = item['weather'][weather]
            for stride, values in row['observation'].items():
                scale = by_stride.setdefault(stride, {})
                for name, measure in values.items():
                    scale.setdefault(name, Counter()).update({k: measure[k] for k in ('source_cells', 'cells')})
            hits = {str(p['object_id']) for p in row['A0']['matches']['0.7']['pairs']}
            scene = per_scene.setdefault(item['scene'], Counter())
            for oid, labels in row['target_states'].items():
                counts['targets'] += 1
                is_missed = oid not in hits
                missed['targets'] += is_missed
                scene['missed_targets'] += is_missed
                for k, value in labels.items():
                    if isinstance(value, bool):
                        counts[k] += value
                        missed[k] += is_missed and value
                        scene[f'missed_{k}'] += is_missed and value
        result[weather] = dict(all_targets=dict(counts), A0_missed_targets=dict(missed), by_scene=per_scene,
            observation_by_stride=by_stride,
            proportion_among_missed={k: v/missed['targets'] if missed['targets'] else None
                                      for k, v in missed.items() if k != 'targets'})
    return result


def run_weather(runtime, dataset, sample, clean_grid, operators, cfg, index, weather, probe, baseline, smoke, checked):
    a0, layers = runtime.baseline(dataset, sample, trace=False)
    if (a0['tensor_hashes'] != baseline['A0']['tensor_hashes'] or capture_record(layers, probe) != baseline['fingerprints']
            or sample['slot_input_sha256'] != baseline['physical_slot_sha256']):
        raise ValueError('Re-read A0 and its single-car features differ from the opportunity pass')
    measured, low, step = grid(sample, dataset.pre)
    plans, audits = {}, {}
    for i, (stride, layer) in enumerate(zip(runtime.strides, layers, strict=True)):
        h, w = measured['slots'].shape[1:]
        if layer.shape != (h//stride, w//stride):
            raise ValueError('Observed live BEV shape does not align with the stock stride and voxel grid')
        row = states(clean_grid, measured, stride, sample['label_verified'], cfg)
        weak, support, counts = ordinary(measured, stride, cfg)
        distance = distances(layer.shape, stride, low, step, sample)
        norms = layer.norms()
        for operator in operators:
            regular = build(operator, weak, support, counts, preserve_sparse=True)
            main = build(operator, row['eligible'], row['support'], row['usable'])
            parts = {operator: main, f'A5_{operator}_full': regular}
            acts = [(f'A4_{operator}_{seed}', seed) for seed in cfg['random_seeds']]
            acts.append((f'A5_{operator}_matched', None))
            for name, seed in acts:
                rng = None if seed is None else np.random.SeedSequence([seed, index, stride, int(operator[1]), 0 if weather == 'fog' else 1])
                parts[name], info = match(operator, main, row['physical'], distance, norms, support,
                                          regular if seed is None else None, cfg, rng)
                audits.setdefault(name, {})[str(stride)] = info
            for name, plan in parts.items():
                plans.setdefault(name, {})[i] = plan
    out = {}
    for operator in operators:
        for name in names_for(operator, cfg):
            active = any(p.mask.any() for p in plans[name].values())
            validation = (weather, operator)
            check = smoke and name == operator or (name == operator and active and validation not in checked)
            out[name] = runtime.intervention(dataset, sample, operator, plans[name], layers, verify_full=check)
            if check and active:
                checked.add(validation)
            if len(sample['slots']) == 1 or not active:
                if any(a0['tensor_hashes'][k] != v for k, v in out[name]['tensor_hashes'].items()):
                    raise ValueError('Single-vehicle or empty mask changed a native head')
        if probe:
            for i, stride in enumerate(runtime.strides):
                name = f'{operator}_scale_{stride}'
                out[name] = runtime.intervention(dataset, sample, operator, {i: plans[operator][i]}, layers)
    return dict(arms=out, control_matching=audits)


def execute(runtime, dataset, cfg, target, bind, indices, probes, weather_arms, labels, mode):
    weathers = tuple(sorted(weather_arms))
    observed, keys = [], {}
    for n, index in enumerate(indices, 1):
        scene, stamp = dataset.keys[index]
        print(f'START A0/observations {n}/{len(indices)} {scene}/{stamp}', flush=True)
        key = identity(dict(run=bind, index=index, frame=[scene, stamp], files=dataset.frame_input(index)))
        keys[index] = key
        path = target / 'a0_frames' / f'{index:04d}.json'
        if path.exists():
            row = receipt(path, key)
        else:
            inputs = input_pair(dataset, index, weathers, labels)
            row = dict(index=index, scene=scene, stamp=stamp,
                       weather=collect_baseline(runtime, dataset, inputs, cfg, mode == 'smoke', index in probes))
            receipt(path, key, row)
        observed.append(row)
        print(f'PASS A0/observations {n}/{len(indices)} {scene}/{stamp}', flush=True)
    early = opportunities(observed)
    write(target / 'OBSERVATION_OPPORTUNITIES_BEFORE_INTERVENTIONS.json', early)
    print(f'PASS opportunities computed before intervention pass: {target}', flush=True)

    interventions, checked = [], set()
    for n, row in enumerate(observed, 1):
        index = row['index']
        key = keys[index]
        path = target / 'intervention_frames' / f'{index:04d}.json'
        if key != identity(dict(run=bind, index=index, frame=[row['scene'], row['stamp']], files=dataset.frame_input(index))):
            raise ValueError('Validation assets changed between passes')
        if path.exists():
            result = receipt(path, key)
            checked.update(map(tuple, result['full_forward_verified']))
        else:
            inputs = input_pair(dataset, index, weathers, labels)
            clean, _, _ = grid(inputs['clean'], dataset.pre)
            by_weather = {}
            for w in weathers:
                print(f'START {mode} {w} intervention {n}/{len(indices)} {row["scene"]}/{row["stamp"]}', flush=True)
                by_weather[w] = run_weather(runtime, dataset, inputs[w], clean, weather_arms[w], cfg,
                    index, w, index in probes, row['weather'][w], mode == 'smoke', checked)
            result = dict(weather=by_weather, full_forward_verified=sorted([list(entry) for entry in checked]))
            receipt(path, key, result)
        interventions.append(result)
        print(f'PASS {mode} intervention frame {n}/{len(indices)} {row["scene"]}/{row["stamp"]}', flush=True)
    return observed, interventions, early, checked
