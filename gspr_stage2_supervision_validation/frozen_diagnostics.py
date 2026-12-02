"""Run the P1/P2 physical interventions with one frozen checkpoint per worker."""
from pathlib import Path

import numpy as np

from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.pipeline import assert_equal, geometry, parity, supports
from gspr_joint_degradation_diagnostics.common import config as stage1_config, frame_scope
from gspr_joint_degradation_diagnostics.scoring import factorial, matched, summarize
from gspr_joint_degradation_diagnostics.v2xr_joint.analyze import P1, P2
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_joint_degradation_diagnostics.v2xr_joint.feature_diagnostics import feature_summary, fp_pairs, sample_clean
from gspr_joint_degradation_diagnostics.v2xr_joint.interventions import check_invariants, partition, prepare
from gspr_joint_degradation_diagnostics.v2xr_joint.pipeline import pairs_for

from .checkpoint_audit import set_weights
from .common import bound, checked, identity, require, seal, sources, write
from .point_metrics import collect, merge
from .preflight import UNAVAILABLE

P4A_ARMS = ('V0', 'V1', 'V2', 'V3', 'V6')
P4C_ARMS = ('V0', 'V1', 'V2', 'V3', 'V4', 'V5')


def frame(runtime, dataset, index, labels, cfg, scheme, arms, probe, smoke):
    clean = dataset.read_labelled(index, 'clean', labels['clean']['verified'])
    geo = geometry(dataset, clean)
    masks = partition(clean, geo, dataset.cfg['radius_m'])
    clean_row, clean_observer = runtime.infer(dataset, clean, clean['slots'], geo, observe=probe, fingerprint=smoke,
                                               candidate_trace=False)
    if smoke:
        parity(dataset, runtime, index, 'clean', clean, geo, clean_row)
    clean_row['timing_s'] = dict(forward=clean_row.pop('forward_seconds'))
    result = dict(clean=clean_row, frame=list(dataset.keys[index]), weather={})
    clean_support = np.asarray(supports(clean)).sum(axis=0).tolist()
    for w in ('fog', 'snow'):
        sample = dataset.read_labelled(index, w, labels[w]['verified'])
        verify_pair(clean, sample)
        if not sample['label_verified']:
            raise ValueError(f'Frozen {w} P1/P2 requires the accepted validation source labels')
        ids = [str(x['object_id']) for x in sample['fixed']]
        gt = dict(ids=ids, distance_m=np.linalg.norm(sample['corners'].mean(1), axis=1).tolist(),
                  clean_points=clean_support, weather_points=np.asarray(supports(sample)).sum(axis=0).tolist())
        rows, effects, audits, features, source = {}, {}, {}, {}, None
        for name in arms:
            print(f'  {w}/{name} {dataset.keys[index]}', flush=True)
            _, slots, audits[name] = prepare(dataset, sample, clean, geo, masks, name, smoke)
            capture = []

            def capture_gspr(_, args, output):
                arrays = [args[2], *(output[key] for key in ('point_valid_mask', 'point_reliability', 'point_uncertainty'))]
                capture.append(tuple(x.detach().cpu().numpy().copy() for x in arrays))

            hook = runtime.model.gspr.register_forward_hook(capture_gspr) if name == 'V0' else None
            try:
                row, observer = runtime.infer(dataset, sample, slots, geo, observe=probe,
                                              candidate_trace=probe, fingerprint=smoke and (name == 'V0' or name == 'V6' and len(slots) == 1))
            finally:
                if hook is not None:
                    hook.remove()
            row['timing_s'] = dict(forward=row.pop('forward_seconds'))
            rows[name] = row
            if name == 'V0':
                if smoke:
                    parity(dataset, runtime, index, w, sample, geo, row)
                if not capture and all(len(s.ids) == 0 for s in slots):
                    capacity = slots[0].ids.shape[1]
                    capture = [(np.empty((0, 4), int), np.empty((0, capacity), bool),
                                np.empty((0, capacity)), np.empty((0, capacity)))]
                measured, = capture
                source = collect(measured, sample, cfg, scheme)
                if probe:
                    pairs = pairs_for(observer, sample, geo, masks, scheme)
                    samples = sample_clean(clean_observer, pairs)
            else:
                if smoke and name == 'V6' and len(slots) == 1:
                    assert_equal(rows['V0'], row, 'V6 without an active peer')
                baseline, candidate = (matched(x, ids) for x in (rows['V0'], row))
                new, removed = fp_pairs(rows['V0'], row)
                effects[name] = dict(recovered=len(candidate-baseline), lost=len(baseline-candidate),
                    net_recovery=len(candidate)-len(baseline), new_fp=len(new), removed_fp=len(removed), net_fp=len(new)-len(removed))
            if probe:
                features[name] = feature_summary(observer, pairs, samples, dataset.cfg['feature_eps'])
        invariant = check_invariants(audits)
        result['weather'][w] = dict(frame=result['frame'], truth=gt, arms=rows, effects=effects,
                                   point=source, feature=features, invariants=invariant, protection=audits)
    return result


def reports(folder, rows, cfg, scheme, code, tag):
    from gspr_joint_degradation_diagnostics.scoring import count_scores

    weather, points = {}, {}
    bins = cfg['point_histogram_bins']
    for w in ('fog', 'snow'):
        same = [r['weather'][w] for r in rows]
        scenes = sorted({r['frame'][0] for r in same})
        scores = summarize(same, 'V0', scheme, True)
        weather[w] = dict(scores=scores, denoise=factorial(same, P1, scheme, True), target=factorial(same, P2, scheme, True),
            target_state=target_states(same), feature=[dict(frame=r['frame'], arms=r['feature']) for r in same if r['feature']])
        points[w] = dict(all=merge([r['point'] for r in same], bins),
                         scenes={s: merge([{'all': r['point']['all']} for r in same if r['frame'][0] == s], bins)['all'] for s in scenes})
    write(folder / 'DETECTION.json', dict(model=tag, code=code, frames=len(rows), weather=weather,
                                         clean=count_scores([r['clean'] for r in rows], True)))
    write(folder / 'POINT_RELIABILITY.json', dict(model=tag, weather=points))
    return ('DETECTION.json', 'POINT_RELIABILITY.json')


def target_states(rows):
    from collections import Counter

    result = {}
    for row in rows:
        gt = row['truth']
        baseline = matched(row['arms']['V0'], gt['ids'])
        for name, prediction in row['arms'].items():
            hits = matched(prediction, gt['ids'])
            for i, (clear, weather) in enumerate(zip(gt['clean_points'], gt['weather_points'], strict=True)):
                state = ('zero_weather_points' if weather == 0 else 'weather_below_clean' if weather < clear
                         else 'weather_at_least_clean')
                dest = result.setdefault(name, {}).setdefault(state, Counter())
                dest.update(targets=1, baseline_hit=int(i in baseline), arm_hit=int(i in hits),
                            recovered=int(i in hits-baseline), lost=int(i in baseline-hits))
    return {n: {s: dict(v, recovery_of_baseline_misses=v['recovered']/(v['targets']-v['baseline_hit'])
                        if v['targets'] > v['baseline_hit'] else None) for s, v in groups.items()} for n, groups in result.items()}


def run(runtime, folder, native, checkpoint, weight, cfg, code, tag, mode, resume, role, historical=None):
    if historical is not None and historical['status'] in UNAVAILABLE:
        contract = bound(folder, dict(code=code, mode=mode, model=tag, historical=historical), resume)
        if not checked(folder):
            write(folder / 'MISSING.json', historical)
            seal(folder, contract, ('MISSING.json',))
        print(f'SKIP historical checkpoint {tag} {historical["status"]}: {historical.get("reason") or historical.get("file")}', flush=True)
        return
    set_weights(runtime, checkpoint, weight)
    ds = Dataset(runtime.paths, native, runtime.hypes)
    __import__('opencood.utils.eval_utils_opv2v')
    selected, _, smoke = ds.choose()
    from gspr_context_propagation_a7.run import TRACE_FRAME

    if len(selected) != 180 or len(ds.scenes) != 6:
        raise ValueError('Stage 2 must use the same six-scene 180-frame P1/P2 selection')
    scheme = stage1_config()
    if mode == 'smoke':
        selected = sorted({*smoke, ds.keys.index(TRACE_FRAME)})
    probes = set(selected) if mode == 'smoke' else (ds.probes(selected, scheme['v2xr_probes_per_scene']) if role == 'p4c' else set())
    labels = ds.audit_source(selected, ('fog', 'snow'))
    if not all(v['verified'] for v in labels.values()):
        raise ValueError('One of the required held-out label sets failed the source audit')
    assets = [ds.keys[i] for i in selected]
    lookup = {key: i for i, key in enumerate(ds.keys)}
    arms = P4A_ARMS if role == 'p4a' else P4C_ARMS
    modules = runtime.module_audit()
    base = dict(code=code, role=role, model=tag, mode=mode, weight=weight, historical=historical, slots=list(arms),
                policy=scheme, runtime=runtime.env, native=modules, state=runtime.state, frames=[list(k) for k in assets],
                fixed=ds.pins, probes=[list(ds.keys[i]) for i in sorted(probes)], labels=labels)

    def verify():
        runtime.check_state()
        require(Path(checkpoint), weight)
        for name, sha in ds.pins.items():
            require(runtime.paths['audit'] / name, sha)
        live = runtime.module_audit()
        if any(live.get(name) != sha for name, sha in modules.items()) or sources() != code:
            raise ValueError('Frozen diagnostic runtime or Stage 2 sources changed')

    frame_scope(folder, base, assets, lambda key: ds.frame_input(lookup[key]),
        lambda key, _: frame(runtime, ds, lookup[key], labels, cfg, scheme, arms, lookup[key] in probes, mode == 'smoke'),
        lambda rows: reports(folder, rows, cfg, scheme, identity(base), tag), verify, resume)
