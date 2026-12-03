"""Fixed P4c cohort, original postprocessor, paired frozen or trained variants."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from gspr_context_propagation_a7.common import receipt
from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.pipeline import geometry
from gspr_joint_degradation_diagnostics.common import frame_scope
from gspr_joint_degradation_diagnostics.scoring import matched
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from .common import code_identity, diagnostic_identity, read, require
from .diagnostics.d1_observability import (inside, isolated_region, masks_for_counts, observability, raw_source,
                                           restricted, slot_observations)
from .diagnostics.d2_uncertainty import diagnostic, slot_tags
from .diagnostics.d4_cooperative_feedback import complement_stats


def cached(folder, assets, key, number, bound, index):
    name = f'{number:04d}.json'
    path = folder/'frames'/name
    require(path, index[name])
    return receipt(path, dict(contract=bound, frame=list(key), assets=assets))


def target_support(sample, observations):
    arrays = []
    for slot in sample['slots']:
        live = slot.ids >= 0
        points = slot.features['voxel_features'][live]
        support = np.full(len(points), -1, dtype=int)
        for rows, row in zip(inside(points, sample['corners']), observations, strict=True):
            support[rows] = np.maximum(support[rows], row['effective_retained'])
        view = np.full(live.shape, -1, dtype=int)
        view[live] = support
        arrays.append(view)
    return np.concatenate(arrays)


def strata_targets(baseline, result, ids, observations):
    a, b = (matched(row, ids) for row in (baseline, result))
    rows = {}
    for i, record in enumerate(observations):
        source = ('none' if not record['effective_retained'] else 'peer_only' if not record['ego_retained'] else
                  'complementary' if record['complement']['peer_new'] else 'ego_without_novel_peer')
        distance = ('0–30' if record['distance'] < 30 else '30–60' if record['distance'] < 60 else '60+')
        for name, group in (('slots', record['point_stratum']), ('coverage', source), ('distance', distance),
                            ('roster', len(record['vehicles'])), ('observing_cavs', record['observing_vehicles'])):
            key = f'{name}:{group}'
            params = rows.setdefault(key, dict(gt=0, baseline_tp=0, tp=0, recovered=0, lost=0))
            params['gt'] += 1
            params['baseline_tp'] += int(i in a)
            params['tp'] += int(i in b)
            params['recovered'] += int(i in b-a)
            params['lost'] += int(i in a-b)
    return rows


def d2_arms(controls):
    yield 'unit', dict(point_rule=lambda a: a.valid.to(a.r.dtype))
    for eta in (.5, .75, 1.):
        if eta == .5:
            yield 'eta_0.5', {}
        else:
            yield f'eta_{eta:g}', dict(point_rule=lambda a, eta=eta: a.floor*a.valid+(1-a.floor)*(a.br+eta*a.u))
    for key, weight in controls.items():
        yield key, dict(point_rule=lambda a, w=weight: a.r.new_tensor(w))


def d3_arms(tags, moment, seed):
    from .diagnostics.d3_pillar_encoding import shuffled

    weighted = lambda a: a.r
    yield 'weighted', dict(center_rule=weighted)
    yield 'ideal', dict(center_rule=lambda a: (a.r.new_tensor(tags) == 0).float())
    yield 'shuffled', dict(center_rule=lambda a: shuffled(a, seed))
    yield 'masked', dict(pool='masked')
    yield 'valid', dict(pool='valid')
    yield 'train_bn', dict(pool='calibrated', moments=moment)
    yield 'weighted_masked', dict(center_rule=weighted, pool='masked')


def d4_arms(cfg):
    yield 'plain_direct', dict(feedback='plain', gain=1.)
    for gain in cfg['feedback_gains']:
        yield f'plain_{gain:g}', dict(feedback='residual', gain=gain)
    for name in ('complementary', 'branch', 'random', 'occupied', 'matched'):
        yield name, dict(feedback=name, gain=.5)


def switches_for(job):
    groups = {}
    if job in ('T1', 'T3'):
        groups.update({f'without_{k}': (k,) for k in ('center', 'uncertainty', 'calibration')})
    if job in ('T2', 'T3'):
        groups.update({f'without_{k}': (k,) for k in ('complement', 'feedback', 'assembly', 'deduplicate')})
    return groups


def run_frame(runtime, ds, index, weather, label_audit, job, cfg, probe, smoke, previous=None, moment=None):
    from .diagnostics.d3_pillar_encoding import centroid_summary, padding_wins
    from .models.backbone_adapter import Adapter

    clear = ds.read_labelled(index, 'clean', label_audit['clean']['verified'])
    sample = clear if weather == 'clean' else ds.read_labelled(index, weather, label_audit[weather]['verified'])
    verify_pair(clear, sample)
    sample['pre'] = ds.pre
    geo = geometry(ds, clear)
    r, br = slot_observations(runtime, sample)
    labels = [row['slots'] for row in sample['source']]
    observations = observability(sample['corners'], sample['scans'], sample['slots'],
        [raw_source(x, src) for x, src in zip(sample['scans'], sample['source'], strict=True)], labels, r, br, geo, cfg['reliable_min'])
    ids = [str(r['object_id']) for r in sample['fixed']]
    source_origins = np.asarray([scan.matrix[:3, 3] for scan in sample['scans']])
    has_points = any(len(s.ids) for s in sample['slots'])
    tags = slot_tags(sample)
    is_train = job.startswith('T')
    data = {'source_semantics': 'V2X-R retained and simulator-added classes'}

    def infer(slots, controls, variant=None, reference=None):
        active = any(len(s.ids) for s in slots)
        adapter = Adapter(runtime.model, origins=source_origins, trace=probe and job != 'D1', train_variant=variant,
                          reference=reference, **controls)
        pooled = []
        padding = []
        with adapter if active else nullcontext():
            if active and job == 'D3':
                if controls.get('pool') in ('masked', 'valid'):
                    adapter.stack.callback(adapter.pfn.register_forward_hook(lambda m, a, y: pooled.append(y.detach())).remove)
                elif not controls:
                    adapter.stack.callback(adapter.pfn.norm.register_forward_hook(
                        lambda m, a, y: padding.append(padding_wins(y.transpose(1, 2), adapter.valid))).remove)
            row, _ = runtime.infer(ds, sample, slots, geo, candidate_trace=probe and job == 'D2', fingerprint=smoke)
        row['timing_s'] = {'forward': row.pop('forward_seconds')}
        return row, adapter, pooled, padding

    if job == 'D1' and previous:
        old = previous['clean'] if weather == 'clean' else previous['weather'][weather]['arms']['V0']
    else:
        old, base_adapter, _, padding = infer(sample['slots'], {}, job if is_train else None)
    predictions, traces = {'base': old}, {}
    if job != 'D1' and has_points:
        traces['base'] = dict(base_adapter.snapshot)
    selection, trims = {}, {}
    if job == 'D1':
        for name, select in masks_for_counts([v['effective_retained'] for v in observations]).items():
            if weather == 'clean':
                break
            if name == 'all' and previous:
                predictions[name] = previous['weather'][weather]['arms']['V4']
                selection[name] = dict(eligible=len(select), restored=len(select), origin='historical_P4c_V4')
                continue
            region, take = isolated_region(geo, sample['corners'], clear['protected'], select)
            selection[name] = dict(eligible=int(select.sum()), restored=int(take.sum()), conflicts=int((select & ~take).sum()))
            edits, trims[name] = restricted(ds, clear, sample, geo, region)
            predictions[name] = infer(edits, {})[0] if take.any() else old
    else:
        if job == 'D2' and has_points:
            controls, evidence = diagnostic(base_adapter, tags, cfg, index+cfg['seed'], target_support(sample, observations))
            data.update(evidence)
            present = matched(old, ids)
            reliable = base_adapter.r[base_adapter.valid].detach().cpu().numpy()
            source = tags[base_adapter.valid.cpu().numpy()]
            points = np.concatenate([s.features['voxel_features'][s.ids >= 0] for s in sample['slots']])
            data['weak_points_by_detection'] = []
            for i, (oid, rows) in enumerate(zip(ids, inside(points, sample['corners']), strict=True)):
                classes = {n: rows[source[rows] == k] for n,k in (('retained',0),('added',1))}
                data['weak_points_by_detection'].append(dict(target=oid, detected=i in present,
                    weak_fraction={n: float((reliable[group]<cfg['reliable_min']).mean()) if len(group) else None
                                   for n,group in classes.items()}))
            arms = list(d2_arms(controls))
        elif job == 'D2':
            arms = list(d2_arms({k: np.empty_like(tags) for k in ('retained', 'added', 'random', 'uniform')}))
            data['no_effective_points'] = True
        elif job == 'D3':
            arms = list(d3_arms(tags, moment, index+cfg['seed']))
            if has_points:
                data.update(centroid=centroid_summary(base_adapter, tags), padding=padding[0])
        elif job == 'D4':
            arms = list(d4_arms(cfg))
            data.update(complement_stats(sample, r, cfg['reliable_min']))
        else:
            arms = [(name, dict(switches=switches)) for name, switches in switches_for(job).items()]
            traces['base'] = dict(base_adapter.snapshot)
        pooled = None
        for name, controls in arms:
            if not has_points:
                predictions[name] = old
                continue
            if name == 'random' and job == 'D4':
                controls = dict(controls, seed=cfg['seed']+index)
            row, adapter, pools, _ = infer(sample['slots'], controls, job if is_train else None, base_adapter.samples)
            predictions[name], traces[name] = row, dict(adapter.snapshot)
            if (job == 'D2' and name == 'eta_0.5') or (job == 'D4' and name == 'plain_0'):
                if any(row[k] != old[k] for k in ('matches', 'boxes', 'scores')) or (smoke and row['tensor_hashes'] != old['tensor_hashes']):
                    raise ValueError(f'{job} off-path equivalent arm changed the native outputs')
            if job == 'D3' and name == 'masked':
                pooled = pools[0]
            if job == 'D3' and name == 'valid':
                diff = (pooled - pools[0]).abs().max()
                data['masked_vs_valid_pfn_max_abs'] = float(diff)
                if not runtime.torch.allclose(pooled, pools[0], atol=1e-5, rtol=1e-5):
                    raise ValueError('Masked and separately normalized valid slots are not numerically equivalent')
        if job == 'D2' and probe:
            fields = ('stage', 'best_raw_iou', 'best_eligible_score', 'best_overlap_score', 'matched_iou', 'matched_score')
            data['detection_score_and_overlap'] = {name: {oid: {k: row.get(k) for k in fields}
                                                          for oid,row in prediction.get('targets', {}).items()}
                                                   for name,prediction in predictions.items()}
        if smoke and is_train and has_points:
            disabled = tuple(k for k in ('center', 'uncertainty', 'calibration', 'assembly'))
            row, _, _, _ = infer(sample['slots'], {'switches': disabled}, job)
            recovered, _, _, _ = infer(sample['slots'], {})
            if row['tensor_hashes'] != recovered['tensor_hashes']:
                raise ValueError('All switches off failed exact native output parity')
    stratified = {name: strata_targets(old, row, ids, observations) for name, row in predictions.items()}
    predictions = {name: {k: v for k,v in row.items() if k in ('matches','timing_s','targets')} for name,row in predictions.items()}
    return dict(ids=ids, observations=observations, arms=predictions, layer_statistics=traces,
                diagnostic=data, stratified=stratified, selection=selection, trimmed=trims)


def run(runtime, native, historical, cfg, folder, job, mode, code, resume, checkpoint=None, moment=None, calibration=None):
    from .models.backbone_adapter import add_modules
    from .summaries import publish_job

    if job.startswith('T'):
        add_modules(runtime.model, job)
        runtime.model.to(runtime.device).requires_grad_(False).eval()
    else:
        checkpoint = dict(path=historical['s1'], sha=historical['s1_sha256'])
    set_weights(runtime, checkpoint['path'], checkpoint['sha'])
    ds = Dataset(runtime.paths, native, runtime.hypes)
    __import__('opencood.utils.eval_utils_opv2v')
    native_runtime = runtime.module_audit()
    required = ('point_pillar_intermediate', 'common_modules.pillar_vfe', 'common_modules.att_bev_backbone',
                'common_modules.self_attn')
    for suffix in required:
        name = 'opencood.models.'+suffix
        if native_runtime.get(name) != historical['official_modules'][name]:
            raise ValueError(f'Official model source differs from P4c: {name}')
    selected, _, short = ds.choose()
    keys = [ds.keys[i] for i in selected]
    if [list(x) for x in keys] != historical['frames'] or ds.pins != historical['fixed']:
        raise ValueError('Native validation cohort or GT differs from P4c')
    positions = {key: i for i, key in enumerate(keys, 1)}
    if mode == 'smoke':
        subset = set(short)
        selected = [i for i in selected if i in subset] or selected[:3]
    assets = [ds.keys[i] for i in selected]
    label = ds.audit_source(selected, ('fog', 'snow'))
    if not all(v['verified'] for v in label.values()):
        raise ValueError('Verified held-out source labels are required')
    lookup = dict(zip(assets, selected, strict=True))
    probes = {tuple(x) for x in historical['probes']}
    if mode == 'pilot' and job in ('D2','D3','D4'):
        assets.sort(key=lambda key: (key not in probes, positions[key]))
    history = Path(historical['eval_folder'])
    parent = read(history/'CONTRACT.json')['id']
    index = read(history/'RESULT_INDEX.json')
    request = dict(code=diagnostic_identity(code, job), job=job, mode=mode, checkpoint=checkpoint, frames=[list(x) for x in assets],
                   fixed=ds.pins, runtime=runtime.env, calibration=calibration, label=label, parent=parent)

    def compute(key, hashes):
        previous = cached(history, hashes, key, positions[key], parent, index) if job == 'D1' else None
        observation = mode == 'smoke' or (job in ('D2', 'D3', 'D4') and key in probes)
        return dict(frame=list(key), by_weather={w: run_frame(runtime, ds, lookup[key], w, label, job, cfg, observation,
                                                              mode == 'smoke', previous, moment) for w in ('clean', 'fog', 'snow')})

    def verify():
        runtime.check_state()
        require(Path(checkpoint['path']), checkpoint['sha'])
        live = runtime.module_audit()
        if any(live.get(name) != value for name, value in native_runtime.items()) or code_identity() != code:
            raise ValueError('Official model sources changed during inference')

    frame_scope(folder, request, assets, lambda f: ds.frame_input(lookup[f]), compute,
                lambda rows: publish_job(folder, sorted(rows, key=lambda r: positions[tuple(r['frame'])]), job, True, calibration), verify, resume)
