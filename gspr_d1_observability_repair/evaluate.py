"""One paired frame read, inherited scoring, and independent R/S detector inputs."""
from collections import Counter
from pathlib import Path

import numpy as np

from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.model_adapter import Runtime
from gspr_context_propagation_a7.pipeline import geometry
from gspr_evidential_geometry_cooperation.diagnostics.d1_observability import slot_observations
from gspr_joint_degradation_diagnostics.common import frame_scope
from gspr_joint_degradation_diagnostics.scoring import matched
from gspr_joint_degradation_diagnostics.v2xr_joint.interventions import partition, prepare
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from .analyze import publish
from .common import Archive, REPO, WEATHERS, read, require, source_identity
from .identity_adapter import Dataset, reconcile
from .interventions import content_sha, edit, slot_difference
from .observability import annotate, donor_grid, observed, strata
from .protection_repair import Protection
from .spatial_degradation import spatial


def prediction_equal(a, b):
    return all(a[k] == b[k] for k in ('boxes','scores','matches','none'))


def subsets(protection, observed_rows, donors):
    plans = {}
    donors = {i for i, mask in enumerate(protection.target) if (mask & donors).any()}
    for arm, flags in strata(observed_rows).items():
        desired = set(np.flatnonzero(flags).tolist())
        _, identity_accepted, blocked = protection.select(desired)
        missing = set(identity_accepted)-donors
        region, targets, propagation = protection.select(set(identity_accepted)-missing)
        reasons = blocked | {i:'no_clear_donor' for i in missing} | propagation
        plans[arm] = (region, targets, dict(eligible=len(desired), identity_protection_accepted=len(identity_accepted),
            with_clear_reference=len(desired & donors), accepted=len(targets), eligible_legacy_self_overlap=sum(protection.self_overlap_legacy[i] for i in desired),
            legacy_replay_restored=protection.legacy_count(desired),
            excluded=dict(Counter(reasons.values())), accepted_ids=[protection.ids[i] for i in targets],
            excluded_ids={protection.ids[i]: why for i,why in reasons.items()}))
    return plans


def compute(runtime, ds, index, label, cfg, archived, old, smoke):
    clear = ds.read_labelled(index, 'clean', label['clean']['verified'])
    geo = geometry(ds, clear)
    ids, groups, unknown, decisions = reconcile(clear['fixed'], clear['corners'], clear['annotations'], cfg['identity'])
    protection = Protection(geo, ids, clear['corners'], groups, unknown, decisions,clear['protected'])
    v4_masks = partition(clear, geo, ds.cfg['radius_m'])
    expected_union = np.logical_or.reduce(protection.target) if ids else np.zeros_like(geo.protected)
    if not np.array_equal(v4_masks[0], expected_union):
        raise ValueError('Replacement ROI departed from the registered historical V4 target union')
    donor = annotate(clear)
    available = donor_grid(donor,geo)
    rows = {}
    for w in WEATHERS:
        sample = ds.read_labelled(index, w, label[w]['verified'])
        verify_pair(clear, sample)
        previous = archived['weather'][w]
        if ids != previous['truth']['ids']:
            raise ValueError('Historical P4c target ID or order differs')
        baseline, v4 = (previous['arms'][name] for name in ('V0','V4'))
        matched_base = matched(baseline,ids)
        current = annotate(sample)
        sample['pre'] = ds.pre
        r, b = slot_observations(runtime, sample)
        obs = observed(current,r,b,sample['corners'],ids,cfg['reliability_threshold'])
        arms, interventions = {'R0': baseline, 'S0': baseline, 'V4_history': v4}, {}

        def infer(slots):
            result, _ = runtime.infer(ds,sample,slots,geo,candidate_trace=False)
            result['timing_s'] = {'forward': result.pop('forward_seconds')}
            return result

        if smoke and not prediction_equal(infer(sample['slots']),baseline):
            raise ValueError(f'Live smoke baseline differs from archived V0: {ds.keys[index]}/{w}')
        plans = subsets(protection,obs,available)
        for current_arm, original_arm in [('Rzero','zero'),('Rpositive','positive'),('R3','at_least_3'),('Rsparse','sparse_1_20')]:
            counters = plans[current_arm][2]
            past = old['by_weather'][w]['selection'][original_arm]
            counters['historical_restored'] = past['restored']
            counters['legacy_replay_matches_history'] = past['restored'] == counters['legacy_replay_restored'] and past['eligible'] == counters['eligible']
        inference_cache = {}

        def restoration(arm, region, select, selection, owners=None):
            slots, audit, packed = edit(ds,geo,donor,current,region,select,owners)
            changes = any(row['input_changed'] for row in audit)
            content = any(row['modified_pillars'] for row in audit)
            signature = tuple(row['slot_order_sha256'] for row in audit)
            performed = changes and signature not in inference_cache
            if performed:
                inference_cache[signature] = infer(slots)
            result = inference_cache[signature] if changes else baseline
            transitions = matched(result,ids)
            arms[arm] = result
            interventions[arm] = dict(**selection, per_vehicle=audit, input_changed=changes, effective_content_changed=content,
                raw_changed=any(row['raw_changed'] for row in audit), inference_executed=performed,
                shared_prediction_cache=changes and not performed, reused_baseline=not changes,
                prediction_changed=not prediction_equal(baseline,result), recovered=len(transitions-matched_base), harmed=len(matched_base-transitions))
            return slots, packed

        for arm, (roi, select, counters) in plans.items():
            outputs = restoration(arm, [roi]*len(current), select, counters)
            if arm == 'Rall':
                all_slots, points = outputs
        positive_region, positive, _ = plans['Rpositive']
        counts, masks, owners = spatial(donor,current,geo,sample['corners'],obs,set(positive),positive_region,matched_base,
                                        cfg['sparse_ratio_report'],protection.group)
        for arm in ('S1','S2','S3'):
            used = sorted({i for car in owners[arm] for group in car.values() for i in group})
            restoration(arm, masks[arm], used, dict(eligible=len(positive), accepted=len(used),
                        eligible_sensor_columns=sum(int(x.sum()) for x in masks[arm])), owners[arm])
        scans, native, region_audit = prepare(ds,sample,clear,geo,v4_masks,'V4',False)
        if any(live['regions'] != past['regions'] for live,past in zip(region_audit,previous['protection']['V4'],strict=True)):
            raise ValueError(f'Live V4 raw/slot regions differ from archived V4 receipts: {ds.keys[index]}/{w}')
        if smoke and not prediction_equal(infer(native),v4):
            raise ValueError(f'Live smoke V4 differs from archived V4: {ds.keys[index]}/{w}')
        parity = []
        same_scope = bool(np.array_equal(plans['Rall'][0],v4_masks[0]))
        for orig, (cloud, tags), native_slot, current_slot in zip(scans,points,native,all_slots,strict=True):
            raw_same = content_sha(orig.points) == content_sha(cloud)
            if same_scope and not raw_same:
                raise ValueError('Identical historical V4 scope did not produce identical point content')
            slot_diff = slot_difference(native_slot,current_slot)
            parity.append(dict(cav=orig.cav, same_point_multiset=raw_same,
                same_point_order=bool(np.array_equal(orig.points,cloud) and np.array_equal(orig.ids,tags)),
                v4_filtered_points=len(orig.points), repaired_filtered_points=len(cloud),
                v4_effective_points=int((native_slot.ids >= 0).sum()), repaired_effective_points=int((current_slot.ids >= 0).sum()),
                slot_change_with_equal_points=raw_same and bool(slot_diff['missing_pillars']+slot_diff['changed_payload_pillars']), **slot_diff))
        compact = {n: {k:p[k] for k in ('matches','timing_s')} for n,p in arms.items()}
        rows[w] = dict(arms=compact, interventions=interventions, observations=obs, spatial=counts,
                       parity=dict(compared=parity, target_columns_v4=int(v4_masks[0].sum()),
                           target_columns_repaired=int(plans['Rall'][0].sum()),
                           repaired_scope_equal_v4=same_scope,
                           same_predictions=prediction_equal(arms['Rall'],v4), voxel_total_cap=int(ds.pre.max_voxels),
                           range_min=geo.low.tolist(), range_max=(geo.low+geo.step*geo.grid).tolist(), checked_historical_protection_receipts=True,
                           live_v0_v4_predictions_checked=smoke))
    return dict(frame=list(ds.keys[index]), identity=decisions, target_ids=ids, weather=rows)


def run(root, cfg, history, code, mode, resume):
    paths = {k: Path(v) for k,v in history['paths'].items()}
    native = read(REPO/'gspr_context_propagation_a7/config.json')
    runtime = Runtime(paths,native)
    set_weights(runtime,history['checkpoint'],history['weight_sha256'])
    if runtime.state != history['state'] or {k:v for k,v in runtime.env.items() if k != 'gpu'} != {k:v for k,v in history['runtime'].items() if k != 'gpu'}:
        raise ValueError('Live frozen state or runtime environment differs from P4c')
    ds = Dataset(paths,native,runtime.hypes)
    __import__('opencood.utils.eval_utils_opv2v')
    selected, _, _ = ds.choose()
    all_keys = [ds.keys[i] for i in selected]
    fixed_targets = sum(len(ds.frames[i]['conditions']['clean']['final_gt']) for i in selected)
    if list(map(list,all_keys)) != history['frames'] or fixed_targets != 1200 or ds.pins != history['fixed']:
        raise ValueError('Live validation cohort or fixed 1200 targets differ')
    if mode == 'smoke':
        scenes = {}
        for i in selected:
            scenes.setdefault(ds.keys[i][0],[]).append(i)
        selected = [values[len(values)//2] for values in scenes.values()][:cfg['smoke_frames']]
    keys = [ds.keys[i] for i in selected]
    labels = ds.audit_source(selected,WEATHERS)
    if not all(x['verified'] for x in labels.values()) or (mode == 'pilot' and labels != history['labels']):
        raise ValueError('Weather source labels differ from P4c')
    archive = Archive(Path(history['p4c']))
    prior = Archive(Path(history['old_d1']))
    indices = dict(zip(keys,selected,strict=True))
    historical_index = {k:i for i,k in enumerate(all_keys)}
    def verify():
        runtime.check_state()
        require(Path(history['checkpoint']),history['weight_sha256'])
        require(root/'OLD_D1_FAILURE_AUDIT.json',history['old_audit_sha256'])
        if (archive.sha != history['p4c_archive'] or prior.sha != history['old_archive'] or source_identity() != code or
                Archive(archive.folder).sha != archive.sha or Archive(prior.folder).sha != prior.sha):
            raise ValueError('Immutable source or historical archive changed')
        live = runtime.module_audit()
        if any(live.get(k) != value for k,value in history['native'].items()):
            raise ValueError('Live official OpenCOOD source hashes differ from P4c')

    # Per-receipt file hashes bind YAML and point clouds before use.
    request = dict(code=code, mode=mode, frames=[list(k) for k in keys], history=history, runtime=runtime.env, labels=labels)
    frame_scope(root/mode,request,keys,lambda k: ds.frame_input(indices[k]),
                lambda k, assets: compute(runtime,ds,indices[k],labels,cfg,archive.frame(historical_index[k],k,assets),
                                          prior.frame(historical_index[k],k,assets),mode=='smoke'),
                lambda rows: publish(root/mode,rows,cfg,read(root/'OLD_D1_FAILURE_AUDIT.json')),verify,resume)
