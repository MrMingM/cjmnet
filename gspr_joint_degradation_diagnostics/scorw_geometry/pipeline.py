"""Reuse the A6 detector, native preprocessing, and fixed-target metrics."""
import numpy as np

from gspr_context_propagation_a7.common import array_sha
from gspr_context_propagation_a7.target_protection import Geometry
from gspr_physical_degradation_a6.evaluate import false_positive_transitions
from gspr_physical_degradation_a6.feature_hooks import Comparison, metric
from scorw_diagnostics.point_flow import membership

from ..scoring import matched
from .intensity_controls import metrics
from .interventions import MAIN, assemble, fixed_background, region_equal, require_geometry, restoration_audit, voxel_input
from .provenance import load_full

PROBES = ('A6a_frozen_gspr', 'A6d_frozen_gspr', 'A6b_fixed_slots', 'G3_quantized', 'G4_quantized',
          'G3_hard_only', 'G4_hard_only')


def frame(runtime, dataset, key, inputs, calibration, cfg, probe, smoke=False):
    files, active, ego = inputs
    gt, ids = dataset.fixed_gt(files, active, ego)
    history = dataset.audit_historical_gt(key, gt, ids, active)
    geometry = Geometry(gt, gt, runtime.pre.lidar_range[:3], runtime.pre.voxel_size, runtime.pre.grid_size)
    full = [load_full(files[cav]) for cav in active]
    memberships = [membership(c.cloud.clean, c.cloud.pose, ego, gt, dataset.cfg['point_box_tolerance_m']) for c in full]
    target = [n > 0 for _, n in memberships]
    gain = dataset.cfg['gain_max']
    arms, reports, effects, features, intensity = {}, {}, {}, {}, {}
    bases, raw_zero, ref_before, ref_clear, frozen = {}, None, None, None, None
    # Probe comparisons need both reference observations before any intervention.
    names = ('G0', 'Clean', *(x for x in MAIN if x not in ('G0', 'Clean')), *(PROBES if probe else ()))
    check = Comparison(gt, runtime.pre.lidar_range[:3], runtime.pre.voxel_size, runtime.pre.grid_size, runtime.anchor_xy) if probe else None
    truth_counts = np.zeros(len(gt), dtype=int)
    cap_audit = {}
    for name in names:
        print(f'  START SCOR-W/{name} {key}', flush=True)
        values = [assemble(c, t, name, gain, calibration, base.effective if name == 'A6b_fixed_slots' else None)
                  for c, t, base in zip(full, target, bases.get('G0', [None]*len(full)), strict=True)]
        pairs = [voxel_input(runtime, c, v, ego) for c, v in zip(full, values, strict=True)]
        slots, origins = [s for s, _ in pairs], [o for _, o in pairs]
        if name in ('G0', 'G1', 'G2', 'G3', 'G4', 'Clean'):
            bases[name] = slots
        refs = {'A6a': 'G0', 'A6d': 'G0', 'C3': 'G0', 'C4': 'G0', 'C5': 'G0', 'A6a_frozen_gspr': 'G0',
                'A6d_frozen_gspr': 'G0', 'G2': 'G1', 'G5': 'G3', 'G6': 'G4',
                'G3_quantized': 'G3', 'G4_quantized': 'G4', 'G3_hard_only': 'G3', 'G4_hard_only': 'G4'}
        if name in refs:
            require_geometry(bases[refs[name]], slots)
        if name == 'A6b_fixed_slots' and any(not np.array_equal(v.keep, x.effective) for v, x in zip(values, slots, strict=True)):
            raise ValueError('A6b auxiliary refilled previously excluded points')
        if name == 'G0':
            for c, slot, (matches, multiplicity) in zip(full, slots, memberships, strict=True):
                ray_valid = np.zeros(len(c.cloud.clean), dtype=bool)
                source = c.cloud.provenance
                ray_valid[source.original_id[slot.effective & (source.origin == 0)]] = True
                for i, members in enumerate(matches):
                    truth_counts[i] += int((ray_valid[members] & (multiplicity[members] == 1)).sum())
        row, observation, state = runtime.predict(slots, origins, gt, capture=probe, save_gspr=probe and name == 'G0',
            fixed=frozen if name.endswith('_frozen_gspr') else None, fingerprint=smoke and name == 'G0')
        arms[name] = row
        if name == 'G0':
            frozen = state
            ref_before = observation
            raw_zero = [array_sha(v.ids[v.keep], v.points[v.keep]) for v in values]
            if smoke:
                parity, _, _ = runtime.predict(slots, origins, gt, fingerprint=True)
                if any(row[k] != parity[k] for k in ('boxes', 'scores', 'matches', 'output_tensor_hashes')):
                    raise ValueError('G0 changed when the diagnostic observers were toggled')
        elif name == 'Clean':
            ref_clear = observation
        if probe:
            def feature_stats(a, b, clean_pair):
                measured = check.compare(a, b, clean_pair=clean_pair)
                return dict(point_support=measured['point_support'], stages={stage: {place: metric(v) for place, v in vals.items()}
                                                                            for stage, vals in measured['stages'].items()})
            if name == 'Clean':
                features['G0'] = dict(vs_Clean=feature_stats(ref_before, ref_clear, True))
            if name != 'G0':
                features[name] = dict(vs_G0=feature_stats(observation, ref_before, False), vs_Clean=feature_stats(observation, ref_clear, True))
        if name in ('G3', 'G4', 'G5', 'G6', 'G3_quantized', 'G4_quantized'):
            reports[name] = [restoration_audit(c, v, s, o, t) for c, v, s, o, t in
                             zip(full, values, slots, bases['G1'], target, strict=True)]
        if name in ('G3', 'G5'):
            reference = 'G1' if name == 'G3' else 'G2'
            same = [region_equal(b, v, geometry.protected) for b, v in zip(bases[reference], slots, strict=True)]
            if name == 'G3' and not all(same):
                limited = [fixed_background(b, v, geometry.protected, c.origin, runtime.pre.max_voxels)
                           if not identity else (v, o, 0) for b, v, c, o, identity in
                           zip(bases['G1'], slots, full, origins, same, strict=True)]
                if any(not region_equal(b, x[0], geometry.protected) for b, x in zip(bases['G1'], limited, strict=True)):
                    raise ValueError('Fixed-background diagnostic failed slot preservation')
                arms['G3_fixed_background'], _, _ = runtime.predict([x[0] for x in limited], [x[1] for x in limited], gt)
                cap_audit['fixed_background_trimmed_target_pillars'] = [x[2] for x in limited]
            cap_audit[name] = dict(outside_target_slots_identical=same, reference=reference)
        if name == 'G6':
            cap_audit['G6_vs_Clean'] = [dict(missing_clean_ids=int((~np.isin(np.arange(len(c.cloud.clean)), v.ids[v.keep])).sum()),
                      xyz_or_intensity_diff=int((c.cloud.clean[v.ids[v.keep]] != v.points[v.keep]).any(axis=1).sum()),
                      ordered_xyzi_identical=np.array_equal(c.cloud.clean, v.points[v.keep]),
                      native_slots_match_including_order=region_equal(s, t, np.zeros_like(geometry.protected)) and np.array_equal(s.ids, t.ids))
                      for c, v, s, t in zip(full, values, slots, bases['Clean'], strict=True)]
        if name in ('A6d', 'C3', 'C4', 'C5'):
            intensity[name] = []
            for c, v, b in zip(full, values, bases['G0'], strict=True):
                keep = (c.cloud.provenance.origin == 0) & b.effective
                before = c.cloud.fog[keep, 3]
                after = v.points[:len(keep)][keep, 3]
                d = np.linalg.norm(c.cloud.fog[keep, :3].astype(float), axis=1)
                edges = cfg['control_distance_m']
                bins = np.searchsorted(edges[1:], d, side='right')
                intensity[name].append(dict(cav=c.cloud.cav, overall=metrics(before, after),
                    by_distance=[metrics(before[bins == i], after[bins == i]) for i in range(len(edges))]))
        del values, pairs, observation
        print(f'  PASS SCOR-W/{name} {key}', flush=True)
    for name, row in arms.items():
        if name == 'G0':
            continue
        a, b = matched(arms['G0'], ids), matched(row, ids)
        fp = false_positive_transitions(arms['G0'], row)
        effects[name] = dict(recovered=len(b-a), lost=len(a-b), net_recovery=len(b)-len(a),
                             new_fp=fp['new'], removed_fp=fp['removed'], net_fp=fp['new']-fp['removed'])
    return dict(frame=list(key), truth=dict(ids=ids, distance_m=np.linalg.norm(gt.mean(1), axis=1).tolist(),
                weather_points=truth_counts.tolist()), arms=arms, effects=effects, provenance=reports, capacity=cap_audit,
                feature=features, intensity=intensity, A0_input=raw_zero, historical_gt=history)
