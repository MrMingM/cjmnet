"""D1 restricted restoration on the authenticated P3 cohort and optical paths."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gspr_context_propagation_a7.target_protection import Geometry
from gspr_joint_degradation_diagnostics.common import frame_scope
from gspr_joint_degradation_diagnostics.scorw_geometry.interventions import assemble, voxel_input
from gspr_joint_degradation_diagnostics.scorw_geometry.provenance import load_full
from gspr_joint_degradation_diagnostics.v2xr_joint.interventions import belongs
from scorw_diagnostics.point_flow import membership
from shared_weather_benchmark.geometry import inverse, pose_matrix

from ..common import code_identity, diagnostic_identity, digest, read
from ..evaluate import cached, strata_targets
from ..summaries import publish_job
from .d1_observability import isolated_region, masks_for_counts, observability, preserve_unselected, slot_observations

P3_REPORTS = ('AP_COMPARISON.csv', 'GEOMETRY_INTENSITY_FACTORIAL.json', 'GEOMETRY_RESTORATION_AUDIT.json',
              'VOXEL_RESTORATION_REPORT.json', 'FROZEN_GSPR_DIAGNOSTICS.json', 'SCENE_COMPARISON.csv')


def report_gate(root):
    from ..preflight import completed
    from ..common import checked

    completed(root)
    outputs = checked(root)['outputs']
    if not set(P3_REPORTS).issubset(outputs):
        raise ValueError('The signed P3 report inventory is incomplete')
    factorial = read(root/'GEOMETRY_INTENSITY_FACTORIAL.json')
    effect = factorial['target_geometry']
    tests = dict(delta_at_least_one_pp=effect['pooled_pp'] is not None and effect['pooled_pp'] >= 1,
                 stable_scene_signal=effect['stable_positive'], positive_net_detections=effect['net_recovery'] > 0,
                 within_original_fp_budget=effect['fp_budget_pass'])
    positive = effect.get('positive_scenes', 0)
    total = effect.get('scene_count', 0)
    sources = read(root/'GEOMETRY_RESTORATION_AUDIT.json')
    slots = read(root/'VOXEL_RESTORATION_REPORT.json')
    fixed = read(root/'FINAL_RESULTS.json')['arms']
    return dict(files={n: outputs[n] for n in P3_REPORTS}, target_geometry=effect, gate_checks=tests,
                failed=[k for k, flag in tests.items() if not flag], positive_scene_fraction=positive/total if total else None,
                quantized=fixed.get('G3_quantized'), fixed_background=fixed.get('G3_fixed_background'),
                source_totals=sources['totals'], voxel_audit=slots['totals'], original_fp_budget=.05)


def run(loc, folder, mode, code, resume):
    from gspr_physical_degradation_a6.dataset_adapter import Dataset
    from gspr_physical_degradation_a6.model_adapter import Runtime

    p3 = loc['p3']
    gate = report_gate(p3)
    record = read(p3/'CONTRACT.json')
    config = record['request']['base']
    protocol = config['a6_config']
    model_paths = config.get('model_paths', {})
    def model_path(name, default):
        return os.environ.get(name) or str(default)

    p3_model_dir = Path(model_path('GEC_A6_MODEL_DIR', protocol['model_dir_history']))
    runtime_paths = {'A6_MODEL_DIR': str(p3_model_dir),
                     'A6_CHECKPOINT': model_path('GEC_A6_CHECKPOINT', model_paths.get('checkpoint', p3_model_dir/'net_best_validation.pth')),
                     'A6_MODEL_CONFIG': model_path('GEC_A6_MODEL_CONFIG', model_paths.get('config', p3_model_dir/'config.yaml'))}
    os.environ.update(runtime_paths)
    runtime = Runtime(protocol)
    if runtime.model_files != config['model'] or runtime.initial != config['model_state']:
        raise ValueError('A6/P3 config, checkpoint bytes or frozen state changed')
    ds = Dataset(Path(config['data']), Path(config['clean']), 'validate', protocol)
    if ds.manifest_sha256 != config['val_manifest']:
        raise ValueError('P3 native Validate manifest differs')
    keys = [tuple(x) for x in record['request']['frames']]
    if ds.selection('pilot') != keys:
        raise ValueError('P3 did not use the registered 270-frame cohort')
    frames = keys[:2] if mode == 'smoke' else keys
    index = read(p3/'RESULT_INDEX.json')
    positions = {frame: i for i, frame in enumerate(keys, 1)}
    request = dict(code=diagnostic_identity(code, 'D1_scorw'), mode=mode, history=record['id'], weights=runtime.model_files, runtime=runtime.environment,
                   parent=digest(p3/'COMPLETE.json'), frames=[list(f) for f in frames], audit=gate['files'])
    loaded = {}

    def inputs(key):
        files, active, ego = ds.frame_files(key)
        hashes = dict(files={cav: f.hashes for cav, f in files.items()}, active=active, ego_pose=ego)
        loaded.clear()
        loaded.update(files=files, active=active, ego=ego)
        return hashes

    def frame(key, hashes):
        old = cached(p3, hashes, key, positions[key], record['id'], index)
        files, active, ego = [loaded[k] for k in ('files', 'active', 'ego')]
        gt, ids = ds.fixed_gt(files, active, ego)
        geo = Geometry(gt, gt, runtime.pre.lidar_range[:3], runtime.pre.voxel_size, runtime.pre.grid_size)
        scans = [load_full(files[c]) for c in active]
        scan_raw = []
        for item in scans:
            matrix = np.asarray(inverse(pose_matrix(ego))) @ np.asarray(pose_matrix(item.cloud.pose))
            points = item.cloud.fog.copy()
            points[:, :3] = points[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
            scan_raw.append(SimpleNamespace(raw=points, cav=item.cloud.cav))
        noedit = [assemble(s, np.zeros(len(s.cloud.clean), bool), 'G0', protocol['gain_max']) for s in scans]
        slots = [voxel_input(runtime, s, v, ego) for s, v in zip(scans, noedit, strict=True)]
        r, b = slot_observations(runtime, dict(pre=runtime.pre, slots=[x[0] for x in slots]))
        for s in scans:
            if len(s.cloud.provenance.origin) != len(s.cloud.fog):
                raise ValueError('P3 emitted source identity disagrees with Fog rows')
        obs = observability(gt, scan_raw, [x[0] for x in slots], [s.cloud.provenance.origin for s in scans],
                          [x[1] for x in slots], r, b, geo, .65)
        base = old['arms']['G1']
        arms, selected, trims = {'base': base, 'all': old['arms']['G3']}, {}, {}
        g1 = [voxel_input(runtime, s, assemble(s, np.zeros(len(s.cloud.clean), bool), 'G1', protocol['gain_max']), ego)
              for s in scans]
        for name, mask in masks_for_counts([row['effective_retained'] for row in obs]).items():
            if name == 'all':
                selected[name] = dict(restored=len(gt), origin='historical_P3_G3')
                continue
            region, accepted = isolated_region(geo, gt, gt, mask)
            selected[name] = dict(eligible=int(mask.sum()), restored=int(accepted.sum()), conflicts=int((mask & ~accepted).sum()))
            if not accepted.any():
                arms[name] = base
                continue
            patches, kinds, dropped = [], [], []
            for x, (native, _) in zip(scans, g1, strict=True):
                matched, _ = membership(x.cloud.clean, x.cloud.pose, ego, gt, protocol['point_box_tolerance_m'])
                need = np.zeros(len(x.cloud.clean), bool)
                matrix = np.asarray(inverse(pose_matrix(ego))) @ np.asarray(pose_matrix(x.cloud.pose))
                xyz = x.cloud.clean[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
                for use, rows in zip(accepted, matched, strict=True):
                    if use:
                        need[rows] = True
                need &= belongs(geo, xyz, region)
                value = assemble(x, need, 'G3', protocol['gain_max'])
                candidate, _ = voxel_input(runtime, x, value, ego)
                restored, dropped_count = preserve_unselected(native, candidate, region, runtime.pre.max_voxels)
                origins = x.origin.copy()
                origins[value.recovered] = 3
                patches.append(restored)
                kinds.append(origins[restored.ids[restored.ids >= 0]])
                dropped.append(dropped_count)
            arms[name] = runtime.predict(patches, kinds, gt)[0]
            trims[name] = dropped
        by = dict(ids=ids, observations=obs, arms=arms, diagnostic={'source_semantics':'SCOR-W provenance-confirmed hard returns'},
                  layer_statistics={}, selection=selected, trimmed=trims,
                  stratified={n: strata_targets(base, row, ids, obs) for n, row in arms.items()})
        return dict(frame=list(key), by_weather={'scorw_fog': by})

    def verify():
        runtime.assert_frozen()
        if code_identity() != code or digest(p3/'COMPLETE.json') != request['parent']:
            raise ValueError('Source or P3 contract changed')

    frame_scope(folder, request, frames, inputs, frame, lambda rows: publish_job(folder, rows, 'D1', False, gate), verify, resume)
