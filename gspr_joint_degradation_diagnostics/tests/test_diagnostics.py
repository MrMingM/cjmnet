import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gspr_context_propagation_a7.analyze import REPORTS as A7_REPORTS
from gspr_context_propagation_a7.background_interventions import clean_restore
from gspr_context_propagation_a7.target_protection import Geometry
from gspr_physical_degradation_a6.interventions import apply as a6_apply
from gspr_joint_degradation_diagnostics.common import config, digest, frame_scope, identity, read, receipt, write
from gspr_joint_degradation_diagnostics.integrated import build
from gspr_joint_degradation_diagnostics.p0_report_audit import run as p0
from gspr_joint_degradation_diagnostics.scoring import factorial
from gspr_joint_degradation_diagnostics.scorw_geometry.analyze import REPORTS as P3_REPORTS, publish as p3
from gspr_joint_degradation_diagnostics.scorw_geometry.intensity_controls import apply, fit_gain, quantile_map
from gspr_joint_degradation_diagnostics.scorw_geometry.interventions import assemble
from gspr_joint_degradation_diagnostics.scorw_geometry.pipeline import PROBES, frame as physical_frame
from gspr_joint_degradation_diagnostics.scorw_geometry.provenance import from_arrays
from gspr_joint_degradation_diagnostics.v2xr_joint.analyze import REPORTS as V2_REPORTS, publish as v2
from gspr_joint_degradation_diagnostics.v2xr_joint import pipeline as joint
from gspr_joint_degradation_diagnostics.v2xr_joint.feature_diagnostics import FEATURE_STAGES, boundary_audit, feature_group, sampled_pairs
from gspr_joint_degradation_diagnostics.v2xr_joint.interventions import belongs, partition, splice
from gspr_joint_degradation_diagnostics.v2xr_joint.shared_frames import wait_for_p1


def metric(tp=1):
    row = dict(tp=[tp], fp=[1-tp], score=[.9], gt=1, matched_gt=[0] if tp else [], pairs=[{'object_id': '0'}] if tp else [])
    return dict(matches={k: row for k in ('0.3', '0.5', '0.7')}, timing_s={'forward': 0.1})


class GeometryAndIntensity(unittest.TestCase):
    def cloud(self):
        clean = np.array([[1, 2, 0, .8], [4, 2, 0, .9], [7, 2, 0, .4], [9, 2, 0, .2], [8, 2, 0, .6]], dtype=np.float32)
        fog = clean[[0, 1, 2]].copy()
        fog[0, 3], fog[1, 0] = .3, 1.1
        arrays = dict(original_index=np.arange(len(clean)), emitted=np.array([True, True, True, False, False]),
                      origin=np.array([0, 1, 2, 0, 2]), integral=np.array([.2, .4, .05, 6., .1]),
                      hard_signal=np.zeros(5), soft_signal=np.ones(5), overlap_unknown=np.array([False, False, True, False, True]))
        stats = dict(original=5, output=3, lost=2, unmodelled_near_field=2, hard=1, weather=1, unknown=1)
        item = SimpleNamespace(cav='2', row={'points': len(clean), 'pose': [0]*6}, receipt={'stats': stats})
        return from_arrays(item, clean, fog, arrays)

    def test_preserve_full_source_order_unknown_and_recovered_attenuation(self):
        ray = self.cloud()
        target = np.array([False, True, False, True, True])
        g3, g5, probe = [assemble(ray, target, n, 25) for n in ('G3', 'G5', 'G3_hard_only')]
        self.assertEqual(g3.recovered.tolist(), [1, 3])
        self.assertEqual(g3.ids[g3.keep].tolist(), [0, 2, 1, 3])
        self.assertEqual(g3.roundtrip_zero.tolist(), [False, True])
        self.assertTrue(np.array_equal(g3.points[:, :3], g5.points[:, :3]))
        self.assertEqual(probe.points[-2:, 3].tolist(), g3.points[-2:, 3].tolist())
        self.assertAlmostEqual(g3.points[-2, 3], float(ray.cloud.clean[1, 3])*np.exp(-.8), places=6)
        self.assertEqual(g5.points[-1, 3], ray.cloud.clean[3, 3])
        self.assertEqual(assemble(ray, target, 'G3_quantized', 25).points[-1, 3], 0.)

    def test_old_A6_controls_receive_the_same_geometry_and_strengths(self):
        record = self.cloud()
        for name, historical in [('G0', 'A0'), ('G1', 'A6b'), ('G2', 'A6c'), ('A6a', 'A6a'), ('A6d', 'A6d')]:
            a = assemble(record, np.ones(5, dtype=bool), name, 25)
            points, ids, keep = a6_apply(historical, record.cloud, {'gain_max': 25})
            self.assertTrue(np.array_equal(a.points[a.keep], points))
            self.assertTrue(np.array_equal(a.ids[a.keep], ids))
            self.assertTrue(np.array_equal(a.keep, keep))

    def test_train_control_refuses_saturation_when_a_low_saturation_gain_exists(self):
        sites, counts = np.array([0, .25, .5, 1.]), np.array([0, 100, 100, 0])
        fit = fit_gain(sites, counts, 200, .01, 25)
        self.assertLessEqual(fit['approximate_training_saturation'], .01)
        result = apply({'C3': fit}, 'C3', np.array([.25, .5]), np.array([10., 20.]))
        self.assertTrue((result < 1.).all())
        self.assertTrue(np.all(np.diff(quantile_map(sites, counts, np.array([0, 0, 100, 100]))) >= 0))

    def test_probe_frame_dispatch_and_valid_control_membership(self):
        record = self.cloud()
        roi = np.array([[3, 1, 0], [5, 1, 0], [5, 3, 0], [3, 3, 0],
                        [3, 1, 1], [5, 1, 1], [5, 3, 1], [3, 3, 1]], dtype=np.float32)[None]
        stage_tag = dict(code='frozen')
        used = []

        def voxel_impl(runtime, full, value, ego):
            source_rows = np.flatnonzero(value.keep)
            points = value.points[source_rows]
            vox = dict(voxel_coords=np.column_stack((np.zeros(len(points), int), points[:, [1, 0]].astype(int))),
                       voxel_num_points=np.ones(len(points), dtype=int), voxel_features=points[:, None, :])
            reasons = np.where(value.keep, 6, 0)
            return SimpleNamespace(features=vox, ids=value.ids[source_rows, None], source_rows=source_rows,
                                   reasons=reasons, effective=value.keep), value.origins[source_rows]

        def predict(slots, origins, truth, **options):
            if options.get('fixed'):
                self.assertIs(options['fixed'], stage_tag)
                used.append(options['fixed'])
            result = metric()
            result['matches'] = {q: {k: v for k, v in row.items() if k != 'pairs'} for q, row in result['matches'].items()}
            trace = None
            if options.get('capture'):
                slot, = slots
                features = slot.features['voxel_features'][:, 0]
                trace = dict(coords=np.pad(slot.features['voxel_coords'], ((0, 0), (1, 0))),
                             features={'pillar_vfe': features}, point_ids=slot.ids.ravel(),
                             origins=np.concatenate(origins), point_xy=features[:, :2], point_values=features[:, 2:])
            return dict(result, boxes=[], scores=[], output_tensor_hashes={}), trace, stage_tag

        dataset = SimpleNamespace(cfg={'gain_max': 25, 'point_box_tolerance_m': 1e-6},
                                  fixed_gt=lambda files, active, ego: (roi, ['a']), audit_historical_gt=lambda *args: 'fixture')
        pre = SimpleNamespace(lidar_range=[0, 0, -1, 16, 16, 2], voxel_size=[1, 1, 3], grid_size=np.array([16, 16, 1]), max_voxels=16)
        runtime = SimpleNamespace(pre=pre, predict=predict, anchor_xy=None)
        calibration = {'C3': {'gain': 1.1}, 'C4': [None], 'C5': [0, 1], 'histogram_intensity': [0, 1], 'distance_edges_m': [0]}
        with (patch('gspr_joint_degradation_diagnostics.scorw_geometry.pipeline.load_full', return_value=record),
              patch('gspr_joint_degradation_diagnostics.scorw_geometry.pipeline.voxel_input', side_effect=voxel_impl),
              patch('gspr_joint_degradation_diagnostics.scorw_geometry.pipeline.false_positive_transitions', return_value={'new': 0, 'removed': 0})):
            out = physical_frame(runtime, dataset, ('s', '1'), ({'2': {}}, ['2'], [0]*6), calibration, config(), True, True)
        self.assertTrue(set(PROBES) <= out['arms'].keys())
        self.assertEqual(len(used), 2)
        self.assertEqual(out['feature']['G1']['vs_Clean']['point_support']['reference'], len(record.cloud.clean))
        self.assertEqual(out['feature']['G1']['vs_G0']['point_support']['reference'], len(record.cloud.fog))
        self.assertEqual(out['provenance']['G3'][0]['restored_from_replacement'], 1)
        self.assertEqual(out['provenance']['G4'][0]['restored_from_no_output'], 1)


class V2XRPartition(unittest.TestCase):
    def check_geometry(self):
        cube = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float32)
        protected = np.stack((cube, cube+[5, 0, 0]))
        geo = Geometry(protected, protected[:1], [-8, -8, -1], [1, 1, 3], [16, 16, 1])
        masks = partition({'corners': protected[:1]}, geo, 6)
        return geo, masks

    def test_factorial_preserves_outside_and_matches_A7_background(self):
        geo, masks = self.check_geometry()
        p = np.array([[0, 0, .2, .4], [3, 2, .2, .5], [5, 0, .1, .3], [7, 7, 0, .1]], dtype=np.float32)
        fog = SimpleNamespace(points=p, ids=np.arange(4))
        clean = SimpleNamespace(points=p+np.array([0, 0, 0, .2], dtype=np.float32), ids=np.arange(4))
        tags = np.array([1, 1, -1, 0])
        self.assertEqual([masks[k].sum() for k in range(3)][0] > 0, True)
        self.assertFalse((masks[0] & masks[1]).any())
        v2, v2_ids, a = splice(fog, clean, geo, masks, tags, False, False, True)
        v3, v3_ids, b = splice(fog, clean, geo, masks, tags, True, False, True)
        points, ids = clean_restore(fog, clean, geo, masks[1])
        np.testing.assert_array_equal(v2, points)
        np.testing.assert_array_equal(v2_ids, ids)
        self.assertEqual(a['clean_background_donor_sha256'], b['clean_background_donor_sha256'])
        self.assertTrue(2 in v3_ids and 3 in v3_ids and 0 not in v3_ids)
        v4, _, _ = splice(fog, clean, geo, masks, tags, False, True, False)
        t = belongs(geo, v4, masks[0])
        np.testing.assert_array_equal(v4[t], clean.points[belongs(geo, clean.points, masks[0])])
        self.assertTrue(np.any(v3))

    def test_matched_feature_pairs_and_boundary_area(self):
        geo, masks = self.check_geometry()
        sample = SimpleNamespace(features={'voxel_coords': np.empty((0, 3), dtype=int), 'voxel_num_points': np.empty(0, dtype=int)})
        matched = sampled_pairs(geo, masks, [sample], [SimpleNamespace(matrix=np.eye(4))], 1, config())
        t, b = matched[0]['pair'].T
        self.assertTrue(masks[0].ravel()[t].all() and masks[1].ravel()[b].all())
        empty = {'boxes': []}
        result = boundary_audit(geo, masks, masks[1], empty, empty, [], [], config(), 6)
        self.assertEqual(sum(result['by_boundary']['actual_edit']['area_m2']), masks[1].size)


class SharedV2XR(unittest.TestCase):
    def test_split_runs_each_arm_once_and_preserves_p2_probe_diagnostics(self):
        seen = []
        support = np.ones((1, 2), dtype=bool)
        pairs = {feature_group(tag): [dict(pair=np.array([[0, 1]]))] for tag in FEATURE_STAGES}
        geo_audit = [dict(cav='ego', regions=dict(T={}, B={}, U={}), clean_background_donor_sha256='same')]

        def sample(_, weather, verified):
            return dict(slots=[weather + '/V0'], label_verified=verified, weather=weather,
                        fixed=[dict(object_id='0')], corners=np.zeros((1, 8, 3)))

        def infer(dataset, item, slots, geo, **options):
            seen.extend(slots)
            signal = float(sum(map(ord, slots[0])))
            maps = {tag: np.arange(4, dtype=np.float32).reshape(1, 2, 1, 2) + signal for tag in FEATURE_STAGES}
            maps['pillar_vfe'] = np.empty((0, 2))
            return dict(metric(), forward_seconds=.1), SimpleNamespace(maps=maps, coords=np.empty((0, 4)))

        dataset = SimpleNamespace(read_labelled=sample, keys=[('s', '01')], cfg=dict(radius_m=12, feature_eps=1e-6))
        labels = {name: dict(verified=True) for name in ('clean', 'fog', 'snow')}
        cfg = config()
        mocks = dict(geometry=lambda *_: None, partition=lambda *_: (support, ~support, ~support),
                     verify_pair=lambda *_: None, supports=lambda *_: [[1]], pairs_for=lambda *_: pairs,
                     prepare=lambda _, item, clean, geo, mask, arm, smoke: ([], [item['weather'] + '/' + arm], geo_audit),
                     point_summary=lambda *_: [], competition=lambda *_: {}, fp_pairs=lambda *_: ([], []),
                     changed_cells=lambda *_: (support,), boundary_audit=lambda *_: {}, path_probe=lambda *_: ({}, {}),
                     input_audit=lambda *_: [])
        with ExitStack() as stack:
            for name, function in mocks.items():
                stack.enter_context(patch.object(joint, name, function))
            args = (SimpleNamespace(infer=infer), dataset, 0, labels, cfg, ('fog', 'snow'), True, False)
            owner = joint.frame(*args, task='p1')
            use = []

            def shared():
                use.append(tuple(seen))
                return owner, 'verified'

            target = joint.frame(*args, task='p2', shared=shared)
            self.assertEqual(use[0][-2:], ('fog/V4', 'fog/V5'))
            self.assertEqual(len(use), 1)
            self.assertEqual(seen.count('clean/V0'), 1)
            self.assertEqual(len(seen), len(set(seen)))
            self.assertEqual(target['shared_p1_frame_sha256'], 'verified')
            combined = joint.frame(*args)
            for weather in ('fog', 'snow'):
                row = target['weather'][weather]
                expect = combined['weather'][weather]
                self.assertEqual(set(row['arms']), {'V0', 'V2', 'V4', 'V5'})
                for name in row['arms']:
                    self.assertEqual(row['contrasts'][name], expect['contrasts'][name])
                    self.assertEqual(row['arms'][name], expect['arms'][name])

    def test_shared_frame_authenticates_contract_assets_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / 'v2xr/p1/pilot'
            request = dict(task='p1', mode='pilot', files=['sample'])
            key, assets = ('s', '01'), dict(input='hash')
            target = stage / 'frames/0001.json'
            with self.assertRaises(TimeoutError):
                wait_for_p1(root, stage, request, 1, key, assets, grace_seconds=0)
            write(stage / 'CONTRACT.json', dict(request=request, id=identity(request)))
            receipt(target, dict(contract=identity(request), frame=list(key), assets=assets), {'clean': 'unchanged'})
            self.assertEqual(wait_for_p1(root, stage, request, 1, key, assets), ({'clean': 'unchanged'}, digest(target)))
            for bad_contract, bad_assets in ((dict(request, files=[]), assets), (request, {})):
                with self.assertRaises(ValueError):
                    wait_for_p1(root, stage, bad_contract, 1, key, bad_assets)
            write(target, dict(read(target), payload={}))
            with self.assertRaises(ValueError):
                wait_for_p1(root, stage, request, 1, key, assets)


class Reports(unittest.TestCase):
    def test_combined_report_checks_p2_reference_against_completed_p1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = {'0001.json': 'reference'}
            p1, p2 = (root / f'v2xr/{task}/pilot' for task in ('p1', 'p2'))

            def seal(folder, task, outputs):
                request = dict(task=task)
                key = identity(request)
                write(folder / 'CONTRACT.json', dict(id=key, request=request))
                for name, value in outputs.items():
                    write(folder / name, value)
                write(folder / 'COMPLETE.json', dict(status='PASSED', contract=key,
                                                     outputs={name: digest(folder / name) for name in outputs}))

            seal(p1, 'p1', {'RESULT_INDEX.json': index, 'RESEARCH_DECISION.json': {'weather': {}},
                            'P1_DENOISE_FACTORIAL.json': {}})
            outputs = {'RESEARCH_DECISION.json': {'weather': {}}, 'P2_TARGET_BACKGROUND_FACTORIAL.json': {},
                       'P2_SHARED_BASELINE.json': {'p1_contract': identity(dict(task='p1')), 'frames': index}}
            seal(p2, 'p2', outputs)
            build(root)
            report = root / 'STAGE1_INTEGRATED_REPORT.md'
            self.assertIn('- P2 已完成。', report.read_text('utf-8'))
            outputs['P2_SHARED_BASELINE.json']['frames'] = {'0001.json': 'another-reference'}
            seal(p2, 'p2', outputs)
            build(root)
            self.assertIn('- P2 共享基线校验失败。', report.read_text('utf-8'))

    def test_frame_scope_resume_and_detection_of_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'stage'
            frames = [('s', 'a'), ('s', 'b')]
            request = dict(task='fixture', code='static')
            def publish(rows):
                write(folder / 'REPORT.json', rows)
                return ['REPORT.json']
            def run(frame, key):
                return list(frame)
            same = lambda _: {'input': 'pinned'}
            frame_scope(folder, request, frames, same, run, publish, lambda: None, False)
            frame_scope(folder, request, frames, same, lambda *_: self.fail('A receipt was rerun'), publish, lambda: None, True)
            path = folder / 'frames/0002.json'
            broken = read(path)
            broken['payload'] = []
            write(path, broken)
            with self.assertRaises(ValueError):
                frame_scope(folder, request, frames, same, run, publish, lambda: None, True)

    def test_cpu_P0_checks_every_report_and_the_six_probe_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot, out = Path(tmp) / 'a7/pilot', Path(tmp) / 'p0'
            request = dict(mode='pilot', frames=list(range(6)), probes=list(range(6)))
            ident = identity(request)
            write(pilot / 'CONTRACT.json', dict(id=ident, request=request))
            active = {'fog': {}, 'snow': {}}
            common = {'mode': 'pilot', 'contract': ident}
            necessary = dict(FINAL_RESULTS=dict(adverse=active, **common), RESEARCH_DECISION=dict(by_weather=active, **common),
                LAYER_ATTRIBUTION_REPORT=dict(by_weather=active), FEATURE_PROPAGATION_REPORT=dict(by_weather=active),
                RANDOM_CONTROL_MATCHING=dict(summary={'fog': {}, 'snow': {}}, seeds=[1, 2, 3], paired_measurement=active, note='fixture'),
                SPATIAL_DISTANCE_REPORT=dict(by_weather=active))
            for name in A7_REPORTS:
                write(pilot / name, necessary.get(Path(name).stem, {}))
            index = []
            for i in range(6):
                frame = [f'scene_{i}', '01']
                key = dict(contract=ident, frame=frame)
                hashes = {w: {} for w in active}
                for weather in active:
                    for arm in ('A0', 'A7c', 'D2'):
                        path = pilot / weather / arm / 'frames' / f'{i:06d}.json'
                        receipt(path, dict(key, weather=weather, experiment=arm), metric())
                        hashes[weather][arm] = digest(path)
                path = pilot / 'frames' / f'{i:06d}.json'
                receipt(path, key, {'result_hashes': hashes})
                index.append(dict(index=i, frame=frame, sha256=digest(path)))
            write(pilot / 'RESULT_INDEX.json', index)
            write(pilot / 'COMPLETE.json', dict(status='PASSED', contract=ident, outputs={n: digest(pilot / n) for n in (*A7_REPORTS, 'RESULT_INDEX.json')}))
            hashes = p0(pilot, out)
            self.assertEqual(len(hashes), 4)
            self.assertEqual(len(read(out / 'P0_LAYER_SUMMARY.json')['snow']['probes']), 6)
            write(pilot / 'RANDOM_CONTROL_MATCHING.json', {'changed': True})
            with self.assertRaises(ValueError):
                p0(pilot, out)

    def test_factorial_requires_common_cohort_and_reports_signed_interaction(self):
        rows = [dict(frame=[str(i), '01'], arms={'base': metric(0), 'edit': metric()}) for i in range(6)]
        rows[0]['arms']['ref'] = metric()
        effects = factorial(rows, {'gain': {'edit': 1, 'base': -1}, 'same': {'edit': 1, 'ref': -1}}, config(), False)
        self.assertEqual(effects['gain']['pooled_pp'], 100.)
        self.assertTrue(effects['gain']['stable_positive'])
        self.assertEqual(effects['same']['frames'], 1)
        self.assertFalse(effects['same']['stable_positive'])

    def test_reports_publish_with_unavailable_optional_arms_and_integrate_partial_results(self):
        cfg = config()
        truth = dict(ids=['0'], distance_m=[15.], weather_points=[1])
        data = dict(truth=truth, effects={}, invariant=[], partition={}, protection={}, source=[], contrasts={}, boundaries={}, propagation={})
        v2arms = {n: metric() for n in ('V0', 'V2', 'V4', 'V5')}
        p3arms = {n: metric() for n in ('G0', 'G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'A6d', 'C3', 'C4', 'C5')}
        optical = dict(count=1, saturated=0, absolute_delta_sum=.2, input_sum=.1, output_sum=.3)
        matched = {n: [dict(overall=optical, by_distance=[optical]*len(cfg['control_distance_m']))] for n in ('A6d', 'C3', 'C4', 'C5')}
        def official(rows, threshold):
            return dict(ap=.8, GT=len(rows), TP=len(rows), FP=0, FN=0)

        with (tempfile.TemporaryDirectory() as tmp,
              patch('gspr_context_propagation_a7.evaluate.ap_stats', official)):
            root = Path(tmp)
            key = ['s', '01']
            a, b = root / 'v2xr/pilot', root / 'scorw/pilot'
            frame = dict(frame=key, clean=metric(), weather={'fog': dict(data, frame=key, arms=v2arms)})
            self.assertEqual(set(v2(a, [frame], {'fog': {'verified': False}}, cfg, 'pilot', 'id')), set(V2_REPORTS))
            self.assertEqual(set(p3(b, [dict(frame=key, truth=truth, arms=p3arms, effects={}, provenance={}, capacity={},
                                               feature={}, intensity=matched, A0_input=[], historical_gt='fixture')], {}, {}, cfg, 'pilot', 'id')), set(P3_REPORTS))
            self.assertEqual(read(a / 'RESEARCH_DECISION.json')['weather']['fog']['independent_background_value'], 'unmeasured_labels')
            build(root)
            self.assertIn('缺少已完成报告', (root / 'STAGE1_INTEGRATED_REPORT.md').read_text('utf-8'))
