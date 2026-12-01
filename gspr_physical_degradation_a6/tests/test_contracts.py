"""Synthetic software fixtures only. No model, weather generation, GPU or real samples."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gspr_physical_degradation_a6.analyze import REPORTS, Summary, selection
from gspr_physical_degradation_a6.common import config, digest, evenly, identity, load_receipt, read, save_receipt
from gspr_physical_degradation_a6.dataset_adapter import Cloud, Dataset
from gspr_physical_degradation_a6.evaluate import Stratified, bootstrap_scores, box_errors
from gspr_physical_degradation_a6.feature_hooks import Comparison, metric
from gspr_physical_degradation_a6.interventions import (
    apply, bounded_gain, cap_optical_depth, choose_random_deletions, intensity_bin_edges, intensity_stats,
)
from gspr_physical_degradation_a6.provenance import align
from gspr_physical_degradation_a6.run import full_variants
from gspr_physical_degradation_a6.voxel import REASONS, flow, identical, reuse_control, voxelize
from scorw_diagnostics.ap_audit import ap
from scorw_diagnostics.core import write
from scorw_r3.metrics import match_matrix
from shared_weather_benchmark.geometry import box_corners


def fixture():
    arrays = dict(original_index=np.array([2, 0, 3, 1]), emitted=np.array([True, True, False, True]),
                  origin=np.array([0, 1, 0, 2], dtype=np.uint8), integral=np.array([0.6, 0.3, 0.4, 0.1]),
                  hard_signal=np.array([.1, .01, .1, .1]), soft_signal=np.array([.03, .4, 0., .1]),
                  overlap_unknown=np.array([False, False, False, True]))
    expected = dict(original=4, output=3, lost=1, hard=1, weather=1, unknown=1, unmodelled_near_field=1)
    return arrays, expected


class Interventions(unittest.TestCase):
    def setUp(self):
        arrays, stats = fixture()
        self.source = align(arrays, 4, 3, stats)
        self.clean = np.array([[1, 1, 0, .2], [3, 1, 0, .4], [8, 2, 0, .7], [4, 1, 0, .5]], dtype=np.float32)
        self.fog = np.array([[8, 2, 0, .14], [.2, .1, 0, .8], [3, 1, 0, .35]], dtype=np.float32)
        self.cloud = Cloud('0', [0]*6, self.clean, self.fog, self.source)
        self.cfg = config()

    def test_original_id_and_emission_flags(self):
        np.testing.assert_array_equal(self.source.original_id, [2, 0, 1])
        np.testing.assert_array_equal(self.source.origin, [0, 1, 2])
        for field, replacement in [('original_index', [2, 0, 0, 1]), ('emitted', [1, 1, 0, 1]),
                                   ('integral', [.6, np.nan, .4, .1]), ('origin', [0, 8, 0, 2])]:
            arrays, expected = fixture()
            arrays[field] = np.asarray(replacement)
            with self.subTest(field=field), self.assertRaises(ValueError):
                align(arrays, 4, 3, expected)

    def test_isolated_and_joint_changes(self):
        restored, ids, keep = apply('A6a', self.cloud, self.cfg)
        np.testing.assert_array_equal(restored[:, :3], self.fog[:, :3])
        np.testing.assert_array_equal(restored[:, 3], [self.clean[2, 3], *self.fog[1:, 3]])
        np.testing.assert_array_equal(ids, [2, 0, 1])
        self.assertTrue(keep.all())
        removed, ids, keep = apply('A6b', self.cloud, self.cfg)
        np.testing.assert_array_equal(removed, self.fog[[0, 2]])
        np.testing.assert_array_equal(ids, [2, 1])
        np.testing.assert_array_equal(keep, [True, False, True])
        both, _, _ = apply('A6c', self.cloud, self.cfg)
        np.testing.assert_array_equal(both, restored[[0, 2]])
        self.assertAlmostEqual(float(self.fog[0, 3]), 0.14)

    def test_physics_no_clean_access_and_extreme_tau(self):
        class FogOnly:
            fog = self.fog
            provenance = self.source
            @property
            def clean(self):
                raise AssertionError('Leaked paired Clean intensity')
        gains = bounded_gain(np.array([0, np.log(2) / 2, 1e308]), 4.)
        np.testing.assert_allclose(gains, [1, 2, 4])
        corrected, _, _ = apply('A6d', FogOnly(), self.cfg)
        np.testing.assert_array_equal(corrected[1:], self.fog[1:])
        self.assertAlmostEqual(float(corrected[0, 3]), 0.14 * np.exp(1.2))
        distance = np.linalg.norm(self.fog[:, :3], axis=1)
        rows = intensity_stats(self.cloud, np.ones(3, bool), distance, self.cfg, 2.)['by_tau']
        self.assertEqual(sum(r['count'] for r in rows), 1)
        self.assertLess(sum(r['absolute_error_after'] for r in rows), sum(r['absolute_error_before'] for r in rows))

    def test_new_gain_spans_more_paths_and_diagnostics_match_applied_intensities(self):
        distance = np.array([20., 25., 30., 70., 15.])
        tau = 0.06 * distance
        maximum = self.cfg['gain_max']
        self.assertEqual(maximum, 25)
        np.testing.assert_array_equal(bounded_gain(tau[:4], 4), [4, 4, 4, 4])
        np.testing.assert_allclose(bounded_gain(tau[:4], maximum), [np.exp(2.4), np.exp(3), 25, 25])
        self.assertIn(cap_optical_depth(maximum), intensity_bin_edges(self.cfg)['by_tau'])

        points = np.column_stack((distance, np.zeros((len(distance), 2)), [.01, .02, .10, .02, 0])).astype(np.float32)
        source = SimpleNamespace(original_id=np.arange(len(distance)), origin=np.zeros(len(distance), dtype=int), tau=tau,
                                 hard_signal=np.zeros_like(tau), soft_signal=np.zeros_like(tau))
        cloud = Cloud('0', [0]*6, points, points, source)
        selection = np.array([True, True, True, False, True])
        rows = intensity_stats(cloud, selection, distance, self.cfg, 15.)
        a, _, _ = apply('A6d', cloud, self.cfg)
        c, _, _ = apply('C1', cloud, self.cfg, gain=15.)
        for groups in rows.values():
            self.assertEqual(sum(row['count'] for row in groups), 4)
            self.assertEqual(sum(row['gain_cap'] for row in groups), 1)
            self.assertEqual(sum(row['uncapped_unsaturated'] for row in groups), 2)
            self.assertEqual(sum(row['identical_to_uniform'] for row in groups), int((a[selection, 3] == c[selection, 3]).sum()))
            delta = a[selection, 3].astype(float) - c[selection, 3].astype(float)
            self.assertAlmostEqual(sum(row['absolute_difference_vs_uniform'] for row in groups), abs(delta).sum())
        at_thirty = self.cfg['intensity_distance_edges_m'].index(30)
        self.assertEqual(rows['by_sensor_distance_m'][at_thirty]['gain_cap'], 1)
        self.assertEqual(rows['by_sensor_distance_m'][at_thirty]['saturated'], 1)
        self.assertEqual(rows['by_sensor_distance_m'][at_thirty]['uniform_saturated'], 1)

    def test_c2_matches_effective_density_range_and_reports_shortfall(self):
        origin = np.array([1, 0, 2, 1, 1, 0])
        distance = np.array([1, 2, 1, 50, 51, 52])
        density = np.array([9, 12, 12, 32, 32, 32])
        effective = np.array([True, True, False, True, True, True])
        a, rows = choose_random_deletions(origin, distance, density, effective, self.cfg, 'scene', 'stamp', 'cav')
        b, _ = choose_random_deletions(origin, distance, density, effective, self.cfg, 'scene', 'stamp', 'cav')
        np.testing.assert_array_equal(a, [False, True, False, False, False, True])
        np.testing.assert_array_equal(a, b)
        self.assertEqual(sum(r['shortfall'] for r in rows), 1)


class SlotTracking(unittest.TestCase):
    def test_native_slot_refill_and_empty(self):
        cfg = config()
        ranges = [-4, -4, -1, 4, 4, 1]
        def native(pc):
            vox = np.zeros((int(bool(len(pc))), 2, 4), np.float32)
            if len(pc):
                vox[0, :min(2, len(pc))] = pc[:2]
            return dict(voxel_features=vox, voxel_coords=np.array([[0, 6, 6]] if len(pc) else [], np.int32).reshape(-1, 3),
                        voxel_num_points=np.array([min(2, len(pc))] if len(pc) else [], np.int32))
        def tagged(pc):
            out = native(pc)
            left = out['voxel_features']
            tags = np.zeros((*left.shape[:2], 1), np.float32)
            if len(pc) >= 2:
                tags[0, 1] = 1
            return np.concatenate((left, tags), -1), out['voxel_coords'], out['voxel_num_points']
        pre = SimpleNamespace(lidar_range=ranges, voxel_size=[1, 1, 2], grid_size=np.array([8, 8, 1]),
                              max_voxels=64, max_points_per_voxel=2, preprocess=native)
        pcd = SimpleNamespace(mask_ego_points=lambda p: p, mask_points_by_range=lambda p, r: p)
        rt = SimpleNamespace(pre=pre, pcd=pcd, tracer=SimpleNamespace(tagged=tagged))
        xyz = np.repeat(np.array([[2.2, 2.5, 0., .2]], np.float32), 3, axis=0)
        ids = np.array([10, 11, 12])
        original = voxelize(rt, xyz, ids, np.ones(3, bool), [0]*6, [0]*6)
        keep = np.array([False, True, True])
        corrected = voxelize(rt, xyz[keep], ids[keep], keep, [0]*6, [0]*6)
        np.testing.assert_array_equal(original.ids, [[10, 11]])
        np.testing.assert_array_equal(corrected.ids, [[11, 12]])
        self.assertEqual(original.reasons[2], REASONS.index('voxel_point_limit'))
        report = flow(corrected, original, np.array([1, 0, 0]), np.ones(3), cfg)
        self.assertEqual(report['refill_from_point_limit_by_origin']['0'], 1)
        self.assertEqual(report['lost_effective_by_origin']['1'], 1)
        self.assertTrue(identical([original], [original]))
        with self.assertRaisesRegex(ValueError, 'exact A0'):
            reuse_control([original], [corrected])
        empty = voxelize(rt, xyz[:0], ids[:0], np.zeros(3, bool), [0]*6, [0]*6)
        self.assertEqual(empty.ids.shape, (0, 2))
        self.assertFalse(empty.effective.any())


class DatasetPaths(unittest.TestCase):
    def test_relocated_clean_view_checked_against_cloud_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / 'SCOR-W'
            clean = Path(folder) / 'original'
            rel = Path('validate/2021_01_01/0/00001.pcd')
            cold, fog = clean / rel, data / 'fog' / rel
            cold.parent.mkdir(parents=True)
            fog.parent.mkdir(parents=True)
            cold.write_bytes(b'synthetic clean file fixture')
            fog.write_bytes(b'synthetic fog file fixture')
            yaml = cold.with_suffix('.yaml')
            yaml.write_bytes(b'fixture metadata')
            scene, stamp, cav = '2021_01_01', '00001', '0'
            row = dict(scene=scene, timestamp=stamp, cav=cav, split='validate', pose=[0]*6, relative=rel.as_posix(),
                       pcd='/old/server/path.pcd', yaml='/old/server/path.yaml', pcd_sha256=digest(cold), yaml_sha256=digest(yaml))
            layout = dict(scene=scene, cavs=[cav], timestamps=[stamp])
            write(data / 'manifests/VALIDATE_SELECTION.json', dict(split='validate', layout=[layout], rows=[row], frames=1))
            output = data / 'records/validate' / scene / 'clouds' / cav / stamp
            write(output / 'CONTRACT.json', dict(request=row, identity=identity(row)))
            provenance = output / 'provenance.npz'
            provenance.write_bytes(b'fixture sidecar')
            write(output / 'RESULT.json', dict(relative=rel.as_posix(), input_sha256=digest(cold), yaml_sha256=digest(yaml),
                  provenance_sha256=digest(provenance), output_sha256=digest(fog),
                  point_frame_identity=['validate', scene, stamp, cav, digest(cold)]))
            write(output / 'COMMIT.json', dict(contract=identity(row), status='passed', hashes={
                'RESULT.json': digest(output / 'RESULT.json'), 'provenance.npz': digest(provenance)}))
            d = Dataset(data, clean, 'validate', config() | dict(expected_clouds=1, expected_frames=1, expected_scenes=1))
            files, active, pose = d.frame_files((scene, stamp))
            self.assertEqual((active, pose), ([cav], [0]*6))
            self.assertEqual(files[cav].clean, cold)
            gt = np.empty((0, 8, 3))
            self.assertEqual(d.audit_historical_gt((scene, stamp), gt, [], active), 'D6_GT_CACHE_ABSENT')
            history = data / 'stages/D6/frames' / scene / stamp / 'RESULT.json'
            write(history, dict(scene=scene, timestamp=stamp, cavs=active, GT_ids=[], clean_GT_sha256=identity([])))
            self.assertEqual(d.audit_historical_gt((scene, stamp), gt, [], active), 'D6_GT_AND_ROSTER_EXACT')
            with self.assertRaisesRegex(ValueError, 'differs from D6'):
                d.audit_historical_gt((scene, stamp), gt, ['unexpected'], active)
            fog.write_bytes(b'corrupt Fog')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                d.frame_files((scene, stamp))


class Reports(unittest.TestCase):
    def test_ap_and_scene_replicas_count_no_prediction_frames(self):
        blank = match_matrix(np.empty((0, 2)), [], .7)
        low_tp = match_matrix([[1]], [.1], .7)
        high_fp = match_matrix([[0]], [.9], .7)
        rows = [blank, low_tp, high_fp]
        self.assertAlmostEqual(ap(rows, True), .125)
        self.assertAlmostEqual(ap(rows, False), .25)
        draws = np.array([[0, 1], [1, 0], [0, 0]])
        got = bootstrap_scores([[blank, low_tp], [high_fp]], draws)
        np.testing.assert_allclose(got, [ap(rows, True), ap([high_fp, blank, low_tp], True),
                                         ap([blank, low_tp, blank, low_tp], True)])

    def test_stratification_empty_frame_and_box_error(self):
        obj = dict(location=[3, 0, 0], center=[0, 0, 0], angle=[0, 0, 0], extent=[1., .5, .25])
        corners = np.asarray(box_corners(obj))
        offset = corners + [.4, .3, .1]
        self.assertAlmostEqual(box_errors(offset, corners)['center_xy_m'], .5)
        matches = {str(q): match_matrix(np.empty((0, 1)), [], q) for q in (.3, .5, .7)}
        s = Stratified([0, 20], 'distance_m')
        s.add(dict(distance_m=[3]), dict(boxes=[], scores=[], matches=matches))
        result = s.summary()['0.7']
        self.assertEqual(result[0]['gt'], 1)
        self.assertEqual(result[0]['global_ap'], 0.)
        self.assertIsNone(result[1]['global_ap'])

    def test_sparse_alignment_and_point_identity(self):
        gt = np.asarray([box_corners(dict(location=[.5, .5, 0], center=[0, 0, 0], angle=[0, 0, 0], extent=[.49, .49, 1]))])
        comp = Comparison(gt, [0, 0, -1], [1, 1, 2], [2, 2, 1])
        a = dict(coords=np.array([[0, 0, 0, 0], [0, 0, 1, 1]]), features={'pillar_vfe': np.array([[2.], [9.]])},
                 point_ids=np.array([7, 8]), origins=np.array([0, 1]), point_xy=np.array([[.5, .5], [1.5, 1.5]]),
                 point_values=np.array([[.5, .1], [.1, .2]]))
        b = dict(coords=a['coords'][::-1], features={'pillar_vfe': a['features']['pillar_vfe'][::-1]},
                 **{key: a[key][::-1] for key in ('point_ids', 'origins', 'point_xy', 'point_values')})
        out = comp.compare(a, b, True)
        self.assertEqual(out['point_support']['matched'], 1)
        self.assertEqual(metric(out['stages']['pillar_vfe']['target'])['relative_l2'], 0)
        self.assertEqual(metric(out['stages']['pillar_vfe']['background'])['cosine'], 1)

    def test_pilot_full_gate_and_receipt(self):
        cfg = config()
        gate = selection(dict(A0=.68, Clean=.83, A6a=.689, A6b=.681, A6c=.69, A6d=.70, C1=.696, C2=.68), cfg)
        self.assertEqual(gate['full_variants'], ['A0', 'Clean', 'A6a', 'A6b', 'A6c', 'C2'])
        self.assertEqual(gate['geometry_sparsification_encoding'], 'NOT_TESTED_BY_A6')
        self.assertAlmostEqual(gate['interaction_pp'], 0)
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            pilot = root / 'pilot'
            path = root / 'frame.json'
            save_receipt(path, ['a'], dict(score=.9))
            self.assertEqual(load_receipt(path, ['a']), dict(score=.9))
            changed = read(path)
            changed['payload']['score'] = .8
            write(path, changed)
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                load_receipt(path, ['a'])
            with self.assertRaisesRegex(ValueError, 'completed Pilot'):
                full_variants(root, 'base')
            request = dict(base_identity='base', mode='pilot')
            code = identity(request)
            write(pilot / 'CONTRACT.json', dict(identity=code, request=request))
            for name in REPORTS:
                write(pilot / name, {})
            write(pilot / 'RESEARCH_DECISION.json', dict(**gate, mode='pilot', contract=code,
                                                        next_action='RUN_SELECTED_FULL_EXPLICITLY'))
            write(pilot / 'COMPLETION.json', dict(contract=code, status='PASSED',
                                                 outputs={n: digest(pilot / n) for n in REPORTS}))
            self.assertEqual(full_variants(root, 'base')[0], gate['full_variants'])
            write(pilot / 'RESEARCH_DECISION.json', {})
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                full_variants(root, 'base')

    def test_fixed_sampling(self):
        frames = list(range(198))
        result = evenly(frames, 30)
        self.assertEqual(len(result), 30)
        self.assertEqual(len(set(result)), 30)
        self.assertEqual(sorted(result), result)
        self.assertEqual(evenly([1, 2], 30), [1, 2])

    def test_publish_complete_report_set_from_fixture(self):
        cfg = config() | {'scene_resamples': 4}
        s = Summary(cfg, ['A0', 'Clean', 'A6a'])
        blank = match_matrix(np.empty((0, 1)), [], .7)
        f = dict(elements=1, sum_left2=1., sum_right2=1., sum_difference2=0., dot=1.)
        pair = dict(stages={'pillar_vfe': {'target': f, 'background': f}}, point_support=dict(matched=1))
        arrays, receipt = fixture()
        source = align(arrays, 4, 3, receipt)
        cloud = Cloud('0', [0]*6, np.zeros((4, 4), np.float32), np.zeros((3, 4), np.float32), source)
        physical = intensity_stats(cloud, np.ones(3, bool), np.zeros(3), cfg, 2.)
        flow_row = dict(cav='0', by_origin={'1': {'effective': 0}},
                        weather_by_emitted_sensor_distance=[{} for _ in cfg['source_distance_edges_m']])
        raw_row = dict(raw_best_score_iou70=None, invalid_overlapping_anchors=0)
        common = dict(boxes=[], scores=[], matches={str(q): blank for q in (.3, .5, .7)}, targets=[{}],
                      raw_targets=[raw_row], timing_s=dict(forward=.1), gspr_by_origin={})
        shared = dict(scene='a', timestamp='1', active=['0'], includes_features=True, read_decode_s=.04,
                      source_receipts={'0': dict(original=1, output=1, hard=1, weather=0, unknown=0, lost=0, unmodelled_near_field=0)},
                      targets=dict(ids=['t'], distance_m=[3], clean_points=[3], fog_hard_effective_points=[3]),
                      clouds=[{key: physical for key in ('all_emitted', 'a0_effective')}])
        fake_fp = dict(shared=0, new=0, removed=0, new_indices=[])
        with patch('gspr_physical_degradation_a6.analyze.false_positive_transitions', return_value=fake_fp):
            s.add(shared, dict(A0=common | dict(point_flow=[flow_row]), Clean=common | dict(feature_pairs={'A0_to_Clean': pair}),
                               A6a=common | dict(feature_pairs={'Clean': pair}, point_flow=[flow_row])))
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            s.publish(root, 'pilot', dict(uniform_gain=2.), 'test')
            self.assertTrue(all((root / name).is_file() for name in REPORTS))
            self.assertEqual(read(root / 'FINAL_RESULTS.json')['results']['A0']['0.7']['FN'], 1)
            decision = read(root / 'RESEARCH_DECISION.json')
            self.assertEqual(decision['next_action'], 'STOP_AFTER_PILOT')
            self.assertEqual(decision['geometry_sparsification_encoding'], 'NOT_TESTED_BY_A6')
            self.assertEqual(decision['a6d_vs_c1_input']['a0_effective_hard_points'], 1)
            self.assertEqual(decision['a6d_vs_c1_input']['identical_to_uniform_fraction'], 1.)
            intensity = read(root / 'INTENSITY_CORRECTION_REPORT.json')['scopes']['a0_effective']
            self.assertEqual(intensity['overall']['count'], sum(r['count'] for r in intensity['by_sensor_distance_m']))
            text_report = (root / 'FINAL_REPORT.md').read_text(encoding='utf-8')
            self.assertIn('点柱与鸟瞰特征编码，仍待专门实验', text_report)


if __name__ == '__main__':
    unittest.main()
