"""CPU synthetic software contracts, no data, model, ROCm or scientific runs."""
import copy
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gspr_context_propagation_a7.analyze import REPORTS, bootstrap, publish, score_gate
from gspr_context_propagation_a7.background_interventions import (
    DONOR_ID, background_control, changed_cells, clean_restore, verify_raw,
)
from gspr_context_propagation_a7.common import HERE, digest, identity, read, receipt, select_even, write
from gspr_context_propagation_a7.dataset_adapter import Scan
from gspr_context_propagation_a7.evaluate import anchor_stages, box_error, observe_postprocessor, stage_transitions
from gspr_context_propagation_a7.feature_hooks import channel_stats, compare
from gspr_context_propagation_a7.pipeline import assert_equal, target_cohorts, verify_control
from gspr_context_propagation_a7.run import pilot_gate
from gspr_context_propagation_a7.target_protection import Geometry, Slots, native_slots, verify_slots


def boxes(x, y, yaw=0.):
    from shared_weather_benchmark.geometry import box_corners
    return np.asarray(box_corners(dict(location=[x, y, 0], center=[0]*3, angle=[0, yaw, 0],
                                       extent=[1.1, .6, .8])))


def geo():
    focus = np.asarray([boxes(2, 2, 40)])
    all_known = np.asarray([*focus, boxes(5, 5, -22)])
    return Geometry(all_known, focus, [0, 0, -2], [1, 1, 4], [16, 16, 1])


def scan(points):
    a = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    return Scan('ego', (0,)*6, np.eye(4), a, a, np.arange(len(a)), False)


class Protection(unittest.TestCase):
    def test_rotated_box_intersection_and_unscored_other_target(self):
        g = geo()
        self.assertTrue(g.protected[1, 2])
        self.assertTrue(g.protected[4, 5])
        self.assertFalse(g.protected[7, 7])
        self.assertTrue(g.region(0, 12)[7, 7])
        self.assertFalse(g.region(0, 12)[4, 5])
        self.assertEqual(g.region(0, 1).sum(), 0)

    def test_restore_never_copies_other_annotated_points(self):
        g = geo()
        old = scan([[2.1, 2.1, 0, .1], [5.1, 5.1, 0, .2], [7.3, 7.1, 0, .3], [15.2, 15.2, 0, .4]])
        donor = scan([[2.1, 2.1, 0, .8], [5.1, 5.1, 0, .9], [7.8, 7.8, 0, .5]])
        r = g.region(0, 12)
        xyzi, ids = clean_restore(old, donor, g, r)
        np.testing.assert_array_equal(ids, [0, 1, 3, DONOR_ID+2])
        np.testing.assert_array_equal(xyzi[:3], old.points[[0, 1, 3]])
        verify_raw(old, xyzi, ids, g, r, True)
        wrong = xyzi.copy()
        wrong[1, 3] = .99
        with self.assertRaisesRegex(ValueError, 'raw XYZI'):
            verify_raw(old, wrong, ids, g, r, True)
        with self.assertRaisesRegex(ValueError, 'raw XYZI'):
            verify_raw(old, np.vstack((xyzi, donor.points[1])), np.append(ids, DONOR_ID+1), g, r, True)
        clean, tag = clean_restore(old, old, g, r)
        np.testing.assert_array_equal(clean, old.points)
        np.testing.assert_array_equal(tag, old.ids)

    def test_same_count_can_still_fail_slot_identity(self):
        g = geo()
        v = np.zeros((2, 2, 4), dtype=np.float32)
        coords = np.array([[0, 2, 2], [0, 7, 7]])
        old = Slots(dict(voxel_coords=coords, voxel_features=v, voxel_num_points=np.array([2, 2])), np.array([[1, 2], [3, 4]]))
        cropped = Slots(dict(old.features), np.array([[2, 1], [3, 4]]))
        with self.assertRaisesRegex(ValueError, 'slot IDs/order'):
            verify_slots(old, cropped, g.protected, g.region(0, 12), True)
        tune = v.copy()
        tune[1, 0, 3] = 0.5
        after = Slots(dict(old.features, voxel_features=tune), old.ids)
        mask, l2 = changed_cells(old, after, g)
        self.assertEqual(mask.sum(), 1)
        self.assertAlmostEqual(l2, .25)
        self.assertEqual(verify_slots(old, after, g.protected, g.region(0, 12), True)['protected_slots'], 2)

    def test_tagging_duplicate_points_keeps_native_rows(self):
        a = np.asarray([[7, 7, 0, .2], [7, 7, 0, .2]], dtype=np.float32)
        v = a[None]
        c, n = np.array([[0, 7, 7]]), np.array([2])
        pre = SimpleNamespace(preprocess=lambda xyz: dict(voxel_features=v, voxel_coords=c, voxel_num_points=n),
                              grid_size=[16, 16, 1], lidar_range=[0, 0, -2, 16, 16, 2], voxel_size=[1, 1, 4])
        tag = SimpleNamespace(tagged=lambda xyz: (np.concatenate((v, np.array([[[0], [1]]])), -1), c, n))
        np.testing.assert_array_equal(native_slots(pre, tag, a, np.array([118, 113])).ids, [[118, 113]])
        tag.tagged = lambda xyz: (np.concatenate((v, np.array([[[1], [0]]])), -1), c, n)
        with self.assertRaisesRegex(ValueError, 'first-in-cell'):
            native_slots(pre, tag, a, np.array([118, 113]))
        tag.tagged = lambda xyz: (np.concatenate((v, np.array([[[1], [1]]])), -1), c, n)
        with self.assertRaisesRegex(ValueError, 'tagged point identities'):
            native_slots(pre, tag, a, np.array([118, 113]))

    def test_seeded_control_uses_only_weather_positions_and_protects_targets(self):
        g = geo()
        old = scan([[2.1, 2.1, 0, .1], [5.1, 5.1, 0, .2], [7.3, 7.1, 0, .3], [8.1, 8.2, 0, .38]])
        donor = scan([[7.7, 7.8, 0, .8], [7.8, 7.8, 0, .9], [7.9, 7.8, 0, .7]])
        a, ids = background_control(old, donor, g, g.region(0, 12), np.random.default_rng(42))
        b, tags = background_control(old, donor, g, g.region(0, 12), np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ids, tags)
        self.assertTrue({tuple(row) for row in a[:, :3]} <= {tuple(row) for row in old.points[:, :3]})
        self.assertTrue(((a[:, 3] >= 0) & (a[:, 3] <= 1)).all())
        verify_raw(old, a, ids, g, g.region(0, 12), True)


class NativeCandidateTrace(unittest.TestCase):
    def test_native_indices_track_size_nms_and_range(self):
        score_mask = np.array([True, False, True, True, True, False, True])
        valid = np.array([True, False, True, True, True])
        # Anchor 2 fails the size/height mask, 3 is suppressed and 4 is out of range.
        flags, shortlist, kept = anchor_stages(score_mask, valid, np.array([.8, .3, .9, .6]),
                                               np.array([2, 0, 3]), np.array([False, True, True]))
        np.testing.assert_array_equal(flags, [5, 0, 1, 3, 4, 0, 5])
        np.testing.assert_array_equal(shortlist, [4, 0, 6, 3])
        np.testing.assert_array_equal(kept, [4, 0, 6])
        with self.assertRaisesRegex(ValueError, 'invalid indices'):
            anchor_stages(score_mask, valid, np.array([.8, .3, .9, .6]), np.array([2, 2]), np.array([True, True]))

    def test_top1000_and_no_remaining_candidates(self):
        score_mask = np.ones(1001, dtype=bool)
        flags, shortlist, kept = anchor_stages(score_mask, score_mask, np.arange(1001),
                                               np.array([1000]), np.array([True]))
        self.assertEqual(len(shortlist), 1000)
        self.assertEqual(flags[0], 2)
        self.assertEqual(flags[1000], 5)
        np.testing.assert_array_equal(kept, [1000])
        flag, shortlist, kept = anchor_stages(np.array([True]), np.array([False]), np.empty(0),
                                              np.empty(0, dtype=int), np.empty(0, dtype=bool))
        np.testing.assert_array_equal(flag, [1])
        self.assertEqual(len(shortlist) + len(kept), 0)

    def test_capture_uses_actual_scores_corners_and_masks(self):
        native_scores = np.array([.1, .9, .2], dtype=np.float32)
        mask = np.array([False, True, False])
        corners = np.full((1, 8, 3), 0.1, dtype=np.float32)
        valid = np.array([True])
        keep = np.array([0])
        torch = SimpleNamespace(masked_select=lambda values, flags: values[flags])
        util = SimpleNamespace(project_box3d=lambda *args: corners, remove_large_pred_bbx=lambda *args: valid,
            remove_bbx_abnormal_z=lambda *args: valid, get_mask_for_boxes_within_range_torch=lambda *args: valid,
            nms_rotated=lambda *args: keep)
        original = dict(util.__dict__)
        select = torch.masked_select
        trace = {}
        with ExitStack() as stack:
            observe_postprocessor(stack, torch, util, trace)
            torch.masked_select(np.zeros((3, 7)), np.repeat(mask[:, None], 7, axis=1))
            chosen_scores = torch.masked_select(native_scores, mask)
            projected = util.project_box3d(None, None)
            self.assertIs(util.remove_large_pred_bbx(projected, 'v2xr'), valid)
            self.assertIs(util.remove_bbx_abnormal_z(projected), valid)
            self.assertIs(util.nms_rotated(projected, chosen_scores, .15), keep)
            self.assertIs(util.get_mask_for_boxes_within_range_torch(projected, None), valid)
        self.assertIs(trace['scores'][0], native_scores)
        self.assertIs(trace['scores'][1], mask)
        self.assertIs(trace['scores'][2], chosen_scores)
        self.assertIs(trace['projected'], corners)
        self.assertIs(trace['nms'][0], corners)
        self.assertIs(trace['nms'][2], keep)
        self.assertIs(torch.masked_select, select)
        self.assertEqual(util.__dict__, original)


class Analysis(unittest.TestCase):
    def setUp(self):
        self.cfg = read(HERE / 'config.json')

    def test_same_slice_stats_and_near_zero(self):
        r = channel_stats(np.eye(2), np.zeros((2, 2)), 1e-8, 1e-5)
        self.assertEqual(r['near_zero_reference_cells'], 2)
        self.assertIsNone(r['cosine'])
        self.assertTrue(np.isfinite(r['relative_l2']))
        self.assertEqual(r['changed_cells'], 2)

    def test_registered_feature_spread_and_matched_target_points(self):
        g = geo()
        shape = (1, 2, 16, 16)
        ref = np.zeros(shape, np.float32)
        shifted = ref.copy()
        shifted[..., 2, 2] = 1
        yy, xx = np.indices((8, 8))
        def make(v):
            return SimpleNamespace(coords=np.array([[0, 0, 2, 2]]), point_valid=np.array([[True]]),
                points=np.array([[[.5, .3]]]), anchors=g.xy(yy, xx, 2), attention={},
                maps=dict(scatter=v, pillar_vfe=np.array([[.2, .2]]), backbone_0=v[..., ::2, ::2], head_cls=v[..., ::2, ::2]))
        edited = np.zeros((1, 16, 16), bool)
        edited[0, 7, 7] = True
        slots = [Slots({}, np.array([[8]]))]
        result = compare(make(shifted), make(ref), g, [2], edited, self.cfg, slots, slots)
        self.assertEqual(result['gspr_matched_target_points']['cells'], 1)
        self.assertAlmostEqual(result['layers']['scatter'][0]['spread_distance_max_m'], np.sqrt(50))

    def test_control_error_and_gate(self):
        initial = dict(cav='0', edited_vehicle=True, region_cells=20, net_points=10, changed_voxels=3,
                       new_slots=6, intensity_quantile_change=.2, slot_input_l2sq=9., density_after=[0, 0, 2],
                       boundary_m_hist=[0, 1, 2])
        value = dict(initial, net_points=7, density_after=[0, 2], intensity_quantile_change=None)
        error = verify_control([initial], [value])[0]
        self.assertEqual(error['net_point_error'], -3)
        self.assertEqual(error['density_hist_l1'], 4)
        self.assertIsNone(error['intensity_shift_error'])
        self.assertTrue(score_gate(1, .5, 10, 100, 105, [.3]*6, [.6]*6, self.cfg)[0])
        self.assertFalse(score_gate(2, 1, 10, 100, 106, [.3]*6, [.6]*6, self.cfg)[0])
        self.assertFalse(score_gate(2, 1, 10, 100, 100, [-.1]*5+[12], [.6]*6, self.cfg)[0])
        self.assertEqual(bootstrap([1, 1], self.cfg)['interval95_pp'], [1., 1.])

    def test_prediction_and_cohort_identity(self):
        blank = dict(boxes=[], scores=[], none=True, matches={'0.7': {'pairs': []}})
        solo = dict(blank, matches={'0.7': {'pairs': [{'object_id':'a'}]}})
        row = dict(fixed=[dict(object_id='a')], corners=np.asarray([boxes(2, 2)]))
        got = target_cohorts(blank, solo, [[10], [0]], [[4], [3]], row)['a']
        self.assertTrue(got['single_hit_cooperative_miss'] and got['weak_ego_peer_support'])
        self.assertFalse(got['original_correct'])
        assert_equal(blank, copy.deepcopy(blank), 'same')
        with self.assertRaisesRegex(ValueError, 'identity check failed'):
            assert_equal(blank, solo, 'different')
        self.assertEqual(stage_transitions({'targets':{'a':{'stage':'nms_suppression'}}},
                                           {'targets':{'a':{'stage':'detected'}}}), {'nms_suppression->detected':1})
        self.assertEqual(box_error(boxes(2, 2), boxes(2, 2))['center_error_m'], 0)

    def test_results_cover_all_requested_artifacts(self):
        cfg = self.cfg | {'bootstrap_samples': 8}
        def standin(rows, threshold):
            gt = sum(r['gt'] for r in rows)
            return dict(ap=0. if gt else None, GT=gt, TP=0, FP=0, FN=gt)
        targets = dict(a=dict(stage='localization', best_eligible_score=None, best_eligible_logit=None, best_raw_iou=0.))
        cohorts = dict(a=dict(original_correct=False, original_miss=True, single_hit_cooperative_miss=False,
                              weak_ego_peer_support=False, distance_ego_m=1., weather_total_slots=0, clean_total_slots=1))
        arm = dict(boxes=[], scores=[], matches={str(q): dict(gt=1, tp=[], fp=[], pairs=[]) for q in (.3,.5,.7)},
                   targets=targets, geometry_audit=[], cohorts=cohorts, background=[])
        clean = [dict(frame=['s','1'], meta={}, result=dict(Clean=arm | {'clean_same_condition_exact': True}))]
        weather = {'fog': [dict(frame=['s','1'], result=dict(A0=arm, A7a=arm, A7b=arm, A7c=arm,
                    **{f'A7d_{k}': arm for k in cfg['random_seeds']}))]}
        with tempfile.TemporaryDirectory() as temp, patch('gspr_context_propagation_a7.analyze.ap_stats', standin):
            out = Path(temp)
            publish(out, clean, weather, cfg, 'sample', 'pilot')
            self.assertEqual(set(p.name for p in out.iterdir()), set(REPORTS))
            result = read(out / 'RESEARCH_DECISION.json')['by_weather']['fog']
            self.assertFalse(result['eligible'])
            self.assertEqual(result['full_experiments'], [])

    def test_receipt_corruption_and_weather_specific_full_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            key = dict(sample='1')
            receipt(p / 'receipt.json', key, {'value':[1]})
            self.assertEqual(receipt(p / 'receipt.json', key), {'value':[1]})
            bad = read(p / 'receipt.json')
            bad['payload']['value'][0] = 2
            write(p / 'receipt.json', bad)
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                receipt(p / 'receipt.json', key)
            folder = p / 'pilot'
            request = dict(mode='pilot', base='base')
            code = identity(request)
            write(folder / 'CONTRACT.json', dict(id=code, request=request))
            experiments = ['A0', 'A7b', 'A7c', *(f'A7d_{s}' for s in self.cfg['random_seeds'])]
            name = 'RESEARCH_DECISION.json'
            for expected in {'RESULT_INDEX.json', *REPORTS} - {name}:
                write(folder / expected, {})
            write(folder / name, dict(contract=code, mode='pilot', by_weather=dict(
                fog=dict(eligible=False), snow=dict(eligible=True, full_experiments=experiments))))
            write(folder / 'COMPLETE.json', dict(status='PASSED', contract=code,
                  outputs={f: digest(folder / f) for f in {'RESULT_INDEX.json', *REPORTS}}))
            self.assertEqual(pilot_gate(p, 'base', self.cfg)[0], {'snow': experiments})
            self.assertEqual(len(select_even(list(range(201)), 30)), 30)


if __name__ == '__main__':
    unittest.main()
