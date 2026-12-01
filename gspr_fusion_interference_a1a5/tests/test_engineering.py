import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gspr_fusion_interference_a1a5.analyze import generate, paired_scene
from gspr_fusion_interference_a1a5.common import config
from gspr_fusion_interference_a1a5.dataset_adapter import summarize_labels
from gspr_fusion_interference_a1a5.fusion_interventions import Fusion
from gspr_fusion_interference_a1a5.matched_controls import Plan, build, match
from gspr_fusion_interference_a1a5.observation_states import audit, coarse_coverage, states
from gspr_fusion_interference_a1a5.pipeline import opportunities
from gspr_fusion_interference_a1a5.reference.common import receipt
from gspr_fusion_interference_a1a5.run import REPORTS
from scorw_diagnostics.core import read, write


class Engineering(unittest.TestCase):
    def test_sources_and_fallback(self):
        def row(levels, nonzero, valid=True):
            return dict(file='test_fixture', levels=levels, nonzero=nonzero, points=10, valid=valid)
        result = summarize_labels(dict(clean=[row([0.], 0)], fog=[row([0., .2], 2)], snow=[row([0.], 0)]))
        self.assertTrue(result['fog']['verified'])
        self.assertFalse(result['snow']['verified'])
        bad = summarize_labels(dict(clean=[row([0., .1], 1)], fog=[row([0., .2], 2)], snow=[row([0., .2], 2)]))
        self.assertFalse(any(x['verified'] for x in bad.values()))

    def test_conservative_coarse_states(self):
        c = np.array([[[3, 3], [0, 0]], [[3, 3], [0, 0]]])
        p = np.array([[[0, 2], [0, 0]], [[3, 3], [0, 0]]])
        r = np.array([[[0, 0], [0, 0]], [[3, 3], [0, 0]]])
        observed = dict(physical=p, physical_retained=r, physical_added=p-r, slots=p, slots_retained=r, slots_added=p-r)
        fine = states({'slots': c}, observed, 1, True, config())
        self.assertTrue(fine['S1'][0, 0])
        self.assertTrue(fine['S2'][1, 0])
        self.assertEqual(fine['eligible'][:, 0].sum(), 2)
        self.assertFalse(states({'slots': c}, observed, 1, False, config())['S2'].any())
        occupied = {**observed, 'physical_retained': p, 'slots_retained': p, 'physical_added': p*0, 'slots_added': p*0}
        coarse = states({'slots': c}, occupied, 2, True, config())
        self.assertFalse(coarse['missing'].any())
        self.assertTrue(coarse['S3'][0, 0])

    def test_coarse_coverage_keeps_sparse_residuals_out_of_the_main_mask(self):
        clean = np.zeros((2, 8, 8), dtype=int)
        clean[:, 0, 0] = (20, 5)
        current = np.zeros_like(clean)
        current[1, 0, 0] = 5
        current[0, 3, 3] = 2
        observed = dict(physical=current, physical_retained=current, physical_added=current*0,
                        slots=current, slots_retained=current, slots_added=current*0)
        fine = states({'slots': clean}, observed, 1, True, config())
        self.assertTrue(fine['eligible'][0, 0])
        for stride in (4, 8):
            coarse = states({'slots': clean}, observed, stride, True, config())
            self.assertTrue(coarse['S3'][0, 0])
            self.assertFalse(coarse['eligible'][0, 0])
            report = audit(coarse, coarse_coverage(fine, coarse, stride, clean.shape, True))
            for name in ('fine_eligible_but_coarse_ineligible', 'fine_missing_kept_with_retained_physical_points',
                         'fine_missing_coarse_S3_one_or_two_usable_slots_with_peer_support'):
                self.assertEqual(report[name]['by_vehicle'], [1, 0])

    def test_match_only_uses_quota_to_choose_sites(self):
        n = 30
        physical = np.tile([0, 4, 4], (n, 1))
        support = physical > 0
        distance = np.full(physical.shape, 10.)
        norms = np.full(physical.shape, .5)
        weak = physical == 0
        for op in ('A1', 'A2', 'A3'):
            plans = []
            for start in (0, 10):
                wanted = np.zeros_like(weak)
                wanted[start:start+4] = weak[start:start+4]
                main = build(op, wanted, support, physical)
                a4, stats = match(op, main, physical, distance, norms, support, None, config(), 77)
                self.assertEqual(stats['sites'], 4)
                self.assertEqual(stats['sources'], 4)
                plans.append(a4)
                full = build(op, weak, support, physical, preserve_sparse=True)
                a5, _ = match(op, main, physical, distance, norms, support, full, config())
                self.assertTrue(np.all(~a5.mask | full.mask))
            np.testing.assert_array_equal(plans[0].mask, plans[1].mask)
            np.testing.assert_array_equal(plans[0].donor, plans[1].donor)
        sparse = np.ones((1, 2), dtype=int)
        self.assertEqual(build('A2', sparse.astype(bool), sparse.astype(bool), sparse, preserve_sparse=True).mask.tolist(), [[False, True]])

    def test_a5_matches_multireturn_s2_budget_outside_the_ordinary_point_bin(self):
        cfg = config()
        physical = np.column_stack(([0]*4 + [5]*6 + [1]*10, [4]*20))
        support = np.broadcast_to([False, True], physical.shape)
        target = np.zeros_like(physical, dtype=bool)
        target[:10, 0] = True
        distance = np.full(physical.shape, 10.)
        norms = np.ones(physical.shape)
        weak = physical <= cfg['ordinary_max_physical_points']
        for operator in ('A1', 'A2', 'A3'):
            with self.subTest(operator=operator):
                main = build(operator, target, support, physical)
                full = build(operator, weak, support, physical, preserve_sparse=True)
                plan, details = match(operator, main, physical, distance, norms, support, full, cfg)
                self.assertEqual(details['sites'], 10)
                self.assertEqual(details['by_source_pattern']['1']['missing'], 0)
                self.assertTrue(np.all(~plan.mask | full.mask))
                self.assertNotIn('source_physical_point_bins', details['exact_match_fields'])
                self.assertEqual(details['physical_point_source_bins']['requested'][:3], [4, 0, 6])
                self.assertEqual(details['physical_point_source_bins']['matched'][:3], [4, 6, 0])
                _, random = match(operator, main, physical, distance, norms, support, None, cfg, 77)
                self.assertIn('source_physical_point_bins', random['exact_match_fields'])
                self.assertEqual(random['physical_point_source_bins']['requested'], random['physical_point_source_bins']['matched'])
                different_distance = distance.copy()
                different_distance[10:, 0] = 50.
                _, mismatch = match(operator, main, physical, different_distance, norms, support, full, cfg)
                self.assertEqual(mismatch['sites'], 4)

    def test_receipt_and_scene_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = Path(tmp) / 'row.json'
            receipt(row, 'input', {'v': [1]})
            self.assertEqual(receipt(row, 'input'), {'v': [1]})
            bad = read(row)
            bad['payload']['v'] = [2]
            write(row, bad)
            with self.assertRaises(ValueError):
                receipt(row, 'input')
        delta = paired_scene(dict(a=2., b=6.), dict(a=1., b=3.), config())
        self.assertEqual(delta['equal_scene_mean_pp'], 2.)
        self.assertEqual(delta['leave_one_scene_out_mean_pp'], dict(a=3., b=1.))

    def test_report_inventory_and_pilot_decision(self):
        cfg = config()
        def result(stage):
            detected = stage == 'detected'
            target = dict(stage=stage, **(dict(center_error_m=1., size_error_m=[1., 2., 3.], yaw_error_deg=5., matched_iou=.8, matched_score=.95) if detected else {}))
            matches = {s: dict(gt=1, tp=[int(detected)], fp=[0], pairs=[]) for s in ('0.3', '0.5', '0.7')}
            return dict(targets={'7': target}, matches=matches, boxes=[], scores=[], forward_seconds=.1)
        obs, out = [], []
        for i in range(6):
            base, edit = result('localization'), result('detected')
            arm = 'A1'
            full = dict(sites=1, sources=1, requested_sites=1, grid_sites=1, fusion_components=1, fusion_squared_delta=1.)
            edit['attention'] = {'2': full}
            observed = {name: dict(source_cells=1, cells=1) for name in ('eligible', 'fine_eligible_but_coarse_ineligible',
                        'fine_missing_coarse_S3_one_or_two_usable_slots_with_peer_support')}
            obs.append(dict(scene=str(i), stamp='10', weather={'fog': dict(A0=base, observation={'4': observed},
                            target_states={'7': dict(ego_native_slots=0, distance_ego_m=35., S1=True)})}))
            names = [*(f'A4_{arm}_{s}' for s in cfg['random_seeds']), f'A5_{arm}_matched', f'A5_{arm}_full']
            matching = dict(requested_sites=1, sites=1, requested_sources=1, sources=1, incidental_site_overlap=0, incidental_source_overlap=0,
                            exact_match_fields=['source_distance_bins'], physical_point_bin_edges=cfg['point_edges'],
                            physical_point_source_bins={'requested': [0, 0, 1], 'matched': [0, 1, 0]})
            out.append(dict(weather={'fog': dict(arms={arm: edit, **{n: {**base, 'attention': {'2': full}} for n in names}},
                        control_matching={n: {'2': matching} for n in names[:-1]})}))

        def synthetic_ap(rows, threshold):
            tp = sum(sum(r['tp']) for r in rows)
            gt = sum(r['gt'] for r in rows)
            return dict(ap=tp/gt if gt else None, GT=gt, TP=tp, FP=0, FN=gt-tp)

        with (tempfile.TemporaryDirectory() as tmp, patch('gspr_fusion_interference_a1a5.analyze.ap_stats', synthetic_ap),
              patch('gspr_fusion_interference_a1a5.analyze.paired_false_positives', return_value=dict(new=0, removed=0, new_indices=[]))):
            target = Path(tmp)
            decision = generate(target, 'pilot', cfg, {'fog': {'verified': True}}, obs, out, opportunities(obs), {('fog', 'A1')})
            self.assertEqual(decision['eligible'], {'fog': ['A1']})
            self.assertTrue(all(decision['weather']['fog']['A1']['matching_checks']['A5_A1_matched'].values()))
            report = read(target / 'RANDOM_CONTROL_MATCHING.json')['fog']['A5_A1_matched']
            self.assertEqual(report['per_stride']['2']['physical_point_source_bins']['matched'], [0, 6, 0])
            report = read(target / 'OBSERVATION_STATE_AUDIT.json')['opportunities']['fog']['observation_by_stride']['4']
            self.assertEqual(report['fine_eligible_but_coarse_ineligible']['source_cells'], 6)
            self.assertIn('| 4 | 6 | 6 | 6 |', (target / 'FINAL_REPORT.md').read_text('utf-8'))
            self.assertEqual({p.name for p in target.iterdir()}, REPORTS - {'RESULT_INDEX.json', 'OBSERVATION_OPPORTUNITIES_BEFORE_INTERVENTIONS.json'})


@unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'PyTorch unavailable on this machine')
class NativeMath(unittest.TestCase):
    def toy(self, features):
        import torch

        x = torch.as_tensor(features, dtype=torch.float32).reshape(-1, 1, 1, 2)
        a = len(x)
        z = x.view(a, 1, 2).permute(2, 0, 1)
        weights = torch.bmm(z, z.transpose(1, 2)).softmax(-1)
        native = torch.bmm(weights, z).permute(1, 2, 0).view(a, 1, 1, 2)[:1]
        return Fusion(x, native, 1.)

    def test_two_vehicle_manual(self):
        fusion = self.toy([[1, 5], [2, 7]])
        plan = Plan(np.array([[True, False], [False, False]]), np.array([1, -1]), np.array([[False, True], [False, False]]))
        expected = {'A1': 2*math.e/(1+math.e), 'A2': 2., 'A3': (1+2*math.e**2)/(1+math.e**2)}
        for arm, want in expected.items():
            actual, stats = fusion.edit(arm, plan)
            self.assertAlmostEqual(actual[0, 0, 0, 0].item(), want, places=6)
            self.assertEqual(actual[0, 0, 0, 1].item(), fusion.output[0, 0, 0, 1].item())
            self.assertEqual(stats['sites'], 1)
            self.assertEqual(fusion.x[:, 0, 0, 0].tolist(), [1., 2.])

    def test_three_vehicle_manual_and_fallback(self):
        fusion = self.toy([[1, 0], [2, 1], [3, 2]])
        plans = Plan(np.array([[True, False, True], [True, True, True]]), np.array([1, 1]), np.array([[False, True, False], [True, True, True]]))
        a1 = 2*math.e**2/sum(math.e**j for j in (1, 2, 3))
        a3 = sum(j*math.e**(2*j) for j in (1, 2, 3))/sum(math.e**(2*j) for j in (1, 2, 3))
        for arm, want in (('A1', a1), ('A2', 2.), ('A3', a3)):
            actual, stats = fusion.edit(arm, plans)
            # All sources masked: retain the native output at the second position.
            self.assertEqual(stats['no_valid_source_sites'], 1)
            self.assertEqual(actual[0, 0, 0, 1].item(), fusion.output[0, 0, 0, 1].item())
            self.assertAlmostEqual(actual[0, 0, 0, 0].item(), want, places=6)
        single = self.toy([[1, 2]])
        plan = Plan(np.zeros((2, 1), bool), np.full(2, -1), np.zeros((2, 1), bool))
        for arm in ('A1', 'A2', 'A3'):
            self.assertIs(single.edit(arm, plan)[0], single.output)
