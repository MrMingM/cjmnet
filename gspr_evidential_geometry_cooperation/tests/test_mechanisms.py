"""Synthetic regression tests, independent of the archived weights and clouds."""
from importlib.util import find_spec
import signal
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import numpy as np

from gspr_context_propagation_a7.target_protection import Geometry, Slots
from gspr_evidential_geometry_cooperation.common import HERE, code_identity, diagnostic_identity, identity, read
from gspr_evidential_geometry_cooperation.diagnostics.d1_observability import isolated_region, masks_for_counts, preserve_unselected
from gspr_evidential_geometry_cooperation.diagnostics.d2_uncertainty import matched_controls
from gspr_evidential_geometry_cooperation.scheduler import Supervisor, devices, install_signal_handlers, jobs_for
from gspr_evidential_geometry_cooperation.summaries import pr_curve


class ObservationTests(unittest.TestCase):
    def test_target_groups_and_protected_overlap(self):
        chosen = masks_for_counts([0, 1, 3, 20, 21])
        self.assertEqual(chosen['sparse_1_20'].tolist(), [False, True, True, True, False])
        box = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
        boxes = np.stack((box, box+[1,0,0], box+[4,0,0]))
        geo = Geometry(boxes, boxes, [-1,-1,-1], [.5,.5,3], [16,8,1])
        region, allowed = isolated_region(geo, boxes, boxes, [True,False,True])
        self.assertEqual(allowed.tolist(), [False,False,True])
        self.assertTrue(region.any())

    def test_preserve_native_slots_when_capacity_is_full(self):
        def slot(cells, ids):
            return Slots(dict(voxel_coords=np.asarray([[0,0,x] for x in cells]), voxel_num_points=np.ones(len(cells),dtype=int)),
                         np.asarray(ids)[:,None])

        base, edit = slot([0,1,4], [10,11,14]), slot([0,2,3,4], [90,12,13,94])
        out, drop = preserve_unselected(base, edit, np.array([[0,1,1,1,0]],dtype=bool), 3)
        self.assertEqual(out.ids.ravel().tolist(), [10,14,12])
        self.assertEqual(drop, 1)

    def test_d2_matched_noise_and_uniform_budgets(self):
        cfg = read(HERE/'config.json')
        r, u = np.array([.55,.57,.61,.59,.9]), np.array([.25,.26,.3,.31,.12])
        args = (r,u,np.ones(5,bool),np.array([0,1,1,-1,0]),np.full(5,12.),np.full(5,2))
        edits, coverage = matched_controls(*args,.05,cfg,23)
        self.assertEqual(coverage['exact_matched'], 1)
        base = edits['retained'].sum()
        self.assertGreater(base, 0)
        for other in ('added','uniform','random'):
            self.assertAlmostEqual(edits[other].sum(), base)
            self.assertTrue(np.all(r+edits[other] <= 1))

    def test_operating_points_group_tied_prediction_scores(self):
        matches = dict(gt=2, tp=[1,0,1], fp=[0,1,0], score=[.7,.7,.5])
        before = pr_curve([matches], 0,2)
        self.assertEqual(before['tp'], [0,1,2])
        self.assertEqual(before['equal_fp_budget_recall'], 0.)
        self.assertEqual(before['equal_recall_fp'], 1)


class SchedulerTests(unittest.TestCase):
    def test_signal_handlers_keep_nohup_and_foreground_behavior(self):
        def handler(*_):
            pass

        with patch.object(signal, 'SIGHUP', 1, create=True), patch.object(signal, 'signal') as install, \
                patch.object(signal, 'getsignal', return_value=signal.SIG_IGN) as current:
            self.assertEqual(install_signal_handlers(handler), 'ignored (inherited)')
            self.assertEqual(install.call_args_list, [call(signal.SIGTERM, handler), call(signal.SIGINT, handler)])
            install.reset_mock()
            current.return_value = signal.SIG_DFL
            self.assertEqual(install_signal_handlers(handler), 'controlled stop')
            install.assert_called_with(signal.SIGHUP, handler)

    def test_resume_identity_is_scoped_to_verified_diagnostics(self):
        pins = read(HERE/'SOURCE_SHA256.json')
        previous = 'f94e85c3c96b43d7eca1a54a5d33b2b53f6aa18f35c28a8b64275f9e9801fc20'
        code = code_identity()
        self.assertNotEqual(code, previous)
        for job in ('D1', 'D1_scorw', 'D2', 'D3', 'D4'):
            self.assertEqual(diagnostic_identity(code, job), previous)
        for job in ('T0', 'T1', 'T2', 'T3', 'preflight'):
            self.assertEqual(diagnostic_identity(code, job), code)
        for path in ('scheduler.py', 'evaluate.py'):
            changed = dict(pins, files=pins['files'] | {f'{HERE.name}/{path}': 'a'*64})
            with patch('gspr_evidential_geometry_cooperation.common.read', return_value=changed):
                self.assertEqual(diagnostic_identity(identity(changed), 'D4'), identity(changed))

    def test_native_four_card_mapping_and_isolation(self):
        cards = devices('4,5,6,7')
        scheduler = Supervisor()
        calls = []

        def runner(phase, job, card):
            calls.append((phase,job,card))
            return 1 if job == 'D2' else 0

        with patch.object(scheduler, 'worker', side_effect=runner):
            out = scheduler.wave('smoke',['D1','D2','D3','D4'],cards)
        self.assertEqual(set(calls), {('smoke','D1',4),('smoke','D1_scorw',4),('smoke','D2',5),('smoke','D3',6),('smoke','D4',7)})
        self.assertEqual(out['D2'],1)
        self.assertEqual(out['D4'],0)
        self.assertEqual(jobs_for('train','T1'), (['D2','D3'],['T1']))


@unittest.skipUnless(find_spec('torch'), 'PyTorch is not installed in the local static-check environment')
class TensorTests(unittest.TestCase):
    def test_soft_dedup_keeps_unaffected_cells_and_neighbor_gradient(self):
        import torch
        from gspr_evidential_geometry_cooperation.models.backbone_adapter import Adapter
        from gspr_evidential_geometry_cooperation.models.complementary_assembly import pooled_injection_ratio

        ratio = torch.zeros(1, 4, 8)
        ratio[0, 0, 0] = .25
        pooled = pooled_injection_ratio(ratio, (1, 2))
        self.assertEqual(pooled.tolist(), [[[.25/16, 0.]]])
        with self.assertRaises(ValueError):
            pooled_injection_ratio(ratio, (1, 3))
        adapter = Adapter(None)
        adapter.lineage = [ratio]
        x = torch.tensor([[[[0., 0.]]], [[[2., 2.]]]], requires_grad=True)
        original = torch.ones(1, 1, 1, 2)
        fusion = SimpleNamespace(att=SimpleNamespace(sqrt_dim=1.))
        corrected = adapter._deduplicate(fusion, (x, torch.tensor([2])), original)
        self.assertEqual(float(corrected[0, 0, 0, 1]), 1.)
        self.assertAlmostEqual(float(corrected[0, 0, 0, 0]), 2*(1-.25/16)/(2-.25/16), places=6)
        corrected.sum().backward()
        self.assertGreater(float(x.grad[1, 0, 0, 0]), 0.)
        adapter.switches.add('deduplicate')
        self.assertIs(adapter._deduplicate(fusion, (x, torch.tensor([2])), original), original)

    def test_sparse_calibration_favors_uncertainty_over_noise(self):
        import torch
        from gspr_evidential_geometry_cooperation.models.degradation_encoder import DegenerationEncoder

        encoder = DegenerationEncoder()
        valid = torch.tensor([[True, False], [True, False], [False, False]])
        br = torch.tensor([[.1, 0.], [.1, 0.], [0., 0.]])
        u = torch.tensor([[.9, 0.], [.1, 0.], [0., 0.]])
        original = torch.zeros(3, 1, 1)
        delta = encoder.calibrate(original, torch.ones_like(original), valid, br, u)
        self.assertGreater(float(delta[0]), float(delta[1]))
        self.assertEqual(float(delta[2]), 0.)

    def test_joint_evidence_uses_applied_weights_and_keeps_d4_reference(self):
        import torch
        from gspr_evidential_geometry_cooperation.models.backbone_adapter import Adapter

        adapter = Adapter(None)
        adapter.xyz = torch.zeros(1, 2, 4)
        adapter.valid = torch.tensor([[True, False]])
        adapter.voxels = {'voxel_coords': torch.zeros(1, 4, dtype=torch.long)}
        adapter.r = torch.tensor([[.6, 0.]])
        adapter.u = torch.tensor([[.7, 0.]])
        adapter.bn = torch.tensor([[.1, 0.]])
        adapter.effective_w = torch.tensor([[.8, 0.]])
        args = (dict(spatial_features=torch.zeros(1, 1, 1, 1), record_len=torch.tensor([1])),)
        adapter._backbone(None, args)
        torch.testing.assert_close(adapter.evidence.flatten(), torch.tensor([1., .6, .7, 0.]))
        adapter.assembly = object()
        adapter._backbone(None, args)
        torch.testing.assert_close(adapter.evidence.flatten(), torch.tensor([1., .8, .1, 0.]))

    def test_invalid_slots_have_zero_gradient_and_empty_case_is_finite(self):
        import torch
        from gspr_evidential_geometry_cooperation.models.degradation_encoder import centroid, masked_pool, valid_pfn

        x = torch.tensor([[[.2,0.,0.],[.6,0.,0.],[8.,7.,6.]], [[3.,2.,1.],[2.,2.,2.],[1.,4.,1.]]], requires_grad=True)
        valid = torch.tensor([[True,True,False],[False,False,False]])
        layer = SimpleNamespace(linear=torch.nn.Linear(3,2), use_norm=False)
        total = centroid(x, valid, torch.zeros(2,3)).sum() + valid_pfn(layer,x,valid).sum() + masked_pool(x,valid).sum()
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertTrue(torch.equal(x.grad[~valid],torch.zeros_like(x.grad[~valid])))

    def test_heterogeneous_roster_and_peer_lineage(self):
        import torch
        from gspr_evidential_geometry_cooperation.models.complementary_assembly import complementary, write_ego

        x = torch.arange(5,dtype=torch.float32).view(5,1,1,1)
        updated = write_ego(x, torch.tensor([0,2]), [x[0]+1,x[2]+1])
        self.assertEqual(updated.flatten().tolist(), [1,1,3,3,4])
        e = torch.tensor([[0.,0.,0.,0.],[1.,.8,.2,1.]]).view(2,4,1,1)
        delta, weights = complementary(x[:2],e)
        self.assertGreater(float(delta.item()),0.)
        self.assertTrue(torch.all(weights > 0))
        self.assertEqual(float(complementary(x[:1],e[:1])[0].item()),0.)
        self.assertEqual(float(complementary(x[:2],torch.zeros_like(e))[0].item()),0.)


if __name__ == '__main__':
    unittest.main()
