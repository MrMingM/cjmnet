"""Synthetic tests only. PyTorch tests also work without ROCm or V2X-R data."""
import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from v2xr_geometry_distribution_refinement.interventions import JOBS, arms, response_control, switches
from v2xr_geometry_distribution_refinement.offline import Audit, CANDIDATES, compare_rank, log_pool, uncertainty
from v2xr_geometry_distribution_refinement.geometry_quality import quality
from v2xr_geometry_distribution_refinement.common import bound, identity, seal, write
from v2xr_geometry_distribution_refinement.source_lineage import checked_training, provenance, reporting_source, runs

HAS_TORCH = importlib.util.find_spec("torch") is not None


class Policy(unittest.TestCase):
    def test_smoke_and_training_response_controls(self):
        self.assertIsNone(response_control("H0"))
        self.assertEqual(response_control("H3"), "AttentionOff")
        for job in JOBS[1:]:
            arm = response_control(job)
            self.assertIn(arm, arms(job, "full"))
            for epoch in (1, 2, 6):
                selected = switches(job, epoch, arm)
                self.assertFalse(selected["attention"] or selected["embed"])

    def test_routes_all_epochs(self):
        for epoch in range(1, 7):
            for job in JOBS:
                with self.subTest(job=job, epoch=epoch):
                    full = switches(job, epoch, "Full")
                    self.assertEqual(full["embed"], epoch > 1 and job in ("H1", "H2"))
                    self.assertEqual(full["attention"], epoch > 1 and job != "H0")
                    self.assertEqual(full["collapse"], job == "H1")
        self.assertFalse(switches("H0", 6, "GeometryDiagnostics")["attention"])
        self.assertFalse(switches("H2", 6, "SpectrumOff")["spectrum"])
        self.assertTrue(switches("H2", 6, "SpectrumOff")["embed"])
        self.assertTrue(switches("H3", 6, "CollapseBeforeFusion")["collapse"])
        self.assertTrue(switches("H3", 6, "CollapseBeforeFusion")["attention"])

    def test_frozen_roster(self):
        self.assertEqual(tuple(len(arms(j, "full")) for j in JOBS), (2, 4, 7, 3))
        self.assertTrue(all(arms(j, "initial") == arms(j, "pilot") == ("Full",) for j in JOBS))
        no_cross = switches("H2", 6, "NoCrossResolve")
        self.assertTrue(no_cross["ego_only"] and no_cross["embed"])
        self.assertFalse(no_cross["attention"])
        with self.assertRaises(ValueError):
            switches("H3", 6, "EmbedOff")


class Recovery(unittest.TestCase):
    def test_report_update_keeps_producer_and_rejects_training_changes(self):
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            folder = root / "preflight"
            module = root / "v2xr_geometry_distribution_refinement"
            report_path = f"{module.name}/analyze.py"
            model_path = f"{module.name}/model.py"
            prior = {"files": {report_path: "before", model_path: "same"}, "archive": "frozen"}
            old = {"source": identity(prior)}
            cid = bound(folder, old, False)
            write(folder / "RUN_CONTRACT.json", old)
            write(folder / "SOURCE_SHA256.json", prior)
            seal(folder, cid, ["RUN_CONTRACT.json", "SOURCE_SHA256.json"])
            updated = prior | {"files": prior["files"] | {report_path: "fixed"}}
            write(module / "SOURCE_SHA256.json", updated)
            namespace = "v2xr_geometry_distribution_refinement.source_lineage"
            with (patch(f"{namespace}.HERE", module),
                  patch(f"{namespace}.H3_FIX_SOURCE", old["source"]),
                  patch(f"{namespace}.source_id", return_value=identity(updated))):
                self.assertEqual(reporting_source(root, old), identity(updated))
                updated["files"][model_path] = "wrong"
                write(module / "SOURCE_SHA256.json", updated)
                with self.assertRaisesRegex(ValueError, "outside the approved reporting update"):
                    reporting_source(root, old)

    def test_merge_only_h012_and_require_matching_contract(self):
        with TemporaryDirectory() as workspace:
            prior, current = (Path(workspace).resolve() / name for name in ("old", "new"))
            pins = {"files": {"example.py": "frozen"}}
            prior_source = identity(pins)
            old = {"source": prior_source, "checkpoint": "shared"}
            new = old | {"source": "fixed"}
            folder = prior / "preflight"
            cid = bound(folder, old, False)
            artifacts = {"RUN_CONTRACT.json": old, "SOURCE_SHA256.json": pins,
                         "SHARED_INITIALIZATION_AUDIT.json": {"H3": "initial"}}
            for name, row in artifacts.items():
                write(folder / name, row)
            seal(folder, cid, artifacts)
            write(current / "preflight/SHARED_INITIALIZATION_AUDIT.json", artifacts["SHARED_INITIALIZATION_AUDIT.json"])
            with patch("v2xr_geometry_distribution_refinement.source_lineage.PREVIOUS_SOURCE", prior_source):
                chosen = runs(current, new, prior)
                self.assertEqual(chosen["H2"], (prior, old))
                self.assertEqual(chosen["H3"], (current, new))
                self.assertEqual(provenance(chosen)["H0"]["source"], prior_source)
                with self.assertRaisesRegex(ValueError, "different common run contracts"):
                    runs(current, new | {"checkpoint": "other"}, prior)
            folder = prior / "train/H2"
            cid = bound(folder, {"contract": identity(old), "stage": "train", "job": "H2"}, False)
            write(folder / "history.json", [])
            seal(folder, cid, ["history.json"])
            self.assertIsNotNone(checked_training(folder, old, "train", "H2"))
            with self.assertRaisesRegex(ValueError, "source run"):
                checked_training(folder, new, "train", "H2")


class PairedReport(unittest.TestCase):
    def test_pair_reports_all_three_fixed_ap_thresholds(self):
        from v2xr_geometry_distribution_refinement.analyze import summarize_pair

        def detections(hits):
            return {"fixed": {q: dict(gt=1, tp=[hit], fp=[1-hit])
                              for q, hit in zip(("0.3", "0.5", "0.7"), hits, strict=True)}}

        # At each threshold the toy predictions are either all hits or all misses.
        def score_fixture(matches, threshold):
            gt = sum(r["gt"] for r in matches)
            tp = sum(sum(r["tp"]) for r in matches)
            return dict(ap=tp / gt, GT=gt, TP=tp, FP=gt-tp, FN=gt-tp)

        rows = [dict(frame=(f"scene{i}", str(i)),
                     arms={"H1": detections((1,0,0)), "H2": detections((1,1,1))})
                for i in range(6)]
        outputs = dict(scenes=[], transitions=[], observations=[], detection=[], scene_draws={})
        with (patch("gspr_context_propagation_a7.evaluate.ap_stats", side_effect=score_fixture) as scorer,
              patch("v2xr_geometry_distribution_refinement.analyze.compare", return_value=([],[],{}))):
            summarize_pair(rows, {"fixed_gt": []}, "H1", "H2", "fog", {"seed": 7}, outputs)
        self.assertEqual(set(call.args[1] for call in scorer.call_args_list), {.3,.5,.7})
        measured, = outputs["detection"]
        self.assertEqual([measured[f"delta_ap{n}_pp"] for n in (30,50,70)], [0.,100.,100.])
        self.assertEqual(len(outputs["scenes"]), 6)


class Offline(unittest.TestCase):
    def setUp(self):
        self.grids = [np.linspace(-w, w, 17) for w in (2,2,1,1)] + [np.arange(12) * math.pi/12]

    def test_circular_wrap_and_dispersion(self):
        grid = self.grids[-1]
        p = np.eye(12)[[0, 1, 11]]
        local = (p[1] + p[2]) / 2
        _, variance = uncertainty(np.stack((p[0], local, np.ones(12)/12)), grid, True)
        self.assertLess(variance[0], variance[1])
        self.assertLess(variance[1], variance[2])
        self.assertLess(quality(local, math.pi - .01, grid, True)["error"], .011)
        self.assertEqual(compare_rank([.1, .3, .3], [.1, .2, .2]), (2,2,1))

    def test_actual_and_true_multi_reweighting(self):
        audit = Audit(self.grids)
        gamma = np.array([.6, .3, .1])
        probs = [np.eye(len(grid))[[len(grid)//2, len(grid)//2+1, len(grid)//2+2]]*.95 + .05/len(grid)
                 for grid in self.grids]
        truth = [grid[len(grid)//2] for grid in self.grids]
        row = dict(local=[[2, 0], [0, 5], [0, 0]], alpha=gamma.tolist(), distance=42., raw=probs,
                   inputs=probs, coop=[log_pool(p, gamma) for p in probs], truth=truth)
        audit.consume("H2", "fog", "scene", row)
        tables = audit.tables()
        weighting = [r for r in tables["ATTRIBUTE_WEIGHTING_OFFLINE.csv"] if r["stratum"] == "all"]
        self.assertEqual({r["candidate"] for r in weighting}, set(CANDIDATES))
        self.assertEqual({r["subset"] for r in weighting}, {"all_actual", "strict_true_multi"})
        self.assertTrue(all(r["mae"] >= 0 and r["mae_n"] == 1 for r in weighting))
        weights = [r for r in tables["ATTRIBUTE_SOURCE_WEIGHT_CHANGE.csv"]
                   if r["stratum"] == "all" and r["subset"] == "strict_true_multi"
                   and r["attribute"] == "offset_x"]
        for label in CANDIDATES:
            self.assertAlmostEqual(sum(r["weight"] for r in weights if r["candidate"] == label), 1.)
        self.assertFalse(any(r["vehicle"] == 2 for r in weights))
        self.assertEqual({r["observed"] for r in tables["ATTRIBUTE_UNCERTAINTY_CORRELATION.csv"]}, {True, False})
        self.assertTrue(all(r["error_delta"] == 0 for r in weighting if r["candidate"] == "shared"))
        self.assertTrue(tables["ATTRIBUTE_RISK_COVERAGE.csv"])

    def test_one_source_preserves_distribution(self):
        p = np.array([[.9,.1],[.1,.9]])
        np.testing.assert_array_equal(log_pool(p,np.array([0.,1.])), p[1])


@unittest.skipUnless(HAS_TORCH, "PyTorch is unavailable in the local Python environment")
class Spectrum(unittest.TestCase):
    def setUp(self):
        import torch
        from v2xr_geometry_ambiguity_resolution.distributions import axes

        self.torch = torch
        torch.manual_seed(20261017)
        self.grids = axes((2,2,1,1), "cpu")
        self.logits = torch.randn(2, 3, 4, 80, requires_grad=True)
        self.gamma = torch.ones(2,3,4, requires_grad=True)
        with torch.no_grad():
            self.gamma[:,0,0] = 0
            self.gamma[1,0,1] = 0

    def embed_inputs(self, job, arm="Full"):
        from v2xr_geometry_ambiguity_resolution.cooperative_pooling import descriptor, pool
        from v2xr_geometry_ambiguity_resolution.distributions import collapse, probabilities
        from v2xr_geometry_distribution_refinement.spectrum import embedding_input

        opt = switches(job, 2, arm)
        # Build a fresh graph for each optimizer step, as in the training loop.
        raw = probabilities(self.logits)
        source = collapse(raw, self.grids) if opt["collapse"] else raw
        pooled, n, alpha = pool(source, self.gamma)
        desc = descriptor(pooled, self.grids, n, self.torch.ones_like(self.gamma), self.gamma.detach())
        return embedding_input(desc, pooled, n > 0, opt["spectrum"]), pooled

    def test_layout_collapse_alignment_normalization_and_zero(self):
        from v2xr_geometry_ambiguity_resolution.distributions import probabilities

        t = self.torch
        raw = probabilities(self.logits)
        x, compressed = self.embed_inputs("H1")
        y, full = self.embed_inputs("H2")
        switch, _ = self.embed_inputs("H2", "CollapseBeforeFusion")
        zero, _ = self.embed_inputs("H2", "SpectrumOff")
        self.assertEqual((tuple(x.shape), x.dtype), ((96,3,4), t.float32))
        t.testing.assert_close(x, switch, rtol=0, atol=0)
        t.testing.assert_close(zero[:16], y[:16], rtol=0, atol=0)
        self.assertEqual(int(zero[16:].count_nonzero()), 0)
        self.assertEqual(int(x[:,0,0].count_nonzero()), 0)
        self.assertGreater(int((x[16:] - y[16:]).count_nonzero()), 0)
        for i, (left, right) in enumerate(zip(compressed, full, strict=True)):
            self.assertGreater(int((left - right).count_nonzero()), 0)
            t.testing.assert_close(right.sum(-1), t.ones(3,4))
            t.testing.assert_close(right[0,1], raw[i][0,0,1], rtol=0, atol=0)
        t.testing.assert_close(y[16:,1,2], t.cat([p[1,2] for p in full]))

    def test_zero_initialization_and_gradient_after_update(self):
        from v2xr_geometry_ambiguity_resolution.geometry_encoder import body, select_geometry_input
        from v2xr_geometry_ambiguity_resolution.geometry_embedding import inject

        t = self.torch
        t.manual_seed(5)
        first = body(96,128,False)
        t.manual_seed(5)
        second = body(96,128,False)
        self.assertTrue(all(t.equal(a,b) for a,b in zip(first.parameters(),second.parameters(),strict=True)))
        self.assertEqual(sum(v.numel() for v in first.parameters()) - sum(v.numel() for v in body(16,128,False).parameters()), 2560)
        opt = t.optim.Adam(first.parameters())
        for iteration in range(2):
            x, _ = self.embed_inputs("H2")
            native = t.randn(1,128,3,4)
            result, residual = inject(native, first, x[None], self.gamma.detach().amax(0)[None], .5)
            self.assertEqual(int(residual[0,:,0,0].count_nonzero()), 0)
            if not iteration:
                t.testing.assert_close(result, native, rtol=0, atol=0)
            opt.zero_grad(set_to_none=True)
            self.logits.grad = None
            result.square().mean().backward()
            if iteration:
                self.assertGreater(float(self.logits.grad.abs().sum()), 0.)
                self.assertGreater(float(first[0].weight.grad.abs().sum()), 0.)
            self.assertIsNone(self.gamma.grad)
            opt.step()
        features = t.rand(2,8,3,4, requires_grad=True)
        select_geometry_input(features, [2]).sum().backward()
        self.assertGreater(int(features.grad[0].count_nonzero()), 0)
        self.assertEqual(int(features.grad[1].count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
