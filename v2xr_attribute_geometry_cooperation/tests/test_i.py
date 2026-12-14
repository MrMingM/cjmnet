"""Synthetic regressions for the fixed I-series study."""
import importlib.util
import math
import unittest
from unittest.mock import patch

import numpy as np

from v2xr_attribute_geometry_cooperation.analyze import fixed_scores, is_focus_scene, summarize_pair
from v2xr_attribute_geometry_cooperation.interventions import JOBS, arms, switches
from v2xr_attribute_geometry_cooperation.mechanism import Mechanism, pooled
from v2xr_attribute_geometry_cooperation.research import decision, factorial

HAS_TORCH = importlib.util.find_spec("torch") is not None


class Study(unittest.TestCase):
    def test_warmup_and_valid_frozen_arms(self):
        for job in JOBS:
            warm = switches(job, 1, "Full")
            self.assertFalse(any(warm[k] for k in ("embed","attention","attribute","gate")))
            for arm in arms(job, "full"):
                self.assertIsInstance(switches(job, 6, arm), dict)
        shared = switches("I3", 6, "SharedGamma")
        self.assertFalse(shared["attribute"])
        self.assertTrue(shared["gate"] and shared["attention"])
        raw = switches("I3", 6, "RawSupportGate")
        self.assertTrue(raw["attribute"] and raw["embed"])
        self.assertFalse(raw["gate"])
        both = switches("I3", 6, "SharedGammaAndRawSupportGate")
        self.assertFalse(both["attribute"] or both["gate"])
        self.assertTrue(switches("I2",6,"UniformEnergyMatched")["uniform"])
        self.assertFalse(switches("I2",6,"NoInlierKernel")["kernel"])

    def test_focus_scene_normalization(self):
        for token in ("19:20:09","19_30_57","18_48_16"):
            self.assertTrue(is_focus_scene("2024_06_28_"+token))
        self.assertFalse(is_focus_scene("2024_06_28_17_45_09"))

    def test_factorial_uses_six_paired_scenes_and_three_thresholds(self):
        def arm(hits):
            return {"fixed": {q:dict(gt=1,tp=[hit],fp=[1-hit]) for q,hit in zip(("0.3","0.5","0.7"),hits)}}
        rows = [dict(frame=("2024_06_28_19_20_09" if i==0 else f"scene{i}", str(i)),
                     arms={j:arm(h) for j,h in zip(JOBS,((1,0,0),(1,1,0),(1,0,0),(1,1,1)))})
                for i in range(6)]
        def scorer(rr,q):
            gt, tp = sum(r["gt"] for r in rr), sum(sum(r["tp"]) for r in rr)
            return dict(ap=tp/gt, GT=gt, TP=tp, FP=gt-tp, FN=gt-tp)
        cfg = dict(seed=7, bootstrap_samples=10000)
        outputs = dict(scenes=[], transitions=[], observations=[], detection=[], scene_draws={})
        with (patch("gspr_context_propagation_a7.evaluate.ap_stats", side_effect=scorer),
              patch("v2xr_attribute_geometry_cooperation.analyze.compare", return_value=([],[],{}))):
            contrasts = factorial({"clean":rows,"fog":rows,"snow":rows}, fixed_scores, cfg)
            summarize_pair(rows, {"fixed_gt":[]}, "I0","I3","fog",cfg,outputs)
        combined = [r for r in contrasts if r["scope"]=="summary" and r["weather"]=="fog_snow_mean"]
        self.assertEqual([r["interaction_pp"] for r in combined], [0.,0.,100.])
        self.assertEqual(sum(r["historical_focus"] for r in outputs["scenes"]), 1)
        self.assertEqual(outputs["detection"][0]["delta_ap50_pp"], 100.)

    def test_partial_results_cannot_choose_training(self):
        tables = {n+".csv":[] for n in ("DETECTION_COMPARISON","GEOMETRY_GATE_SPARSE_TARGET_REPORT",
                                        "ATTRIBUTE_POOLING_ACCURACY","ATTRIBUTE_WEIGHT_DIVERSITY",
                                        "FACTORIAL_INTERACTION_REPORT")}
        outcome = decision(tables, {}, False, {"first_epoch":{}})
        self.assertIsNone(outcome["candidate"])
        self.assertFalse(outcome["formal20_gate_pass"] or outcome["automatic_formal_training"])


class Audit(unittest.TestCase):
    def test_gate_audit_rejects_energy_mismatch(self):
        area = dict(count=2, raw_energy=8., focused_energy=3., applied_energy=3.)
        zero = dict(count=1, raw_energy=0., focused_energy=0., applied_energy=0.)
        regions = dict.fromkeys(("positive","background","ignored","inside","outside","supported",
                                "one_source","multiple_sources","peer_only","positive/offset_m/0-.4"),area)
        regions["zero_source"] = zero
        data = [dict(regions=regions,uniform_scale=math.sqrt(3/8))]
        audit = Mechanism({})
        key = dict(job="I2",arm="UniformEnergyMatched",weather="snow")
        audit.gate(key, 0, data, data)
        self.assertEqual(audit.results()["ENERGY_MATCHED_INTERVENTION_REPORT.csv"][0]["absolute_error"], 0.)
        incorrect = [dict(regions=regions | {"supported": area | {"applied_energy": 2.}},uniform_scale=.5)]
        with self.assertRaisesRegex(ValueError,"same frame"):
            audit.gate(key,1,incorrect,data)

    def test_weight_replay_and_strict_source_roster(self):
        grids = [np.linspace(-w,w,17) for w in (2,2,1,1)] + [np.arange(12)*math.pi/12]
        probabilities = [np.eye(len(grid))[[len(grid)//2,len(grid)//2+1,len(grid)//2+2]]*.9+.1/len(grid)
                         for grid in grids]
        gamma = np.array([.6,.3,.1])
        delta = np.zeros((5,3))
        delta[0] = [.3,-.4,0]
        a = gamma[None]*np.exp(delta)
        a /= a.sum(1,keepdims=True)
        row = dict(gamma_base=gamma, alpha_base=gamma, alpha_attribute=a, delta_attribute=delta,
                   local=[[2,0],[0,5],[0,0]], source_ids=["a","b","clutter"],
                   raw=probabilities, coop=[pooled(p,v) for p,v in zip(probabilities,a)],
                   truth=[g[len(g)//2] for g in grids])
        audit = Mechanism(dict(distinct_weight_l1=1e-4, dominance_weight=.9, saturation_absolute_delta=.95))
        audit.attributes(dict(job="I3",arm="Full",weather="fog"),row,grids,"scene")
        tables = audit.results()
        rows = tables["ATTRIBUTE_POOLING_ACCURACY.csv"]
        self.assertEqual({r["subset"] for r in rows},{"all_actual","strict_true_multi"})
        self.assertNotIn("clutter",{r["source_id"] for r in tables["ATTRIBUTE_WEIGHT_RESPONSE.csv"]
                                    if r["subset"]=="strict_true_multi"})
        row["alpha_attribute"][0,0] += .1
        with self.assertRaisesRegex(ValueError,"normalize"):
            audit.attributes(dict(job="I3",arm="Full",weather="fog"),row,grids,"scene")


@unittest.skipUnless(HAS_TORCH, "PyTorch is unavailable in this local interpreter")
class TensorPaths(unittest.TestCase):
    def setUp(self):
        import torch
        from v2xr_geometry_ambiguity_resolution.distributions import axes
        self.t = torch
        self.grids = axes((2.,2.,1.,1.), "cpu")
        torch.manual_seed(29)

    def test_neighborhood_uses_counts_and_weighted_means(self):
        from v2xr_attribute_geometry_cooperation.attribute_pooling import physical_features
        t = self.t
        maps = t.zeros(1,9,3,3)
        maps[0,0,1,:2] = 1
        maps[0,1,1,:2] = t.tensor([.3,.7])
        maps[0,2,1,:2] = t.tensor([.8,.2])
        maps[0,4,1,:2] = t.tensor([1.,3.]).log1p()
        maps[0,5,1,:2] = 1
        maps[0,6,1,:2] = t.tensor([1.,3.]).log1p()
        maps[0,7,1,:2] = t.tensor([1.,3.])
        out = physical_features(maps.requires_grad_(),t.ones(1,3,3),t.zeros(1,3,3))
        self.assertEqual(out.shape,(1,19,3,3))
        t.testing.assert_close(out[0,11:,1,1],t.tensor([1.,.7,.35,0.,math.log(5),1.,math.log(5),2.5]))
        self.assertFalse(out.requires_grad)

    def test_zero_initialization_single_empty_and_intervention_norm(self):
        from v2xr_geometry_ambiguity_resolution.cooperative_pooling import pool
        from v2xr_attribute_geometry_cooperation.attribute_pooling import AttributeWeights
        from v2xr_attribute_geometry_cooperation.focus import focus_support, norm, uniform_residual
        t = self.t
        model = AttributeWeights()
        p = tuple(t.randn(2,1,3,len(g)).softmax(-1).requires_grad_() for g in self.grids)
        gamma = t.tensor([[[.6,.6,0.]],[[.4,0.,0.]]],requires_grad=True)
        features = t.randn(2,19,1,3,requires_grad=True)
        a, n, base, weights = model(p,self.grids,gamma,features)
        reference = pool(p,gamma)[0]
        for d in range(5):
            t.testing.assert_close(a[d],reference[d])
            t.testing.assert_close(a[d][0,1],p[d][0,0,1],atol=0,rtol=0)
            t.testing.assert_close(a[d][0,2],t.full_like(a[d][0,2],1/len(self.grids[d])))
        t.testing.assert_close(weights["alpha"].sum(1),t.ones(5,1))
        self.assertEqual(n.tolist(),[[2,1,0]])
        raw, fg, kernel, gate, focus = focus_support(a,self.grids,gamma,t.ones_like(gamma))
        self.assertFalse(gate.requires_grad or focus.requires_grad)
        self.assertTrue(bool(((gate >= .5) & (gate <= 1)).all()))
        x = t.randn(1,8,1,3)
        u, scale = uniform_residual(x*raw,x*focus)
        t.testing.assert_close(norm(u),norm(x*focus))
        self.assertEqual(int(u[:,:,:,-1].count_nonzero()),0)
        z,s = uniform_residual(t.zeros_like(x),t.zeros_like(x))
        self.assertEqual(float(s.item()),0.)
        a[0][0,0,8].backward()
        self.assertIsNone(gamma.grad)
        self.assertIsNone(features.grad)
        self.assertIsNotNone(p[0].grad)
        self.assertGreater(float(model.heads[0][-1].weight.grad.abs().sum()),0.)

    def test_learning_improves_geometry_loss_on_an_effective_pair(self):
        from v2xr_attribute_geometry_cooperation.attribute_pooling import AttributeWeights
        t = self.t
        model = AttributeWeights()
        opt = t.optim.Adam(model.parameters(),lr=.04)
        distributions = []
        for grid in self.grids:
            logits = t.zeros(2,1,1,len(grid))
            logits[0,0,0,8] = 5
            logits[1,0,0,2] = 5
            distributions.append(logits.softmax(-1))
        gamma = t.tensor([[[.35]],[[.65]]])
        features = t.zeros(2,19,1,1)
        features[0,0], features[1,0] = 1., -1.
        history = []
        for _ in range(14):
            opt.zero_grad(set_to_none=True)
            posterior,_,_,weights = model(distributions,self.grids,gamma,features)
            cross_entropy = -posterior[0][0,0,8].log()
            (cross_entropy + .01*weights["delta"].square().mean()).backward()
            opt.step()
            history.append(float(cross_entropy))
        self.assertLess(history[-1],history[0]-.1)


if __name__ == "__main__":
    unittest.main()
