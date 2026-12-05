"""Synthetic assertions for intervention isolation and metric boundaries."""
import unittest
from copy import deepcopy

import numpy as np
import torch

from gspr_observation_guided_center_reconstruction.operators import Feedback, Reconstruction, bilinear_vote
from gspr_observation_guided_center_reconstruction.teacher import Teacher

from gspr_center_reconstruction_mechanism_c import (
    c1_foreground,
    c2_amplitude,
    c3_teacher_alignment,
    c4_protection,
)
from gspr_center_reconstruction_mechanism_c.frozen_operators import (
    aggregate,
    anchor_cache,
    anchors,
    protection,
    reconstruct,
)
from gspr_center_reconstruction_mechanism_c.spatial import footprint, owners, separate_targets, vote_parts
from gspr_center_reconstruction_mechanism_c.vote_scatter import scatter


class FrozenTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.cfg = dict(
            height=5,
            width=7,
            origin_xy=[0, 0],
            step_xy=[1.0, 1.0],
            strong_quality=0.65,
            offset_m=3.0,
            mass_floor=1e-4,
            voting="native",
            channel_scale=[1, 1, 1],
            feedback_relative_floor=1e-4,
            feedback_weak_fraction=0.1,
            effective_residual_thresholds=[0.001, 0.01, 0.05],
        )
        self.src = torch.randn(2, 3, 5, 7)
        self.grid = torch.zeros(2, 4, 5, 7)
        self.grid[0, :2, 2, 2] = torch.tensor([1.0, 0.3])
        self.grid[0, :2, 2, 3] = torch.tensor([1.0, 0.0])
        self.grid[1, :2, 2, 2] = torch.tensor([1.0, 0.9])
        self.grid[0, :2, 2, 5] = torch.tensor([1.0, 0.35])
        self.grid[1, :2, 2, 0] = torch.tensor([1.0, 0.95])
        self.model = Reconstruction(3, 0.2, 0.4).requires_grad_(False).eval()

    @torch.inference_mode()
    def test_baseline_is_bitwise_and_threshold_order(self):
        src, grid, m = self.src, self.grid, self.model
        original, detail = m(src, grid, src[0], [1.0, 1.0], self.cfg, 1.0, ())
        cached = anchor_cache(m, src, grid, self.cfg)
        baseline = reconstruct(m, cached, grid, self.cfg, aggregate(cached, grid, self.cfg), {})
        torch.testing.assert_close(original, src[0] + baseline["delta"], atol=0, rtol=0)
        torch.testing.assert_close(detail["mass"], baseline["mass"], atol=0, rtol=0)
        exact = deepcopy(cached)
        v, y, x = exact["indices"]
        exact["prob"][v, 0, y, x] = torch.tensor([0.2, 0.9, 0.19999, 0.7, 0.9])
        gated = anchors(exact, grid, threshold=0.2)
        self.assertGreater(float(gated[0]), 0)
        self.assertEqual(float(gated[1]), 0)
        self.assertEqual(float(gated[2]), 0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(cached["indices"], exact["indices"])))
        self.assertEqual(float(anchors(exact, grid, oracle=torch.zeros(5, dtype=torch.bool)).sum()), 0)

    def test_mass_same_corner_fractional_and_out_of_range(self):
        z = torch.tensor([[4.0], [8.0], [100.0]])
        xy = torch.tensor([[0.5, 0.5], [0.5, 0.5], [-0.6, 0.0]])
        weight = torch.tensor([0.1, 0.3, 1.0])
        for method in ("native", "sorted"):
            num, mass = scatter(z, xy, weight, (5, 7), method)
            old, ref = bilinear_vote(z, xy, weight, (5, 7), method)
            torch.testing.assert_close(num / mass.clamp_min(1), old)
            torch.testing.assert_close(mass, ref)
            torch.testing.assert_close(mass[0, :2, :2], torch.full((2, 2), 0.1))
            self.assertEqual(float(mass[0, 4, 6]), 0.0)

    @torch.inference_mode()
    def test_factors_preserve_support_and_bounds(self):
        cache = anchor_cache(self.model, self.src, self.grid, self.cfg)
        comb = aggregate(cache, self.grid, self.cfg)
        old = reconstruct(self.model, cache, self.grid, self.cfg, comb, {})
        norm = reconstruct(self.model, cache, self.grid, self.cfg, comb, {"normalized": True})
        binary = reconstruct(self.model, cache, self.grid, self.cfg, comb, {"spatial": True})
        self.assertTrue(torch.equal(old["mass"], norm["mass"]))
        self.assertGreater(float(norm["voted"].norm()), float(old["voted"].norm()))
        self.assertTrue(torch.equal(old["support"] > 0, binary["support"] > 0))
        self.assertEqual(float(binary["delta"][:, binary["support"][0] == 0].abs().sum()), 0)
        self.assertTrue((binary["bounded"].norm(dim=0) <= binary["reference"][0] + 1e-6).all())

    def test_peer_only_protection_does_not_change_union(self):
        grid = self.grid.clone()
        grid[0, :2, 3, 0] = torch.tensor([1.0, 0.8])
        values = [protection(grid, 0.65, i) for i in range(4)]
        self.assertEqual(float(values[0][0][0, 2, 2]), 0.0)
        self.assertGreater(float(values[1][0][0, 2, 2]), 0.0)
        self.assertGreater(float(values[2][0][0, 2, 2]), float(values[1][0][0, 2, 2]))
        for gate, ego, peer, union in values:
            self.assertTrue(union.equal(values[0][3]))
            self.assertTrue(torch.equal(gate[ego >= 0.65], torch.zeros_like(gate[ego >= 0.65])))
        one = [protection(grid[:1], 0.65, i)[0] for i in range(4)]
        self.assertTrue(all(one[0].equal(x) for x in one))

    def test_rotated_footprint_and_empty_overlap(self):
        box = np.array([2.5, 2.5, 0.0, 1.0, 0.8, 3.0, np.pi / 2])
        np.testing.assert_equal(footprint(box, self.cfg), [9, 16, 23])
        self.assertIsNone(c3_teacher_alignment.overlap(np.array([], int), np.array([1]))["ratio"])
        self.assertEqual(c3_teacher_alignment.overlap(np.array([1, 2]), np.array([1, 2]))["ratio"], 1)
        self.assertEqual(c3_teacher_alignment.overlap(np.array([1]), np.array([2]))["ratio"], 0)
        m = np.ones(35, bool)
        r, w = c3_teacher_alignment.regions(
            box,
            self.cfg,
            np.array([16]),
            np.array([9]),
            True,
            m,
            ~m,
            np.array([16]),
            np.array([16]),
            np.array([16]),
            np.array([16]),
        )
        self.assertEqual(w, 0)
        self.assertEqual(len(r["eligible"]), 0)
        self.assertEqual(len(r["raw"]), 1)

    def test_vote_mass_has_target_provenance(self):
        xy = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
        parts = vote_parts(xy, np.array([0.125, 0.5]), self.cfg)
        grouped = separate_targets(parts, np.array([0, 1]))
        self.assertEqual(grouped[0][1], 0.125)
        self.assertEqual(grouped[1][1], 0.5)

    @torch.inference_mode()
    def test_all_mechanism_receipts(self):
        m = self.model
        cache = anchor_cache(m, self.src, self.grid, self.cfg)
        comb = aggregate(cache, self.grid, self.cfg)
        orig = reconstruct(m, cache, self.grid, self.cfg, comb, {})
        labels = [
            dict(
                cell=np.array([16, 17, 19]),
                owner=np.array([0, -1, 0]),
                added_only=np.array([False, True, False]),
                sites=[np.array([16, 19])],
                points=[2],
            ),
            dict(
                cell=np.array([14, 16]),
                owner=np.array([-1, 0]),
                added_only=np.array([True, False]),
                sites=[np.array([16])],
                points=[1],
            ),
        ]
        b = np.array([[2.5, 2.5, 0, 1, 2, 4, 0.0]])
        f = [footprint(b[0], self.cfg)]
        meta = owners(cache, labels, 7)
        base = self.src[0]
        assert c1_foreground.measure(cache, orig, meta, b, f, self.cfg)["candidates"] == 5
        assert (
            c2_amplitude.measure(m, cache, orig, meta, b, f, base, self.cfg)["targets"][0]["self_landed_mass"]
            > 0
        )
        teach = dict(sites=[np.array([15, 16, 17])])
        c3 = c3_teacher_alignment.measure(
            cache, orig, meta, b, labels, teach, base, base, base + orig["delta"], self.cfg
        )
        self.assertEqual(c3[0]["counts"]["clean_obs"], 3)
        fb = Feedback(3, 0.2).eval()
        d, w = fb(self.src, self.grid[:, 1:2], ())
        record = dict(source=self.src, grid=self.grid, feedback=d, contribution=w)
        stats, masks = c4_protection.baseline(fb, record, self.src[:1], orig, self.cfg)
        self.assertGreater(stats["peer_strong_ego_weak"]["cells"], 0)
        alt = reconstruct(m, cache, self.grid, self.cfg, comb, {"protection": 1})
        self.assertEqual(len(c4_protection.measure(alt, orig, masks, f)["targets"]), 1)

    def test_teacher_frozen_parameter_and_bn_guard(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pillar_vfe = torch.nn.Module()
                self.pillar_vfe.pfn_layers = torch.nn.ModuleList([torch.nn.BatchNorm1d(3)])

        teacher = Teacher(Tiny())
        teacher.verify()
        teacher.model.pillar_vfe.pfn_layers[0].running_mean.add_(1)
        with self.assertRaises(ValueError):
            teacher.verify()


if __name__ == "__main__":
    unittest.main()
