"""Toy tensors only. Verify the mathematical, gradient and native integration contracts."""
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gspr_center_reconstruction_mechanism_c.frozen_operators import aggregate, anchor_cache, reconstruct
from gspr_observation_guided_center_reconstruction.operators import Reconstruction

from gspr_center_reconstruction_r0r3.adapter import Adapter, register
from gspr_center_reconstruction_r0r3.common import REPO
from gspr_center_reconstruction_r0r3.measure import measures
from gspr_center_reconstruction_r0r3.operators import Repair, accumulate, confidence, feature_projection


class VotingTests(unittest.TestCase):
    def test_quadratic_confidence_and_zero(self):
        for method in ("native", "sorted"):
            for weight in (0.72, 0.02, 1e-6, 0.0):
                z = torch.tensor([[2.0, -4.0]])
                n, a, c = accumulate(z, torch.tensor([[0.5, 0.5]]), torch.tensor([weight]), (2, 2), method)
                torch.testing.assert_close(a, torch.full_like(a, weight / 4))
                torch.testing.assert_close(c, torch.full_like(c, weight**2 / 4))
                v, h = confidence(n, a, c, 1e-4)
                torch.testing.assert_close(
                    v, z[0, :, None, None].expand_as(v) * (weight / 4) / max(weight / 4, 1e-4)
                )
                torch.testing.assert_close(h, torch.full_like(h, weight**2 / 4 / max(weight / 4, 1e-4)))
            z = torch.tensor([[2.0], [4.0], [100.0]])
            xy = torch.tensor([[0.0, 0.0], [0.0, 0.0], [-0.6, 0.0]])
            w = torch.tensor([0.8, 0.2, 1.0])
            n, a, c = accumulate(z, xy, w, (2, 2), method)
            v, h = confidence(n, a, c, 1e-4)
            self.assertAlmostEqual(float(v[0, 0, 0]), 2.4, places=6)
            self.assertAlmostEqual(float(h[0, 0, 0]), 0.68, places=6)
            self.assertEqual(int(a.nonzero().shape[0]), 1)
            n, a, c = accumulate(z[:0], xy[:0], w[:0], (2, 2), method)
            self.assertFalse(any(t.any() for t in (n, a, c)))

    def setUp(self):
        self.cfg = dict(
            seed=20261017,
            geometry_seed_offset=137,
            foreground_prior=0.05,
            initial_gain=0.25,
            epsilon=1e-4,
            offset_m=3.0,
            strong_quality=0.65,
            voting="native",
            width=6,
            height=5,
            origin_xy=[0.0, 0.0],
            step_xy=[0.8, 0.8],
            channel_scale=[1.0] * 64,
            residual_levels=[0.001, 0.01, 0.05],
            low_foreground_probability=0.2,
        )
        torch.manual_seed(8)
        self.src = torch.randn(1, 64, 5, 6)
        self.grid = torch.zeros(1, 4, 5, 6)
        self.grid[0, :2, 2, 2] = torch.tensor([1.0, 0.25])
        self.grid[0, :2, 3, 3] = torch.tensor([1.0, 0.8])

    def test_initial_layout_and_c2_exact(self):
        groups = []
        for v in ("R0", "R1", "R2", "R3"):
            wrapper = torch.nn.Module()
            wrapper.scatter = SimpleNamespace(num_bev_features=64)
            rng = torch.get_rng_state()
            register(wrapper, v, self.cfg)
            torch.testing.assert_close(rng, torch.get_rng_state(), atol=0, rtol=0)
            groups.append(wrapper.og_vote)
        orig, binary, scaled, geo = groups
        self.assertIs(type(orig), Reconstruction)
        self.assertEqual(len(geo.state_dict()) - len(orig.state_dict()), 4)
        for k, p in orig.state_dict().items():
            self.assertTrue(all(p.equal(m.state_dict()[k]) for m in groups[1:]))
        expected = anchor_cache(orig, self.src, self.grid, self.cfg)
        c2 = reconstruct(
            orig, expected, self.grid, self.cfg, aggregate(expected, self.grid, self.cfg), {"spatial": True}
        )
        out, d = binary(self.src, self.grid, self.src[0], [0.8, 0.8], self.cfg, 1.0, ())
        torch.testing.assert_close(d["delta"], c2["delta"], atol=0, rtol=0)
        d = scaled(self.src, self.grid, self.src[0], [0.8, 0.8], self.cfg, 1.0, ())
        g = geo(self.src, self.grid, self.src[0], [0.8, 0.8], self.cfg, 1.0, ())
        torch.testing.assert_close(d[0], g[0], atol=0, rtol=0)

    def test_all_repair_gradients_and_strong_protection(self):
        for variant in ("R1", "R2", "R3"):
            module = Repair(64, self.cfg, variant, 137)
            with torch.no_grad():
                module.offset.bias.fill_(0.08)
                module.refine[-1].bias.fill_(0.2)
            src = self.src.detach().clone().requires_grad_()
            changed, vote = module(src, self.grid, src[0], [0.8, 0.8], self.cfg, 1.0, ())
            self.assertFalse(vote["delta"][:, vote["support"][0] == 0].any())
            self.assertFalse(vote["delta"][:, 3, 3].any())
            self.assertTrue(torch.isfinite(changed).all())
            changed.square().sum().backward()
            if variant == "R3":
                self.assertGreater(float(module.offset_mlp[-1].weight.grad.norm()), 0)
                self.assertEqual(float(module.offset_mlp[0].weight.grad.norm()), 0.0)
                opt = torch.optim.Adam(module.parameters(), lr=0.002)
                for _ in range(3):
                    opt.step()
                    opt.zero_grad()
                    o, _ = module(src, self.grid, src[0], [0.8, 0.8], self.cfg, 1.0, ())
                    o.square().sum().backward()
                self.assertGreater(float(module.offset_mlp[0].weight.grad.norm()), 0)
            for p in (
                module.offset.weight,
                module.foreground.weight,
                module.project.weight,
                module.encoder[0].weight,
                module.refine[0].weight,
                module.gain,
            ):
                self.assertGreater(float(p.grad.norm()), 0)
            _, zero = module(src, self.grid * 0, src[0], [0.8, 0.8], self.cfg, 1.0, ())
            self.assertFalse(zero["delta"].any())

    def test_detach_geometry_only(self):
        module = Repair(64, self.cfg, "R3", 137)
        with torch.no_grad():
            module.offset_mlp[-1].weight.fill_(0.03)
        offset = torch.tensor([[0.1, 0.2]], requires_grad=True)
        anchor = torch.randn(1, 64, requires_grad=True)
        _, r = feature_projection(module, anchor, offset, 3.0, ())
        ga, gd = torch.autograd.grad(r.sum(), (anchor, offset), allow_unused=True)
        self.assertTrue(ga.any())
        self.assertIsNone(gd)
        with torch.no_grad():
            base, _ = feature_projection(module, anchor, offset, 3.0, ("no_geometry",))
            expected = module.project.weight[:, :, 0, 0] @ anchor[0]
            torch.testing.assert_close(base[0], expected)

    @torch.inference_mode()
    def test_actual_diagnostic_uses_real_votes(self):
        m = Repair(64, self.cfg, "R2", 137)
        m.trace = True
        out, vote = m(self.src, self.grid, self.src[0], [0.8, 0.8], self.cfg, 1.0, ())
        row = dict(vote=vote, grid=self.grid, source=self.src, out=out)
        boxes = np.array([[2.0, 2.0, 0.0, 1.0, 2.0, 2.0, 0.0]])
        labels = [
            dict(
                cell=np.array([14, 21]),
                owner=np.array([0, -1]),
                added_only=np.array([False, True]),
                sites=[np.array([14])],
                points=[1],
            )
        ]
        pred = dict(matches={"0.7": {"pairs": []}}, boxes=[])
        d = measures(
            m, row, labels, boxes, pred, self.cfg, ["ego"], dict(sites=[np.array([14, 15])]), self.src[0]
        )
        self.assertGreater(d["diagnostic"]["target"][0]["self_vote_mass"], 0.0)
        self.assertEqual(d["diagnostic"]["teacher"][0]["counts"]["eligible"], 1)

    @torch.inference_mode()
    def test_native_fusion_before_deep_ego_write(self):
        directory = REPO / "gspr_observation_guided_center_reconstruction/tests"
        spec = spec_from_file_location("original_m03_pipeline", directory / "test_pipeline.py")
        module = module_from_spec(spec)
        with patch.object(sys, "path", [str(directory), *sys.path]):
            spec.loader.exec_module(module)
        cfg = module.CFG | self.cfg | {"width": 4, "height": 4, "stride": 2}
        with module.tiny_official() as original:
            register(original, "R3", cfg)
            ids = torch.tensor([[0, 0, 2, 2], [0, 0, 4, 2], [1, 0, 2, 2], [1, 0, 1, 3]], dtype=torch.int32)
            data = dict(
                voxel_coords=ids,
                voxel_features=torch.rand(4, 3, 4),
                voxel_num_points=torch.tensor([3] * 4, dtype=torch.int32),
            )
            x = dict(processed_lidar=data, record_len=torch.tensor([2]))
            first = []
            hook = original.backbone.fuse_modules[0].register_forward_hook(lambda m, a, o: first.append(o))
            try:
                with Adapter(original, cfg) as active:
                    on = original(x)
                    self.assertEqual(len(active.scenes[0]["source"]), 2)
                    self.assertEqual(len(active.scenes[0]["vote"]["logits"]), 1)
                with Adapter(original, cfg, switches=("no_reconstruction",)):
                    off = original(x)
                self.assertTrue(first[0].equal(first[1]))
                self.assertEqual(on["rm"].shape, off["rm"].shape)
            finally:
                hook.remove()
