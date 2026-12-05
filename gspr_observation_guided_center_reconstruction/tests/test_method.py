"""Synthetic tensors only. Native attention loaded directly from the pinned official source."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from gspr_observation_guided_center_reconstruction.adapter import Adapter, register
from gspr_observation_guided_center_reconstruction.common import REPO, student_input
from gspr_observation_guided_center_reconstruction.losses import auxiliary
from gspr_observation_guided_center_reconstruction.operators import (
    Feedback,
    Reconstruction,
    bilinear_vote,
    evidence_grid,
    recenter,
)
from gspr_observation_guided_center_reconstruction.paired_training_dataset import check_pair
from gspr_observation_guided_center_reconstruction.preflight import voting_test
from gspr_observation_guided_center_reconstruction.targets import (
    anchor_targets,
    desired_offsets,
    reference_sites,
)
from gspr_observation_guided_center_reconstruction.teacher import Teacher

CFG = dict(
    seed=20261017,
    initial_gain=0.25,
    foreground_prior=0.05,
    step_xy=[0.8, 0.8],
    origin_xy=[-2.0, -2.0],
    stride=2,
    width=4,
    height=4,
    offset_m=3.0,
    strong_quality=0.65,
    voting="sorted",
    channel_scale=[1.0] * 64,
)


def features(points, coords, counts):
    return dict(
        voxel_features=np.asarray(points, np.float32),
        voxel_coords=np.asarray(coords, np.int32),
        voxel_num_points=np.asarray(counts, np.int32),
    )


def official_attention(channels):
    source = (
        Path(os.environ.get("M03_TEST_UPSTREAM", REPO / "v2xr_official_repro/upstream"))
        / "opencood/models/common_modules/self_attn.py"
    )
    spec = importlib.util.spec_from_file_location("_center_voting_test_attention", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AttFusion(channels)


class OperatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_weighted_centroid_after_native_hook(self):
        from gspr_evidential_geometry_cooperation.models.degradation_encoder import centroid

        pts = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [7.0, 8.0, 9.0, 2.0], [100.0, 100.0, 100.0, 5.0]]])
        for valid, r in (
            ([1, 0, 0], [0.65, 0.0, 0.0]),
            ([1, 1, 0], [0.5, 0.5, 0.0]),
            ([1, 1, 0], [0.95, 0.05, 0.0]),
            ([1, 1, 0], [0.01, 0.01, 0.0]),
        ):
            valid = torch.tensor([valid], dtype=torch.bool)
            weight = torch.tensor([r], requires_grad=True)
            for absolute, start in ((True, 4), (False, 1)):
                native = torch.randn(1, 3, start + 6)
                mean = centroid(pts[..., :3], valid)
                native[..., start : start + 3] = pts[..., :3] - mean
                decorated = native * weight[..., None]
                actual = recenter(decorated, pts, valid, weight, absolute)
                expected = (pts[..., :3] - centroid(pts[..., :3], valid, weight)) * weight[..., None]
                torch.testing.assert_close(actual[..., start : start + 3], expected)
                torch.testing.assert_close(actual[..., :start], decorated[..., :start])
                self.assertTrue(torch.isfinite(torch.autograd.grad(actual.sum(), weight)[0]).all())

    def test_observed_quality_count_weighted_uncertainty(self):
        valid = torch.tensor([[1, 0, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
        ev = torch.tensor([[[6.0, 0.0]] * 3, [[0.0, 0.0]] * 3, [[80.0, 0.0]] * 3], requires_grad=True)
        grid = evidence_grid(
            torch.tensor([[0, 0, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]]),
            dict(point_evidence=ev, point_valid_mask=valid),
            torch.tensor([1, 1, 0]).bool(),
            (4, 4),
            2,
            2,
        )
        torch.testing.assert_close(grid[0, :, 0, 0], torch.tensor([1.0, 0.75, 0.8125, 4.0]))
        self.assertEqual(float(grid[1].sum()), 0.0)
        self.assertFalse(grid.requires_grad)

    def test_native_attention_and_per_source_exclusion(self):
        src = torch.randn(4, 64, 3, 3)
        grid = torch.ones(4, 1, 3, 3)
        feedback = Feedback(64, 0.25)
        delta, _ = feedback(src, grid, {"no_need"})
        native = official_attention(64)(src, torch.tensor([4]))
        torch.testing.assert_close(4 * delta, native - src[:1], atol=2e-6, rtol=1e-5)
        for s, q in ((src[:1], grid[:1]), (src, grid * 0), (src[:1].expand_as(src), grid)):
            self.assertEqual(float(feedback(s, q, set())[0].abs().max()), 0.0)
        grid[2:] = 0
        d, w = feedback(src, grid, set())
        self.assertEqual(float(w[1:].sum()), 0.0)
        perm = [0, 3, 1, 2]
        torch.testing.assert_close(feedback(src[perm], grid[perm], set())[0], d)

    def test_integer_fractional_edge_duplicate_and_weak_votes(self):
        for method in ("native", "sorted"):

            def vote(xy, weight):
                value = torch.ones(len(xy), 1)
                xy = torch.tensor(xy, dtype=torch.float32).reshape(-1, 2)
                return bilinear_vote(value, xy, torch.tensor(weight, dtype=torch.float32), (4, 4), method)

            v, a = vote([[1, 1]], [0.1])
            self.assertAlmostEqual(float(v[0, 1, 1]), 0.1)
            v, a = vote([[1.5, 1.5]], [1.0])
            torch.testing.assert_close(v[0, 1:3, 1:3], torch.full((2, 2), 0.25))
            self.assertEqual(float(v.sum()), 1.0)
            v, a = vote([[1, 1]] * 128, [0.01] * 128)
            self.assertAlmostEqual(float(v[0, 1, 1]), 1.0, places=5)
            self.assertGreater(float(a.max()), 1.0)
            for xy, wt in (([[-0.51, 0.5], [3.5, 3]], [1.0, 1.0]), ([], []), ([[1, 1]], [0.0])):
                self.assertEqual(float(vote(xy, wt)[0].sum()), 0.0)
            self.assertAlmostEqual(float(vote([[-0.25, 1]], [1])[1].sum()), 0.75)

    def test_scatter_gradients(self):
        reference = voting_test("cpu", "sorted")
        for a, b in zip(reference, voting_test("cpu", "native")):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
        for method in ("native", "sorted"):
            z = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
            p = torch.tensor([[0.4, 0.6], [1.1, 0.8]], dtype=torch.double, requires_grad=True)
            w = torch.tensor([0.3, 0.4], dtype=torch.double, requires_grad=True)
            self.assertTrue(
                torch.autograd.gradcheck(lambda z, p, w: bilinear_vote(z, p, w, (3, 3), method), (z, p, w))
            )

    def test_protection_and_repeated_sources(self):
        block = Reconstruction(64, 0.05, 0.25)
        src = torch.randn(3, 64, 7, 7)
        grid = torch.zeros(3, 4, 7, 7)
        grid[:, 0:2, 2, 2] = 1
        grid[:, 0, 4, 4] = 1
        grid[:, 1, 4, 4] = 0.25
        unchanged = grid.clone()
        with torch.no_grad():
            block.foreground.bias.fill_(5.0)
        out, v = block(src, grid, src[0], [0.8, 0.8], CFG, 1, set())
        self.assertTrue(torch.equal(out[:, 2, 2], src[0, :, 2, 2]))
        self.assertTrue(torch.equal(out[:, 0, 0], src[0, :, 0, 0]))
        self.assertLessEqual(float(v["weight"].sum(0).max()), 1.000001)
        self.assertEqual(float(v["offsets"].abs().max()), 0.0)
        self.assertTrue(torch.equal(grid, unchanged))
        self.assertTrue(torch.equal(block(src, grid, src[0], [0.8, 0.8], CFG, 0, set())[0], src[0]))
        self.assertGreater(float(v["delta"].abs().max()), 0.0)

    def test_registration_and_scene_isolation(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.scatter = SimpleNamespace(num_bev_features=64, ny=8, nx=8)

        nets = []
        state = torch.get_rng_state()
        for variant in ("M0", "M1", "M2", "M3"):
            model = Net()
            register(model, variant, CFG)
            nets.append(model)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for i, name in ((1, "og_feedback"), (2, "og_vote")):
            for k, p in getattr(nets[i], name).state_dict().items():
                self.assertTrue(torch.equal(p, getattr(nets[3], name).state_dict()[k]))
        x = torch.randn(3, 64, 4, 4)
        x0 = x.clone()

        def forward(net, features, switches):
            a = Adapter(net, CFG, switches=switches)
            a.voxels = {"voxel_coords": torch.tensor([[i, 0, 2, 3] for i in range(len(features))])}
            a.point = dict(
                point_evidence=torch.ones(len(features), 2, 2),
                point_valid_mask=torch.ones(len(features), 2).bool(),
            )
            a.mix(None, (features, torch.tensor([1, 2])), None)
            return a.inject(None, (features,))[0]

        all_on = forward(nets[3], x, ())
        torch.testing.assert_close(all_on[0], forward(nets[2], x, ())[0])
        torch.testing.assert_close(all_on[2], x[2])
        torch.testing.assert_close(forward(nets[3], x, ("no_feedback", "ego_votes")), forward(nets[2], x, ()))
        torch.testing.assert_close(forward(nets[3], x, ("no_reconstruction",)), forward(nets[1], x, ()))
        x[1:] = 0
        torch.testing.assert_close(all_on[0], forward(nets[3], x, ())[0])
        self.assertTrue(torch.equal(x[0], x0[0]))


class LabelTests(unittest.TestCase):
    def test_unknown_ambiguous_unscored_and_added(self):
        pts = [[[i * 4.0, 0, 0, 1]] for i in range(5)]
        data = features(pts, [[0, 0, i * 2] for i in range(5)], [1] * 5)
        boxes = np.array([[0, 0, 0, 1, 1, 2, 0], [4, 0, 0, 1, 1, 2, 0], [4, 0, 0, 1, 1, 2, 0]])
        excluded = [[8, 0, 0, 1, 1, 2, 0]]
        item = anchor_targets(data, np.array([[1], [1], [1], [-1], [0]]), boxes, excluded, CFG)
        np.testing.assert_equal(item["owner"], [0, -2, -2, -2, -1])
        self.assertTrue(item["added_only"][-1])
        self.assertTrue((anchor_targets(data, np.ones((5, 1)), boxes, [], CFG, True)["owner"] == -2).all())
        np.testing.assert_allclose(desired_offsets(np.array([0]), np.array([0]), boxes, CFG), [[1.6, 1.6]])

    def test_missing_sites_and_weights(self):
        target = lambda cells: dict(sites=[np.array(cells, dtype=int)])
        missing, s = reference_sites(target([0, 1, 2, 3]), [target([0]), target([0])], 0)
        np.testing.assert_equal(missing, [1, 2, 3])
        self.assertEqual(s, 0.5)
        self.assertEqual(reference_sites(target([0]), [target([])], 0)[1], 0)
        self.assertEqual(reference_sites(target([]), [target([1])], 0)[1], 0)

    def test_pair_refuses_wrong_identity(self):
        parse = lambda path: (tuple(path.parts[:3]), path.parts[3])
        check_pair(("s", "t"), "c", Path("s/c/t/clean"), Path("s/c/t/fog"), parse)
        for p in ("s/d/t/clean", "s/c/u/clean", "s/c/t/snow"):
            with self.assertRaises(ValueError):
                check_pair(("s", "t"), "c", Path(p), Path("s/c/t/fog"), parse)

    def test_student_whitelist(self):
        data = dict(
            processed_lidar={"voxel_coords": torch.ones(1)},
            record_len=torch.ones(1),
            label_dict=object(),
            clean_teacher=object(),
            object_bbx_center=object(),
        )
        self.assertEqual(set(student_input({"ego": data}, "cpu")), {"processed_lidar", "record_len"})

    def test_empty_supervision_backward(self):
        class Dummy:
            def __call__(self, _):
                return None

            def verify(self):
                pass

        layer = Reconstruction(64, 0.05, 0.25)
        src = torch.ones(1, 64, 4, 4, requires_grad=True)
        out, v = layer(src, torch.zeros(1, 4, 4, 4), src[0], [0.8, 0.8], CFG, 1, set())
        item = dict(
            sites=[],
            cell=np.array([], int),
            owner=np.array([], int),
            fallback=False,
            added_only=np.array([], bool),
        )
        side = dict(ids=[], boxes=np.empty((0, 7)), student=[item], clear=[item], clean_ego=None)
        losses, _ = auxiliary([dict(vote=v, out=out)], [side], Dummy(), CFG)
        self.assertEqual(float(sum(losses.values())), 0.0)
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(src.grad).all())

    def test_teacher_frozen_bn_guard(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.pillar_vfe = nn.Module()
                self.pillar_vfe.pfn_layers = nn.ModuleList([nn.Linear(3, 3)])
                self.bn = nn.BatchNorm1d(3)

        teacher = Teacher(Model())
        teacher.verify()
        self.assertFalse(teacher.model.bn.training)
        with torch.no_grad():
            teacher.model.bn.running_mean.add_(1.0)
        with self.assertRaises(ValueError):
            teacher.verify()
