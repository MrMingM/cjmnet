"""CPU unit tests with generated feature maps and official model stubs."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from gspr_center_reconstruction_attribution.adapter import Adapter, register
from gspr_center_reconstruction_attribution.auxiliary_losses import auxiliary
from gspr_center_reconstruction_attribution.frozen_diagnostic import intervention
from gspr_center_reconstruction_attribution.measure import coverage, content_measure
from gspr_center_reconstruction_attribution.supervision_targets import supervision
from gspr_observation_guided_center_reconstruction.adapter import register as native_register
from gspr_observation_guided_center_reconstruction.losses import auxiliary as historical_aux
from gspr_observation_guided_center_reconstruction.operators import bounded
from gspr_observation_guided_center_reconstruction.teacher import Teacher as FrozenTeacher


CFG = dict(
    seed=20261017,
    geometry_seed_offset=137,
    foreground_prior=0.05,
    initial_gain=0.25,
    step_xy=[1.0, 1.0],
    origin_xy=[0.0, 0.0],
    strong_quality=0.65,
    offset_m=3.0,
    channel_scale=[1.0] * 64,
    height=5,
    width=6,
    voting="native",
    epsilon=0.0001,
)


def tracked(sites, owner, *, points=None):
    index = np.asarray(sorted(owner), dtype=int)
    return dict(
        sites=[np.asarray(s, dtype=int) for s in sites],
        cell=index,
        owner=np.asarray([owner[k] for k in index], int),
        added_only=np.zeros(len(index), bool),
        fallback=False,
        points=points if points is not None else [len(v) for v in sites],
    )


class Teacher:
    def __init__(self, reference):
        self.reference = reference
        self.calls = 0

    def __call__(self, _):
        self.calls += 1
        return self.reference

    def verify(self):
        return None


class Controls(unittest.TestCase):
    def setUp(self):
        self.box = np.array([[2.5, 2.5, 0.0, 1.5, 3.0, 3.0, 0.0]])
        self.clear = tracked([[7, 8, 14]], {7: 0, 8: 0, 14: 0})
        self.student = tracked([[7]], {7: 0, 14: -1, 15: -2})
        self.src = torch.Generator().manual_seed(42)
        self.src = torch.rand((1, 64, 5, 6), generator=self.src).requires_grad_()
        self.grid = torch.zeros(1, 4, 5, 6)
        self.grid[0, :2, 1, 1] = torch.tensor([1.0, 0.3])
        self.grid[0, :2, 2, 2] = torch.tensor([1.0, 0.8])
        self.reference = torch.full_like(self.src[0], 1.3).detach()
        self.reference[:, 1, 3] = 0
        self.reference[1, 3, 2] = torch.nan
        self.side = dict(
            ids=["t0"],
            boxes=self.box,
            student=[self.student],
            clear=[self.clear],
            clean_ego={},
            conditions=["fog"],
        )

    def module(self, v):
        wrapper = nn.Module()
        wrapper.scatter = SimpleNamespace(num_bev_features=64)
        start = torch.get_rng_state().clone()
        register(wrapper, v, CFG)
        self.assertTrue(torch.equal(start, torch.get_rng_state()))
        return wrapper.og_vote

    def mapped(self, v, ramp=1.0):
        module = self.module(v)
        if v in ("R6", "D-R2"):
            module.trace = True
        out, vote = module(self.src, self.grid, self.src[0], CFG["step_xy"], CFG, ramp, ())
        return module, dict(out=out, source=self.src, grid=self.grid, vote=vote)

    def test_geometry_only_shared_tensors_and_no_write(self):
        original, real = self.mapped("R6", 0.0)
        for label in ("R4", "R5"):
            g, scene = self.mapped(label)
            self.assertEqual(set(k.split(".")[0] for k in g.state_dict()), {"encoder", "foreground", "offset"})
            for k, v in g.state_dict().items():
                torch.testing.assert_close(v, original.state_dict()[k], rtol=0, atol=0)
            for k in ("quality", "logits", "offsets"):
                torch.testing.assert_close(scene["vote"][k], real["vote"][k], rtol=0, atol=0)
            self.assertTrue(scene["source"][0].equal(scene["out"]))
            self.assertNotIn("delta", scene["vote"])

    def test_r4_never_calls_a_teacher_and_backpropagates_geometry(self):
        module, scene = self.mapped("R4")
        teacher = Teacher(self.reference)
        losses, _ = auxiliary([scene], [self.side], teacher, CFG, "R4")
        sum(losses.values()).backward()
        self.assertEqual(set(losses), {"foreground", "offset"})
        self.assertEqual(teacher.calls, 0)
        self.assertGreater(float(self.src.grad.abs().sum()), 0.0)
        self.assertGreater(float(module.foreground.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(module.offset.weight.grad.abs().sum()), 0.0)

    def test_r5_exact_original_regions_and_teacher_gradient(self):
        ref = Teacher(torch.nan_to_num(self.reference))
        _, baseline_off = self.mapped("R6", 0.0)
        old, _ = historical_aux([baseline_off], [self.side], ref, CFG)
        r5, states = self.mapped("R5")
        new, data = auxiliary([states], [self.side], ref, CFG, "R5")
        self.assertEqual(data["final"], 1)
        self.assertEqual(data["added"], 0)
        for k in old:
            torch.testing.assert_close(old[k], new[k], rtol=0, atol=0)
        new["reconstruction"].backward()
        self.assertGreater(float(self.src.grad.abs().sum()), 0.0)
        self.assertIsNone(r5.foreground.weight.grad)
        self.assertIsNone(r5.offset.weight.grad)
        self.assertIsNone(ref.reference.grad)

    def test_expansion_union_rotated_protection_and_teacher_finiteness(self):
        quality = self.grid[0, 1:2]
        (before,) = supervision(self.box, [], self.clear, self.student, quality, self.reference, CFG, False)
        (final,) = supervision(self.box, [], self.clear, self.student, quality, self.reference, CFG, True)
        self.assertEqual(before.old.tolist(), [8])
        self.assertEqual(final.old.tolist(), [8])
        self.assertEqual(final.added.tolist(), [13, 19, 21])
        self.assertEqual(final.final.tolist(), [8, 13, 19, 21])
        self.assertEqual(final.center_added, 3)
        self.assertEqual(before.weight, final.weight)
        exclude = np.array([[1.5, 3.5, 0.0, 1.0, 0.3, 0.3, 0.4]])
        (target,) = supervision(self.box, exclude, self.clear, self.student, quality, self.reference, CFG, True)
        self.assertEqual(target.added.tolist(), [13, 21])
        self.assertGreater(target.blocked, 0)
        rotated = np.array([[2.5, 2.5, 0.0, 1.5, 1.0, 3.0, np.pi / 2]])
        (turned,) = supervision(
            rotated,
            [],
            self.clear,
            self.student,
            quality * 0,
            torch.nan_to_num(self.reference, nan=1.3),
            CFG,
            True,
        )
        self.assertEqual(turned.added.tolist(), [20])
        self.assertTrue({8, 14}.issubset(turned.final))

    def test_original_target_eligibility_and_no_support_gate(self):
        empty = tracked([[]], {}, points=[0])
        no_missing = tracked([[7]], {7: 0})
        for clear, seen, teacher in (
            (self.clear, empty, self.reference),
            (no_missing, self.student, self.reference),
            (self.clear, self.student, None),
        ):
            (region,) = supervision(self.box, [], clear, seen, self.grid[0, 1:2], teacher, CFG, True)
            self.assertEqual(len(region.final), 0)
        _, scene = self.mapped("R6")
        scene["vote"]["support"].zero_()
        scene["vote"]["delta"].zero_()
        ref = torch.nan_to_num(self.reference)
        ref[:, 3, 2] = 0.0
        region = supervision(self.box, [], self.clear, self.student, scene["vote"]["quality"], ref, CFG, True)
        _, counts = coverage(scene, self.box, self.student, region, ref, CFG)
        self.assertGreater(counts["added"], 0)
        self.assertEqual(counts["scene_supported"], 0)
        self.assertEqual(counts["written"], 0)
        self.assertGreaterEqual(counts["own_supported"], 1)
        self.assertEqual(counts["original"], 1)

    def test_overlapping_fixed_target_footprint_cannot_expand(self):
        boxes = np.concatenate((self.box, self.box), axis=0)
        clear = tracked([[7, 8], [21]], {7: 0, 8: 0, 21: 1})
        obs = tracked([[7], [21]], {7: 0, 21: 1})
        first, second = supervision(boxes, [], clear, obs, self.grid[0, 1:2], self.reference, CFG, True)
        self.assertEqual(first.final.tolist(), [8])
        self.assertEqual(first.added.tolist(), [])
        self.assertEqual(second.final.tolist(), [])

    def test_frozen_controls_keep_reference_and_do_not_touch_parameters(self):
        mod, scene = self.mapped("D-R2")
        with torch.no_grad():
            mod.refine[0].bias.fill_(0.2)
            mod.refine[-1].bias.fill_(0.3)
        out, vote = mod(self.src, self.grid, self.src[0], CFG["step_xy"], CFG, 1.0, ())
        scene.update(out=out, vote=vote)
        st = vote["stages"]
        parameters = deepcopy(mod.state_dict())
        original = {k: st[k].detach().clone() for k in ("voted", "reference", "gate", "raw")}
        arms = intervention(mod, vote, ("D2", "D3", "D4"))
        zero = mod.refine(torch.zeros_like(st["voted"])[None])[0]
        torch.testing.assert_close(arms["D2"]["raw"], zero)
        torch.testing.assert_close(arms["D4"]["raw"], st["raw"] - zero)
        self.assertFalse(arms["D3"]["raw"].equal(arms["D4"]["raw"]))
        self.assertTrue(arms["D2"]["delta"].any())
        for arm in arms.values():
            torch.testing.assert_close(
                arm["delta"], mod.gain.sigmoid() * st["gate"] * bounded(arm["raw"], st["reference"])
            )
            self.assertFalse(arm["delta"][:, 2, 2].any())
        self.assertTrue(all(x.equal(mod.state_dict()[k]) for k, x in parameters.items()))
        self.assertTrue(all(x.equal(st[k]) for k, x in original.items()))
        stats = content_measure(scene, self.box, self.student, CFG, arms)
        self.assertGreater(stats["regions"]["allowed"]["content"]["n"], 0)
        self.assertEqual(len(stats["regions"]["target"]["cosine"]["q"]), 6)

    def test_r6_train_gradient_and_ramp_zero(self):
        self.side["excluded_boxes"] = []
        _, ramp_zero = self.mapped("R6", 0.0)
        self.assertFalse(ramp_zero["vote"]["delta"].any())
        module, scene = self.mapped("R6", 0.5)
        clean = torch.nan_to_num(self.reference)
        terms, totals = auxiliary([scene], [self.side], Teacher(clean), CFG, "R6")
        self.assertGreater(totals["added"], 0.0)
        terms["reconstruction"].backward()
        self.assertGreater(float(self.src.grad.abs().sum()), 0.0)
        self.assertGreater(float(module.project.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(module.refine[-1].bias.grad.abs().sum()), 0.0)
        self.assertGreater(float(module.gain.grad.abs().sum()), 0.0)

    def test_native_detection_matches_m0_and_skip_on_toy_points(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "gspr_observation_guided_center_reconstruction/tests/test_pipeline.py"
        )
        spec = spec_from_file_location("old_toy_pipeline", path)
        fixture = module_from_spec(spec)
        with patch.object(sys, "path", [str(path.parent), *sys.path]):
            spec.loader.exec_module(fixture)
        cfg = CFG | fixture.CFG | dict(geometry_seed_offset=137)
        data = dict(
            voxel_coords=torch.tensor([[0, 0, 2, 2], [0, 0, 3, 4], [1, 0, 1, 2]], dtype=torch.int32),
            voxel_num_points=torch.full((3,), 2, dtype=torch.int32),
            voxel_features=torch.rand((3, 2, 4), generator=torch.Generator().manual_seed(18)),
        )
        inputs = dict(processed_lidar=data, record_len=torch.tensor([2]))
        with fixture.tiny_official() as m0:
            native_register(m0, "M0", cfg)
            frozen = FrozenTeacher(m0)
            clean = {k: v[:2].numpy() for k, v in data.items()}
            clean["voxel_coords"] = clean["voxel_coords"][:, 1:]
            before = frozen(clean)
            self.assertFalse(before.requires_grad)
            current = deepcopy(m0)
            with torch.no_grad(), Adapter(m0, cfg):
                expected = m0(inputs)
            for group in ("R4", "R5"):
                register(current, group, cfg)
                with torch.no_grad(), Adapter(current, cfg) as capture:
                    actual = current(inputs)
                with torch.no_grad(), Adapter(current, cfg, switches=("no_reconstruction",)):
                    ignored = current(inputs)
                for k in ("psm", "rm"):
                    torch.testing.assert_close(expected[k], actual[k], rtol=0, atol=0)
                    torch.testing.assert_close(expected[k], ignored[k], rtol=0, atol=0)
                self.assertTrue(capture.scenes[0]["out"].equal(capture.scenes[0]["source"][0]))
                current._raw = current._point_outputs = None
            torch.testing.assert_close(before, frozen(clean), rtol=0, atol=0)
            frozen.verify()

    def test_all_controls_are_finite_and_cannot_write_without_any_anchor(self):
        model = self.module("D-R2")
        model.trace = True
        with torch.no_grad():
            model.refine[-1].bias.fill_(0.7)
        out, vote = model(self.src, torch.zeros_like(self.grid), self.src[0], CFG["step_xy"], CFG, 1.0, ())
        self.assertTrue(out.equal(self.src[0]))
        self.assertEqual(vote["xy"].numel(), 0)
        for row in intervention(model, vote, ("D2", "D3", "D4")).values():
            self.assertTrue(torch.isfinite(row["raw"]).all())
            self.assertFalse(row["delta"].any())

    def test_same_old_region_and_empty_mask_never_create_teacher_loss(self):
        module, view = self.mapped("R6")
        self.assertTrue(isinstance(module, nn.Module))
        with patch(
            "gspr_center_reconstruction_attribution.auxiliary_losses.supervision", wraps=supervision
        ) as call:
            _, tally = auxiliary(
                [view],
                [dict(self.side, clear=[self.student])],
                Teacher(torch.nan_to_num(self.reference)),
                CFG,
                "R6",
            )
        self.assertTrue(call.call_args.args[-1])
        self.assertEqual(tally["supervised_targets"], 0)
        losses, _ = auxiliary(
            [view],
            [dict(self.side, clear=[self.student])],
            Teacher(torch.nan_to_num(self.reference)),
            CFG,
            "R6",
        )
        self.assertEqual(float(losses["reconstruction"]), 0.0)
