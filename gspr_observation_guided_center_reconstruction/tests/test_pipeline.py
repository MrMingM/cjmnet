"""Integration checks on generated voxel tensors and synthetic receipts. No dataset is opened."""
from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gspr_observation_guided_center_reconstruction.adapter import Adapter, register
from gspr_observation_guided_center_reconstruction.common import REPO, identity, read
from gspr_observation_guided_center_reconstruction.losses import auxiliary
from gspr_observation_guided_center_reconstruction.targets import traceable_slots
from gspr_observation_guided_center_reconstruction.teacher import Teacher
from gspr_observation_guided_center_reconstruction.train_receipts import recorded
from test_method import CFG


@contextmanager
def tiny_official():
    # Import the exact official LiDAR modules used by the runtime. Supply generated tensors and grid dimensions only.
    path = Path(os.environ.get("M03_TEST_UPSTREAM", REPO / "v2xr_official_repro/upstream")).resolve()
    with patch.object(sys, "path", [str(path), *sys.path]):
        from opencood.models.point_pillar_intermediate import PointPillarIntermediate
        from attfuse_gspr.reliability import GeometryFirstPillarReliability

        if not Path(sys.modules[PointPillarIntermediate.__module__].__file__).resolve().is_relative_to(path):
            raise ValueError("Unexpected implementation for synthetic integration test")

        class SmokePillars(PointPillarIntermediate):
            def __init__(self):
                limits = [-2, -2, -2, 1.2, 1.2, 2]
                vox = [0.4, 0.4, 4]
                super().__init__(
                    dict(
                        pillar_vfe=dict(
                            use_norm=True, use_absolute_xyz=True, with_distance=False, num_filters=[64]
                        ),
                        voxel_size=vox,
                        lidar_range=limits,
                        point_pillar_scatter=dict(num_features=64, grid_size=[8, 8, 1]),
                        base_bev_backbone=dict(
                            layer_nums=[0, 0, 0],
                            layer_strides=[2, 2, 2],
                            num_filters=[64, 128, 256],
                            upsample_strides=[1, 2, 4],
                            num_upsample_filter=[128, 128, 128],
                        ),
                        anchor_number=2,
                        anchor_num=2,
                    )
                )
                self.gspr = GeometryFirstPillarReliability(
                    read(REPO / "v2xr_gspr_clean/settings.json")["model"], vox, limits
                )
                self.pillar_vfe.register_forward_pre_hook(self.raw)
                self.pillar_vfe.pfn_layers[0].register_forward_pre_hook(self.weight)

            def raw(self, _, args):
                self._raw = args[0]
                self._point_outputs = self.gspr(
                    *(self._raw[k] for k in ("voxel_features", "voxel_num_points", "voxel_coords"))
                )

            def weight(self, _, args):
                return (args[0] * self._point_outputs["point_reliability"][..., None],)

        yield SmokePillars().eval()


class PipelineTests(unittest.TestCase):
    def test_single_surviving_pillar(self):
        with tiny_official() as model:
            teacher = Teacher(model)
            data = dict(
                voxel_coords=torch.tensor([[0, 0, 2, 2]], dtype=torch.int32),
                voxel_features=torch.ones(1, 2, 4),
                voxel_num_points=torch.tensor([2], dtype=torch.int32),
            )
            with Adapter(model, CFG) as adapter:
                pred = model(dict(processed_lidar=data, record_len=torch.tensor([1])))
            reference = {k: v.numpy() for k, v in data.items()}
            reference["voxel_coords"] = reference["voxel_coords"][:, 1:]
            self.assertTrue(torch.isfinite(pred["psm"]).all())
            torch.testing.assert_close(adapter.scenes[0]["source"][0], teacher(reference))

    def test_oriented_physical_duplicate_exclusion(self):
        x = np.array([[1.0, 0, 1, 1], [1.0, -0.0, 1, 1], [3.0, 0, 1, 1]], np.float32)
        f = dict(voxel_features=x[None], voxel_num_points=np.array([3]))
        np.testing.assert_equal(traceable_slots(f, x), [[False, False, True]])
        np.testing.assert_equal(traceable_slots(f, x, True), [[False, False, False]])
        with self.assertRaises(ValueError):
            traceable_slots(f, x[:2])

    def test_native_forward_teacher_and_backward(self):
        torch.manual_seed(45)
        with tiny_official() as model:
            teacher = Teacher(model)
            other = deepcopy(model)
            cfg = dict(CFG, strong_quality=1.0)
            register(model, "M3", cfg)
            ids = torch.tensor([[0, 0, 2, 2], [0, 0, 4, 2], [1, 0, 2, 2], [1, 0, 1, 3]], dtype=torch.int32)
            vox = torch.rand(4, 3, 4)
            vox[:, 2] = 0
            data = dict(
                voxel_coords=ids, voxel_features=vox, voxel_num_points=torch.full((4,), 2, dtype=torch.int32)
            )
            inputs = dict(processed_lidar=data, record_len=torch.tensor([2]))
            native = other(inputs)
            with Adapter(model, cfg, switches=("no_center", "no_feedback", "no_reconstruction")):
                disabled = model(inputs)
            for k in ("psm", "rm"):
                torch.testing.assert_close(disabled[k], native[k], atol=0, rtol=0)
            with Adapter(model, cfg) as a:
                pred = model(inputs)
                self.assertEqual(pred["psm"].shape, (1, 2, 4, 4))
                (pred["rm"].square().sum() + pred["psm"].sum()).backward()
                for family in (
                    model.og_feedback.project,
                    model.og_vote.project,
                    model.og_vote.refine,
                    model.og_vote.offset,
                    model.gspr,
                ):
                    self.assertTrue(
                        any(p.grad is not None and p.grad.abs().sum() > 0 for p in family.parameters())
                    )
            reference = {k: v[:2].numpy() for k, v in data.items()}
            reference["voxel_coords"] = reference["voxel_coords"][:, 1:]
            before = teacher(reference)
            self.assertFalse(before.requires_grad)
            # GSPR uses batch-dependent normalization; compare a clean ego against the same ego in isolation.
            one = {k: v[:2] for k, v in data.items()}
            with Adapter(other, cfg) as a:
                other(dict(processed_lidar=one, record_len=torch.tensor([1])))
                torch.testing.assert_close(before, a.scenes[0]["source"][0], atol=0, rtol=0)
            torch.testing.assert_close(teacher(reference), before, atol=0, rtol=0)
            teacher.verify()

    def test_target_weight_is_not_cancelled(self):
        target = dict(sites=[np.array([0, 1, 2, 3]), np.array([12])])
        item = dict(
            cell=np.array([0]),
            owner=np.array([0]),
            sites=[np.array([0]), np.array([], int)],
            points=[1, 0],
            fallback=False,
            added_only=np.array([False]),
        )
        boxes = np.array([[-1.2, -1.2, 0, 1, 1, 1, 0], [0.5, 0.5, 0, 1, 1, 1, 0]])
        side = dict(
            clear=[target], student=[item], boxes=boxes, ids=["a", "b"], conditions=["snow"], clean_ego={}
        )
        out = torch.ones(64, 4, 4, requires_grad=True)
        view = dict(
            out=out,
            vote=dict(
                logits=torch.zeros(1, 1, 4, 4, requires_grad=True),
                offsets=torch.zeros(1, 2, 4, 4, requires_grad=True),
                quality=torch.zeros(1, 4, 4),
            ),
        )

        class Reference:
            def __call__(self, f):
                return torch.zeros_like(out)

            def verify(self):
                pass

        losses, counts = auxiliary([view], [side], Reference(), CFG)
        self.assertAlmostEqual(float(losses["reconstruction"]), 0.25)
        self.assertEqual(counts["zero_support_targets"], 1)
        self.assertEqual(counts["supervised_targets"], 1)
        sum(losses.values()).backward()
        self.assertTrue(out.grad.abs().sum() > 0)
        self.assertEqual(float(out.grad[:, 3, 0].abs().sum()), 0)

    def test_audit_stream_does_not_publish_interrupted_epoch(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            trace = {
                k: []
                for k in (
                    "frame",
                    "requested",
                    "attempts",
                    "rosters",
                    "conditions",
                    "ids",
                    "fallback",
                    "files",
                    "student_trace",
                    "pair_hash",
                )
            }
            batch = (None, None, {"batch": identity(1)}, [trace], None)
            stream = recorded([batch, batch], folder)
            next(stream)
            stream.close()
            self.assertFalse((folder / "samples.jsonl.gz").exists())
            self.assertEqual(len(list(recorded([batch, batch], folder))), 2)
            import gzip, json

            with gzip.open(folder / "samples.jsonl.gz", "rt", encoding="utf-8") as f:
                self.assertEqual([json.loads(line)["step"] for line in f], [1, 2])
