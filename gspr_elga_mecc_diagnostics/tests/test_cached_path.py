"""Synthetic official three-scale path, preserved bypass and frozen real head class."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gspr_center_reconstruction_attribution.adapter import register as r4
from gspr_center_reconstruction_attribution.frozen_diagnostic import downstream
from gspr_observation_guided_center_reconstruction.adapter import register as m1
from gspr_elga_mecc_diagnostics import h2_frozen_evaluate as evaluate
from gspr_elga_mecc_diagnostics.evidence import Capture
from gspr_elga_mecc_diagnostics.h3_geometry import sources_from


class NativePath(unittest.TestCase):
    def test_frozen_worker_registers_each_model_with_its_own_historical_config(self):
        m1_cfg = dict(seed=11, initial_gain=0.25)
        r4_cfg = dict(seed=12, initial_gain=0.25, foreground_prior=0.05, geometry_seed_offset=137)
        setup = dict(
            config=m1_cfg,
            r4_config=r4_cfg,
            experiment={},
            history={},
            runtime={},
            refs={v: dict(path=v + ".pth", weight=v + "-weight") for v in ("M1", "R4")},
        )
        for task, variant, module_name in (("H2-A", "M1", "og_feedback"), ("H3", "R4", "og_vote")):
            with self.subTest(task=task):
                model = torch.nn.Module()
                model.scatter = SimpleNamespace(num_bev_features=64)
                rt = SimpleNamespace(model=model, device="cpu", env={})
                with (
                    patch.object(evaluate, "setup_at", return_value=setup),
                    patch.object(evaluate, "runtime", return_value=(rt, None)),
                    patch.object(evaluate, "set_weights", side_effect=StopIteration) as weight_loader,
                    self.assertRaises(StopIteration),
                ):
                    evaluate.run(Path("."), task, resume=False, smoke=True)
                self.assertTrue(hasattr(model, module_name))
                weight_loader.assert_called_once_with(rt, Path(variant + ".pth"), variant + "-weight")

    def test_frozen_suffix_reuses_bypass_and_all_source_geometry_is_nonintervening(self):
        old = (
            Path(__file__).resolve().parents[2]
            / "gspr_observation_guided_center_reconstruction/tests/test_pipeline.py"
        )
        spec = spec_from_file_location("h123_historical_toy", old)
        fixture = module_from_spec(spec)
        with patch.object(sys, "path", [str(old.parent), *sys.path]):
            spec.loader.exec_module(fixture)
        cfg = fixture.CFG | dict(
            geometry_seed_offset=137,
            baseline_atol=1e-6,
            baseline_rtol=1e-6,
            equivalence_atol=1e-6,
            equivalence_rtol=1e-6,
        )
        data = dict(
            voxel_coords=torch.tensor(
                [[0, 0, 2, 2], [0, 0, 3, 4], [1, 0, 2, 2], [1, 0, 4, 4]], dtype=torch.int32
            ),
            voxel_num_points=torch.full((4,), 2, dtype=torch.int32),
            voxel_features=torch.rand((4, 2, 4), generator=torch.Generator().manual_seed(37)),
        )
        native = dict(processed_lidar=data, record_len=torch.tensor([2]))
        physical = torch.ones((4, 2), dtype=torch.bool)
        sample = dict(
            ego=dict(anchor_box=torch.empty(0), transformation_matrix=torch.eye(4)),
            fixed=[],
            corners=np.empty((0, 8, 3)),
        )
        ds = SimpleNamespace(models={"clean": SimpleNamespace(post_processor=None)})
        for reg, variant in ((m1, "M1"), (r4, "R4")):
            with self.subTest(variant=variant), fixture.tiny_official() as model, torch.inference_mode():
                reg(model, variant, cfg)
                model.eval().requires_grad_(False)
                cap = Capture(model, cfg, physical, physical)
                with cap:
                    model(native)
                original = cap.first.clone()
                (view,) = cap.scenes
                self.assertEqual(tuple(view["source"].shape), (2, 64, 4, 4))
                if variant == "R4":
                    traced = [
                        dict(cav=str(i), count=n.numpy(), cloud=np.empty((0, 4)), sensor_xy=np.zeros(2))
                        for i, n in enumerate(cap.counts)
                    ]
                    branches = sources_from(model, view, traced, cfg)
                    self.assertEqual([s.cav for s in branches], ["0", "1"])
                with patch(
                    "gspr_center_reconstruction_mechanism_c.frozen_adapter.postprocess", return_value={}
                ):
                    _, change = downstream(model, cap, ds, sample, view["out"], verify=True)
                    if variant == "M1":
                        _, off = downstream(model, cap, ds, sample, view["source"][0])
                        self.assertTrue(any(x["changed"] for x in off.values()))
                self.assertTrue(cap.first.equal(original))
                self.assertTrue(all(x["max"] <= 1e-6 for x in change.values()))
