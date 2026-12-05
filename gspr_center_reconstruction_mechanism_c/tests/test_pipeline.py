"""Synthetic integration for the native suffix, historical parity, and report decisions."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from gspr_center_reconstruction_mechanism_c import analyze
from gspr_center_reconstruction_mechanism_c.common import REPO, WEATHER, arms, read
from gspr_center_reconstruction_mechanism_c.evaluate import baseline_diff
from gspr_center_reconstruction_mechanism_c.frozen_adapter import Capture, cached_predict
from gspr_observation_guided_center_reconstruction.adapter import register


class PipelineTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_suffix_replays_native_and_applies_same_ego_replacement(self):
        from importlib.util import module_from_spec, spec_from_file_location

        fixture = REPO / "gspr_observation_guided_center_reconstruction/tests"
        spec = spec_from_file_location("historical_test_pipeline", fixture / "test_pipeline.py")
        mod = module_from_spec(spec)
        with patch.object(sys, "path", [str(fixture), *sys.path]):
            spec.loader.exec_module(mod)
        cfg = dict(mod.CFG, strong_quality=0.65, baseline_atol=2e-5, baseline_rtol=1e-5)
        with mod.tiny_official() as model:
            register(model, "M3", cfg)
            coords = torch.tensor([[0, 0, 2, 2], [0, 0, 4, 2], [1, 0, 2, 2], [1, 0, 1, 3]], dtype=torch.int32)
            data = dict(
                voxel_coords=coords,
                voxel_features=torch.rand(4, 3, 4),
                voxel_num_points=torch.tensor([3] * 4, dtype=torch.int32),
            )
            inputs = dict(processed_lidar=data, record_len=torch.tensor([2]))
            with Capture(model, cfg) as cap:
                native = model(inputs)
            ds = SimpleNamespace(models={"clean": SimpleNamespace(post_processor=None)})
            sample = dict(
                ego={"anchor_box": torch.zeros(1), "transformation_matrix": torch.zeros(1)},
                fixed=[],
                corners=[],
            )
            with patch(
                "gspr_center_reconstruction_mechanism_c.frozen_adapter.postprocess",
                side_effect=lambda _, p, x, *args: x,
            ):
                now = cached_predict(model, cap, ds, sample, cap.scenes[0]["out"], verify=True)
                self.assertTrue(all(torch.equal(now[k], native[k]) for k in ("psm", "rm")))
                changed = cap.scenes[0]["out"] + 0.1
                intervention = cached_predict(model, cap, ds, sample, changed)
                with Capture(model, cfg) as full:
                    append = model.backbone.blocks[1].register_forward_pre_hook(
                        lambda m, a: (a[0].index_copy(0, full.starts, changed[None]),)
                    )
                    try:
                        explicit = model(inputs)
                    finally:
                        append.remove()
                self.assertTrue(all(torch.equal(intervention[k], explicit[k]) for k in ("psm", "rm")))
                self.assertFalse(intervention["rm"].equal(native["rm"]))

    def test_report_counts_and_empty_arms(self):
        def score(matches, q):
            tp = sum(sum(x["tp"]) for x in matches)
            fp = sum(sum(x["fp"]) for x in matches)
            gt = sum(x["gt"] for x in matches)
            return dict(ap=tp / gt if gt else None, TP=tp, FP=fp, GT=gt, FN=gt - tp)

        def observation(hit):
            m = dict(
                tp=[int(hit)],
                fp=[int(not hit)],
                score=[0.8],
                gt=1,
                pairs=[dict(object_id="test", prediction_index=0)] if hit else [],
            )
            return dict(boxes=[], scores=[], none=False, matches={q: m for q in ("0.3", "0.5", "0.7")})

        baseline_cfg = dict(
            baseline_atol=2e-5, baseline_rtol=1e-5, baseline_ap_tolerance_pp=1e-5, targets_per_weather=6
        )
        self.assertEqual(
            baseline_diff(observation(False), observation(False), baseline_cfg), {"scores": 0, "boxes": 0}
        )
        with self.assertRaises(ValueError):
            baseline_diff(observation(True), observation(False), baseline_cfg)
        rows = []
        for i in range(6):
            conditions = {}
            for w in WEATHER:
                observed = observation(False)
                result = {}
                for k in arms("C2", "M2", w):
                    result[k] = dict(
                        prediction=observed if k == "C2-0" else observation(True),
                        mechanism={},
                        changes=dict(written_grid_changed=int(k != "C2-0")),
                        extra_fp=dict(new=0, removed=int(k != "C2-0")),
                    )
                conditions[w] = dict(
                    historical=observed,
                    arms=result,
                    parity=dict(scores=0, boxes=0),
                    cache_parity=None,
                    slot_sha="test",
                    truth=[
                        dict(
                            id="test",
                            point_group="1–2",
                            anchors=1,
                            peer_only=True,
                            locally_missing=True,
                            peer_new=True,
                            ego_reliable=False,
                        )
                    ],
                )
            rows.append(dict(frame=[f"scene{i}", "1"], weather=conditions))
        sample = dict(code="source", weight=dict(sha="weight"), frames=[r["frame"] for r in rows])
        with tempfile.TemporaryDirectory() as tmp, patch(
            "gspr_context_propagation_a7.evaluate.ap_stats", score
        ):
            f = Path(tmp)
            analyze.publish_scope(f, rows, "C2", "M2", False, baseline_cfg, sample)
            report = read(f / "METRICS.json")
            values = [
                r
                for r in report["scores"]
                if r["arm"] == "C2-1" and r["weather"] == "snow" and r["threshold"] == "0.7"
            ]
            self.assertEqual(values[0]["recovered"], 6)
            self.assertEqual(values[0]["removed_fp"], 6)
            self.assertEqual(values[0]["equal_fp_recall"], 1)
            self.assertEqual(sum(r["arm"] == "safety_normalization" for r in report["contrasts"]), 1)
            self.assertEqual(len(analyze.trial_files("C2", [report])["C2_VOTE_MASS_DISTRIBUTION.json"]), 14)


if __name__ == "__main__":
    unittest.main()
