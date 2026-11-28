"""Synthetic tests. These never read V2X-R or load a detector checkpoint."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from hgr_diagnostics.common import CFG, GEOMETRIES, LAYERS, WEATHERS, current_sources, digest, identity, sealed, write_json
from hgr_diagnostics.data import choose_smoke, slot_source, voxel_xy
from hgr_diagnostics.diagnose_d1 import run as d1
from hgr_diagnostics.diagnose_d2 import run as d2, rankings, top_budgets
from hgr_diagnostics.diagnose_d3 import analyze as d3
from hgr_diagnostics.equivalence import acceptance_errors, differences
from hgr_diagnostics.orchestrate import run_children
from hgr_diagnostics.probe import run_probes
from hgr_diagnostics.spatial import region_categories
from hgr_diagnostics.statistics import paired_interval, rank_metrics
from hgr_diagnostics.summarize import run as summary
from hgr_diagnostics.trace import _chunk_with_observer, cpu_a1_log_histograms, geometry


class MathTests(unittest.TestCase):
    def test_model_equivalence_and_backend_gates(self):
        strict = dict(psm=np.array([1.]), boxes=np.array([10.]), scores=np.array([.9]))
        old = dict(psm=np.array([1.000003]), boxes=np.array([10.00001]), scores=np.array([.900001]))
        exact = differences(strict, strict)
        comparison = dict(deterministic_repeat=exact, deterministic_observer=exact,
                          backend_first=differences(old, strict), backend_second=differences(old, strict))
        self.assertEqual(comparison["backend_first"]["psm"]["different"], 1)
        self.assertEqual(acceptance_errors(comparison, True, .0001, .00001), [])
        self.assertIn("Fixed Clean", acceptance_errors(comparison, False, .0001, .00001)[0])
        comparison["deterministic_observer"] = differences(strict, old)
        self.assertIn("strict equality failed for psm", acceptance_errors(comparison, True, .0001, .00001)[0])
        comparison["deterministic_observer"] = exact
        comparison["backend_second"] = differences(strict, dict(strict, boxes=None))
        self.assertIn("original final boxes differ", acceptance_errors(comparison, True, .0001, .00001)[0])
        comparison["backend_second"] = differences(strict, dict(strict, scores=np.array([.91])))
        self.assertIn("original final scores differ", acceptance_errors(comparison, True, .0001, .00001)[0])

    def test_cpu_log_histogram_scope_is_restored(self):
        class StubTensor:
            def __init__(self, device):
                self.device = SimpleNamespace(type=device)

            def detach(self):
                return self

            def cpu(self):
                return StubTensor("cpu")

        def original(tensor, **kwargs):
            return tensor.device.type, kwargs

        torch = SimpleNamespace(histc=original, are_deterministic_algorithms_enabled=lambda: True)

        class Ggca:
            def forward(self, values):
                return torch.histc(values, bins=20)

        class Model:
            ggca = Ggca()

            def forward(self, values):
                return torch.histc(values, bins=20)

        values, model = StubTensor("cuda"), Model()
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "test cleanup"):
                with cpu_a1_log_histograms(model):
                    self.assertEqual(model.forward(values), ("cpu", {"bins": 20}))
                    self.assertEqual(model.ggca.forward(values), ("cpu", {"bins": 20}))
                    self.assertEqual(torch.histc(values, bins=20), ("cuda", {"bins": 20}))
                    raise RuntimeError("test cleanup")
            self.assertIs(torch.histc, original)
            self.assertEqual(model.forward(values), ("cuda", {"bins": 20}))
            torch.are_deterministic_algorithms_enabled = lambda: False
            with cpu_a1_log_histograms(model):
                self.assertIs(torch.histc, original)

    def test_slot_source_duplicate_conflict(self):
        points = np.asarray([[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]], dtype=np.float32)
        labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
        np.testing.assert_array_equal(slot_source(points, labels, points[[3, 0, 2]]), [1, 0, -1])
        with self.assertRaises(ValueError):
            slot_source(points, labels, points[[3]] + 9)
        self.assertEqual(len(slot_source(points, labels, points[:0])), 0)

    def test_grid_and_states(self):
        keep, ids = voxel_xy(np.array([[.1, .9, .01], [1, 1, 0], [0, 2, 0], [-.01, 0, 0]]),
                             np.zeros(3), np.ones(3), np.array([2, 2, 1]))
        np.testing.assert_array_equal(keep, [1, 1, 0, 0])
        np.testing.assert_array_equal(ids, [0, 3])
        clean = np.array([[10, 10, 10, 10, 0, 0, 10], [5, 5, 5, 5, 0, 5, 5]])
        actual = np.array([[9, 4, 0, 0, 0, 0, 0], [5, 5, 5, 0, 0, 5, 5]])
        natural = actual.copy()
        natural[1, 6] = 0
        state = region_categories(clean, actual, natural, natural, np.ones_like(actual), True, .5)
        for key, expected in {"A": [0], "B": [1], "C": [2], "D": [3, 6], "E": [4], "other": [5]}.items():
            np.testing.assert_array_equal(np.flatnonzero(state[key]), expected)
        unverified = region_categories(clean, actual, natural, actual, np.zeros_like(actual), False, .5)
        self.assertTrue(unverified["unknown_neighbor"][2])

    def test_budgets_and_ties(self):
        y = np.array([0, 1, 1, 0])
        self.assertEqual(rank_metrics(y, np.ones(4)), {"roc_auc": .5, "pr_auc": .5})
        ranks = rankings(np.array([0, 1]), np.array([9, 10]), np.ones((2, 3)), np.array([False, True]), np.array([.1, .2]))
        self.assertTrue(all(value[0] == 1 for key, value in ranks.items() if key != "M0"))
        self.assertEqual(list(top_budgets(np.array([1, 2, 0, 3]), y, y == 0))[0], (.05, 1, 1, 0))
        ci = paired_interval([{"scene": "a", "x": 2, "n": 4}, {"scene": "b", "x": 2, "n": 4}],
                             "x", "n", "scene")
        self.assertEqual((ci["estimate"], ci["low"], ci["high"]), (.5, .5, .5))

    def test_three_distinct_scene_frames(self):
        frames = [{"frame_key": [s, "1"]} for s in ("a", "a", "b", "c")]
        self.assertEqual(choose_smoke(frames), [0, 2, 3])

    def test_ast_hook_preserves_return(self):
        def chunk(self):
            indices = rel = distance = attention = messages = valid = mask = 2
            r = u = ranges = base = pooled = residual = result = 3
            diag = 4
            return result, diag
        observed = []
        wrapped = _chunk_with_observer(chunk, lambda *values: observed.append(values))
        self.assertEqual(wrapped(None), chunk(None))
        self.assertEqual(observed[0], (2,)*7 + (3,)*7)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch installed on server")
    def test_geometry_sparse_mask_and_normalization(self):
        import torch
        from hgr_diagnostics.trace import finish_trace
        rel = torch.zeros((4, 3, 2, 3))
        rel[:, :, 0, 0] = .04
        rel[:, :, 1, 2] = .31
        valid = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool)
        mask = torch.zeros((4, 3, 2), dtype=torch.bool)
        mask[2, :2, 0] = True
        mask[3, :, :] = True
        mask[3, 1, 1] = False
        prior = valid.float()
        bins, messages, known = geometry(rel, mask, mask.float()/2, prior, mask.float(), torch.ones((4, 3, 64)), valid)
        self.assertFalse(known[:3].any())
        self.assertTrue(known[3].all())
        np.testing.assert_allclose(bins[3].reshape(3, 2, 4).sum(2), 1, atol=1e-6)
        self.assertAlmostEqual(float(bins[3, 0, 0]), 1)
        self.assertAlmostEqual(float(bins[3, 0, 7]), .4, places=6)
        self.assertTrue(torch.isfinite(messages).all())
        chunk = np.zeros((1, 420), dtype=np.float32)
        result = finish_trace([chunk], {"scatter": np.zeros((1, 64)), "shape": [1, 64, 1, 1]})
        self.assertFalse(result["geometry_valid"].any())

    def test_probe_scene_holdout(self):
        rows = [dict(weather=w, scene=s, kind=k, error=j % 2, best_iou=float(j % 2))
                for w in WEATHERS for s in ("first", "second", "third")
                for k in ("target", "prediction") for j in range(4)]
        x = np.asarray([[r["error"], r["best_iou"]] for r in rows], dtype=np.float64)
        folds, pred, contrasts = run_probes(rows, x, {"C2": 1, "C3": 2})
        self.assertTrue(all(r["status"] == "complete" for r in folds))
        self.assertTrue(all(r["test"] == 4 and r["train"] == 8 for r in folds))
        self.assertEqual({(r["train_weather"], r["test_weather"]) for r in contrasts},
                         {("clean", "clean"), ("fog", "fog"), ("snow", "snow"), ("fog", "snow"), ("snow", "fog")})
        self.assertTrue(all(rows[r["row_index"]]["scene"] == r["held_out_scene"] for r in pred))


class IntegrationTests(unittest.TestCase):
    def test_parallel_failure_and_independent_retry(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            script = (
                "import pathlib,sys,time;"
                "root=pathlib.Path(sys.argv[1]); name=sys.argv[2]; "
                "(root/(name+'.started')).touch(); "
                "deadline=time.monotonic()+10\n"
                "while len(list(root.glob('*.started'))) != 3:\n"
                " if time.monotonic() > deadline: sys.exit(42)\n"
                " time.sleep(.02)\n"
                "sys.exit(int(sys.argv[3]))"
            )
            args = {name: [sys.executable, "-B", "-c", script, str(root), name, rc]
                    for name, rc in (("D1", "0"), ("D2", "7"), ("D3", "0"))}
            env = os.environ.copy()
            self.assertEqual(run_children(args, env, root), {"D1": 0, "D2": 7, "D3": 0})
            old = (root / "D1/PROCESS.json").read_bytes()
            args["D2"][-1] = "0"
            self.assertEqual(run_children({"D2": args["D2"]}, env, root), {"D2": 0})
            self.assertEqual((root / "D1/PROCESS.json").read_bytes(), old)
            self.assertTrue((root / "D3/PROCESS.json").exists())

    def test_shared_fixture_and_three_reports(self):
        # Two boxes and two cars per frame. Alternate physically changed and retained pillars.
        def fixture(weather, index):
            changed = (weather != "clean") and index % 2 == 1
            n = 3 if changed else 5
            coords = np.asarray([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [1, 0, 0, 1]])
            row = dict(car=np.array(["e", "p"]), coords=coords, cell=coords[:, 3], grid=np.array([2, 2, 1]),
                count=np.asarray([n, 3, 3, 3]), observation_state=np.full(4, 2),
                quality=np.tile([.75, .1, .675, 2, 3, 20], (4, 1)),
                pillar_source=np.asarray([[n, 0, 0], [3, 0, 0], [3, 0, 0], [3, 0, 0]]),
                raw_cells=np.asarray([[0, 0, n, 0], [0, 1, 3, 0], [1, 0, 4, 0], [1, 1, 3, 0]]),
                bounds=np.array([0, 0, 0, 2, 2, 1]), steps=np.array([1, 1, 1]),
                origins=np.array([[0, 0, 0], [2, 1, 0]]), gt_ids=np.array(["a", "b"]),
                matches=np.tile([[-1, 0] if index % 2 else [0, -1]], (3, 1)),
                match_iou=np.array([0., .9]) if index % 2 else np.array([.9, 0.]),
                best_iou=np.array([.5, .9]) if index % 2 else np.array([.9, .5]),
                confidence=np.array([.8, .4]), prediction=np.zeros((2, 8, 3)),
                roi=np.tile([[[n, n, n, n, 0], [4, 4, 3, 3, 0]]], (4, 1, 1)),
                roi_centers=np.ones((4, 7)),
                roi_pillars=np.asarray([[0, 0], [0, 2], [1, 1], [1, 3], [2, 0], [3, 1]]),
                geometry_valid=np.ones((4, 4), dtype=bool))
            for layer in LAYERS:
                row[layer] = np.full((4, 64), .8 if changed else 1.)
            for name in GEOMETRIES:
                row[name] = np.full((4, 128), 1.) if name == "g4" else np.full((4, 8), .25)
            return row

        with tempfile.TemporaryDirectory() as temp, patch.dict(CFG, frames=4, fixed_targets=8, bootstrap_repeats=40):
            root = Path(temp)
            cache = root / "cache"
            cache.mkdir()
            contract = {"test": "synthetic", "sources": {"hgr": current_sources()}}
            write_json(cache / "contract.json", contract)
            write_json(cache / "train_bins.json", {"proportions": [[.25]*4]*2})
            entries = []
            for weather in WEATHERS:
                (cache / weather).mkdir()
            for i in range(4):
                key = [f"scene{i//2}", f"{i:03}"]
                frame = dict(index=i, key=key, files={})
                for weather in WEATHERS:
                    path = cache / weather / f"{i:06d}.npz"
                    np.savez(path, **fixture(weather, i), key=np.asarray(key), weather=np.asarray(weather),
                             contract_id=np.asarray(identity(contract)))
                    frame["files"][weather] = digest(path)
                entries.append(frame)
            manifest = dict(contract_id=identity(contract), frames=4, fixed_targets=8, entries=entries,
                source_labels={w: {"verified": True} for w in WEATHERS},
                inference={w: {"fixed_ap": {"0.7": .3}} for w in WEATHERS})
            write_json(cache / "manifest.json", manifest)
            cache_id = identity(manifest)
            sealed(cache / "COMPLETE.json", ("manifest.json", "contract.json"), cache_id)
            for name, function in (("D1", d1), ("D2", d2), ("D3", d3)):
                dest = root / name
                dest.mkdir()
                sealed(dest / "COMPLETE.json", function(cache, manifest, dest), cache_id)
            summary(root)
            self.assertIn("固定", (root / "AI_CONTEXT_APPEND.md").read_text(encoding="utf-8"))
            # Neither changed shards nor differently sourced completed analyses are silently accepted.
            (cache / "fog/000000.npz").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Bad cache shard"):
                d1(cache, manifest, root / "D1")
            sealed(root / "D2/COMPLETE.json", ("D2.json",), "wrong")
            with self.assertRaisesRegex(ValueError, "Completion identity"):
                summary(root)


if __name__ == "__main__":
    unittest.main()
