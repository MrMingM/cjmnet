"""Synthetic CPU tests of exact edge rules and overnight stage gating."""
import ast
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from v2xr_formal20_geometry_cooperation.metrics import summary

from .candidates import aabb_candidates, first_loss, greedy_witness, native_shortlist
from .contract import REPO, safe
from .launcher import overnight
from .replay import baseline_fp_budget, frame_rank, frozen_labels
from .report import decide


def pinned_function(relative, name, env):
    path = REPO / "v2xr_official_repro" / "upstream" / relative
    tree = ast.parse(path.read_bytes(), filename=str(path))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
    return env[name]


def fixture_match(ids, scores):
    # Detection 0 can match both targets, detection 1 can only match target 0.
    values = {(0, 2): .9, (0, 3): .8, (1, 2): .75, (1, 3): 0.}
    common = SimpleNamespace(torch_tensor_to_numpy=np.asarray, convert_format=lambda value: value,
                             compute_iou=lambda d, g: np.array([values[int(d), int(x)] for x in g], dtype=np.float32))
    match = pinned_function("opencood/utils/eval_utils_opv2v.py", "caluclate_tp_fp",
                            {"np": np, "common_utils": common})
    stat = {.7: dict(tp=[], fp=[], gt=0, score=[])}
    match(ids, scores, np.array([2, 3]), stat, .7)
    return stat[.7]["tp"]


class Core(unittest.TestCase):
    def test_fixed_geometry_reordering_changes_greedy_tp(self):
        ids, scores = np.array([0, 1]), np.array([.9, .8], dtype=np.float32)
        self.assertEqual(fixture_match(ids, scores), [1, 0])
        self.assertEqual(fixture_match(ids, scores[::-1]), [1, 1])

    def test_frame_scores_multiset_preserved_with_ties_and_varying_counts(self):
        for raw in ([], [.6], [.8, .8, .21], [.21, .9, .9, .3, .65]):
            ids = np.arange(len(raw))
            order, scores = frame_rank(ids, np.array(raw), ids.astype(float))
            self.assertEqual(sorted(scores.tolist()), sorted(raw))
            self.assertEqual(set(order.tolist()), set(ids.tolist()))

    def test_equal_score_cutoff_is_excluded(self):
        values = np.array([.19, .20, np.nextafter(np.float32(.2), np.float32(1))], dtype=np.float32)
        self.assertEqual((values > .20).tolist(), [False, False, True])

    def test_native_ties_and_top_1001(self):
        scores = np.repeat(np.float32(.9), 1001)
        predicted = native_shortlist(scores)
        self.assertEqual(len(predicted), 1000)
        self.assertEqual(len(set(range(1001))-set(predicted)), 1)
        self.assertTrue(np.array_equal(predicted, scores.argsort()[::-1][:1000]))

    def test_same_iou_survives_and_outside_winner_still_suppresses(self):
        decisions = [(0, np.array([1, 2]), np.array([.151, .15], dtype=np.float32)),
                     (2, np.array([], dtype=int), np.array([], dtype=np.float32))]
        keep, witnesses = greedy_witness(np.array([0, 1, 2]), decisions, .15)
        self.assertEqual(keep.tolist(), [0, 2])
        self.assertEqual(witnesses[1][0], 0)
        self.assertNotIn(2, witnesses)
        passed_roi = np.array([False, True, True])
        self.assertEqual(keep[passed_roi[keep]].tolist(), [2])

    def test_disjoint_or_tangent_aabb_has_no_edge(self):
        gt = np.array([[0., 0.], [1., 1.]])
        hits = aabb_candidates(np.array([[1.,0.], [2.,0.], [.9,0.]]),
                               np.array([[2.,1.], [3.,1.], [2.,1.]]), gt)
        self.assertEqual(hits.tolist(), [2])

    def test_unknown_geometry_and_matching_competition(self):
        self.assertEqual(first_loss([{"eligible": 0}]*6, False), "UNKNOWN_BELOW_RAW_GATE")
        self.assertEqual(first_loss([{"eligible": 1}]*6, True), "MATCHING_COMPETITION")
        self.assertEqual(first_loss([{"eligible": 1}]*5 + [{"eligible": 0}], True), "POST_NMS_RANGE")

    def test_none_and_empty_denominators_and_frozen_label_count(self):
        none, empty = [{"none": flag, "fixed": {"0.7": {"gt": 1, "rows": []}},
                        "official": {"0.7": {"gt": 1, "rows": []}}} for flag in (True, False)]
        self.assertEqual(summary([none, empty], .7, "F")["gt"], 2)
        self.assertEqual(summary([none, empty], .7, "O")["gt"], 1)
        arm = {"none": False, "fixed": {"0.7": {"gt": 1, "rows": [
            {"score": .9, "tp": 0, "anchor_id": 1}, {"score": .8, "tp": 1, "anchor_id": 2}]}}}
        fitted = frozen_labels(arm)["fixed"]["0.7"]["rows"]
        self.assertEqual([r["score"] for r in fitted], [.9, .8])
        self.assertEqual([r["tp"] for r in fitted], [1, 0])

    def test_fp_budget_uses_original_fp_count(self):
        budgets = baseline_fp_budget({0: {i: (.4, i/100) for i in range(20)}})
        self.assertEqual({p: len(b) for p,b in budgets.items()}, {5:1, 10:2, 20:4, 100:20})
        self.assertEqual(budgets[5], {(0, 0)})

    def test_verdict_reads_saved_replay_arm_then_scene(self):
        arms = ("R0", "R3_fixedK", "R3_nativeK", "R2_delete_FP_5", "R2_delete_FP_10", "R2_delete_FP_20")
        def f70(ap):
            return {"F": {"0.7": {"ap": ap}}}
        def score(ap, fp):
            return {"policies": f70(ap), "fp_at_recall": {"0.4": {"fp_per_frame": fp}, "0.5": None}}
        columns = {}
        for seed in ("a", "b"):
            for weather in ("fog", "snow"):
                scores = {arm: score(.50, 1.) for arm in arms}
                scenes = {arm: {f"s{i}": f70(.50) for i in range(6)} for arm in arms}
                scores["R3_fixedK"] = score(.52, .9)
                scenes["R3_fixedK"]["s0"] = f70(.53)
                scenes["R3_fixedK"]["s2"] = f70(.51)
                columns[f"{seed}/{weather}"] = {"scores": scores, "scenes": scenes, "r4": {}}
        verdicts, checked, _ = decide(columns)
        self.assertEqual(verdicts, ["RANK_PRE_NMS"])
        self.assertAlmostEqual(checked["R3_fixedK"]["seeds"]["b"]["scene_adverse_pp"]["s0"], 3.)
        self.assertAlmostEqual(checked["R3_fixedK"]["seeds"]["b"]["scene_adverse_pp"]["s2"], 1.)
        del columns["b/snow"]["scenes"]["R3_fixedK"]["s0"]
        with self.assertRaisesRegex(ValueError, "Paired scene roster differs"):
            decide(columns)

    def test_overnight_does_not_start_full_if_pilot_fails(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with (patch(f"{__package__}.contract.inputs", return_value=({"status":"VERIFIED"}, {})),
                  patch(f"{__package__}.launcher.gpu_capture") as gpu,
                  patch(f"{__package__}.launcher.cpu_replay", side_effect=ValueError("R0 mismatch"))):
                with self.assertRaisesRegex(ValueError, "R0 mismatch"):
                    overnight(root, root/"phase2", "source", 7)
            self.assertEqual(gpu.call_count, 1)
            self.assertFalse(gpu.call_args.kwargs["full"])
            self.assertTrue(safe(root, "OVERNIGHT_STATUS.json").is_file())
