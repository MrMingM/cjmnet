"""Exercise paired scoring and independent phase failure handling with synthetic receipts."""
from pathlib import Path
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gspr_center_reconstruction_attribution import analyze, scheduler


def prediction(records):
    return dict(
        matches={
            q: dict(
                gt=1,
                tp=[int(hit) for _, hit in records],
                fp=[int(not hit) for _, hit in records],
                score=[score for score, _ in records],
                pairs=[dict(object_id="t", prediction_index=i) for i, (_, hit) in enumerate(records) if hit],
            )
            for q in ("0.3", "0.5", "0.7")
        }
    )


class Reporting(unittest.TestCase):
    def test_content_pools_actual_valid_grid_denominators(self):
        row = analyze.summarize_content(
            {
                "gate/ratios": [
                    dict(n=0, sum=0, mean=None, median=None),
                    dict(n=1, sum=4, mean=4, median=4),
                    dict(n=3, sum=0, mean=0, median=0),
                ]
            }
        )["gate/ratios"]
        self.assertEqual((row["n"], row["frames"], row["mean"]), (4, 2, 1))
        self.assertEqual(row["frame_mean_quantiles"]["p50"], 2.0)

    def test_teacher_common_grid_uses_matching_cell_and_target(self):
        r2 = dict(
            old_region=[7, 8],
            added_region=[9],
            region=[7, 8, 9],
            before_by_cell=[1.0, 10.0, 3.0],
            after_by_cell=[1.0, 8.0, 3.0],
        )
        r6 = dict(
            old_region=[8],
            added_region=[9, 10],
            region=[8, 9, 10],
            before_by_cell=[2.0, 3.0, 100.0],
            after_by_cell=[1.0, 2.0, 100.0],
        )
        stats = analyze.new_measures()
        analyze.common_teacher([r2], [r6], stats["common_teacher"])
        result = analyze.finish_measures(stats)["common_teacher"]
        self.assertEqual(result["old"]["grids"], 1)
        self.assertEqual(result["old"]["R2_after_mean"], 8.0)
        self.assertEqual(result["added"]["R6_after_mean"], 2.0)

    def test_paired_scoring_aligns_truth_handles_absent_switches_and_budget(self):
        setup = {"config": {"pilot_frames": 2, "pilot_targets": 2, "equivalence_ap_pp": 1e-5}}
        truth = dict(
            id="t",
            point_group="1–2",
            ego_anchor_count=1,
            locally_missing=True,
            peer_only=False,
            peer_new=False,
            ego_reliable=False,
        )

        def cohort(variant):
            hit = variant != "M0"
            arms = {"base": dict(prediction=prediction([(0.7, hit)]), changed=0)}
            if variant in ("D-R2", "R6"):
                arms["D1"] = dict(prediction=prediction([(0.5, False)]), changed=1)
            return [
                dict(
                    key=dict(frame=[s, "p"], assets={"x": "sha"}),
                    payload=dict(
                        weather={
                            w: dict(
                                fixed_ids=["t"],
                                roster=["ego"],
                                slot_sha="x",
                                truth=[truth],
                                arms=arms,
                                empty=False,
                            )
                            for w in analyze.WEATHER
                        }
                    ),
                )
                for s in ("a", "b")
            ]

        def toy_ap(rows, *args):
            n = sum(x["gt"] for x in rows)
            tp = sum(sum(x["tp"]) for x in rows)
            fp = sum(sum(x["fp"]) for x in rows)
            return dict(ap=tp / n, GT=n, TP=tp, FP=fp, FN=n - tp)

        names = ("M0", "R2", *analyze.GROUPS, "D-R2")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paired/pilot6.jsonl"
            with patch.object(
                analyze, "scope_sources", return_value=iter((n, cohort(n)) for n in names)
            ), patch("gspr_context_propagation_a7.evaluate.ap_stats", side_effect=toy_ap), patch.object(
                analyze, "paired_false_positives", return_value=dict(new=0, removed=0, new_indices=[])
            ):
                score, _, strata, comparison, _, _, _ = analyze.inspect_scope(Path(tmp), setup, "pilot6", path)
            self.assertTrue(path.is_file())
            self.assertTrue(any(r["variant"] == "R2_off" for r in score))
        self.assertEqual(comparison["fog"]["R2-R2_off"]["pooled_pp"], 100.0)
        self.assertEqual(comparison["fog"]["R2-R2_off"]["local_missing"]["recovered"], 2)
        self.assertEqual(comparison["fog"]["R2-R2_off"]["equal_fp_budget_recall"], 1.0)
        self.assertNotIn("DR2_D2-D0", comparison["fog"])
        self.assertTrue(any(r["stratum"] == "anchors_1" for r in strata))


class Scheduling(unittest.TestCase):
    def test_mapping_and_independent_failure(self):
        with patch.dict(
            scheduler.os.environ, {"MODE": "all", "RESUME": "1", "TASK": "all", "GPU_LIST": "4,5,6,7"}
        ):
            mode, resume, assignment = scheduler.plan()
        self.assertTrue(resume)
        self.assertEqual(assignment, {"D-R2": 4, "R4": 5, "R5": 6, "R6": 7})
        starts = Barrier(4, timeout=5)
        history, blocked = [], []

        def launch(phase, name, card):
            history.append((phase, name, card))
            if phase == "smoke":
                starts.wait()
                return name != "R5"
            return True

        def record(variants, phase, requested, _):
            blocked.append((variants, phase, requested))

        self.assertFalse(
            scheduler.independent(SimpleNamespace(launch=launch, blocked=record), mode, assignment)
        )
        self.assertIn(("eval", "R4", 5), history)
        self.assertIn(("eval", "R6", 7), history)
        self.assertNotIn(("run", "R5", 6), history)
        self.assertIn((("R5",), "smoke", ("run", "eval")), blocked)
        self.assertNotIn(("eval", "D-R2", 4), history)

    def test_user_card_remapping_requires_distinct_cards(self):
        with patch.dict(scheduler.os.environ, {"MODE": "all", "RESUME": "0", "TASK": "R4", "GPU_LIST": "7"}):
            self.assertEqual(scheduler.plan()[-1], {"R4": 7})
        with patch.dict(
            scheduler.os.environ, {"MODE": "all", "RESUME": "0", "TASK": "all", "GPU_LIST": "4,5,6,6"}
        ):
            with self.assertRaisesRegex(ValueError, "GPU_LIST"):
                scheduler.plan()

    def test_original_worker_traceback_is_preserved_in_total_and_worker_logs(self):
        from io import StringIO
        import json

        record = dict(
            reason="ValueError: controlled failure", traceback="Traceback\nValueError: controlled failure\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = SimpleNamespace(
                pid=11,
                stdout=StringIO(scheduler.ERROR + json.dumps(record) + "\n"),
                wait=lambda: 1,
                poll=lambda: 1,
            )
            with patch.object(scheduler.subprocess, "Popen", return_value=proc), patch.object(
                scheduler, "log"
            ) as log:
                controller = scheduler.Controller(root, True)
                self.assertFalse(controller.launch("run", "R6", 7))
                controller.final()
            self.assertEqual(controller.states["run-R6"]["traceback"], record["traceback"])
            self.assertIn(record["traceback"], (root / "logs/run-R6.log").read_text(encoding="utf8"))
            notices = [x.args[0] for x in log.call_args_list]
            self.assertTrue(any("Traceback" in m and m.startswith("ERROR run-R6") for m in notices))
            self.assertTrue(any("Traceback" in m and m.startswith("FAILURE run-R6") for m in notices))
