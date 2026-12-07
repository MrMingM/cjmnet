"""Center votes and fitted transformations with generated CPU data only."""
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np

from gspr_elga_mecc_diagnostics import scheduler
from gspr_elga_mecc_diagnostics.h3_center_statistics import Bank, Source, at, features, banks, perturb
from gspr_elga_mecc_diagnostics.h3_discrimination import fit_fold, loso, metrics
from gspr_elga_mecc_diagnostics.h2_merge import paired_measure

CFG = dict(height=3, width=5, origin_xy=[-2.0, -1.2], step_xy=[0.8, 0.8])
EXP = dict(
    h3_radii=[0, 1, 2],
    h3_mass_minima=[1e-6, 0.0001, 0.01],
    h3_mass_main=0.0001,
    h3_l2=1.0,
    h3_fp_rate=0.1,
    h3_required_recall=0.8,
)


def src(cav, cell, displacement, weights=None):
    q = np.asarray(weights if weights is not None else [1.0] * len(cell))
    return Source(
        cav,
        np.asarray(cell, dtype=int),
        q,
        np.ones(len(q)),
        np.ones(len(q), dtype=int),
        np.asarray(displacement, float).reshape(-1, 2),
        np.empty((0, 4)),
        np.zeros(2),
    )


class Moments(unittest.TestCase):
    def test_single_anchor_variance_and_metric_center(self):
        car = src("ego", [7], [[0.4, 0]])
        bank = Bank(car, car.displacement, CFG, np.ones(1))
        one = bank.query(7, 1)
        self.assertEqual(one["anchors"], 1)
        self.assertAlmostEqual(one["mass"], 1.0)
        self.assertEqual(one["dispersion"], 0.0)
        np.testing.assert_allclose(one["center"], [0.4, 0.0], atol=1e-12)
        value = features([one], 1e-4)
        self.assertIsNone(value["between_vehicle_center_dispersion"])
        self.assertEqual(value["active_vehicle_count"], 1)

    def test_same_source_vs_distinct_src_and_validity_floor(self):
        car = src("ego", [6, 8], [[0, 0], [0, 0]])
        other = src("127", [7], [[0.40, 0.0]])
        m1 = Bank(car, car.displacement, CFG, np.ones(2)).query(7, 1)
        m2 = Bank(other, other.displacement, CFG, np.ones(1)).query(7, 1)
        self.assertEqual(m1["anchors"], 2)
        self.assertGreater(m1["dispersion"], 0.0)
        self.assertEqual(features([m1], 1e-4)["active_vehicle_count"], 1)
        m = features([m1, m2], 1e-4)
        self.assertEqual(m["active_vehicle_count"], 2)
        self.assertGreater(m["between_vehicle_center_dispersion"], 0.0)
        tiny = src("tiny", [7], [[0, 0]], [1e-8])
        zero = src("zero", [], [])
        rows = [Bank(a, a.displacement, CFG, np.ones(len(a.cells))).query(7, 1) for a in (tiny, zero)]
        self.assertFalse(features(rows, 1e-6)["cross_source_valid"])
        self.assertIsNone(rows[-1]["dispersion"])

    def test_boundary_and_dedup_and_controls_preserve_weights(self):
        ego = src("e", [0, 7], [[-0.39, 0], [0.3, -0.2]])
        peer = src("p", [7], [[0.4, 0.1]], [0.8])
        actual = banks([ego, peer], CFG, ("s", "f"), "real", 12)
        control = banks([ego, peer], CFG, ("s", "f"), "Z1", 12)
        dedup = banks([ego, peer], CFG, ("s", "f"), "real", 12, dedup=True)
        self.assertLess(actual[0].audit["landed"], actual[0].audit["weight"])
        self.assertGreater(actual[0].audit["lost"], 0)
        self.assertEqual(actual[1].audit["weight"], control[1].audit["weight"])
        self.assertAlmostEqual(actual[1].audit["displacement_norm"], control[1].audit["displacement_norm"])
        self.assertFalse(np.array_equal(peer.displacement, perturb(peer, ("s", "f", False), "Z1", 12)))
        self.assertEqual(dedup[1].audit["weight"], actual[1].audit["weight"] / 2)
        answer = at({"real": actual}, [0.0, 0.0], CFG, EXP)
        self.assertEqual(set(answer), {"real/0", "real/1", "real/2"})
        self.assertIsNone(
            at({"real": actual}, [10.0, 0.0], CFG, EXP)["real/1"]["features"]["0.0001"]["ego_center"]
        )

    def test_no_truth_parameter_needed_for_center_statistics(self):
        a = src("a", [7], [[0, 0]])
        x = at({"real": banks([a], CFG, ("a", "b"), "real", 3)}, [0.0, 0.0], CFG, EXP)
        self.assertEqual(x["real/1"]["sources"][0]["anchors"], 1)


class Scores(unittest.TestCase):
    def test_tied_ranking_and_empty_labels(self):
        self.assertAlmostEqual(metrics([0, 1], [0.5, 0.5])["auroc"], 0.5)
        self.assertEqual(metrics([0, 1], [0.2, 0.9])["auprc"], 1.0)
        self.assertIsNone(metrics([1], [0.5])["auroc"])

    def test_train_only_fill_and_scale(self):
        p, info = fit_fold(
            np.array([[0.0, np.nan], [1.0, 2.0], [2.0, 4.0], [3.0, 8.0]]), [0, 0, 1, 1], [[900.0, 10000.0]], 1.0
        )
        self.assertEqual(info["medians"], [1.5, 4.0])
        self.assertNotIn(900.0, info["location"])
        self.assertGreater(p[0], 0.99)
        self.assertIsNone(fit_fold([[1.0]], [0], [[2.0]], 1.0)[0])

    def test_scene_holdout_all_weather_samples_together(self):
        s = [
            dict(scene=scene, weather=w, labels={"0.7": y})
            for scene in ("a", "b", "c")
            for w in ("fog", "snow")
            for y in ("tp", "background")
        ]
        x = [[float(z["labels"]["0.7"] == "tp"), np.nan] for z in s]
        p, m, each, audit = loso(s, x, "0.7", EXP)
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(m["auroc"], 1.0)
        self.assertEqual(each["a"]["total"], 4)
        for fold in audit:
            self.assertNotIn(fold["held_out_scene"], fold["train_scenes"])

    def test_paired_misses_follow_target_identity(self):
        truth = [
            dict(
                id="100",
                point_bin="1–2",
                distance_m=38,
                local=True,
                peer_only=False,
                all_zero=False,
                m0_miss=True,
                m1_miss=True,
            )
        ]
        good = {"matches": {"0.7": {"pairs": [{"object_id": "100"}]}}}
        poor = {"matches": {"0.7": {"pairs": []}}}
        self.assertEqual(paired_measure(truth, good, poor)["local"]["recovered"], 1)


class Schedule(unittest.TestCase):
    def test_mapping_and_failed_stage_blocks_only_own_job(self):
        with patch.dict(
            scheduler.os.environ, {"MODE": "all", "TASK": "all", "RESUME": "1", "GPU_LIST": "4,5,6,7"}
        ):
            mode, resume, cards = scheduler.plan()
        self.assertTrue(resume)
        self.assertEqual(cards, {"H1": 4, "H2-A": 5, "H2-B": 6, "H3": 7})
        log = []
        with TemporaryDirectory() as tmp:

            class Controller:
                root = Path(tmp)

                def launch(self, mode, task, card=None):
                    log.append((mode, task, card))
                    return not (mode == "smoke" and task == "H2-A")

                def blocked(self, *args):
                    log.append(("blocked", args[0][0]))

            c = Controller()
            self.assertFalse(scheduler.group(c, "H2-A", 5, mode))
            self.assertTrue(scheduler.group(c, "H3", 7, mode))
        self.assertNotIn(("run", "H2-A", 5), log)
        self.assertIn(("analysis", "H3", None), log)
