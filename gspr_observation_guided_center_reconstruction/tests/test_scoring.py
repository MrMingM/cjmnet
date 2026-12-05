"""Run the complete table builder on in-memory generated records; never publish them."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from gspr_observation_guided_center_reconstruction import analyze
from gspr_observation_guided_center_reconstruction.common import WEATHER


class ScoringTests(unittest.TestCase):
    def test_none_denominator_and_paired_target_counts(self):
        def fake_ap(matches, _q):
            n = sum(v["gt"] for v in matches)
            hits = sum(sum(v["tp"]) for v in matches)
            fp = sum(sum(v["fp"]) for v in matches)
            return dict(ap=hits / n if n else None, GT=n, TP=hits, FP=fp, FN=n - hits)

        def scope(root, v, phase):
            for i in range(180):
                key = ["s" + str(i % 6), str(i)]
                hit = v != "M0" and i % 2 == 0
                none = not hit
                match = dict(
                    tp=[1] if hit else [],
                    fp=[0] if hit else [],
                    score=[0.7] if hit else [],
                    pairs=[dict(prediction_index=0, object_id="one")] if hit else [],
                    gt=1,
                )
                prediction = dict(
                    matches={q: deepcopy(match) for q in ("0.3", "0.5", "0.7")},
                    boxes=[[[0] * 3] * 8] if hit else [],
                    scores=[0.7] if hit else [],
                    none=none,
                    forward_seconds=0.001,
                )
                data = dict(
                    truth=[
                        dict(
                            id="one",
                            point_group="1–2",
                            center_xy=[0, 0],
                            peer_new=False,
                            peer_only=True,
                            ego_reliable=False,
                            locally_missing=True,
                        )
                    ],
                    slot_sha="same",
                    fixed_ids=["one"],
                    roster=["a", "b"],
                    original_protocol=prediction,
                    arms={"base": dict(prediction=prediction, mechanism={"counts": {}}, peak_bytes=123)},
                )
                yield dict(
                    key=dict(frame=key, assets={}),
                    payload=dict(frame=key, weather={w: data for w in WEATHER}),
                )

        with patch.object(analyze, "load_scope", scope), patch(
            "gspr_context_propagation_a7.evaluate.ap_stats", fake_ap
        ):
            rows, _, strata, contrasts, curves, _, _ = analyze.evaluation(None, "pilot3")
        score = lambda v, p: next(
            r for r in rows if (r["variant"], r["protocol"], r["iou"], r["weather"]) == (v, p, "0.7", "fog")
        )
        self.assertEqual(score("M0", "O")["GT"], 0)
        self.assertEqual(score("M1", "O")["GT"], 90)
        self.assertEqual(score("M0", "O*")["GT"], 180)
        self.assertEqual(score("M1", "F")["GT"], 180)
        self.assertEqual(contrasts["fog"]["M1-M0"]["net_recovery"], 90)
        self.assertEqual(curves["fog"]["M1"]["equal_fp_budget_recall"], 0.5)
        self.assertTrue(
            any(r["variant"] == "M1" and r["stratum"] == "peer_only" and r["recovered"] == 90 for r in strata)
        )
        self.assertEqual(set(contrasts["snow"]), set(analyze.FACTORS))
