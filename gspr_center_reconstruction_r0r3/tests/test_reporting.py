"""Small matched receipts cover protocol isolation and historical contrasts."""
from pathlib import Path
import unittest
from unittest.mock import patch

from gspr_center_reconstruction_r0r3.analyze import inspect_scope
from gspr_center_reconstruction_r0r3.common import WEATHER


def reference_score(matches, threshold):
    gt = sum(row["gt"] for row in matches)
    tp = sum(sum(row["tp"]) for row in matches)
    fp = sum(sum(row["fp"]) for row in matches)
    return dict(ap=tp / gt if gt else None, GT=gt, TP=tp, FP=fp, FN=gt - tp)


def prediction(hit):
    m = dict(
        tp=[int(hit)],
        fp=[int(not hit)],
        score=[0.5],
        gt=1,
        pairs=[dict(object_id="car", prediction_index=0)] if hit else [],
    )
    return dict(
        matches={str(th): m for th in (0.3, 0.5, 0.7)}, boxes=[], scores=[], none=False, forward_seconds=0.1
    )


def pack(group):
    for i in range(6):
        key = dict(frame=[f"scene{i}", "t"], assets={"lidar": "same"})
        source = prediction(group == "R2")
        frame = dict(
            arms={"base": dict(prediction=source, mechanism=dict(counts={}), peak_bytes=3)},
            original_protocol=dict(matches=source["matches"], none=False),
            fixed_ids=["car"],
            roster=["0", "1"],
            slot_sha="matched",
            truth=[
                dict(
                    id="car",
                    point_group="1–2",
                    ego_anchor_count=1,
                    locally_missing=True,
                    peer_only=False,
                    peer_new=False,
                    ego_reliable=False,
                )
            ],
        )
        yield dict(key=key, payload=dict(weather={w: frame for w in WEATHER}))


class SummaryTests(unittest.TestCase):
    def test_separate_protocols_and_recovered_target_counts(self):
        rows = [(name, pack(name)) for name in ("M0", "M2", "R0", "R1", "R2", "R3")]
        setup = {"config": dict(pilot_frames=6)}
        with patch("gspr_center_reconstruction_r0r3.analyze.choose_scopes", return_value=rows), patch(
            "gspr_context_propagation_a7.evaluate.ap_stats", side_effect=reference_score
        ):
            a, _, strata, contrasts, _, _, _ = inspect_scope(Path("."), setup, "pilot3")
        self.assertEqual({r["protocol"] for r in a if r["variant"] == "R2"}, {"F", "O", "O*"})
        self.assertEqual({r["protocol"] for r in a if r["variant"] == "M0"}, {"F"})
        self.assertEqual(contrasts["snow"]["R2-R1"]["net_recovery"], 6)
        self.assertEqual(contrasts["snow"]["R2-R1"]["pooled_pp"], 100)
        row = next(
            r
            for r in strata
            if r["contrast"] == "R2-R0" and r["weather"] == "snow" and r["stratum"] == "anchors_1"
        )
        self.assertEqual(row["recovered"], 6)
