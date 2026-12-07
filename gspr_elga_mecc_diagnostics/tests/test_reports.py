"""Exercise report writers, fold outputs and the archived frame binding."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import csv
import gzip
import unittest

from gspr_center_reconstruction_r0r3.receipts import frame_scope
from gspr_elga_mecc_diagnostics.common import read
from gspr_elga_mecc_diagnostics.h1_coverage import coverage_rows
from gspr_elga_mecc_diagnostics.h3_discrimination import LEVELS, run


def candidate(dx, kind="same"):
    return dict(
        cav="42",
        cell=5 + dx,
        dx=dx,
        dy=0,
        r=abs(dx),
        distance_m=0.8 * abs(dx),
        q=0.75,
        evidence=[0.5, 0.1, 0.4],
        class_name=kind,
        physical_same=kind == "same",
        points=5,
        target_points=4,
        mixed=False,
    )


class Reports(unittest.TestCase):
    def test_h1_novel_and_conditional_denominators_and_uncertain_trace(self):
        target = dict(
            id="ref",
            point_bin="1–2",
            distance_bin="0–30m",
            m0_miss=True,
            m1_miss=True,
            local=True,
            peer_only=False,
            all_zero=False,
            other_near=True,
        )
        q = [
            dict(target="ref", cell=i, category="unclear" if i == 3 else "empty", usable=i != 3, candidates=cs)
            for i, cs in ((1, [candidate(0)]), (2, [candidate(1), candidate(0, "other")]), (3, [candidate(1)]))
        ]
        rows = [
            dict(
                payload=dict(
                    frame=["s", "f"],
                    weather={
                        "fog": dict(
                            targets=[target], queries=q, query_counts={"query_unclear": 1, "query_empty": 2}
                        )
                    },
                )
            )
        ]
        with TemporaryDirectory() as d:
            root = Path(d)
            info = coverage_rows(
                root, rows, dict(quality_thresholds=[None, 0.5], radii=[0, 1], main_quality=0.5)
            )
            main = next(x for x in info["missed_m0"] if x["mode"] == "A" and x["radius_cells"] == 1)
            self.assertEqual((main["den"], main["newly"], main["base_uncovered"]), (2, 1, 1))
            self.assertEqual(main["conditional_new"], 1.0)
            self.assertEqual(len(gzip.open(root / "H1_QUERY_RECORDS.jsonl.gz").read().splitlines()), 3)

    def test_h3_reports_use_unseen_predictions_and_null_geometry(self):
        experiment = dict(
            h3_mass_main=0.0001,
            h3_radii=[0, 1, 2],
            h3_mass_minima=[1e-6, 0.0001, 0.01],
            h3_match_distance_m=10.0,
            h3_match_point_ratio=2.0,
            h3_fp_rate=0.1,
            h3_required_recall=0.8,
            h3_l2=1.0,
        )

        def condition():
            examples = []
            for i, y in enumerate(("tp", "background")):
                base = {k: float(i + 1) for k in LEVELS["H3-0"]}
                value = {k: 0.1 for g, cols in LEVELS.items() if g != "H3-0" for k in cols}
                for k in ("center_consensus_error", "ego_peer_center_distance"):
                    value[k] = None
                features = {str(q): value for q in experiment["h3_mass_minima"]}
                x = dict(features=features)
                examples.append(
                    base
                    | dict(
                        candidate=i,
                        labels={k: y for k in ("0.3", "0.5", "0.7")},
                        statistics={k: x for k in ("real/0", "real/1", "real/2", "Z0/1", "Z1/1", "dedup/1")},
                    )
                )
            return dict(
                parity=dict(scores=0.0, boxes=0.0),
                center=dict(candidates=examples, matched_geometry=[], negative={}, geometry={}, missed=[]),
            )

        frames = [
            dict(payload=dict(frame=[s, "f"], weather={w: condition() for w in ("clean", "fog", "snow")}))
            for s in ("a", "b", "c")
        ]
        with TemporaryDirectory() as d:
            folder = Path(d)
            run(folder, frames, experiment)
            with (folder / "H3_LOSO_PREDICTIONS.csv").open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows)
            self.assertEqual({r["scene"] for r in rows}, {"a", "b", "c"})
            summary = read(folder / "H3_LOSO_AUDIT.json")
            for fold in summary["folds"]["combined/0.7/H3-3"]:
                self.assertNotIn(fold["held_out_scene"], fold["train_scenes"])
            self.assertTrue((folder / "H3_GEOMETRY_SUPPORT_SUMMARY.json").is_file())

    def test_frame_resume_rejects_modified_contract_or_input(self):
        frame = ("scene", "001")
        req = dict(task="H2-A", frames=[list(frame)], arms=["H2-0"])

        def compute(k, _):
            return dict(frame=list(k))

        with TemporaryDirectory() as d:
            path = Path(d) / "scope"
            with patch("builtins.print"):
                frame_scope(
                    path, req, [frame], lambda _: {"a": "sha"}, compute, lambda _: [], lambda: None, False
                )
                frame_scope(
                    path, req, [frame], lambda _: {"a": "sha"}, compute, lambda _: [], lambda: None, True
                )
                with self.assertRaises(ValueError):
                    frame_scope(
                        path, req, [frame], lambda _: {"a": "other"}, compute, lambda _: [], lambda: None, True
                    )
                with self.assertRaises(ValueError):
                    frame_scope(
                        path,
                        req | dict(arms=["H2-1"]),
                        [frame],
                        lambda _: {"a": "sha"},
                        compute,
                        lambda _: [],
                        lambda: None,
                        True,
                    )
