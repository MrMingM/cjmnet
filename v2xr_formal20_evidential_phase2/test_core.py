"""Pure CPU checks for launch, evidence and scientific decision invariants."""
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .contract import (A1_A, MAIN, accept_inputs, digest, safe, validate_output, write)
from .evidence import MissingEval, validate_eval
from .launcher import authorize_epoch, plan, train
from .report import factorial, main_decision, stage2_decision


def score(percent):
    return {w: {p: {"0.7": {"ap": percent/100}} for p in ("F", "F_global", "O", "O*")}
            for w in ("clean", "fog", "snow")}


class Core(unittest.TestCase):
    def test_default_gpu_domains_and_a1_exclusion(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            domain = plan(root, "all", None, None, False)
            self.assertEqual(len(domain), 3)
            mapping = {t: g for m in domain.values() for t, g in m.items()}
            self.assertEqual(tuple(sorted(mapping.values())), (4, 5, 6, 7))
            self.assertEqual(set(mapping), set(MAIN))
            self.assertNotIn(A1_A, mapping)
            self.assertEqual(len(plan(root, "attfuse", "G0_norecenter_b", None, False)), 1)
            with self.assertRaises(ValueError):
                plan(root, "l4dr", "L4DR_a", None, False)

    def test_dry_run_neither_creates_output_nor_checks_gpu(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve() / "no-output"
            mapping = plan(root, "all", None, None, False)
            with patch(f"{__package__}.launcher.inventory") as gpu:
                self.assertEqual(train(root, {}, "source", mapping, False, True), 1)
                gpu.assert_not_called()
                self.assertFalse(root.exists())

    def test_l4dr_uses_same_host_bytes_and_not_attfuse_bytes(self):
        tasks = ("L4DR_a", "L4DR+G0_norecenter_a")
        history = {"epochs": {"a": {"1": {"common_input_sha": "2"*64, "sensor_sha": "3"*64}}}}
        preflight = {"request_plans": {"a": {"1": "order"}}}
        row = dict(epoch=1, updates=1010, common_input_sha="0"*64, sensor_sha="1"*64,
                   request_weather_sha="weather", request_plan_sha="order")
        rows = {t: dict(row) for t in tasks}
        accept_inputs(tasks, rows, 1, history, preflight)
        rows[tasks[-1]]["sensor_sha"] = "4"*64
        with self.assertRaisesRegex(ValueError, "Packed input mismatch"):
            accept_inputs(tasks, rows, 1, history, preflight)

    def test_historical_hashes_and_pending_gate(self):
        from .contract import identity
        with TemporaryDirectory() as temp:
            domain = Path(temp).resolve()
            task = "G0_norecenter_b"
            state = safe(domain, task, "pending_state.pth")
            state.parent.mkdir()
            state.write_bytes(b"saved")
            weights = safe(domain, task, "weights_01.pth")
            weights.write_bytes(b"weights")
            pair = {"common_input_sha": "a"*64, "sensor_sha": "b"*64}
            history = {"epochs": {"b": {"1": pair}}}
            evidence = {"request_plans": {"b": {"1": "order"}}}
            proposal = safe(domain, task, "proposals", "01.json")
            row = pair | dict(epoch=1, updates=1010, request_plan_sha="order", contract=identity(["r", task]),
                              state_file_sha=digest(state), weight_file_sha=digest(weights), attempt="old")
            write(proposal, row)
            self.assertFalse(authorize_epoch(domain, "r", (task,), 1, "new", history, evidence))
            row["attempt"] = "new"
            write(proposal, row)
            self.assertTrue(authorize_epoch(domain, "r", (task,), 1, "new", history, evidence))
            self.assertTrue(authorize_epoch(domain, "r", (task,), 1, "third", history, evidence))
            history["epochs"]["b"]["1"]["sensor_sha"] = "c"*64
            with self.assertRaisesRegex(ValueError, "Packed input mismatch"):
                authorize_epoch(domain, "r", (task,), 1, "third", history, evidence)

    def test_hardlinks_and_escape_paths_are_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            self.assertRaises(ValueError, safe, root, "..")
            p = root / "file"
            p.write_bytes(b"1")
            alias = root / "alias"
            try:
                alias.hardlink_to(p)
            except OSError:
                stat = p.lstat()
                altered = os.stat_result(tuple(stat[:3]) + (2,) + tuple(stat[4:]))
                original = Path.lstat
                with patch.object(Path, "lstat", lambda path: altered if path == p else original(path)):
                    with self.assertRaisesRegex(ValueError, "hard link"):
                        validate_output(root)
            else:
                with self.assertRaisesRegex(ValueError, "hard link"):
                    validate_output(root)

    def test_factorial_requires_real_fourth_cell(self):
        scores = {"G0_a": score(62), "G0_ego_a": score(59), "G0_norecenter_a": score(58), "D0_a": score(60)}
        self.assertEqual(factorial(scores)["status"], "PENDING")
        scores["G0_ego_norecenter_a"] = score(57)
        row = factorial(scores)["contrasts"]["F"]["effects"]["fog"]
        self.assertAlmostEqual(row["sensor_at_recenter"], 3.)
        self.assertAlmostEqual(row["sensor_at_no_recenter"], 1.)
        self.assertAlmostEqual(row["interaction"], 2.)

    def test_main_thresholds_and_global_nonreversal(self):
        values = {}
        for label in ("a", "b"):
            for group, value in (("G0", 51.5), ("D0", 49), ("G0_norecenter", 51)):
                values[f"{group}_{label}"] = score(value)
        self.assertEqual(main_decision(values)["status"], "PASS")
        values["G0_norecenter_b"]["fog"]["F_global"]["0.7"]["ap"] = .40
        self.assertEqual(main_decision(values)["status"], "FAIL")

    def test_a1_gates_strict_and_no_automatic_transition(self):
        weather = dict(clean=-.50, fog=.50, snow=.50)
        strict = dict(clean=0., fog=.01, snow=.01)
        loo = {str(i): .01 for i in range(6)}
        self.assertEqual(stage2_decision(weather, strict, loo, True)["status"], "A1_STAGE2_PASS")
        loo["5"] = 0.
        self.assertEqual(stage2_decision(weather, strict, loo, True)["status"], "STOP_AT_A1_A")
        loo["5"] = .01
        self.assertEqual(stage2_decision(weather, dict(clean=0., fog=0., snow=0.), loo, True)["status"],
                         "STOP_AT_A1_A")
        self.assertEqual(stage2_decision(weather, strict, loo, None)["status"], "STOP_AT_A1_A")

    def test_missing_global_cannot_be_backfilled_with_f(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp).resolve()
            write(folder / "METRICS.json", dict(epoch=20, full=True, contract="key", state_before="model",
                  state_after="model", model_sha="model", weather={"clean": {"scores": {"Full": {
                  "F": {level: {"gt": 6235, "ap": .50} for level in ("0.3", "0.5", "0.7")}
                  }}}}))
            with self.assertRaisesRegex(MissingEval, "Recompute F_global"):
                validate_eval(folder, "key", "model")

    def test_sources_parse_and_shell_uses_lf(self):
        package = Path(__file__).resolve().parent
        for path in package.glob("*.py"):
            ast.parse(path.read_bytes(), filename=str(path))
        self.assertNotIn(b"\r", (package / "run.sh").read_bytes())
        self.assertEqual(len(json.loads((package / "reference.json").read_bytes())["F70"]), 6)
