"""Check the recovery scheduler with synthetic child processes."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .controller import ERROR_MARKER, Recovery, checked_complete, identity, verified_scope, write
from gspr_center_reconstruction_mechanism_c.common import digest


class RecoveryTests(unittest.TestCase):
    def test_sealed_scope_reuses_without_gpu_and_rejects_modified_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "C4/M3"
            frames = [["s", "0001"]]
            cfg = dict(diagnostic_source="source", historical_source="parent",
                       checkpoint={"M3": {"sha": "weight"}}, frame_sha256=identity(frames))
            request = dict(code="source", historical="parent", contract=identity(cfg), variant="M3",
                           task="C4", weight=cfg["checkpoint"]["M3"], protocol="historical_pilot6_F",
                           smoke=False, frames=frames)
            write(f / "CONTRACT.json", dict(id=identity(request), request=request))
            receipt = f / "frames/0001.json"
            write(receipt, dict(frame=frames[0]))
            write(f / "RESULT_INDEX.json", {"0001.json": digest(receipt)})
            write(f / "COMPLETE.json", dict(status="PASSED", contract=identity(request),
                                           outputs={"RESULT_INDEX.json": digest(f / "RESULT_INDEX.json")}))
            self.assertTrue(checked_complete(f))
            self.assertTrue(verified_scope(root, cfg, "run", "C4", "M3"))
            write(receipt, dict(frame=["s", "0002"]))
            with self.assertRaises(ValueError):
                verified_scope(root, cfg, "run", "C4", "M3")

    def test_fresh_worker_per_variant_and_error_repeated_after_healthy_output(self):
        original = subprocess.Popen
        spawned = []
        child = (
            "import json, sys, traceback\n"
            "if sys.argv[1] == 'M3':\n"
            "    try:\n"
            "        raise RuntimeError('example OpenCOOD failure')\n"
            "    except RuntimeError:\n"
            "        print(sys.argv[2] + json.dumps(dict(reason='RuntimeError: example OpenCOOD failure', "
            "traceback=traceback.format_exc())), flush=True)\n"
            "    sys.exit(1)\n"
            "print('healthy model ran')\n"
        )

        def launch(command, **kwargs):
            variant = command[command.index("--variant") + 1]
            proc = original([sys.executable, "-c", child, variant, ERROR_MARKER], **kwargs)
            spawned.append((variant, proc.pid))
            return proc

        with tempfile.TemporaryDirectory() as tmp, patch(
            "gspr_center_reconstruction_mechanism_c_recovery.controller.subprocess.Popen", side_effect=launch
        ), redirect_stdout(io.StringIO()) as log:
            root = Path(tmp)
            controller = Recovery(root, {})
            self.assertFalse(controller.task("C1"))
            self.assertEqual([v for v, _ in spawned], ["M2", "M3"])
            self.assertNotEqual(spawned[0][1], spawned[1][1])
            self.assertIn("Traceback (most recent call last)", log.getvalue())
            self.assertIn("RuntimeError: example OpenCOOD failure", (root / "logs/smoke-C1-M3.log").read_text())
            controller.print_result({"C4"}, ("C1",))
            final = log.getvalue().split("本轮结束")[-1]
            self.assertIn("已完成 C4", final)
            self.assertIn("失败 smoke-C1-M3 card=3 exit=1", final)
            self.assertIn("RuntimeError: example OpenCOOD failure", final)
            self.assertEqual(controller.tasks["run-C1"]["exit"], 125)
