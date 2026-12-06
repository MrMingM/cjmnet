"""Exercise sealed frame replay and phase-error logging without a research dataset."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from gspr_center_reconstruction_r0r3.common import read, write
from gspr_center_reconstruction_r0r3.receipts import frame_scope
from gspr_center_reconstruction_r0r3.scheduler import Controller, ERROR


class ReceiptsTests(unittest.TestCase):
    def test_resume_checks_existing_frame_bytes(self):
        calls = []

        def model(frame, assets):
            calls.append(frame)
            return dict(frame=list(frame), gt=1)

        def publish(rows):
            estimate = sum(r["payload"]["gt"] for r in rows)
            write(folder / "SCORE.json", estimate)
            return ["SCORE.json"]

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "scope"
            kwargs = dict(
                folder=folder,
                request=dict(frames=[["s", "1"]]),
                frames=[("s", "1")],
                inputs=lambda f: dict(key=list(f)),
                run=model,
                publish=publish,
                verify=lambda: None,
            )
            frame_scope(**kwargs, resume=False)
            frame_scope(**kwargs, resume=True)
            self.assertEqual(calls, [("s", "1")])
            self.assertEqual(read(folder / "SCORE.json"), 1)
            write(folder / "frames/0001.json", {})
            with self.assertRaises((ValueError, KeyError)):
                frame_scope(**kwargs, resume=True)

    def test_controller_prints_root_error_at_exit(self):
        start = subprocess.Popen

        def child(command, **kwargs):
            script = "import json,sys; print(sys.argv[1]+json.dumps(dict(reason='ValueError: sample',traceback='Traceback sample'))); sys.exit(1)"
            return start([sys.executable, "-c", script, ERROR], **kwargs)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as buffer, patch(
            "gspr_center_reconstruction_r0r3.scheduler.subprocess.Popen", side_effect=child
        ):
            folder = Path(tmp)
            run = Controller(folder, False)
            self.assertFalse(run.launch("smoke", "R3", 7))
            run.blocked(["R3"], "smoke", ("train",))
            run.final()
            self.assertIn("ERROR smoke-R3 card=7 ValueError: sample", buffer.getvalue())
            self.assertIn("BLOCKED train-R3", buffer.getvalue())
            self.assertTrue(buffer.getvalue().rstrip().endswith("smoke-R3 card=7 exit=1 ValueError: sample"))
            self.assertEqual(read(folder / "RUN_STATUS.json")["tasks"]["train-R3"]["exit"], 125)
