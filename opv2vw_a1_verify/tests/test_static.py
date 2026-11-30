from pathlib import Path
import tempfile
import unittest

from opv2vw_a1_verify.kit import checkpoint_rows, complete, fingerprint, hash_file, receipt, save
from opv2vw_a1_verify.results import blocks, intervals, macro_interval


class ProtocolTests(unittest.TestCase):
    def test_scene_blocks_and_tail(self):
        keys = [("s", f"{i:04}") for i in range(33)] + [("t", "0000")]
        chunks = blocks(keys, 16)
        self.assertEqual([[len(b) for b in scene] for scene in chunks], [[16, 16, 1], [1]])
        with self.assertRaises(ValueError):
            blocks([("s", "01"), ("t", "01"), ("s", "02")], 16)

    def test_native_order_replay_and_identical_weather_draws(self):
        arms = {"A0": "01", "A1": "1", "A1_off": "01"}
        thresholds = ("0.3", "0.5", "0.7")
        row = dict(frame=["s", "00"], gt=1, tp={a: {t: flags for t in thresholds} for a, flags in arms.items()})
        metrics = {a: {t: {"ap": .5 if a != "A1" else 1.} for t in thresholds} for a in arms}
        out, primary = intervals([row], metrics)
        self.assertEqual(out["A1-A0"]["0.7"]["low"], .5)
        self.assertEqual(len(primary), 1000)
        macro = macro_interval({w: dict(paired=out, adverse_delta_draws=primary) for w in ("fog", "rain", "snow")})
        self.assertEqual(macro, dict(delta=.5, low=.5, high=.5))

    def test_receipt_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "epoch-01.pt"
            path.write_bytes(b"synthetic")
            record = dict(epoch=1, contract="test", arm="A1", sha256=hash_file(path))
            save(root / "epoch-01.json", record)
            (root / "epoch-02.pt").write_bytes(b"incomplete epoch")
            self.assertEqual(checkpoint_rows(root, "test", "A1"), [record])
            complete(root, "test", ("epoch-01.pt", "epoch-01.json"))
            self.assertTrue(receipt(root, "test", ("epoch-01.pt", "epoch-01.json")))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                receipt(root, "test", ("epoch-01.pt", "epoch-01.json"))
            with self.assertRaises(ValueError):
                checkpoint_rows(root, "test", "A1")

    def test_contract_identity(self):
        self.assertEqual(fingerprint({"b": 1, "a": 2}), fingerprint({"a": 2, "b": 1}))
        self.assertNotEqual(fingerprint({"a": 1}), fingerprint({"a": 2}))
