"""Standard-library CPU tests for the launch contract and exact AP semantics."""
import ast
from contextlib import nullcontext
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from subprocess import CalledProcessError
import tempfile
import unittest
from unittest.mock import Mock, patch

from .contract import REPO, derive_seed, digest, identity, read, write
from .devices import card_list, inventory, occupied_pids, smi
from .metrics import all_point_ap, fp_at_recall, global_order, summary


def detection(tp, score, frame=0, anchor=0):
    return dict(tp=tp, score=score, frame_index=frame, anchor_id=anchor)


def frame(rows, gt, none=False):
    matched = {"0.7": dict(rows=rows, gt=gt)}
    return dict(none=none, fixed=matched, official=matched)


def pinned_ap():
    path = REPO / "v2xr_official_repro/upstream/opencood/utils/eval_utils_opv2v.py"
    tree = ast.parse(path.read_bytes())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("voc_ap", "calculate_ap")]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["calculate_ap"]


HAIGUANG_PIDS = """PIDs for KFD processes:

PID: 894438
    HCU Index:
    GPUID:
    PCI BUS:
    VRAM USED(MiB): 0
    VRAM USED(%): inf

PID: 862120
    HCU Index: ['2']
    PCI BUS: ['0000:0f:00.0']
    VRAM USED(MiB): 25926

PID: 862119
    HCU Index: ['1']
    PCI BUS: ['0000:0a:00.0']
    VRAM USED(MiB): 26165

PID: 862118
    HCU Index: ['0']
    PCI BUS: ['0000:07:00.0']
    VRAM USED(MiB): 21383
"""


def mock_device_rows():
    return {f"card{i}": {"PCI Bus": f"0000:{bus}:00.0", "Unique ID": str(i),
                         "Card series": "HCU", "VRAM Total Used Memory (B)": "0"}
            for i, bus in enumerate(("07", "0a", "0f", "19", "27", "37", "47", "57"))}


def fake_smi(*, side_effect=None, return_value=None):
    replies = iter(side_effect) if side_effect is not None else None

    def reply(*args, track_pid=False):
        value = next(replies) if replies is not None else return_value
        if isinstance(value, Exception):
            raise value
        if track_pid and isinstance(value, str):
            return value, 999999
        return value

    return patch(f"{__package__}.devices.smi", side_effect=reply)


class Core(unittest.TestCase):
    def test_voc_all_recall_jumps(self):
        self.assertEqual(all_point_ap([detection(1, .9)], 2), .5)
        self.assertNotEqual(all_point_ap([detection(1, .9)], 2), 6 / 11)

    def test_empty_frame_denominator(self):
        frames = [frame([detection(1, .7)], 1), frame([], 1, True)]
        native = pinned_ap()
        for policy in ("F", "F_global", "O*"):
            self.assertEqual(summary(frames, .7, policy, native)["ap"], .5)
        self.assertEqual(summary(frames, .7, "O", native)["ap"], 1.)

    def test_frame_order_vs_global(self):
        a = frame([detection(1, .4, 0)], 1)
        b = frame([detection(0, .8, 1)], 0)
        self.assertNotEqual(summary([a, b], .7, "F"), summary([b, a], .7, "F"))
        self.assertEqual(summary([a, b], .7, "F_global"), summary([b, a], .7, "F_global"))

    def test_cross_frame_ties_preserve_native_matches(self):
        first = detection(1, .8, 3, 9)
        second = detection(0, .8, 3, 2)
        third = detection(0, .8, 1, 6)
        rows = [first, second, third]
        backup = deepcopy(rows)
        self.assertEqual(global_order(rows), [third, second, first])
        self.assertEqual(global_order(rows, reverse_ties=True), rows)
        self.assertEqual(rows, backup)

    def test_gt_double_candidate_native_tp_flags(self):
        from .audit import fp_buckets
        rows = [detection(1, .9, anchor=5) | {"object_id": "gt"},
                detection(0, .8, anchor=3) | {"object_id": None}]
        self.assertEqual(fp_buckets(rows, ["gt"], {5: [.95], 3: [.88]}),
                         {3: "Duplicate"})
        self.assertEqual(all_point_ap(rows, 1), 1.)

    def test_highest_real_threshold_includes_all_ties(self):
        rows = [detection(0, .9), detection(1, .8, anchor=0), detection(0, .8, anchor=1),
                detection(1, .2)]
        self.assertEqual(fp_at_recall(rows, 2, 2, .5), dict(threshold=.8, recall=.5, fp_per_frame=1))
        self.assertIsNone(fp_at_recall(rows, 3, 2, 1.))

    def test_seed_domains(self):
        values = [derive_seed(purpose, seed, epoch, extra)
                  for purpose in ("perm", "worker", "sample_py", "sample_np")
                  for seed in (20261017, 20261018) for epoch in range(1, 21) for extra in range(20)]
        self.assertEqual(len(values), len(set(values)))
        self.assertEqual(derive_seed("perm", 20261017, 1), derive_seed("perm", 20261017, 1))
        self.assertTrue(all(0 <= x < 2**63 for x in values))

    def test_card_mapping_and_unknown_process_gate(self):
        self.assertEqual(card_list("4,5,6,7"), (4, 5, 6, 7))
        with self.assertRaises(ValueError):
            card_list("4,5,5,7")
        with fake_smi(side_effect=["  48 python 1", "GPU[5]"]):
            self.assertEqual(occupied_pids((4, 5)), {4: [], 5: [48]})
        with fake_smi(return_value="Unknown ROCm output"):
            with self.assertRaises(ValueError):
                occupied_pids((4,))

    def test_haiguang_pci_mapping_and_confirmed_empty_zero_vram_process(self):
        rows = mock_device_rows()
        # Check the full physical roster before verifying that Batch 1 is unaffected.
        detail = "PID 894438 is using 0 DRM device(s):\n"
        with fake_smi(side_effect=[HAIGUANG_PIDS, detail]) as smi:
            self.assertEqual(occupied_pids(tuple(range(8)), rows),
                             {0: [862118], 1: [862119], 2: [862120], 3: [], 4: [], 5: [], 6: [], 7: []})
            smi.assert_called_with("--showpidgpus", "894438")
            self.assertEqual(smi.call_count, 2)
        with fake_smi(side_effect=[json.dumps(rows), HAIGUANG_PIDS, detail]):
            self.assertTrue(all(not v["pids"] for v in inventory((4, 5, 6, 7), require_idle=True).values()))
        with fake_smi(side_effect=[HAIGUANG_PIDS, "PID: 894438\nHCU Index: []\nPCI BUS: []\n"]):
            self.assertEqual(occupied_pids((4,), rows), {4: []})

    def test_unlocated_process_can_still_block_a_card_with_zero_vram(self):
        with fake_smi(side_effect=[json.dumps(mock_device_rows()), HAIGUANG_PIDS,
                                "PID 894438 is using 1 DRM device(s):\n4\n"]):
            with self.assertRaisesRegex(ValueError, "occupied.*894438"):
                inventory((4, 5, 6, 7), require_idle=True)

    def test_unverifiable_empty_mapping_or_nonzero_vram_stops_launch(self):
        bad = (("No identifiable mapping", HAIGUANG_PIDS),
               ("PID 894438 is using 0 DRM device(s):\n",
                HAIGUANG_PIDS.replace("VRAM USED(MiB): 0", "VRAM USED(MiB): 1")),
               ("PID 894438 is using 1 DRM device(s):\n", HAIGUANG_PIDS))
        for detail, primary in bad:
            with self.subTest(detail=detail), fake_smi(side_effect=[primary, detail]):
                with self.assertRaisesRegex(ValueError, "Cannot map ROCm PID 894438"):
                    occupied_pids((4,), mock_device_rows())

    def test_pci_only_and_inconsistent_physical_index(self):
        primary = "PID: 48\nPCI BUS: ['0000:27:00.0']\n"
        with fake_smi(return_value=primary):
            self.assertEqual(occupied_pids((4,5), mock_device_rows()), {4:[48], 5:[]})
        for invalid in (primary + "HCU Index: [5]\n",
                        primary.replace("27:00.0", "7a:00.0"),
                        primary + "PID: missing\n"):
            with self.subTest(invalid=invalid), fake_smi(return_value=invalid):
                with self.assertRaises(ValueError):
                    occupied_pids((4,), mock_device_rows())

    def test_explicit_no_processes_does_not_bypass_vram_check(self):
        with fake_smi(return_value="No KFD PIDs currently running"):
            self.assertEqual(occupied_pids((4,5)), {4:[], 5:[]})
        rows = mock_device_rows()
        rows["card5"]["VRAM Total Used Memory (B)"] = "4096"
        with fake_smi(side_effect=[json.dumps(rows), "No KFD PIDs currently running"]):
            with self.assertRaisesRegex(ValueError, "occupied.*4096"):
                inventory((4,5,6,7), require_idle=True)

    def test_haiguang_device_json_reports_two_mib_and_blocks_launch(self):
        observed = {"Card Series": "K100_AI", "Card Vendor": "Chengdu C-3000 IC Design Co., Ltd.",
                    "Unique ID": "0123456789abcdef", "PCI Bus": "0000:1d:00.0",
                    "vram Total Memory (MiB)": "65520", "vram Total Used Memory (MiB)": "2"}
        payload = json.dumps({"card4": observed})
        with fake_smi(return_value=payload):
            row = inventory((4,))[4]
            self.assertEqual((row["name"], row["pci"], row["used_bytes"]),
                             ("K100_AI", "0000:1d:00.0", 2 * 2**20))
        with fake_smi(side_effect=[payload, "No KFD PIDs currently running"]):
            with self.assertRaisesRegex(ValueError, "Requested cards are occupied: .*2097152"):
                inventory((4,), require_idle=True)

    def test_vram_zero_passes_and_nonzero_fraction_is_rounded_up(self):
        rows = mock_device_rows()
        row = rows["card4"]
        row.pop("VRAM Total Used Memory (B)")
        field = "vram Total Used Memory (MiB)"
        row[field] = "0.00"
        with fake_smi(side_effect=[json.dumps(rows), "No KFD PIDs currently running"]):
            self.assertEqual(inventory((4,), require_idle=True)[4]["used_bytes"], 0)
        row[field] = "0.00000001"
        with fake_smi(return_value=json.dumps(rows)):
            self.assertEqual(inventory((4,))[4]["used_bytes"], 1)
        row[field] = "0.0"
        row["VRAM Total Used Memory (B)"] = "32"
        with fake_smi(side_effect=[json.dumps(rows), "No KFD PIDs currently running"]):
            with self.assertRaisesRegex(ValueError, "Requested cards are occupied: .*32"):
                inventory((4,), require_idle=True)

    def test_missing_or_invalid_vram_is_not_treated_as_idle(self):
        for value in (None, "N/A", "nan", "-1"):
            rows = mock_device_rows()
            row = rows["card4"]
            row.pop("VRAM Total Used Memory (B)")
            if value is not None:
                row["vram Total Used Memory (MiB)"] = value
            with self.subTest(value=value), fake_smi(side_effect=[json.dumps(rows), "No KFD PIDs currently running"]):
                with self.assertRaisesRegex(ValueError, "used VRAM"):
                    inventory((4,), require_idle=True)

    def test_occupancy_telemetry_failures_do_not_block_verified_identity(self):
        rows = mock_device_rows()
        rows["card4"].pop("VRAM Total Used Memory (B)")
        with fake_smi(side_effect=[json.dumps(rows), "Unknown ROCm process output"]):
            row = inventory((4,), observe_occupancy=True)[4]
        self.assertIsNone(row["used_bytes"])
        self.assertIsNone(row["pids"])
        self.assertEqual(set(row["occupancy_errors"]), {"vram", "pids"})
        unsupported = CalledProcessError(1, ["rocm-smi", "--showmeminfo"], output="VRAM unavailable")
        with fake_smi(side_effect=[unsupported, json.dumps(rows), "No KFD PIDs currently running"]):
            row = inventory((4,), observe_occupancy=True)[4]
        self.assertEqual(row["pci"], "0000:27:00.0")
        self.assertIn("VRAM unavailable", row["occupancy_errors"]["vram"])
        self.assertEqual(row["pids"], [])

    def test_busy_preflight_card_still_launches_gpu_checks(self):
        from . import launcher

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = mock_device_rows()
            rows["card4"]["VRAM Total Used Memory (B)"] = str(3 * 2**20)
            controller = Mock()
            with (patch.object(launcher.sys, "argv", ["formal20"]),
                  patch.dict("os.environ", {"MODE":"preflight", "PREFLIGHT_CARD":"4",
                                            "GPU_LIST":"4,5,6,7", "RESUME":"0"}),
                  patch.object(launcher, "root_path", return_value=root),
                  patch.object(launcher, "source_id", return_value="test-source"),
                  patch.object(launcher, "lock", return_value=nullcontext()),
                  patch.object(launcher, "Controller", return_value=controller),
                  patch.object(launcher.signal, "SIGHUP", 1, create=True),
                  patch.object(launcher.signal, "signal"),
                  fake_smi(side_effect=[json.dumps(rows), "No KFD PIDs currently running"])):
                self.assertEqual(launcher.main(), 0)
            self.assertEqual([call.args for call in controller.launch.call_args_list],
                             [("preflight-cpu", "shared", None), ("preflight", "shared", 4)])
            report = read(root / "resources" / "preflight-launch.json")
            self.assertEqual(report["occupancy_policy"], "record_only")
            self.assertEqual(report["inventory"]["4"]["used_bytes"], 3 * 2**20)

    def test_busy_batch_cards_still_launch_all_four_after_ready(self):
        from . import launcher

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            receipt = {"data":"fixture", "runtime":"fixture", "torch":"fixture", "hip":"fixture"}
            write(root / "preflight" / "READY.json", receipt)
            rows = mock_device_rows()
            rows["card4"]["VRAM Total Used Memory (B)"] = str(3 * 2**20)
            controller = Mock(jobs={}, interrupted=None)
            controller.launch.return_value.is_alive.return_value = False
            with (patch.object(launcher, "ready", return_value=receipt) as verify,
                  patch.object(launcher, "commit_epochs"),
                  fake_smi(side_effect=[json.dumps(rows), "PID: 48\nHCU Index: [5]\n"])):
                self.assertEqual(launcher.start(root, 1, "test-source", (4,5,6,7), False, controller), 0)
            verify.assert_called_once_with(root, "test-source")
            self.assertEqual([call.args[:3] for call in controller.launch.call_args_list],
                             [("train", task, card) for task,card in zip(launcher.BATCH1,(4,5,6,7),strict=True)])
            launch, = (root / "batch1").glob("launch-*.json")
            report = read(launch)
            self.assertEqual(report["inventory"]["5"]["pids"], [48])
            self.assertEqual(report["occupancy_policy"], "record_only")

    def test_failed_pid_query_uses_full_scoped_mapping_and_refreshes_all_pids(self):
        primary = HAIGUANG_PIDS.replace("894438", "908222")
        failed = CalledProcessError(1, ["rocm-smi", "--showpidgpus", "908222"],
                                    output="Device lookup failed for query form")
        global_listing = "PID 908222 is using 0 DRM device(s):\n"
        with fake_smi(side_effect=[primary, failed, global_listing, primary]) as smi:
            self.assertEqual(occupied_pids((4,5,6,7), mock_device_rows()), {4:[],5:[],6:[],7:[]})
            self.assertEqual([call.args for call in smi.call_args_list],
                             [("--showpids",), ("--showpidgpus","908222"), ("--showpidgpus",), ("--showpids",)])
        fresh = primary + "\nPID: 73\nHCU Index: [6]\nPCI BUS: ['0000:47:00.0']\n"
        with fake_smi(side_effect=[primary,failed,global_listing,fresh]):
            self.assertEqual(occupied_pids((4,5,6,7), mock_device_rows()), {4:[],5:[],6:[73],7:[]})
        with fake_smi(side_effect=[primary,failed,"PID 908222 is using 1 DRM device(s):\n4\n",primary]):
            self.assertEqual(occupied_pids((4,5,6,7), mock_device_rows()), {4:[908222],5:[],6:[],7:[]})

    def test_failed_pid_query_can_resolve_an_exited_process(self):
        primary = HAIGUANG_PIDS.replace("894438", "908222")
        failed = CalledProcessError(1, ["rocm-smi", "--showpidgpus", "908222"], output="query failed")
        gone = primary[primary.index("PID: 862120"):]
        with fake_smi(side_effect=[primary,failed,CalledProcessError(1,["rocm-smi","--showpidgpus"]),gone]):
            self.assertEqual(occupied_pids((0,4), mock_device_rows()), {0:[862118],4:[]})

    def test_failed_pid_query_cannot_mark_a_still_unknown_process_idle(self):
        primary = HAIGUANG_PIDS.replace("894438", "908222")
        failed = CalledProcessError(1, ["rocm-smi", "--showpidgpus", "908222"], output="per-PID raw output")
        for global_result in (CalledProcessError(1, ["rocm-smi","--showpidgpus"], output="global raw output"),
                              "No KFD PIDs currently running", "PID 48 is using 1 DRM device(s):\n5\n"):
            with self.subTest(global_result=global_result), fake_smi(side_effect=[primary,failed,global_result,primary,primary,primary]):
                with self.assertRaisesRegex(ValueError, "Cannot map ROCm PID 908222 after refreshing") as raised:
                    occupied_pids((4,), mock_device_rows())
                self.assertIn("per-PID raw output", str(raised.exception))
                if isinstance(global_result, CalledProcessError):
                    self.assertIn("global raw output", str(raised.exception))

    def test_completed_showpids_child_retains_actual_pid(self):
        namespace = f"{__package__}.devices.subprocess"
        with patch(f"{namespace}.Popen") as mock:
            child = mock.return_value.__enter__.return_value
            child.pid, child.returncode = 913528, 0
            child.communicate.return_value = ("snapshot", None)
            self.assertEqual(smi("--showpids", track_pid=True), ("snapshot", 913528))
            child.communicate.assert_called_once_with(timeout=20)

    def test_showpids_omits_only_its_own_empty_completed_process(self):
        observed = HAIGUANG_PIDS.replace("894438", "913528").replace(
            "VRAM USED(%): inf", "VRAM USED(%): inf\n    SDMA USED: 0")
        rows = mock_device_rows()
        with fake_smi(side_effect=[(observed,913528)]) as query:
            self.assertEqual(occupied_pids((0,1,2,4,5,6,7), rows),
                             {0:[862118],1:[862119],2:[862120],4:[],5:[],6:[],7:[]})
            query.assert_called_once_with("--showpids", track_pid=True)
        mapped_query = "PID: 913528\nHCU Index: [4]\nPCI BUS: ['0000:27:00.0']\nVRAM USED(MiB): 0\n"
        with fake_smi(side_effect=[(mapped_query,913528)]):
            self.assertEqual(occupied_pids((4,), rows), {4:[913528]})

    def test_haiguang_unsupported_query_uses_fresh_snapshots(self):
        observed = HAIGUANG_PIDS.replace("894438", "913528")
        cleared = observed[observed.index("PID: 862120"):]
        rejected = CalledProcessError(1, ["rocm-smi","--showpidgpus","913528"],
                                      output="\x1b[31mError\x1b[0m: Invlaid arguments: --showpidgpus 913528 ")
        no_queues = CalledProcessError(1, ["rocm-smi","--showpidhcus","913528"],
                                       output="Unable to open queues directory for process 913528: No such file or directory")
        replies = [(observed,913529), rejected, no_queues, (observed,913540), (cleared,915665)]
        with fake_smi(side_effect=replies) as query, patch(f"{__package__}.devices.sleep"):
            self.assertEqual(occupied_pids((4,5,6,7), mock_device_rows()), {4:[],5:[],6:[],7:[]})
            self.assertEqual([call.args for call in query.call_args_list],
                             [("--showpids",), ("--showpidgpus","913528"), ("--showpidhcus","913528"),
                              ("--showpids",), ("--showpids",)])
        with fake_smi(side_effect=[(observed,913529), rejected, "HCU[4]\n"]):
            self.assertEqual(occupied_pids((4,5), mock_device_rows()), {4:[913528],5:[]})

    def test_unsupported_query_preserves_stop_for_persistent_unknown_pid(self):
        observed = HAIGUANG_PIDS.replace("894438", "913528")
        rejected = CalledProcessError(1, ["rocm-smi","--showpidgpus","913528"],
                                      output="Error: Invlaid arguments: --showpidgpus 913528")
        replies = [(observed, 913529), rejected, "Error: Get process gpus failed: RSMI_STATUS_NOT_FOUND"]
        replies += [(observed, pid) for pid in (913540, 913541, 913542)]
        with fake_smi(side_effect=replies), patch(f"{__package__}.devices.sleep"):
            with self.assertRaisesRegex(ValueError, r"PID 913528 after refreshing \(query PID 913542\)") as error:
                occupied_pids((4,), mock_device_rows())
            self.assertIn("Invlaid arguments", str(error.exception))
            self.assertIn("RSMI_STATUS_NOT_FOUND", str(error.exception))

    def test_cpu_preflight_child_is_reaped_with_no_gpu_exposed(self):
        from .launcher import Controller

        with tempfile.TemporaryDirectory() as folder:
            controller = Controller(Path(folder), "preflight-start")
            child = Mock(pid=920043, stdout=StringIO("CPU checks complete\n"))
            child.wait.return_value = 0
            with (patch(f"{__package__}.launcher.subprocess.Popen", return_value=child) as spawn,
                  patch.object(controller, "log")):
                thread = controller.launch("preflight-cpu", "shared", None)
                controller.wait_for("preflight-cpu", "shared", thread)
            args = spawn.call_args.args[0]
            env = spawn.call_args.kwargs["env"]
            self.assertIn("preflight-cpu", args)
            self.assertNotIn("--card", args)
            self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "")
            self.assertNotIn("HIP_VISIBLE_DEVICES", env)
            child.wait.assert_called_once()
            self.assertEqual(controller.jobs["preflight-cpu-shared"]["status"], "complete")

    def test_epoch_commit_ignores_exited_preflight_children(self):
        from .launcher import commit_epochs

        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder)
            contract, attempt, task = "batch-contract", "one-attempt", "D0_a"
            state = batch / task / "pending_state.pth"
            state.parent.mkdir()
            state.write_bytes(b"synthetic pending checkpoint")
            for epoch in range(1, 20):
                write(batch / "epochs" / f"{epoch:02d}.json", dict(epoch=epoch, contract=contract))
            write(batch / task / "proposals" / "20.json",
                  dict(epoch=20, contract=identity([contract,task]), attempt=attempt,
                       state_file_sha=digest(state), updates=1010, common_input_sha="matched"))
            exited = Mock()
            exited.poll.return_value = 0
            live = Mock()
            live.poll.return_value = None
            control = Mock(interrupted=None, children={"preflight-cpu-shared":exited,
                                                       "preflight-shared":exited, f"train-{task}":live})
            commit_epochs(control, batch, (task,), contract, attempt)
            self.assertEqual(read(batch / "epochs" / "20.json")["common_input_sha"], {"a":"matched"})
            exited.poll.assert_not_called()

    def test_atomic_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "receipt.json"
            write(p, {"complete": 1})
            first = digest(p)
            write(p, {"complete": 2})
            self.assertNotEqual(first, digest(p))
            self.assertEqual(read(p), {"complete": 2})
            self.assertEqual(list(p.parent.iterdir()), [p])
            self.assertEqual(identity({"other": 3, "complete": 2}), identity({"complete": 2, "other": 3}))

    def test_q_families_use_their_own_endpoints(self):
        from .audit import classify_q
        def rows(*targets):
            return [{"tp": 1, "object_id": t, "anchor_id": i} for i, t in enumerate(targets)]
        record = classify_q(dict(Q00=rows("old"), Q01=rows("new"), Q10=rows("old"), Q11=rows("new")))
        self.assertEqual(record["rescue"][0]["mechanism"], "box")
        self.assertEqual(record["harm"][0]["mechanism"], "box")


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Core)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(not run_tests())
