"""Verify the historical LiDAR-only contract and bind the restored machine."""
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from hgr_diagnostics.common import CFG, REPO, WEATHERS, current_sources, digest, identity, read_json


class Inputs:
    def __init__(self):
        historical = "/data/cjm/datasets"
        self.runtime = self.path("HGR_RUNTIME", f"{historical}/v2xr-official-runtime-v1")
        self.config = self.path("HGR_A1_CONFIG", f"{historical}/logs/v2xr-official-attfuse-model-v1/config.yaml")
        self.weight = self.path("HGR_A1_WEIGHT", "/home/cjm/datasets/logs/gspr-ggca-v3/A1/epochs/20/"
                                f"checkpoint_{CFG['weight_sha256']}.pth")
        self.gt_audit = self.path("HGR_GT_AUDIT", f"{historical}/logs/v2xr-official-gt-audit-v1")
        self.d1c = self.path("HGR_D1C", f"{historical}/logs/v2xr-dminus1c-protocol-v1")
        self.train = self.path("HGR_TRAIN", "/data/new_disk/cjm/datasets/v2xr-official-train-v2")

    @staticmethod
    def path(name, default):
        p = Path(os.environ.get(name, default)).expanduser().resolve(strict=True)
        if any(part.lower() in ("test", "testing") for part in p.parts):
            raise ValueError(f"Only training/validation inputs are allowed: {p}")
        return p

    def verify(self, run):
        pins = read_json(REPO / "v2xr_protocol_audit/EVIDENCE.json")
        for name, expected in pins["d1b_artifacts"].items():
            verify_hash(self.gt_audit / name, expected)
        fixed_manifest = self.d1c / "gt_manifest.json"
        verify_hash(fixed_manifest, read_json(REPO / "v2xr_train_attfuse/PINS.json")["d1c"]["files"]["gt_manifest.json"])
        locked_gt = {(r["condition"], r["index"]): r for r in read_json(fixed_manifest)["frames"]}
        manifest = read_json(self.gt_audit / "input_manifest.json")
        self.overlay = self.path("HGR_OVERLAY", manifest["overlay"])
        for protected in (REPO, self.runtime, self.overlay, self.train, self.gt_audit, self.d1c,
                          self.config.parent, self.weight.parent.parent.parent):
            if run == protected or run in protected.parents or protected in run.parents:
                raise ValueError(f"Output overlaps inputs: {protected}")
        verify_hash(self.gt_audit / "per_frame.jsonl", CFG["a1_fixed_audit_frame_sha256"])
        self.frames = [json.loads(line) for line in (self.gt_audit / "per_frame.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.scenes = manifest["scenes"]
        if (len(self.frames) != CFG["frames"] or len(self.scenes) != CFG["scenes"]
                or [f["frame_key"] for f in self.frames] != manifest["frame_keys"]
                or len({tuple(f["frame_key"]) for f in self.frames}) != CFG["frames"]):
            raise ValueError("Paired validation frame inventory differs")
        fixed_count = 0
        for i, frame in enumerate(self.frames):
            fixed = frame["conditions"]["clean"]["final_gt"]
            fixed_count += len(fixed)
            for weather in WEATHERS:
                locked = locked_gt[weather, i]
                actual = frame["conditions"][weather]["final_gt"]
                if (locked["frame_key"] != frame["frame_key"] or frame["index"] != i
                        or set(locked["fixed_ids"]) != {r["object_id"] for r in fixed}
                        or set(locked["official_ids"]) != {r["object_id"] for r in actual}):
                    raise ValueError(f"Fixed or weather GT identity differs: {weather}/{i}")
        if fixed_count != CFG["fixed_targets"]:
            raise ValueError("Expected exactly 6,224 LiDAR-only fixed targets")

        inventory = {str(p.relative_to(self.overlay).as_posix()) for p in self.overlay.rglob("*") if p.is_file()}
        if inventory != {r["relative"] for r in manifest["files"]}:
            raise ValueError(f"Missing or additional files in official validation overlay: {self.overlay}")
        for i, row in enumerate(manifest["files"], start=1):
            path = self.overlay / row["relative"]
            if "test" in path.resolve().parts or path.stat().st_size != row["size"]:
                raise ValueError(f"Wrong validation input: {path}")
            verify_hash(path, row["sha256"])
            if i % 4000 == 0:
                print(f"Validation input hashes {i}/{len(inventory)}", flush=True)
        verify_hash(self.weight, CFG["weight_sha256"])
        verify_hash(self.config, CFG["model_config_sha256"])
        self.validate_protocol = read_json(self.gt_audit / "protocol.json")
        return dict(input_id=manifest["identity"], validation_overlay=str(self.overlay),
                    gt_manifest_sha256=digest(fixed_manifest), frame_audit_sha256=digest(self.gt_audit / "per_frame.jsonl"),
                    weight_sha256=digest(self.weight), model_config_sha256=digest(self.config),
                    train_manifest_sha256=digest(self.train / "manifest.json"))


def verify_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}. Expected {expected}")


def paths_for_original():
    # The original implementation imports its peers by short module name.
    sys.path[:0] = [str(REPO / "gspr_ggca"), str(REPO / "v2xr_protocol_audit"), str(REPO / "v2xr_official_repro")]


def frozen_sources():
    """Files used by the historical imports and the corresponding evidence manifests."""
    a1 = read_json(REPO / "gspr_ggca/source_snapshot.json")["files"]
    relevant = {
        **{f"gspr_ggca/{key}": a1[key] for key in (
            "auditlib.py", "bridge.py", "models.py", "modules.py", "settings.json", "PINS.json")},
        **{key: value for key, value in read_json(REPO / "gspr_ggca/PINS.json")["files"].items()
           if (key.startswith("attfuse_gspr/") or key in (
               "v2xr_gspr_clean/integration.py", "v2xr_gspr_clean/settings.json", "v2xr_gspr_clean/PINS.json",
               "gspr_repe/settings.json", "gspr_repe/modules.py", "v2xr_train_attfuse/auditlib.py", "v2xr_train_attfuse/PINS.json",
               "v2xr_protocol_audit/EVIDENCE.json", "v2xr_official_repro/UPSTREAM.json",
               "v2xr_protocol_audit/predict.py", "v2xr_protocol_audit/support.py", "v2xr_protocol_audit/evaluate.py",
               "v2xr_official_repro/common.py", "v2xr_official_repro/observe.py"))}}
    relevant["gspr_ggca/source_snapshot.json"] = digest(REPO / "gspr_ggca/source_snapshot.json")
    for name, expected in relevant.items():
        verify_hash(REPO / name, expected)
    return relevant


def verify_sources(runtime):
    relevant = frozen_sources()
    sources = read_json(REPO / "v2xr_official_repro/UPSTREAM.json")["files"]
    for name, expected in sources.items():
        verify_hash(runtime / name, expected)
    return dict(official=identity(sources), a1=relevant, hgr=current_sources())


def gpu_idle(card):
    binary = os.environ.get("HGR_GPU_MONITOR", "rocm-smi")
    if shutil.which(binary) is None:
        raise RuntimeError(f"GPU monitor is unavailable: {binary}")
    output = subprocess.check_output([binary, "--showbus", "--showuniqueid", "--showuse", "--showmeminfo",
                                      "vram", "--json"], text=True, timeout=25)
    row = json.loads(output)[f"card{card}"]
    bus = row["PCI Bus"].lower()
    pids = subprocess.check_output([binary, "--showpids"], text=True, timeout=25).lower()
    used = int(row["vram Total Used Memory (MiB)"])
    if (not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus)
            or not row["Unique ID"] or not pids.strip()):
        raise RuntimeError(f"GPU identity/process visibility is incomplete: {row}")
    utilization = row["HCU use (%)"] if "HCU use (%)" in row else row["GPU use (%)"]
    if (bus in pids or re.search(rf"(hcu|gpu) index:.*\b{card}\b", pids)
            or float(utilization) > 0 or used > CFG["gpu_max_idle_mib"]):
        raise RuntimeError(f"GPU {card} ({bus}) is occupied: {row}")
    return dict(bus=bus, unique_id=row["Unique ID"], used_mib=used)


def environment(run):
    import ctypes
    import torch
    if sys.platform != "linux" or not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Requires the restored Linux HIP PyTorch environment with exactly one visible HCU")
    if os.environ.get("PYTHONHASHSEED") != str(CFG["seed"]):
        raise ValueError("Use run_all.sh for the official hash seed")
    if any(k in os.environ for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")):
        raise ValueError("Set ROCR_VISIBLE_DEVICES only")
    if not os.access(run, os.W_OK) or shutil.disk_usage(run).free < 2**30:
        raise ValueError(f"Output requires a writable filesystem with at least 1 GiB free: {run}")
    write_probe = run / ".write-probe"
    write_probe.touch(exist_ok=False)
    write_probe.unlink()
    expected_bus = os.environ["HGR_EXPECTED_GPU_BUS"]
    libraries = [r.split()[-1] for r in Path("/proc/self/maps").read_text().splitlines() if "/libamdhip64.so" in r]
    hip = ctypes.CDLL(libraries[0] if libraries else "libamdhip64.so")
    bus = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(bus, len(bus), 0) or bus.value.decode().lower() != expected_bus:
        raise RuntimeError(f"HIP logical device does not match the idle card at {expected_bus}")
    versions = {p: metadata.version(p) for p in ("torch", "numpy", "PyYAML", "open3d", "shapely", "scipy")}
    return dict(versions=versions, python=sys.version.split()[0], hip=torch.version.hip,
                gpu=torch.cuda.get_device_name(0), physical_gpu=os.environ["ROCR_VISIBLE_DEVICES"], pci_bus=expected_bus,
                gpu_unique_id=os.environ["HGR_EXPECTED_GPU_ID"],
                platform=os.uname().sysname, backend=dict(deterministic_debug_mode=torch.get_deterministic_debug_mode(),
                    a1_log_histogram_device="cpu",
                    cudnn_benchmark=torch.backends.cudnn.benchmark,
                    cudnn_deterministic=torch.backends.cudnn.deterministic,
                    cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                    matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32))
