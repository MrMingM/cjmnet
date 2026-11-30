"""One physical ROCm card, with separate train and locked test stages."""
import argparse
import ctypes
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from opv2vw_a1_verify.kit import CFG, ROOT, WEATHERS, bind, fingerprint, hash_file, read, receipt, save, verify_package


def chosen(env, default):
    path = Path(os.environ.get(env, default)).expanduser()
    return path.resolve(strict=True)


def native():
    import opencood.utils
    candidates = (os.environ["OPV_NATIVE_ROOT"],) if "OPV_NATIVE_ROOT" in os.environ else (
        "/data/cjm/datasets/v2xr-official-runtime-v1", "/home/cjm/OpenCOOD-main/cjmnet")
    for base in candidates:
        folder = Path(base) / "opencood/utils"
        pyx = folder / "box_overlaps.pyx"
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            path = folder / ("box_overlaps" + suffix)
            if path.is_file() and pyx.is_file() and hash_file(pyx) == CFG["native_pyx_sha256"]:
                name = "opencood.utils.box_overlaps"
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                if not callable(module.bbox_overlaps):
                    raise RuntimeError("Native extension does not export bbox_overlaps")
                return dict(path=str(path.resolve()), sha256=hash_file(path), pyx_sha256=hash_file(pyx))
    raise FileNotFoundError("Set OPV_NATIVE_ROOT to a runtime with matching box_overlaps.pyx and its compiled extension")


def gpu_card(card):
    if sys.platform != "linux":
        raise RuntimeError("Expected Linux ROCm")
    env = {k: v for k, v in os.environ.items() if k not in (
        "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")}
    binary = os.environ.get("OPV_GPU_MONITOR", "rocm-smi")
    raw = subprocess.check_output([binary, "--showbus", "--showuse", "--showmeminfo", "vram", "--json"],
                                  env=env, text=True, timeout=25)
    row = json.loads(raw)[f"card{card}"]
    pids = subprocess.check_output([binary, "--showpids"], env=env, text=True, timeout=25).lower()
    bus = row["PCI Bus"].lower()
    used = int(row["vram Total Used Memory (MiB)"])
    utilization = float(row.get("HCU use (%)", row.get("GPU use (%)", "nan")))
    if (not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bus)
            or not pids.strip() or bus in pids or re.search(rf"(hcu|gpu) index:.*\b{card}\b", pids)
            or used > 32 or utilization != 0):
        raise RuntimeError(f"Physical GPU {card} at {bus} is busy or could not be verified: {row}")
    import torch
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible Linux ROCm HCU")
    libraries = [line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                 if "/libamdhip64.so" in line and line.split()[-1].startswith("/")]
    hip = ctypes.CDLL(libraries[0] if libraries else "libamdhip64.so")
    actual = ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(actual, len(actual), 0) or actual.value.decode().lower() != bus:
        raise RuntimeError(f"Logical cuda:0 does not map to requested physical card {card}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = dict(torch=str(torch.__version__), hip=str(torch.version.hip), card=card, pci=bus,
                       name=torch.cuda.get_device_name(0), python=sys.version.split()[0])
    print(f"GPU physical {card} / logical cuda:0, PCI {bus}, idle {used} MiB", flush=True)
    return environment


def init_options():
    front = Path("/data/cjm/datasets/logs/gspr_joint_full_v1_seed20260907_20260907_161155")
    clean = chosen("OPV_CLEAN", "/data/scd/datasets/opv2v_official_data_dumping")
    development = chosen("OPV_DEV_WEATHER", "/data/new_disk/opv2v-physics-fixed-v1")
    test = Path(os.environ.get("OPV_TEST_WEATHER", "/data/new_disk/opv2v-w")).resolve()
    weight = chosen("OPV_BASE_WEIGHT", front / "net_best_validation.pth")
    config = chosen("OPV_BASE_CONFIG", weight.parent / "config.yaml")
    output = Path(os.environ["OPV_RUN"]).expanduser()
    if not output.is_absolute():
        raise ValueError("Set OPV_RUN to an absolute directory")
    output = output.resolve()
    for source in (ROOT, clean, development, test, config.parent, weight.parent):
        if output == source or output in source.parents or source in output.parents:
            raise ValueError(f"Output is not separate from input path {source}")
    return output, clean, development, test, weight, config


def workflow(mode, options, package, machine):
    from opv2vw_a1_verify.core import aligned, base_state, fit, smoke
    from opv2vw_a1_verify.results import evaluate_group, report
    from opencood.hypes_yaml.yaml_utils import load_yaml
    import numpy as np
    import shapely

    root, clean, development, test, weight, config = options
    hypes = load_yaml(str(config))
    if (hypes["model"]["core_method"] != "point_pillar_gspr_attfuse"
            or hypes["fusion"]["core_method"] != "IntermediateFusionDataset"
            or hypes["preprocess"]["args"]["max_points_per_voxel"] != 32
            or hypes["postprocess"]["order"] != "hwl"):
        raise ValueError("Expected historical LiDAR-only OPV2V GSPR configuration")
    if hash_file(weight) != CFG["base_sha256"]:
        raise ValueError(f"Wrong GSPR starting weight: expected SHA256 {CFG['base_sha256']}")
    for name in ("weather_augmentation", "wild_setting"):
        hypes.pop(name, None)
    hypes["train_params"]["max_cav"] = 5
    dev = {}
    for split, count, scenes in (("train", 6374, CFG["train_scenes"]),
                                  ("validate", 1980, CFG["validation_scenes"])):
        clean_split = (clean / split).resolve(strict=True)
        roots = {w: clean_split if w == "clean" else (development / w / split).resolve(strict=True)
                 for w in WEATHERS}
        dev[split] = aligned(hypes, roots, (clean_split,), split, count, scenes)
    training, train_keys, train_sig = dev["train"]
    validation, valid_keys, val_sig = dev["validate"]
    scenes = [{scene for scene, _ in keys} for keys in (train_keys, valid_keys)]
    test_scenes = {path.name for path in (clean / "test").iterdir() if path.is_dir()}
    if scenes[0] & scenes[1] or (scenes[0] | scenes[1]) & test_scenes:
        raise ValueError("Development and Clean test scene split leaks")
    train_contract = dict(protocol=CFG, source=package, weight=str(weight), weight_sha256=CFG["base_sha256"],
        config=str(config), config_sha256=hash_file(config), machine=machine,
        environment=dict(numpy=np.__version__, shapely=shapely.__version__),
        train=train_sig, validation=val_sig)
    bind(root / "CONTRACT.json", train_contract)
    train_id = fingerprint(train_contract)
    state = base_state(weight)
    smoke_file = root / "SMOKE.json"
    if smoke_file.exists():
        if read(smoke_file)["contract"] != train_id:
            raise ValueError("Smoke result belongs to another run")
    else:
        save(smoke_file, dict(contract=train_id, **smoke(hypes, state, training, validation)))
        print("SMOKE_COMPLETE", flush=True)
    if mode == "smoke":
        return
    models, histories = {}, {}
    for arm in ("A0", "A1"):
        models[arm], histories[arm] = fit(root, arm, hypes, state, training, train_id)
    if any(any(a[k] != b[k] for k in ("schedule", "counts", "updates"))
           for a, b in zip(histories["A0"], histories["A1"])):
        raise ValueError("Matched experiments consumed different training schedules")
    weights = {a: rows[-1]["sha256"] for a, rows in histories.items()}
    bind(root / "SELECTED.json", dict(epoch=CFG["epochs"], rule="fixed before evaluation",
                                     weights=weights, contract=train_id))
    _, clean_val = evaluate_group(root / "validation_clean", validation["clean"], valid_keys, models, weights, train_id)
    clean_test = (clean / "test").resolve(strict=True)
    roots = {w: clean_test if w == "clean" else (test / w / "test").resolve(strict=True) for w in WEATHERS}
    tests, keys, signatures = aligned(hypes, roots, (clean_test,), "test", CFG["test_frames"], CFG["test_scenes"])
    if {scene for scene, _ in keys} != test_scenes:
        raise ValueError("Official test scene inventory changed")
    test_contract = dict(train=train_id, weights=weights, inventory=signatures)
    bind(root / "TEST_CONTRACT.json", test_contract)
    identity = fingerprint(test_contract)
    if receipt(root, identity, ("FINAL_RESULTS.json", "FINAL_REPORT.md")):
        return
    results, reference = {}, None
    for weather in WEATHERS:
        rows, results[weather] = evaluate_group(root / "test" / weather, tests[weather], keys,
                                               models, weights, identity, reference)
        if weather == "clean":
            reference = [r["gt_key"] for r in rows]
    report(root, identity, results, clean_val, histories)
    print(f"COMPLETE {root / 'FINAL_REPORT.md'}", flush=True)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "all"))
    args = parser.parse_args()
    card = int(os.environ["ROCR_VISIBLE_DEVICES"])
    if not 0 <= card < 8 or os.environ.get("PYTHONHASHSEED") != str(CFG["seed"]):
        raise ValueError("Use run_all.sh with one physical GPU index")
    package = verify_package()
    options = init_options()
    root = options[0]
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as run_lock, (
            Path("/tmp") / f"opv2vw-a1-{os.getuid()}-gpu-{card}.lock").open("a") as gpu_lock:
        for lock in (run_lock, gpu_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "CONTRACT.json").exists() and any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Choose a new output directory for the first launch")
        machine = gpu_card(card)
        sys.path[:0] = [str(ROOT / "gspr_ggca"), str(ROOT / "opv2v_gspr_a1")]
        machine["native"] = native()
        workflow(args.mode, options, package, machine)


if __name__ == "__main__":
    main()
