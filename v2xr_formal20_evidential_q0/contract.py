"""Source, immutable input receipts, and frame storage."""
import ast
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from v2xr_formal20_evidential_phase2.contract import safe, require, validate_output
from v2xr_formal20_evidential_phase2.evidence import records
from v2xr_formal20_geometry_cooperation.contract import digest, identity, read, text_digest, write

__all__ = ("safe", "require", "digest", "identity", "read", "write")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
P2 = "v2xr_formal20_evidential_phase2"
PROTOCOL = read(HERE / "q0_protocol.json")
WEATHER = PROTOCOL["weathers"]
SEEDS = tuple(PROTOCOL["seeds"])
POLICIES = ("F", "F_global", "O", "O*")
LEVELS = (.3, .5, .7)


def sources():
    return {p.relative_to(REPO).as_posix(): p for p in HERE.iterdir()
            if p.suffix in {".py", ".json", ".md", ".sh"} and p.name != "SOURCE_SHA256.json"}


def source_id():
    manifest = read(safe(HERE, "SOURCE_SHA256.json"))
    require(set(sources()) == set(manifest["files"]), "Q0 source inventory differs")
    for file, sha in (manifest["files"] | manifest["dependencies"]).items():
        require(text_digest(safe(REPO, file)) == sha, f"Source hash differs: {file}")
    require(identity(read(safe(REPO, P2, "SOURCE_SHA256.json"))) == PROTOCOL["phase2_source"],
            "Q0 is bound to a different Phase 2 source")
    return identity(manifest)


def paths():
    from v2xr_conditional_task_utility.common import locations

    home = (Path.home() / "cjm_logs").resolve()
    root = Path(os.environ.get("Q0_OUT", home / HERE.name)).expanduser()
    phase2 = Path(os.environ.get("PHASE2_RO", home / P2)).expanduser()
    for path in (root, phase2):
        require(path.is_absolute() and path.resolve() == path, f"Expected canonical absolute path: {path}")
    protection = [phase2, REPO, *locations().values()]
    for base in (home, Path("/data/new_disk/cjm_logs").resolve()):
        protection.extend(path.resolve() for path in base.glob("*") if path.resolve() != root)
    for path in protection:
        require(path != root and path not in root.parents and root not in path.parents,
                f"Q0 output overlaps {path}")
    validate_output(root)
    return root, phase2


def external(root, value):
    p = Path(value)
    require(p.is_absolute() and p.resolve() == p and p != root and root not in p.parents and
            p not in root.parents, f"Invalid linked or overlapping historical input: {p}")
    return p


def historical_row(root, phase2, history, seed):
    task = f"G0_norecenter_{seed}"
    if seed == "a":
        phase1 = external(root, os.environ.get("Q0_PHASE1_RUN", history["phase1_run"]))
        folder = safe(phase1, task)
        run = read(safe(phase1, "RUN_CONTRACT.json"))
        run_id = identity(run)
        require(run_id == history["contract"] and run["source"] == history["phase1_source"],
                "Unexpected actual Phase 1 identity")
        ledger = safe(phase1, "domains", run["protocol"]["jobs"][task]["domain"], "epochs", "20.json")
    else:
        domain = safe(phase2, "runs", "norecenter_b")
        run = read(safe(domain, "RUN_CONTRACT.json"))
        run_id = identity(run)
        require(run["source"] == PROTOCOL["phase2_source"] and run["history"] == identity(history)
                and run["tasks"] == [task], "Unexpected actual Phase 2 contract")
        require(read(safe(domain, "COMPLETE.json")) == dict(contract=run_id, tasks=[task], epochs=20),
                "Phase 2 b domain incomplete")
        folder = safe(domain, task)
        ledger = safe(domain, "epochs", "20.json")
    row = read(ledger)
    complete_path = safe(folder, "COMPLETE.json")
    complete = read(complete_path)
    committed = row["tasks"][task]
    task_contract = identity([run_id, task])
    require(row["epoch"] == committed["epoch"] == complete["epoch"] == 20 and row["contract"] == run_id
            and committed["updates"] == 1010 and complete["updates"] == 20200 and complete["task"] == task
            and committed["contract"] == complete["contract"] == task_contract,
            f"Incomplete or inconsistent e20 ledger: {task}")
    eval_dir = external(root, os.environ.get(f"Q0_EVAL_{seed.upper()}", safe(folder, "evaluation", "20")))
    weight = external(root, os.environ.get(f"Q0_WEIGHTS_{seed.upper()}", safe(folder, "weights_20.pth")))
    metric_path = safe(eval_dir, "METRICS.json")
    metric = read(metric_path)
    require(digest(weight) == committed["weight_file_sha"] and digest(metric_path) == complete["metrics_sha"],
            f"Frozen weight or metric file differs: {task}")
    if seed == "a":
        sealed = history["tasks"][task]
        require(sealed["weight_sha"] == committed["weight_file_sha"]
                and sealed["model_sha"] == committed["model_sha"] and sealed["metrics_sha"] == complete["metrics_sha"],
                "Historical a e20 differs from the Phase 2 verification of Phase 1")
    require(metric["epoch"] == 20 and metric["full"] and metric["contract"] == task_contract and
            metric["state_before"] == metric["state_after"] == metric["model_sha"] == committed["model_sha"],
            f"Historical state does not bind to evaluation: {task}")
    return dict(task=task, weights=str(weight), weight_sha=committed["weight_file_sha"], eval=str(eval_dir),
                metrics_sha=complete["metrics_sha"], model_sha=committed["model_sha"],
                ledger=str(ledger), ledger_sha=digest(ledger), complete=str(complete_path),
                complete_sha=digest(complete_path), runtime_source=run["source"])


def inputs(root, phase2, source, thorough=False):
    history_path = safe(phase2, "PHASE1_VERIFIED.json")
    history = read(history_path)
    require(history["status"] == "VERIFIED" and history["source"] == PROTOCOL["phase2_source"],
            f"Expected the known Phase 2 history receipt: {history_path}")
    runtime = external(root, history["paths"]["runtime"])
    pins = read(safe(REPO, "v2xr_official_repro", "UPSTREAM.json"))["files"]
    runtime_checks = history["runtime"] | {name: pins[name] for name in (
        "opencood/utils/box_utils.py", "opencood/utils/common_utils.py")}
    for file, expected in runtime_checks.items():
        require(digest(safe(runtime, file)) == expected, f"Runtime SHA differs: {file}")
    selected = {seed: historical_row(root, phase2, history, seed) for seed in SEEDS}
    receipt = dict(status="VERIFIED", source=source, phase2=str(phase2), history_sha=digest(history_path),
                   runtime=str(runtime), runtime_checks=runtime_checks, seeds=selected)
    if not thorough:
        require(read(safe(root, "INPUT.json")) == receipt, "Run verify-input to bind these immutable inputs")
        return receipt, history

    import torch
    # Reuse the pinned tensor hashing function without importing the GPU model stack.
    source_file = safe(REPO, "v2xr_formal20_geometry_cooperation", "models.py")
    functions = ast.parse(source_file.read_bytes(), filename=str(source_file))
    tensor_hash = next(n for n in functions.body if isinstance(n, ast.FunctionDef) and n.name == "tensors_sha")
    namespace = {"torch": torch, "sha256": sha256}
    exec(compile(ast.Module(body=[tensor_hash], type_ignores=[]), str(source_file), "exec"), namespace)
    tensors_sha = namespace["tensors_sha"]
    fixed = {}
    for seed, value in selected.items():
        state = torch.load(value["weights"], map_location="cpu", weights_only=True)
        require(tensors_sha(state) == value["model_sha"], f"Frozen CPU weight tensors differ: {seed}")
        del state
        folder = Path(value["eval"])
        metric = read(safe(folder, "METRICS.json"))
        for weather in WEATHER:
            expected = metric["weather"][weather]["scores"]["Full"]
            require(set(expected) == set(POLICIES) and all(set(v) == {str(t) for t in LEVELS} for v in expected.values())
                    and expected["F"]["0.7"]["gt"] == PROTOCOL["fixed_gt"], f"Missing native AP evidence {seed}/{weather}")
            count = 0
            for row in records(folder, weather, metric):
                key = row["index"]
                checksum = identity([row["frame"], row["fixed_gt"]])
                require(fixed.setdefault(key, checksum) == checksum, f"Fixed roster or GT differs at frame {key}")
                count += len(row["fixed_gt"])
            require(count == PROTOCOL["fixed_gt"], f"Historical fixed GT count differs: {seed}/{weather}")
            print(f"VERIFY {seed}/{weather} 829 frames, {count} fixed GT", flush=True)
    write(safe(root, "INPUT.json"), receipt)
    return receipt, history


def frame_dir(root, seed, weather, index):
    return safe(root, "captures", seed, weather, f"{index:04d}")


def historical_frame(value, metric, weather, index):
    folder = Path(value["eval"])
    path = safe(folder, weather, "frames", f"{index:04d}.json")
    require(digest(path) == metric["weather"][weather]["frames"][str(index)], f"Changed frame: {path}")
    saved = read(path)
    require(saved["sha"] == identity(saved["record"]), f"Changed historical record: {path}")
    return saved["record"]


def save_arrays(path, values):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".array-", delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def frame_receipt(folder, key):
    proof = read(safe(folder, "FRAME.json"))
    require(proof["key"] == key, f"Changed frame input: {folder}")
    require(set(proof["parts"]) == {"candidates.npz", "geometry.json"}, f"Missing frame artifacts: {folder}")
    for name, sha in proof["parts"].items():
        require(digest(safe(folder, name)) == sha, f"Changed frame artifact: {folder}/{name}")
    return proof
