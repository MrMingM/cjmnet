"""Bind new outputs with source hashes and the historical D1 checkpoint receipt."""
import os
from pathlib import Path

from v2xr_conditional_task_utility import common as d
from v2xr_ctu_failure_diagnostics.common import ORIGINAL, original, receipt
from v2xr_conditional_task_utility.common import bound, checked, digest, identity, identity_file, lock, read, require, seal, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
JOBS = ("G0", "G1", "G2", "G3")
WEATHER = d.WEATHER
SUFFIXES = {".py", ".json", ".md", ".sh"}


def locations():
    old = Path(os.environ.get("G_D_ROOT", d.locations()["output"])).expanduser().resolve()
    root = Path(os.environ.get("G_OUT", Path.home() / "cjm_logs" / HERE.name)).expanduser().resolve()
    previous = [base / name for base in (Path.home() / "cjm_logs", Path("/data/new_disk/cjm_logs"))
                for name in ("v2xr_ctu_failure_diagnostics", "v2xr_conditional_task_utility",
                             "gspr_final_geometry_selection", "gspr_observation_guided_center_reconstruction")]
    d.protect(root, [REPO, old, *previous])
    return root, old


def source_id():
    manifest = read(HERE / "SOURCE_SHA256.json")
    actual = {p.relative_to(REPO).as_posix() for p in HERE.rglob("*")
              if p.is_file() and p.suffix in SUFFIXES and p != HERE / "SOURCE_SHA256.json"}
    if actual != manifest["files"].keys() or d.source_id() != ORIGINAL:
        raise ValueError("Unexpected G or archived D source inventory")
    for name, sha in (manifest["files"] | manifest["extra_dependencies"]).items():
        if identity_file(REPO / name) != sha:
            raise ValueError(f"G source SHA-256 differs: {name}")
    return identity(manifest)


def old_checkpoint(old, info):
    train = old / "train/D1"
    mark, request = receipt(train)
    stem = "epochs/10/"
    member = stem + "weights.pth"
    weight = train / member
    sha = mark["outputs"][member]
    require(weight, sha)
    require(train / (stem + "EPOCH.json"), mark["outputs"][stem + "EPOCH.json"])
    row = read(train / (stem + "EPOCH.json"))
    if (request["job"] != "D1" or request["contract"] != identity(info)
            or request["source"] != ORIGINAL or row["contract"] != mark["contract"]
            or row["epoch"] != 10 or row["hashes"]["weights.pth"] != sha):
        raise ValueError("D1 epoch-10 checkpoint disagrees with the sealed training contract")
    return {"path": str(weight), "sha256": sha, "epoch": 10, "source": ORIGINAL,
            "training_contract": mark["contract"], "train_epoch_sha256": mark["outputs"][stem + "EPOCH.json"]}


def setup(root, old, verify_source=True):
    if not checked(root / "preflight"):
        raise ValueError("Missing the sealed G preflight")
    contract = read(root / "preflight/RUN_CONTRACT.json")
    if (verify_source and source_id() != contract["source"]) or str(old) != contract["historical_root"]:
        raise ValueError("Run source or D input root changed")
    info = d.setup(old)
    if identity(info) != contract["data_contract"]:
        raise ValueError("Historical data contract changed")
    for p, sha in contract["runtime_files"].items():
        require(Path(info["paths"]["runtime"]) / p, sha)
    return info, contract


def restore_common(model, checkpoint):
    import torch

    path = checkpoint["path"]
    require(path, checkpoint["sha256"])
    result = model.shared.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"Incomplete D1 loading: {result}")
