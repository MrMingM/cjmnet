"""Atomic experiment contracts; inputs and source hashes are independent of Git."""
import os
from pathlib import Path

from gspr_stage2_supervision_validation.common import (
    bound,
    checked,
    digest,
    identity,
    identity_file,
    lock,
    protect,
    read,
    require,
    seal,
    write,
)

__all__ = ["bound", "checked", "digest", "identity", "lock", "read", "require", "seal", "write"]
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GROUPS = ("M0", "M1", "M2", "M3")
WEATHER = ("clean", "fog", "snow")


def paths():
    logs = Path.home() / "cjm_logs"
    old = Path(os.environ.get("GEC_OUT", logs / "gspr_evidential_geometry_cooperation_v2")).resolve()
    default = logs / "gspr_stage2_supervision_validation"
    for audit in (
        old / "preflight/PREFLIGHT.json",
        logs / "gspr_evidential_geometry_cooperation/preflight/PREFLIGHT.json",
    ):
        if audit.is_file():
            default = Path(read(audit)["eval_folder"]).parents[1]
            break
    p4 = Path(os.environ.get("M03_P4_ROOT", os.environ.get("GEC_P4_ROOT", default))).resolve()
    root = Path(os.environ.get("M03_OUT", logs / HERE.name)).resolve()
    protect(
        root,
        [REPO, p4, old, logs / "gspr_d1_observability_repair", logs / "gspr_evidential_geometry_cooperation"],
    )
    manifest = root / "SOURCE_SHA256.json"
    if manifest.is_file() and read(manifest) != read(HERE / "SOURCE_SHA256.json"):
        raise ValueError(f"Existing output belongs to another source version: {root}")
    if root.exists() and not manifest.is_file():
        unexpected = {p.name for p in root.iterdir()} - {"run_all.log", "launcher.log", ".supervisor"}
        if unexpected:
            raise ValueError(f"Choose an independent output directory: {root}")
    return root, p4


def source_id():
    pins = read(HERE / "SOURCE_SHA256.json")
    own = {
        p.relative_to(REPO).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p.suffix in (".json", ".md", ".py", ".sh") and p.name != "SOURCE_SHA256.json"
    }
    if own != set(pins["files"]):
        raise ValueError("Experiment package inventory differs")
    for name, sha in (pins["files"] | pins["dependencies"]).items():
        if identity_file(REPO / name) != sha:
            raise ValueError(f"Changed source {name}")
    return identity(pins)


def student_input(native, device):
    # Detection GT and teacher tensors never enter the forward interface.
    ego = native["ego"]
    return dict(
        processed_lidar={k: v.to(device) for k, v in ego["processed_lidar"].items()},
        record_len=ego["record_len"].to(device),
    )
