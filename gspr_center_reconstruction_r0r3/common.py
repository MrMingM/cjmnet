"""Source and result identities. Server execution uses content hashes."""
import os
from pathlib import Path

from gspr_observation_guided_center_reconstruction.common import student_input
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GROUPS = ("R0", "R1", "R2", "R3")
WEATHER = ("clean", "fog", "snow")
__all__ = [
    "bound",
    "checked",
    "digest",
    "identity",
    "lock",
    "protect",
    "read",
    "require",
    "seal",
    "student_input",
    "write",
]


def paths():
    logs = Path.home() / "cjm_logs"
    out = Path(os.environ.get("R_OUT", logs / HERE.name)).expanduser().resolve()
    m03 = (
        Path(os.environ.get("R_M03_ROOT", logs / "gspr_observation_guided_center_reconstruction"))
        .expanduser()
        .resolve()
    )
    c14 = (
        Path(os.environ.get("R_C14_ROOT", logs / "gspr_center_reconstruction_mechanism_c"))
        .expanduser()
        .resolve()
    )
    protect(out, [REPO, m03, c14])
    return out, m03, c14


def source_id():
    pins = read(HERE / "SOURCE_SHA256.json")
    actual = {
        p.relative_to(REPO).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p.suffix in (".json", ".md", ".py", ".sh") and p.name != "SOURCE_SHA256.json"
    }
    if actual != set(pins):
        raise ValueError("R0–R3 source inventory differs")
    for name, sha in pins.items():
        if identity_file(REPO / name) != sha:
            raise ValueError(f"R0–R3 source hash differs: {name}")
    return identity(pins)


def setup_at(root):
    if not checked(root / "preflight"):
        raise ValueError("Missing sealed R0–R3 preflight")
    setup = read(root / "preflight/RUN_CONTRACT.json")
    if setup["source"] != source_id():
        raise ValueError("R0–R3 source changed after preflight")
    return setup


def cohort(ds, history, config):
    subset, _, _ = ds.choose()
    if (
        [list(ds.keys[i]) for i in subset] != history["frames"]
        or ds.pins != history["fixed"]
        or len(ds.keys) != config["validation_frames"]
    ):
        raise ValueError("Historical validation roster or fixed truth identity changed")
    for ids, expected in (
        (subset, config["pilot_targets"]),
        (range(len(ds.keys)), config["validation_targets"]),
    ):
        if sum(len(ds.frames[i]["conditions"]["clean"]["final_gt"]) for i in ids) != expected:
            raise ValueError("Fixed sunny truth count differs")
    return subset
