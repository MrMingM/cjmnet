"""Separate run output, pinned source and historical contracts."""
import os
from pathlib import Path

from gspr_center_reconstruction_r0r3.common import cohort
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
GROUPS = ("R4", "R5", "R6")
TASKS = ("D-R2", *GROUPS)
WEATHER = ("clean", "fog", "snow")
__all__ = [
    "bound",
    "checked",
    "cohort",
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

    def get(k, d):
        return Path(os.environ.get(k, d)).expanduser().resolve()

    root = get("ATTR_OUT", logs / HERE.name)
    prior = get("ATTR_R03_ROOT", logs / "gspr_center_reconstruction_r0r3")
    m03 = get("ATTR_M03_ROOT", logs / "gspr_observation_guided_center_reconstruction")
    protect(root, [REPO, prior, m03, logs / "gspr_center_reconstruction_mechanism_c"])
    return root, prior, m03


def source_id():
    pins = read(HERE / "SOURCE_SHA256.json")
    actual = {
        p.relative_to(REPO).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json", ".sh", ".md") and p.name != "SOURCE_SHA256.json"
    }
    if actual != set(pins):
        raise ValueError("Attribution source inventory differs")
    for name, sha in pins.items():
        if identity_file(REPO / name) != sha:
            raise ValueError(f"Changed attribution source {name}")
    return identity(pins)


def setup_at(root):
    if not checked(root / "preflight"):
        raise ValueError("Missing attribution preflight")
    s = read(root / "preflight/RUN_CONTRACT.json")
    if s["source"] != source_id():
        raise ValueError("Source differs from this run contract")
    return s
