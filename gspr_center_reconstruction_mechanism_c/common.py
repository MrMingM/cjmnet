"""Independent output and source contracts."""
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TASKS = ("C1", "C2", "C3", "C4")
WEATHER = ("clean", "fog", "snow")

__all__ = ["bound", "checked", "digest", "identity", "lock", "protect", "read", "require", "seal", "write"]


def paths():
    logs = Path.home() / "cjm_logs"
    old = Path(os.environ.get("C_M03_ROOT", logs / "gspr_observation_guided_center_reconstruction")).resolve()
    out = Path(os.environ.get("C_OUT", logs / HERE.name)).resolve()
    protect(out, [old, REPO])
    return out, old


def source_id():
    pins = read(HERE / "SOURCE_SHA256.json")
    current = {
        p.relative_to(REPO).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json", ".md", ".sh") and p.name != "SOURCE_SHA256.json"
    }
    if current != set(pins["files"]):
        raise ValueError("Diagnostic source inventory differs")
    for name, sha in pins["files"].items():
        if identity_file(REPO / name) != sha:
            raise ValueError(f"Diagnostic source changed: {name}")
    return identity(pins)


def arms(task, variant, weather):
    if task == "C1":
        return {f"C1-{i}": dict(threshold=t) for i, t in enumerate((None, 0.05, 0.10, 0.20, 0.35, 0.50))} | {
            "C1-O": dict(oracle=True),
        }
    if task == "C2":
        plan = {
            "C2-0": {},
            "C2-1": dict(normalized=True),
            "C2-2": dict(spatial=True),
            "C2-3": dict(normalized=True, spatial=True),
        }
        if (variant, weather) == ("M2", "snow"):
            plan |= {"C2-S0": dict(safety=True), "C2-S1": dict(safety=True, normalized=True)}
        return plan
    if task == "C4":
        return {f"C4-{i}": dict(protection=i) for i in range(4)}
    return {"C3-0": {}}


def variants(task):
    return ("M3",) if task == "C4" else ("M2", "M3")
