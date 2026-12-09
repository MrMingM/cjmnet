"""Versioning and reporting primitives shared by all jobs."""
import csv
import io
import os
from pathlib import Path

from scorw_diagnostics.core import text
from gspr_stage2_supervision_validation.common import (
    bound, checked, digest, identity, identity_file, lock, protect, read, require, seal, write,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TASKS = ("J2", "J3", "J4", "J0")
WEATHER = ("clean", "fog", "snow")


def locations():
    home = Path.home() / "cjm_logs"
    root, m03, attr = (
        Path(os.environ.get(k, home / n)).expanduser().resolve()
        for k, n in (
            ("J_OUT", HERE.name),
            ("J_M03_ROOT", "gspr_observation_guided_center_reconstruction"),
            ("J_ATTR_ROOT", "gspr_center_reconstruction_attribution"),
        )
    )
    protect(root, [REPO, m03, attr])
    if os.environ.get("J_J0_RESULT_ROOT"):
        protect(root, [Path(os.environ["J_J0_RESULT_ROOT"]).expanduser()])
    marker = root / "SOURCE_SHA256.json"
    if marker.is_file():
        if read(marker) != read(HERE / "SOURCE_SHA256.json"):
            raise ValueError(f"Output already belongs to a different source version: {root}")
    elif root.is_dir() and {p.name for p in root.iterdir()} - {"run_all.log", "launcher.log", ".supervisor"}:
        raise ValueError(f"Choose an independent output folder: {root}")
    return root, m03, attr


def source_id():
    pins = read(HERE / "SOURCE_SHA256.json")
    ours = {
        p.relative_to(REPO).as_posix() for p in HERE.rglob("*")
        if p.is_file() and p.suffix in (".py", ".md", ".json", ".sh") and p.name != "SOURCE_SHA256.json"
    }
    if ours != set(pins["files"]):
        raise ValueError("J source inventory differs from delivery")
    changed = [n for n, sha in (pins["files"] | pins["dependencies"]).items()
               if not (REPO / n).is_file() or identity_file(REPO / n) != sha]
    if changed:
        raise ValueError("Missing or changed source: " + ", ".join(changed))
    return identity(pins)


def setup_at(root, job):
    folder = root / "preflight" / ("J0" if job == "J0" else "matched")
    if not checked(folder):
        raise ValueError(f"Missing committed preflight: {folder}")
    setup = read(folder / "RUN_CONTRACT.json")
    if setup["source"] != source_id():
        raise ValueError("Source differs from run contract")
    return setup


def csv_report(path, rows):
    rows = list(rows)
    names = list(dict.fromkeys(k for row in rows for k in row))
    dest = io.StringIO(newline="")
    if names:
        writer = csv.DictWriter(dest, names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text(path, dest.getvalue())
