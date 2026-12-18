"""Source identity, path isolation and input-chain invariants."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import stat

from v2xr_formal20_geometry_cooperation.contract import digest as digest, write as write
from v2xr_formal20_geometry_cooperation.contract import identity, read, text_digest
from v2xr_formal20_evidential_pipeline.contract import lock as lock
from v2xr_formal20_evidential_pipeline.contract import require, within

__all__ = ("digest", "write", "lock")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROTOCOL = read(HERE / "protocol.json")
JOBS = PROTOCOL["jobs"]
WEATHER = ("clean", "fog", "snow")
FIELDS = ("common_input_sha", "sensor_sha")
POLICIES = ("F", "F_global", "O", "O*")
LEVELS = ("0.3", "0.5", "0.7")
A1_A, A1_B = (f"G0_norecenter+A1_{seed}" for seed in ("a", "b"))
MAIN = tuple(k for k, spec in JOBS.items() if spec["scope"] != "a1")


def now():
    return datetime.now(timezone.utc).isoformat()


def safe(root, *parts):
    path = root.joinpath(*parts)
    require(path.resolve() == path and within(path, root)
            and not any(part == ".." for part in path.parts), f"Escaping or linked path: {path}")
    return path


def paths():
    from v2xr_conditional_task_utility.common import locations as dataset_locations

    home = (Path.home() / "cjm_logs").resolve()
    locations = {
        "phase1": Path(os.environ.get("PHASE1_RO", home / "v2xr_formal20_evidential_pipeline")).expanduser(),
        "batch1": Path(os.environ.get("FORMAL20_B1_RO",
                                      home / "v2xr_formal20_geometry_cooperation_shared_gpu" / "batch1")).expanduser(),
        "out": Path(os.environ.get("PHASE2_OUT", home / HERE.name)).expanduser(),
    }
    for key, path in locations.items():
        require(path.is_absolute() and path.resolve() == path, f"{key} must be absolute and canonical: {path}")
    a, b, root = (locations[k] for k in ("phase1", "batch1", "out"))
    require(not (within(a, b) or within(b, a)), "Historical roots overlap")
    for protected in (a, b.parent, REPO, *dataset_locations().values()):
        require(not (within(root, protected) or within(protected, root)), f"Output overlaps {protected}")
    for base in (home, Path("/data/new_disk/cjm_logs").resolve()):
        for known in base.glob("*"):
            known = known.resolve()
            if known != root:
                require(not (within(root, known) or within(known, root)), f"Output overlaps {known}")
    return root, a, b


def validate_output(root):
    # Python/torch helpers perform several internal writes through paths we supply.
    # Audit existing descendants before those helpers can follow a link.
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(directory) / name
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                # An independent domain may have just promoted an atomic temporary file.
                continue
            require(not stat.S_ISLNK(metadata.st_mode) and not getattr(path, "is_junction", lambda: False)(),
                    f"Unexpected output link: {path}")
            require(stat.S_ISDIR(metadata.st_mode) or (stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1),
                    f"Unexpected output object or hard link: {path}")


def sources():
    return {p.relative_to(REPO).as_posix(): p for p in HERE.iterdir()
            if p.is_file() and p.suffix in {".py", ".sh", ".json", ".md"} and p.name != "SOURCE_SHA256.json"}


def verify_source():
    manifest = read(safe(HERE, "SOURCE_SHA256.json"))
    require(set(sources()) == set(manifest["files"]), "Phase 2 source inventory differs")
    require(manifest["phase1_source"] == PROTOCOL["phase1_source"], "Wrong Phase 1 source binding")
    for name, sha in (manifest["files"] | manifest["dependencies"]).items():
        require(text_digest(safe(REPO, name)) == sha, f"Source SHA differs: {name}")
    p1 = read(safe(REPO, "v2xr_formal20_evidential_pipeline", "SOURCE_SHA256.json"))
    old = read(safe(REPO, "v2xr_formal20_geometry_cooperation", "SOURCE_SHA256.json"))
    require(identity(p1) == PROTOCOL["phase1_source"] and identity(old) == PROTOCOL["batch1_source"],
            "Historical source manifests changed")
    return identity(manifest)


def expect_sha(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"Invalid digest: {value}")
    return value


def inputs(row):
    return {field: expect_sha(row[field]) for field in FIELDS}


def accept_inputs(tasks, rows, epoch, history, preflight):
    require(set(tasks) == set(rows), "Unmatched domain proposal roster")
    for task in tasks:
        row, spec = rows[task], JOBS[task]
        require(row["epoch"] == epoch and row["updates"] == PROTOCOL["updates"], f"Wrong epoch budget: {task}")
        expected = history["epochs"][spec["seed"]][str(epoch)] if spec["scope"] != "l4dr" else inputs(rows[tasks[0]])
        require(inputs(row) == expected, f"Packed input mismatch: {task}/{epoch}")
        expected_plan = preflight["request_plans"][spec["seed"]][str(epoch)]
        require(row["request_plan_sha"] == expected_plan, f"Outer request plan changed: {task}/{epoch}")
        if spec["scope"] == "l4dr":
            require(row["request_weather_sha"] == rows[tasks[0]]["request_weather_sha"],
                    f"L4DR fallback/weather mismatch: {task}/{epoch}")


def domain_for(root, task):
    return safe(root, "runs", JOBS[task]["domain"])
