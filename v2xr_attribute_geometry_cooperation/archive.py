"""Archive all verified I reports, receipts, raw batches, frame records and logs."""
import os
import tarfile
from datetime import datetime, timezone

from .common import JOBS, WEATHER, checked, digest, read, require, source_id
from .interventions import arms
from .historical import checked_training


def pack(root):
    index = read(root / "REPORT_INDEX.json")
    required = {f"evaluation/{job}/{epoch:02d}/{scope}/{weather}"
                for job in JOBS for epoch, scope in ((0,"initial"),(3,"pilot"),(6,"full")) for weather in WEATHER}
    if not index["evidence_complete"] or not index["mechanism_complete"] or index["evaluation"].keys() != required:
        raise ValueError("All four model groups, initial/pilot/full frames and frozen arms are required")
    contract = read(root / "RUN_CONTRACT.json")
    if not checked(root / "preflight") or contract["source"] != index["source"] or index["source"] != source_id():
        raise ValueError("Report, preflight and run source identities differ")
    for stage in ("train", "smoke"):
        for job in JOBS:
            folder = root / stage / job
            mark = checked_training(folder, contract, stage, job)
            if mark is None:
                raise ValueError(f"Missing sealed {stage} for {job}")
            count = 2 if stage == "smoke" else 6
            required_training = {f"epochs/{i:02d}/{file}" for i in range(1, count+1)
                                 for file in ("EPOCH.json", "batches.json.gz", "weights.pth", "state.pth")}
            if not required_training <= mark["outputs"].keys():
                raise ValueError(f"Missing raw batches or checkpoints in {folder}")
    for name, sha in index["files"].items():
        require(root / name, sha)
    for folder, sha in index["evaluation"].items():
        _, job, _, scope, _ = folder.split("/")
        path = root / folder
        require(path / "COMPLETE.json", sha)
        mark = checked(path)
        if mark is None:
            raise ValueError(f"Missing sealed validation {path}")
        request = read(path / "CONTRACT.json")["request"]
        indices = list(range(829)) if scope == "full" else contract["pilot"]
        if (request["source"] != contract["source"]
                or set(request["arms"]) != set(arms(job, scope)) or request["indices"] != indices
                or not {f"frames/{i:04d}.json.gz" for i in indices} <= mark["outputs"].keys()):
            raise ValueError(f"Missing frozen arm or raw frames in {folder}")
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    destination = root / "archives"
    destination.mkdir(exist_ok=True)
    target = destination / f"v2xr-attribute-geometry-cooperation-results-{version}.tar.gz"
    partial = target.with_suffix(".partial")
    # Weights and complete optimizer snapshots remain on the server and can be included explicitly.
    include_weights = os.environ.get("I_PACK_CHECKPOINTS") == "1"
    archive_root = target.name.removesuffix(".tar.gz")
    with tarfile.open(partial, "x:gz", compresslevel=3) as bundle:
        for item in sorted(root.rglob("*")):
            relative = item.relative_to(root)
            if (not item.is_file() or item.is_symlink() or relative.parts[0] == "archives"
                    or item.name == ".lock" or item.suffix in (".partial",".tmp")
                    or (not include_weights and item.suffix == ".pth")):
                continue
            bundle.add(item, arcname=f"{archive_root}/{relative.as_posix()}", recursive=False)
    os.replace(partial, target)
    sha = digest(target)
    target.with_suffix(".gz.sha256").write_text(f"{sha}  {target.name}\n", encoding="ascii", newline="\n")
    print(target, flush=True)
