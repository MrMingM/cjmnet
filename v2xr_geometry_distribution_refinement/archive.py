"""Archive all verified H reports, receipts, raw batches, frame records and logs."""
import os
import tarfile
from datetime import datetime, timezone

from .common import JOBS, WEATHER, checked, digest, identity, read, require
from .interventions import arms
from .source_lineage import checked_training, provenance, reporting_source, runs


def pack(root):
    index = read(root / "REPORT_INDEX.json")
    required = {f"evaluation/{job}/{epoch:02d}/{scope}/{weather}"
                for job in JOBS for epoch, scope in ((0,"initial"),(3,"pilot"),(6,"full")) for weather in WEATHER}
    if not index["evidence_complete"] or index["evaluation"].keys() != required:
        raise ValueError("All four model groups, initial/pilot/full frames and frozen arms are required")
    contract = read(root / "RUN_CONTRACT.json")
    if contract["source"] != index["source"]:
        raise ValueError("Report and run source identities differ")
    current = reporting_source(root, contract)
    if (index.get("analysis_source") != current
            or identity(read(root / "ANALYSIS_SOURCE_SHA256.json")) != current):
        raise ValueError("The reports use a different analysis source. Run MODE=report before packing.")
    prior_root = index["group_origins"]["H0"]["root"]
    group_runs = runs(root, contract, prior_root if prior_root != str(root) else "")
    if provenance(group_runs) != index["group_origins"]:
        raise ValueError("Group origins differ from the completed report")
    external = {}

    def archive_external(folder, marker, prefix):
        for name in ("CONTRACT.json", "COMPLETE.json", *marker["outputs"]):
            external[f"{prefix}/{name}"] = folder / name

    for stage in ("train", "smoke"):
        for job in JOBS:
            group_root, group_contract = group_runs[job]
            folder = group_root / stage / job
            mark = checked_training(folder, group_contract, stage, job)
            if mark is None:
                raise ValueError(f"Missing sealed {stage} for {job}")
            count = 2 if stage == "smoke" else 6
            required_training = {f"epochs/{i:02d}/{file}" for i in range(1, count+1)
                                 for file in ("EPOCH.json", "batches.json.gz", "weights.pth", "state.pth")}
            if not required_training <= mark["outputs"].keys():
                raise ValueError(f"Missing raw batches or checkpoints in {folder}")
            if group_root != root:
                archive_external(folder, mark, f"{stage}/{job}")
    for name, sha in index["files"].items():
        require(root / name, sha)
    for folder, sha in index["evaluation"].items():
        _, job, _, scope, _ = folder.split("/")
        group_root, group_contract = group_runs[job]
        path = group_root / folder
        require(path / "COMPLETE.json", sha)
        mark = checked(path)
        if mark is None:
            raise ValueError(f"Missing sealed validation {path}")
        request = read(path / "CONTRACT.json")["request"]
        indices = list(range(829)) if scope == "full" else contract["pilot"]
        if (request["source"] != group_contract["source"]
                or set(request["arms"]) != set(arms(job, scope)) or request["indices"] != indices
                or not {f"frames/{i:04d}.json.gz" for i in indices} <= mark["outputs"].keys()):
            raise ValueError(f"Missing frozen arm or raw frames in {folder}")
        if group_root != root:
            archive_external(path, mark, folder)
    prior = group_runs["H0"][0]
    if prior != root:
        archive_external(prior / "preflight", checked(prior / "preflight"), "provenance/H012/preflight")
        prior_logs = [prior / name for name in ("run_h_series.log", "RUN_STATUS.json")]
        for kind in ("logs", "resources"):
            prior_logs.extend(p for p in (prior / kind).glob("*") if p.is_file())
        for path in prior_logs:
            if path.is_file():
                external[f"provenance/H012/{path.relative_to(prior).as_posix()}"] = path
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    destination = root / "archives"
    destination.mkdir(exist_ok=True)
    target = destination / f"v2xr-geometry-distribution-refinement-results-{version}.tar.gz"
    partial = target.with_suffix(".partial")
    # Weights and complete optimizer snapshots remain on the server and can be included explicitly.
    include_weights = os.environ.get("H_PACK_CHECKPOINTS") == "1"
    archive_root = target.name.removesuffix(".tar.gz")
    with tarfile.open(partial, "x:gz", compresslevel=3) as bundle:
        for item in sorted(root.rglob("*")):
            relative = item.relative_to(root)
            if (not item.is_file() or item.is_symlink() or relative.parts[0] == "archives"
                    or item.name == ".lock" or item.suffix in (".partial",".tmp")
                    or (not include_weights and item.suffix == ".pth")):
                continue
            bundle.add(item, arcname=f"{archive_root}/{relative.as_posix()}", recursive=False)
        for name, path in sorted(external.items()):
            if include_weights or path.suffix != ".pth":
                bundle.add(path, arcname=f"{archive_root}/{name}", recursive=False)
    os.replace(partial, target)
    sha = digest(target)
    target.with_suffix(".gz.sha256").write_text(f"{sha}  {target.name}\n", encoding="ascii", newline="\n")
    print(target, flush=True)
