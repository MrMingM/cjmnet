"""Read sealed H0-H2 evidence from the release preceding the H3 response fix."""
import os
from pathlib import Path

from .common import HERE, JOBS, checked, d, identity, read, source_id

PREVIOUS_SOURCE = "4a638cd36cfc6b8b27ce0f20ea9939f01891f312de51d9c749fb620b69e80128"
H3_FIX_SOURCE = "033aeb904aa1ad3a020109f9fa3fda545bd0fa6a8d6f86a9a813adf3bab2da98"
H012 = ("H0", "H1", "H2")
REPORT_CHANGES = {
    "README.md", "analyze.py", "archive.py", "common.py", "scheduler.py",
    "source_lineage.py", "target_iou_analysis.py", "tests/test_h.py",
}


def reporting_source(root, contract):
    """Allow a reviewed report-code update while preserving the producer of each receipt."""
    current = source_id()
    if current == contract["source"]:
        return current
    if contract["source"] not in (PREVIOUS_SOURCE, H3_FIX_SOURCE):
        raise ValueError("The reporting update does not recognize this run source")
    folder = root / "preflight"
    marker = checked(folder)
    if marker is None or not {"SOURCE_SHA256.json", "RUN_CONTRACT.json"} <= marker["outputs"].keys():
        raise ValueError(f"Missing sealed reporting inputs in {folder}")
    prior = read(folder / "SOURCE_SHA256.json")
    if identity(prior) != contract["source"] or read(folder / "RUN_CONTRACT.json") != contract:
        raise ValueError(f"Sealed reporting source or contract differs in {folder}")
    now = read(HERE / "SOURCE_SHA256.json")
    if {k:v for k,v in prior.items() if k != "files"} != {k:v for k,v in now.items() if k != "files"}:
        raise ValueError("Reporting dependency archive differs from the producer archive")
    permitted = REPORT_CHANGES if contract["source"] == H3_FIX_SOURCE else (
        REPORT_CHANGES | {"delivery.py", "interventions.py", "training.py"})
    prefix = HERE.name + "/"
    before, after = prior["files"], now["files"]
    differences = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    if differences - {prefix + name for name in permitted}:
        raise ValueError("Unexpected source differences outside the approved reporting update")
    return current


def runs(root, contract, previous=None):
    result = dict.fromkeys(JOBS, (root, contract))
    if previous is None:
        previous = os.environ.get("H_H012_ROOT")
    if not previous:
        return result
    prior = Path(previous).expanduser().resolve()
    d.protect(root, [prior])
    if any((root / stage / job).exists() for stage in ("smoke", "train", "evaluation") for job in H012):
        raise ValueError("Current output already contains H0-H2 artifacts. Use the H3-only output for the merged report.")
    folder = prior / "preflight"
    mark = checked(folder)
    required = {"RUN_CONTRACT.json", "SOURCE_SHA256.json", "SHARED_INITIALIZATION_AUDIT.json"}
    if mark is None or not required <= mark["outputs"].keys():
        raise ValueError(f"Missing sealed common prerequisites in {folder}")
    old = read(folder / "RUN_CONTRACT.json")
    pins = read(folder / "SOURCE_SHA256.json")
    if old["source"] != PREVIOUS_SOURCE or identity(pins) != PREVIOUS_SOURCE:
        raise ValueError(f"H0-H2 run does not have the expected prior source identity: {folder}")
    if old | {"source": contract["source"]} != contract:
        raise ValueError("H0-H2 and H3 use different common run contracts")
    if read(folder / "SHARED_INITIALIZATION_AUDIT.json") != read(root / "preflight/SHARED_INITIALIZATION_AUDIT.json"):
        raise ValueError("H0-H2 and H3 initialization audits differ")
    return result | dict.fromkeys(H012, (prior, old))


def provenance(group_runs):
    return {job: dict(root=str(folder), source=contract["source"], contract=identity(contract))
            for job, (folder, contract) in group_runs.items()}


def checked_training(folder, contract, kind, job):
    marker = checked(folder)
    if marker is not None:
        request = read(folder / "CONTRACT.json")["request"]
        if (request["contract"] != identity(contract) or request["job"] != job
                or request["stage"] != kind):
            raise ValueError(f"Training receipt differs from its source run: {folder}")
    return marker
