"""I source identity, protected paths and historical prerequisites."""
import os
from pathlib import Path

from v2xr_conditional_task_utility import common as d
from v2xr_conditional_task_utility.common import bound, checked, digest, identity, lock, read, require, seal, write
from v2xr_ctu_failure_diagnostics.common import original
from v2xr_geometry_ambiguity_resolution.common import restore_common

from .interventions import JOBS

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEATHER = d.WEATHER
DEFAULT_LOGS = Path("/data/new_disk/cjm_logs")


def historical_root():
    value = os.environ.get("I_G_ROOT")
    if value:
        return Path(value).expanduser().resolve()
    for base in (DEFAULT_LOGS, Path.home() / "cjm_logs"):
        candidate = base / "v2xr_geometry_ambiguity_resolution"
        if (candidate / "preflight/COMPLETE.json").is_file():
            return candidate.resolve()
    return (DEFAULT_LOGS / "v2xr_geometry_ambiguity_resolution").resolve()


def locations():
    root = Path(os.environ.get("I_OUT", Path.home() / "cjm_logs" / HERE.name)).expanduser().resolve()
    old = Path(os.environ.get("I_D_ROOT", d.locations()["output"])).expanduser().resolve()
    previous = [base / name for base in (DEFAULT_LOGS, Path.home() / "cjm_logs")
                for name in ("v2xr_geometry_ambiguity_resolution", "v2xr_geometry_distribution_refinement",
                             "v2xr_geometry_distribution_refinement_preflight_fix",
                             "v2xr_geometry_distribution_refinement_h3_fix", "v2xr_ctu_failure_diagnostics",
                             "v2xr_conditional_task_utility", "gspr_final_geometry_selection",
                             "gspr_observation_guided_center_reconstruction")]
    d.protect(root, [REPO, old, historical_root(), *previous])
    return root, old


def source_id():
    manifest = read(HERE / "SOURCE_SHA256.json")
    for name, sha in manifest["files"].items():
        require(REPO / name, sha)
    return identity(manifest)


def setup(root, old):
    if not checked(root / "preflight"):
        raise ValueError("Missing sealed I preflight")
    contract = read(root / "preflight/RUN_CONTRACT.json")
    if str(old) != contract["historical_root"] or str(historical_root()) != contract["g_root"]:
        raise ValueError("Historical input root changed")
    if identity(read(HERE / "SOURCE_SHA256.json")) != contract["source"]:
        raise ValueError("I source identity changed")
    info = d.setup(old)
    if identity(info) != contract["data_contract"]:
        raise ValueError("Historical data contract changed")
    for p, sha in contract["runtime_files"].items():
        require(Path(info["paths"]["runtime"]) / p, sha)
    return info, contract
