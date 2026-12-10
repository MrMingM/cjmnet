"""Run contracts and source-verified access to frozen official modules."""
import json
import os
from pathlib import Path
import sys

from gspr_stage2_supervision_validation.common import bound, checked, digest, identity, identity_file, lock, protect, read, require, seal, write

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
WEATHER=("clean","fog","snow")
GROUPS=("D0","D1","D2","D3")
DATA=Path("/data/cjm/datasets")
RUNTIME_DEFAULT=DATA/"v2xr-official-runtime-v1"


def locations():
    return {k:Path(os.environ.get(env,default)).expanduser().resolve() for k,env,default in (
        ("output","CTU_OUT",Path.home()/"cjm_logs/v2xr_conditional_task_utility"),
        ("runtime","CTU_RUNTIME",RUNTIME_DEFAULT),
        ("train","CTU_TRAIN",DATA/"v2xr-official-train-v2"),
        ("validation","CTU_VALIDATION",DATA/"logs/v2xr-official-gt-audit-v1/data_view/validate"),
        ("val_manifest","CTU_VAL_MANIFEST",DATA/"logs/v2xr-official-gt-audit-v1/input_manifest.json"),
        ("train_audit","CTU_TRAIN_AUDIT",Path.home()/"cjm_logs/gspr_observation_guided_center_reconstruction/historical/PREFLIGHT.json"),
        ("lr0_gt","CTU_LR0_GT",DATA/"logs/v2xr-lr0-v3/final_evaluation/gt_manifest.json"))}


def source_id():
    pins=read(HERE/"SOURCE_SHA256.json")
    found={p.relative_to(REPO).as_posix() for p in HERE.rglob("*")
           if p.is_file() and p.suffix in (".py",".sh",".md",".json") and p.name!="SOURCE_SHA256.json"}
    if found!=set(pins["files"]):
        raise ValueError("Experiment source inventory differs")
    for name,sha in (pins["files"]|pins["dependencies"]).items():
        if identity_file(REPO/name)!=sha:
            raise ValueError(f"Source SHA-256 differs: {name}")
    return identity(pins)


def boot(runtime):
    from gspr_stage2_supervision_validation.preflight import boot_cpu
    boot_cpu(runtime)
    sys.path[1:1]=[str(REPO/p) for p in ("v2xr_protocol_audit","v2xr_weather_l012","gspr_e01","v2xr_lidar_radar_baseline")]


def output_guard(paths):
    previous=("gspr_final_geometry_selection","gspr_final_geometry_selection_dispatch_fix",
              "gspr_observation_guided_center_reconstruction","gspr_elga_mecc_diagnostics",
              "gspr_stage2_supervision_validation","gspr_joint_degradation_diagnostics")
    protect(paths["output"],[REPO,*(v for k,v in paths.items() if k!="output"),
            *(base/k for base in (Path.home()/"cjm_logs",Path("/data/new_disk/cjm_logs")) for k in previous)])


def setup(root):
    folder=root/"preflight"
    if not checked(folder):
        raise ValueError("Missing sealed data preflight")
    data=read(folder/"RUN_CONTRACT.json")
    if source_id()!=data["source"]:
        raise ValueError("Source differs from sealed run")
    for name,sha in data["asset_hashes"].items():
        require(name,sha)
    return data


def stats_path(root,job,stage,epoch):
    return root/stage/job/"epochs"/f"{epoch:02d}"


def score_runtime(runtime):
    from opencood.utils import eval_utils_opv2v
    from observe import module_inventory
    return module_inventory(Path(runtime)), eval_utils_opv2v
