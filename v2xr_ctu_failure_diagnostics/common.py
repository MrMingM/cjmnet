"""Bind the original D-series run and immutable frame/weight receipts."""
import csv
import os
from pathlib import Path

from v2xr_conditional_task_utility import common as d

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
JOBS = ("E1", "E2", "E3", "E4")
MODELS = {"E1": ("D3",), "E2": ("D3",), "E3": ("D0","D1"), "E4": ("D0","D1")}
WEATHER = d.WEATHER
ORIGINAL = "32b0cb9ad2f0a02c8803252d3defb138e4afc4a380b980482114d51e84ee247c"
INDEX_SHA = "d973af78db1bab354191bb77133c720e2b47e3f7aa6e501ca039ad4ebad5212a"
from v2xr_conditional_task_utility.common import bound, checked, digest, identity, identity_file, lock, read, require, seal, write


def locations():
    old = Path(os.environ.get("E_D_ROOT", d.locations()["output"])).expanduser().resolve()
    root = Path(os.environ.get("E_OUT", Path.home()/"cjm_logs"/HERE.name)).expanduser().resolve()
    d.protect(root, [REPO, old])
    return root,old


def source_id():
    pins = read(HERE/"SOURCE_SHA256.json")
    actual = {p.relative_to(REPO).as_posix() for p in HERE.rglob("*")
              if p.is_file() and p.suffix in (".py",".md",".sh",".json") and p.name!="SOURCE_SHA256.json"}
    if actual != set(pins["files"]):
        raise ValueError("E source inventory differs")
    for name,sha in pins["files"].items():
        if identity_file(REPO/name)!=sha:
            raise ValueError(f"E source differs: {name}")
    if d.source_id()!=ORIGINAL:
        raise ValueError("Use the original D source shipped with the E delivery")
    return identity(pins)


def original(old):
    require(old/"REPORT_INDEX.json", INDEX_SHA)
    index = read(old/"REPORT_INDEX.json")
    for name in ("RUN_CONTRACT.json","FULL_VAL_AP_COMPARISON.csv","SCORING_RUNTIME.json","DATA_IDENTITY.json"):
        require(old/name,index["files"][name])
    info = d.setup(old)
    if info != read(old/"RUN_CONTRACT.json") or info["source"]!=ORIGINAL or info["payload"]!=read(old/"DATA_IDENTITY.json"):
        raise ValueError("The original D data contract differs")
    cfg=info["config"]
    keys=info["validation_keys"]
    if (cfg["validation_frames"]!=829 or len(keys)!=829 or len({k[0] for k in keys})!=6
            or sum(map(len,info["fixed_gt"]))!=6235 or cfg["utility_cost"]!=.15):
        raise ValueError("Unexpected D validation/cost contract")
    return info,index


def receipt(folder):
    """Read a sealed contract; large members are checked when accessed."""
    mark,contract = (read(folder/n) for n in ("COMPLETE.json","CONTRACT.json"))
    if mark["contract"]!=contract["id"] or identity(contract["request"])!=contract["id"] or not mark["outputs"]:
        raise ValueError(f"Broken completion receipt: {folder}")
    return mark,contract["request"]


def bind_model(old, model, index, info):
    t=old/"train"/model
    seal_row, request=receipt(t)
    weight="epochs/20/weights.pth"
    sha=seal_row["outputs"][weight]
    require(t/weight,sha)
    require(t/"epochs/20/EPOCH.json",seal_row["outputs"]["epochs/20/EPOCH.json"])
    epoch=read(t/"epochs/20/EPOCH.json")
    if (epoch["epoch"]!=20 or epoch["hashes"]["weights.pth"]!=sha or epoch["contract"]!=seal_row["contract"]
            or request["source"]!=ORIGINAL or request["job"]!=model or request["contract"]!=identity(info)):
        raise ValueError(f"{model} epoch-20 checkpoint and training contract disagree")
    out=dict(weight=str(t/weight),sha256=sha,torch=request["torch"],hip=request["hip"],states={})
    for weather in WEATHER:
        p=old/"evaluation"/model/"20"/"full20"/weather
        require(p/"COMPLETE.json",index["full20"][model][weather])
        seal_row, request=receipt(p)
        if (request["weight"]!=sha or request["epoch"]!=20 or request["code"]!=ORIGINAL
                or request["data"]!=info["payload"] or request["fixed"]!=info["payload"]["fixed_gt"]
                or request["indices"]!=list(range(829)) or request["weather"]!=weather or request["scope"]!="full20"):
            raise ValueError(f"Unexpected historical evaluation contract: {p}")
        require(p/"METRICS.json",seal_row["outputs"]["METRICS.json"])
        out["states"][weather]=dict(folder=str(p),seal=index["full20"][model][weather])
    return out


def baseline_rows(old, model, weather):
    with (old/"FULL_VAL_AP_COMPARISON.csv").open(encoding="utf8",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["job"]==model and r["weather"]==weather and r["arm"]=="full"]
    if len(rows)!=9 or any(int(r["frames"])!=829 for r in rows):
        raise ValueError("Expected nine unrounded D baseline AP rows")
    return {(r["protocol"],r["iou"]):dict(ap=float(r["ap"]),**{k:int(r[k]) for k in ("GT","TP","FP","FN")}) for r in rows}


def preflight(root,old,job,resume):
    info,index=original(old)
    runtime=Path(info["paths"]["runtime"])
    d.protect(root,[runtime,*(Path(p) for p in info["paths"].values())])
    folder=root/job/"preflight"
    pins=read(REPO/"v2xr_official_repro/UPSTREAM.json")["files"]
    frozen_runtime=("opencood/models/common_modules/pillar_vfe.py",
                    "opencood/utils/transformation_utils.py",
                    "opencood/data_utils/datasets/opv2v/intermediate_fusion_dataset.py",
                    "opencood/utils/eval_utils_opv2v.py")
    for path in frozen_runtime:
        require(runtime/path,pins[path])
    refs={name:bind_model(old,name,index,info) for name in MODELS[job]}
    contract=dict(job=job,source=source_id(),old=str(old),old_source=ORIGINAL,old_index=INDEX_SHA,
                  inputs=info["payload"],refs=refs,runtime={p:pins[p] for p in frozen_runtime})
    cid=bound(folder,contract,resume)
    if not checked(folder):
        write(folder/"RUN_CONTRACT.json",contract)
        seal(folder,cid,["RUN_CONTRACT.json"])
    print(f"PASS {job} preflight {list(refs)} 829 frames x 3, 6235 fixed GT",flush=True)


def setup(root,old,job):
    folder=root/job/"preflight"
    if not checked(folder):
        raise ValueError(f"{job} needs a completed preflight")
    contract=read(folder/"RUN_CONTRACT.json")
    if contract["source"]!=source_id() or contract["old"]!=str(old):
        raise ValueError("Diagnostic run source or historical output path differs")
    info,_=original(old)
    if contract["inputs"]!=info["payload"]:
        raise ValueError("Preflight data differs")
    for p,sha in contract["runtime"].items():
        require(Path(info["paths"]["runtime"])/p,sha)
    return info,contract
