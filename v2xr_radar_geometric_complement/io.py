"""Atomic, immutable identities and resumable per-frame records."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

WEIGHT="a5e12d10cde649c5a198b814277134ae06f8069a5b8e4d32505438c19b1fe8b1"
REUSED_PINS={'design.py': 'c5378092f7ada08112aa00b08cf0063812455c1440a4d44f860e18933d6f0a69', 'probes.py': 'e5994899686772ff85113d6d05bfc742bb32b6100e37fb53b02b52212d3a43f4', 'run.py': '18437d633d3e70a050951d5890886935551aa5ffca7f95b9a5c3fff70754d19b', 'report.py': '9e0a5d1b66a30f6cee1b2ebe06768e5899167833b2ef413c14b33feaa9c2431e'}
WEATHERS=("clean","fog","snow")
HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""):
            h.update(b)
    return h.hexdigest()


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def _json_scalar(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def json_dumps(obj, **options):
    return json.dumps(obj, default=_json_scalar, allow_nan=False, **options)


def atomic(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(f".{p.name}.{os.getpid()}.tmp")
    try:
        with temp.open("w",encoding="utf8",newline="\n") as f:
            json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False,default=_json_scalar)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temp.replace(p)
    finally:
        temp.unlink(missing_ok=True)


def bind(p,obj):
    obj=json.loads(json_dumps(obj))
    if Path(p).exists():
        require(read(p)==obj,f"Immutable identity changed {p}")
    else:
        atomic(p,obj)


def committed(p,binding):
    marker=Path(p).with_suffix(".done.json")
    if not marker.exists():
        return False
    require(read(marker)==dict(binding=binding,sha256=sha(p)),f"Corrupt cache {p}")
    return True


def commit(p,binding):
    atomic(Path(p).with_suffix(".done.json"),dict(binding=binding,sha256=sha(p)))


def paths():
    def locate(env, options, optional=False):
        raw=os.environ.get(env)
        choices=[Path(raw)] if raw else [Path(p) for p in options]
        for p in choices:
            if p.exists():
                return p
        if optional and not raw:
            return None
        raise FileNotFoundError(f"{env} missing; checked {choices}")
    f0=locate("D4G_F0",["/data/cjm/datasets/logs/v2xr-radar-ra-rb-v1/F0",
                       "/data/new_disk/cjm_logs/v2xr-radar-ra-rb-v1/F0"])
    ref=locate("D4G_REFERENCE",["/data/cjm/datasets/logs/v2xr-radar-gspr-complement-audit-v1",
                              "/data/new_disk/cjm_logs/v2xr-radar-gspr-complement-audit-v1"], optional=True)
    return f0,ref


def initialize(out):
    f0,ref=paths()
    selected=read(f0/"selected.json")
    require(selected["epoch"]==20 and selected["sha256"]==WEIGHT,"Wrong F0 selected identity")
    weight=Path(selected["checkpoint"])
    if not weight.exists():
        weight=f0/"epochs"/"20"/"weights.pth"
    require(sha(weight)==WEIGHT,"Wrong actual F0 checkpoint")
    contract=read(f0/"CONTRACT.json")
    require(sha(f0/"config.yaml")==contract["base_config"],"F0 configuration hash differs")
    reference_contract=None
    if ref is not None and not (ref/"COMPLETE.json").is_file():
        ref=None
    if ref is not None:
        comp=read(ref/"COMPLETE.json")
        require(comp["status"]=="complete" and sha(ref/"CONTRACT.json")==comp["contract"],"Invalid D2 archive")
        for key in ("RADAR_PAIRS.json","TARGET_LEVEL_RESULTS.json"):
            require(sha(ref/key)==comp["artifacts"][key],f"Invalid frozen {key}")
        reference_contract=comp["contract"]
    else:
        ref=f0/"final_evaluation"
    frozen=read(f0/"final_evaluation"/"summary.json")
    require(frozen["checkpoint_sha256"]==WEIGHT,"F0 final weight mismatch")
    predictions=f0/"final_evaluation"/"prediction_manifest.json"
    require(sha(predictions)==frozen["artifacts"]["prediction_manifest.json"],"Frozen F0 predictions manifest changed")
    gt=f0/"final_evaluation"/"gt_manifest.json"
    require(sha(gt)==frozen["artifacts"]["gt_manifest.json"],"GT manifest changed")
    rows=read(gt)["frames"]
    for w in WEATHERS:
        r=[x for x in rows if x["condition"]==w]
        require(len(r)==829 and sum(x["fixed_count"] for x in r)==6235
                and len({x["frame_key"][0] for x in r})==6,"Wrong F protocol inventory")
    require(all([r["fixed_ids"] for r in rows if r["condition"]==w]==
                [r["fixed_ids"] for r in rows if r["condition"]=="clean"] for w in WEATHERS),
            "Weather GT identity differs")
    record=dict(f0=str(f0),reference=str(ref),weight=str(weight),weight_sha256=WEIGHT,
                f0_config_sha256=sha(f0/"config.yaml"),gt_sha256=sha(gt),reference_contract=reference_contract,
                reference_kind="D2_native_input_cache" if reference_contract else "F0_prediction_archive",
                prediction_manifest_sha256=sha(predictions),
                source={p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob("*"))
                        if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py",".sh",".md",".json")
                        and p.name not in ("LOCAL_CHECKS.json","DELIVERY_MANIFEST.json")},
                physical_gpus=[0,3,4],threshold=.2,protocol="F",frames=829,fixed_gt=6235)
    bind(out/"CONTRACT.json",record)
    return sha(out/"CONTRACT.json")
