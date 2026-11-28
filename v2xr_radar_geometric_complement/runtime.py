"""Bind original OpenCOOD components to current verified server paths."""
import importlib
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import torch

from .geometry import point_hash
from .io import HERE, WEIGHT, atomic, read, require, sha

REPO=HERE / "support_snapshot"
if str(REPO) not in sys.path:
    sys.path.insert(0,str(REPO))


def bootstrap():
    runtime=os.environ.get("D4G_RUNTIME","/data/cjm/datasets/v2xr-official-runtime-v1")
    require((Path(runtime)/"opencood/models/point_pillar_intermediate_lrf.py").is_file(),
            "D4G_RUNTIME must contain the frozen official dual-modal model")
    # Preserve the original module resolution used by F0.
    for folder in reversed(("v2xr_lidar_radar_baseline","v2xr_official_repro",
                            "v2xr_protocol_audit","v2xr_weather_l012","v2xr_radar_ra_rb")):
        sys.path.insert(0,str(REPO/folder))
    sys.path.insert(0,runtime)
    import opencood
    require(Path(opencood.__file__).resolve().is_relative_to(Path(runtime).resolve()),"Wrong OpenCOOD loaded")
    return Path(runtime)


def tensor_sha(x):
    from .legacy_helpers import tensor_digest
    return tensor_digest(x)


def stat(pred,fixed):
    from evaluate import official_match_trace, statistics
    from support import corner_array
    boxes=None if pred["none"] else torch.tensor(pred["boxes"],dtype=torch.float32).reshape(-1,8,3)
    scores=None if boxes is None else torch.tensor(pred["scores"],dtype=torch.float32)
    gt=torch.from_numpy(corner_array(fixed))
    result=statistics()
    hits,fp={},[]
    for t in (.3,.5,.7):
        matches,_=official_match_trace(boxes,scores,gt,[str(r["object_id"]) for r in fixed],result,t)
        if t==.7:
            hits={p["object_id"]:dict(iou=p["iou"],prediction=p["prediction_index"]) for p in matches}
            ids={p["prediction_index"] for p in matches}
            fp=[i for i in range(len(pred["boxes"])) if i not in ids]
    return dict(F={str(t):v for t,v in result.items()},hits=hits,fp=fp)


def post(model_result,ego,pp):
    from .legacy_helpers import valid_nms_candidates
    from collections import Counter
    require(float(pp.params["target_args"]["score_threshold"])==.2,"Official score threshold changed")
    with valid_nms_candidates(Counter()):
        boxes,scores=pp.post_process({"ego":ego},{"ego":model_result})
    if boxes is None:
        return dict(none=True,boxes=[],scores=[])
    require(torch.isfinite(boxes).all().item() and torch.isfinite(scores).all().item(),"Invalid predictions")
    return dict(none=False,boxes=boxes.cpu().tolist(),scores=scores.cpu().tolist())


def compare(got,old,fixed):
    require(got["none"]==old["none"] and len(got["boxes"])==len(old["boxes"]),"F0 archive prediction count drift")
    boxes=np.asarray(got["boxes"],np.float32).reshape(-1,8,3)
    original=np.asarray(old["boxes"],np.float32).reshape(-1,8,3)
    err=float(np.max(np.abs(boxes-original))) if len(boxes) else 0.
    score=float(np.max(np.abs(np.asarray(got["scores"])-old["scores"]))) if len(boxes) else 0.
    require(err<=.005 and score<=.001,"F0 archive prediction geometry drift")
    st,ref=stat(got,fixed),stat(old,fixed)
    require(st["hits"].keys()==ref["hits"].keys(),"F0 target match drift")
    require(all({k:v for k,v in row.items() if k!="score"}==
                {k:v for k,v in ref["F"][t].items() if k!="score"} for t,row in st["F"].items()),
            "F0 official TP/FP trace drift")
    return [err,score]


def reference(ref,weather,i,fallback=None):
    if fallback is not None and not all((ref/folder/weather/f"{i:04d}.npz").exists() for folder in ("validate","D2")):
        return reference(fallback,weather,i)
    if (ref/"prediction_manifest.json").exists() and not (ref/"D2").exists():
        manifest=read(ref/"prediction_manifest.json")["files"]
        def old(w):
            file=ref/"predictions"/w/f"{i:06d}.json"
            item=[x for x in manifest if x["condition"]==w and x["index"]==i]
            require(len(item)==1 and sha(file)==item[0]["sha256"],"F0 archived prediction hash differs")
            return read(file)
        row,clean=old(weather),old("clean")
        require(row["frame_key"]==clean["frame_key"],"Frozen weather/Clean frame identity differs")
        obs=dict(key=row["frame_key"],fixed=clean["official_gt"],native=row["official_gt"])
        d2=dict(inputs=None,predictions={"R0":dict(none=row["prediction_is_none"],
                boxes=row["prediction_boxes"] or [],scores=row["scores"] or [])})
        return obs,d2
    contract=read(ref/"COMPLETE.json")["contract"]
    values=[]
    for folder in ("validate","D2"):
        p=ref/folder/weather/f"{i:04d}.npz"
        require(read(p.with_suffix(".done.json"))==dict(contract=contract,sha256=sha(p)),
                f"Frozen archive cache changed {p}")
        with np.load(p,allow_pickle=False) as z:
            values.append(json.loads(z["meta"].item()))
    obs,d2=values
    require(d2["observations"]==sha(ref/"validate"/weather/f"{i:04d}.npz")
            and obs["key"]==d2["key"],"D2 frame pairing changed")
    return obs,d2


class Runtime:
    def __init__(self,contract,out):
        self.paths=contract
        self.official=bootstrap()
        from .legacy_helpers import seed
        from opencood.hypes_yaml import yaml_utils
        from v2xr_radar_ra_rb.model import Model
        from v2xr_radar_source_audit.interventions import capture
        f0=Path(contract["f0"])
        parent=read(f0/"CONTRACT.json")
        require(not parent["settings"]["ra"] and not parent["settings"]["rb"],"Wrong F0 switches")
        require(torch.version.hip and torch.cuda.device_count()==1 and os.environ.get("ROCR_VISIBLE_DEVICES") in ("0","3","4"),
                "Expected an approved physical GPU 0, 3 or 4")
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True,warn_only=True)
        warnings.filterwarnings("error",message=r".*does not have a deterministic implementation.*")
        warnings.filterwarnings("default",message=r"^_histc_cuda does not have a deterministic implementation",
                                module=r"^gspr_ggca\.modules$")
        seed(20261016)
        self.cfg=yaml_utils.load_yaml(str(f0/"config.yaml"))
        self.model=Model(self.cfg["model"]["args"],parent["settings"]).eval().requires_grad_(False)
        self.model.load_state_dict(torch.load(contract["weight"],map_location="cpu",weights_only=False),strict=True)
        self.model=self.model.to("cuda:0")
        self.rng=torch.get_rng_state()
        self.state=tensor_sha(self.model.state_dict())
        self.capture=capture
        self.out=out
        self.lidar_hash=None
        self.index=None

    def data(self,weather,stop):
        from torch.utils.data import DataLoader, Subset
        from opencood.data_utils.datasets import build_dataset
        from empty_input import allow_empty_observations
        from .legacy_helpers import GuardedDataset
        from .legacy_helpers import audit_tags
        from copy import deepcopy
        cfg=deepcopy(self.cfg)
        if os.environ.get("D4G_VALIDATE"):
            cfg["validate_dir"]=os.environ["D4G_VALIDATE"]
        require(Path(cfg["validate_dir"]).is_dir(),"Validation path missing; set D4G_VALIDATE after verifying its identity")
        cfg.update(eval_sim=weather!="clean",sim_weather={"clean":"_fog_0.060","fog":"_fog_0.060",
                                                         "snow":"_snow_2.5_2.0"}[weather])
        native=build_dataset(cfg,visualize=True,train=False)
        allow_empty_observations(native)
        meta=read(Path(self.paths["f0"])/"final_evaluation"/"gt_manifest.json")["frames"]
        keys=[r["frame_key"] for r in meta if r["condition"]==weather]
        ds=GuardedDataset(native,keys)
        require(len(native)==len(keys)==829 and native.proj_first and not native.async_flag,
                "Dataset inventory or transformation flags differ")
        collate=audit_tags(ds)
        torch.set_rng_state(self.rng)
        for _ in range(("clean","fog","snow").index(weather)):
            torch.empty((),dtype=torch.int64).random_()
        self.dataset=native
        self.prep=native.pre_processor
        self.pp=native.post_processor
        return DataLoader(Subset(ds,range(stop)),batch_size=1,num_workers=16,
                          collate_fn=collate,shuffle=False),keys

    def forward(self,ego,fixed,tag,smoke=False):
        from opencood.tools.train_utils import to_device
        device=to_device(ego,"cuda:0")
        with torch.inference_mode(), self.capture(self.model,device,"A",smoke) as trace:
            heads=self.model(device)
        require(all(torch.isfinite(v).all().item() for v in heads.values()),"Nonfinite frozen detector heads")
        if self.lidar_hash is None:
            self.lidar_hash=trace["lidar_bev"]
        require(trace["lidar_bev"]==self.lidar_hash,"Radar intervention changed LiDAR BEV")
        pred=post(heads,device,self.pp)
        slots=ego["processed_radar"]["voxel_coords"][:,0].unique().tolist()
        return dict(pred=pred,metrics=stat(pred,fixed),lidar_hash=self.lidar_hash,
                    head_hash=tensor_sha(heads),slots=slots,tag=tag)

    def verify_frozen(self):
        require(not self.model.training and not any(p.requires_grad for p in self.model.parameters())
                and tensor_sha(self.model.state_dict())==self.state,"Frozen weights or BN state changed")
