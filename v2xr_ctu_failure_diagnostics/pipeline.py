"""Infer once per D3 frame, replay only affected D1 layers, and commit paired frames."""
from collections import Counter, defaultdict
from pathlib import Path
import os
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from gspr_context_propagation_a7.evaluate import match
from v2xr_conditional_task_utility.baseline import make, official_hypes
from v2xr_conditional_task_utility.data import Dataset
from v2xr_conditional_task_utility.evaluate import observations, payload, summarize_records
from v2xr_conditional_task_utility.training import hashes

from .common import WEATHER, baseline_rows, bound, checked, digest, identity, read, receipt, require, seal, setup, write
from .geometry import ARMS, FrozenD1, attach_sensor_trace
from .point_audit import Cohort, hit_ids, measurements, noise_grid, noise_overlaps, noise_response
from .utility import beta_name, interventions

BASELINES={"E1":{"D3":"Learned"},"E2":{"D3":beta_name(0)},
           "E3":{"D0":"D0","D1":"Base"},"E4":{"D1":"Base"}}


class Historical:
    def __init__(self,ref,weather):
        self.folder=Path(ref["states"][weather]["folder"])
        require(self.folder/"COMPLETE.json",ref["states"][weather]["seal"])
        mark,request=receipt(self.folder)
        self.files,self.contract=mark["outputs"],mark["contract"]
        if request["weight"]!=ref["sha256"]:
            raise ValueError("Historical prediction weight changed")

    def frame(self,i,key,batch):
        name=f"frames/{i:04d}.json.gz"
        require(self.folder/name,self.files[name])
        frame=payload(self.folder/name)
        if (frame["key"]!=dict(contract=self.contract,frame=key,input=batch)
                or frame["payload"]["frame"]!=key or identity(frame["payload"])!=frame["id"]):
            raise ValueError(f"Historical frame/order/input identity differs: {self.folder}/{name}")
        return frame["payload"]["arms"]["full"],self.files[name]


def compare_replay(new,old,label):
    if new["none"]!=old["none"] or len(new["boxes"])!=len(old["boxes"]) or len(new["scores"])!=len(old["scores"]):
        raise ValueError(f"{label}: replay prediction counts or None status differ")
    differences={}
    for key,tol in (("boxes",5e-5),("scores",2e-6)):
        delta=float(np.abs(np.asarray(new[key])-np.asarray(old[key])).max(initial=0))
        differences[key]=delta
        if delta>tol or not np.isfinite(delta):
            raise ValueError(f"{label}: {key} differs from original D prediction by {delta}, tolerance {tol}")
    for protocol in ("fixed","official"):
        for threshold,v in new[protocol].items():
            h=old[protocol][threshold]
            if any(v[k]!=h[k] for k in ("gt","tp","fp")):
                raise ValueError(f"{label}: ordered detection flags differ ({protocol}/{threshold})")
            ids=lambda k:[(x["prediction_index"],str(x["object_id"])) for x in k["pairs"]]
            if ids(v)!=ids(h):
                raise ValueError(f"{label}: target identity assignment differs ({protocol}/{threshold})")
    return differences


def post(processor,batch,heads,fixed,official,fg,og,rejected):
    from v2xr_lidar_radar_baseline.metrics import valid_nms_candidates

    torch.cuda.synchronize()
    start=perf_counter()
    with valid_nms_candidates(rejected):
        boxes,scores=processor.post_process(batch,{"ego":heads})
    torch.cuda.synchronize()
    decode=perf_counter()-start
    if any(x is not None and not x.isfinite().all() for x in (boxes,scores)):
        raise ValueError("Nonfinite official detection output")
    started=perf_counter()
    arm=dict(none=boxes is None,boxes=[] if boxes is None else boxes.cpu().tolist(),
             scores=[] if scores is None else scores.cpu().tolist(),
             fixed=match(boxes,scores,fixed,fg),official=match(boxes,scores,official,og))
    return arm,dict(decode_s=decode,matching_s=perf_counter()-started)


def store_vectors(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**raw)
    os.replace(tmp,path)


def frame_names(job,i):
    names=[f"frames/{i:04d}.json.gz"]
    if job=="E2":
        names.append(f"utility/{i:04d}.npz")
    elif job=="E3":
        names.append(f"detail/{i:04d}.json.gz")
    return names


def get_frame(folder,job,i,meta):
    names=frame_names(job,i)
    row=payload(folder/names[0])
    if row["key"]!=meta or identity(row["payload"])!=row["id"]:
        raise ValueError(f"Stored frame receipt differs: {folder/names[0]}")
    for name in names[1:]:
        require(folder/name,row["payload"]["detail_sha256"])
    return row["payload"]


def frame_request(cid,info,history,i):
    return dict(contract=cid,frame=info["validation_keys"][i],i=i,
                history={m:h.files[f"frames/{i:04d}.json.gz"] for m,h in history.items()})


def frame(job,models,criteria,processor,batch,labels,rows,old,info,i,w,input_sha,where):
    from opencood.tools import train_utils
    from predict import live_gt_observer
    from support import compare_gt, corner_array

    cfg=info["config"]
    key=info["validation_keys"][i]
    fixed=info["fixed_gt"][i]
    live=train_utils.to_device(batch,torch.device("cuda:0"))
    ego=live["ego"]
    _,official=live_gt_observer(processor,live,processor.generate_gt_bbx)
    ids={str(x["object_id"]) for x in official}
    compare_gt(official,fixed if w=="clean" else [x for x in fixed if str(x["object_id"]) in ids],str(key))
    fg,og=corner_array(fixed),corner_array(official)
    targets=observations(rows,fixed)
    recorded=dict(frame=key,index=i,input_sha=input_sha,targets=targets,arms={},timing={},replay={})
    sizes=Counter()
    old_arms={name:h.frame(i,key,input_sha)[0] for name,h in old.items()}
    torch.cuda.reset_peak_memory_stats()

    def record(name,heads):
        recorded["arms"][name],recorded["timing"][name]=post(processor,live,heads,fixed,official,fg,og,sizes)

    def verify(model,heads):
        name=BASELINES[job][model]
        record(name,heads)
        recorded["replay"][model]=compare_replay(recorded["arms"][name],old_arms[model],f"{job}/{w}/{key}/{model}")

    torch.cuda.synchronize()
    start=perf_counter()
    detail=None
    names=frame_names(job,i)
    if job in ("E1","E2"):
        result=models["D3"](ego,epoch=20,diagnostics=True)
        torch.cuda.synchronize()
        recorded["native_forward_s"]=perf_counter()-start
        verify("D3",result["prediction"])
        arms,mechanism,raw=interventions(job,models["D3"],result,criteria["D3"],processor,fixed,
                                         live["ego"]["anchor_box"],cfg,targets)
        recorded["mechanism"]=mechanism
        for name,heads in arms:
            record(name,heads)
        if raw is not None:
            store_vectors(where/names[1],raw)
    else:
        native=FrozenD1(models["D1"],ego,rows,probe=True)
        started=perf_counter()
        d0=models["D0"](ego,epoch=20)["prediction"] if job=="E3" else None
        torch.cuda.synchronize()
        recorded["native_forward_s"]=native.base_seconds
        recorded["sensor_evidence_s"]=native.sensor_seconds
        if d0 is not None:
            recorded["D0_forward_s"]=perf_counter()-started
        verify("D1",native.base["prediction"])
        if d0 is not None:
            verify("D0",d0)
        cohort=Cohort(native,labels.numpy(),fixed,old_arms["D0"],old_arms["D1"])
        if job=="E3":
            started=perf_counter()
            _,unit=native.intervene("UnitWeight",probe=True,predict=False)
            torch.cuda.synchronize()
            recorded["unit_pfn_s"]=perf_counter()-started
            detail=measurements(native,cohort,unit,rows)
            payload(where/names[1],detail)
        else:
            recorded["historical_d0_hits"]=sorted(hit_ids(old_arms["D0"]))
            recorded["noise_cells_n"]=len(cells:=noise_grid(native,cohort))
            recorded["noise"]={}
            recorded["noise_fp"]={}
            for name in ARMS:
                if name=="Base":
                    probes=native.base_detail
                else:
                    started=perf_counter()
                    heads,probes=native.intervene(name)
                    torch.cuda.synchronize()
                    forward_s=perf_counter()-started
                    record(name,heads)
                    recorded["timing"][name]["affected_forward_s"]=forward_s
                recorded["noise"][name]=noise_response(native,cohort,probes)
                recorded["noise_fp"][name]=noise_overlaps(recorded["arms"][name],cells,cfg["lidar_origin"])
            recorded["sensor_matrices"]=[dict(cav=r["cav"],matrix=r["sensor_matrix"],**r["sensor_audit"]) for r in rows]
    if len(names)==2:
        recorded["detail_sha256"]=digest(where/names[1])
    recorded["geometry_filter"]=dict(sizes)
    recorded["peak_allocated"]=torch.cuda.max_memory_allocated()
    recorded["peak_reserved"]=torch.cuda.max_memory_reserved()
    return recorded


def check_scores(folder,job,weather,phase,rows,old):
    stats=summarize_records(folder,phase,weather,rows)
    if phase=="run":
        for model,name in BASELINES[job].items():
            expected=baseline_rows(old,model,weather)
            for r in (x for x in stats if x["arm"]==name):
                h=expected[r["protocol"],r["iou"]]
                if abs(r["ap"]-h["ap"])>1e-12 or any(r[k]!=h[k] for k in ("GT","TP","FP","FN")):
                    raise ValueError(f"{job}/{weather}/{model} fails unrounded AP replay: {r} / {h}")
        if any(r["GT"]!=6235 for r in stats if r["protocol"]=="F"):
            raise ValueError("F target denominator differs")
    return stats


def scoring_view(item):
    return {"arms": {name:{"none":r["none"],**{
        p:{t:{k:v[k] for k in ("gt","tp","fp")} for t,v in r[p].items()} for p in ("fixed","official")
        }} for name,r in item["arms"].items()}}


@torch.inference_mode()
def execute(root,old,job,phase,resume):
    from observe import module_inventory
    from checkpoint import seed

    info,contract=setup(root,old,job)
    h=official_hypes(info)
    models,criteria,initial={},{},{}
    for name,ref in contract["refs"].items():
        if str(torch.__version__)!=ref["torch"] or torch.version.hip!=ref["hip"]:
            raise ValueError(f"{name} evaluation runtime Torch/HIP differs from the sealed D run")
        if job=="E4" and name=="D0":
            continue
        require(ref["weight"],ref["sha256"])
        model,criterion,_,_=make(h,name,info["config"])
        model.load_state_dict(torch.load(ref["weight"],map_location="cpu",weights_only=True),strict=True)
        models[name]=model.to("cuda:0").eval().requires_grad_(False)
        criteria[name]=criterion.to("cuda:0").eval()
        initial[name]=hashes(model)
    # D final_evaluation starts a fresh worker and seeds immediately before the first weather.
    seed(info["config"]["validation_seed"])
    # Smoke spans the six scenery rosters; full uses exactly the original frame order.
    if phase=="smoke":
        seen={}
        for i in info["pilot"]:
            seen.setdefault(info["validation_keys"][i][0],i)
        indices=sorted(seen.values())
    else:
        indices=list(range(829))
    stage=root/job/phase
    stage_id=bound(stage,dict(phase=phase,indices=indices,preflight=identity(contract),initial=initial),resume)
    if checked(stage):
        print(f"REUSE {job}/{phase}",flush=True)
        return
    for w in WEATHER:
        hist={name:Historical(ref,w) for name,ref in contract["refs"].items()}
        folder=stage/w
        cid=bound(folder,dict(stage=stage_id,weather=w,indices=indices),resume)
        if checked(folder):
            print(f"REUSE {job}/{phase}/{w}",flush=True)
            continue
        def meta(i):
            return frame_request(cid,info,hist,i)

        todo=[]
        for i in indices:
            if (folder/frame_names(job,i)[0]).exists():
                get_frame(folder,job,i,meta(i))
            else:
                todo.append(i)
        if todo:
            ds=Dataset(h,info,"validate",w,todo)
            if [list(k) for k in ds.keys]!=info["validation_keys"]:
                raise ValueError("Native validation order differs")
            if job in ("E3","E4"):
                attach_sensor_trace(ds)
            loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=2 if phase=="smoke" else 8,collate_fn=ds.collate)
            for i,(batch,labels,trace,sources) in zip(todo,loader,strict=True):
                item=frame(job,models,criteria,ds.native.post_processor,batch,labels,sources[0],hist,info,i,w,trace["batch"],folder)
                payload(folder/frame_names(job,i)[0],dict(key=meta(i),payload=item,id=identity(item)))
                print(f"PASS {job}/{phase}/{w} frame {i+1}/829 {item['frame']} arms={len(item['arms'])}",flush=True)
            module_inventory(Path(info["paths"]["runtime"]))

        slim,names=[],[]
        replay=defaultdict(dict)
        timing=defaultdict(list)
        peaks=Counter()
        for i in indices:
            item=get_frame(folder,job,i,meta(i))
            slim.append(scoring_view(item))
            names.extend(frame_names(job,i))
            for model,fields in item["replay"].items():
                for k,v in fields.items():
                    replay[model][k]=max(v,replay[model].get(k,0))
            timing["native_forward_s"].append(item["native_forward_s"])
            for k in ("unit_pfn_s","D0_forward_s","sensor_evidence_s"):
                if k in item:
                    timing[k].append(item[k])
            for n,details in item["timing"].items():
                for k,v in details.items():
                    timing[f"{n}/{k}"].append(v)
            for k in ("peak_allocated","peak_reserved"):
                peaks[k]=max(peaks[k],item[k])
        scores=check_scores(folder,job,w,phase,slim,old)
        if {name:hashes(model) for name,model in models.items()}!=initial:
            raise ValueError(f"{job}/{w} changed frozen parameters or BN buffers before weather commit")
        write(folder/"METRICS.json",dict(scores=scores,frames=len(indices),resumed=len(indices)-len(todo),replay=replay,
               timing={k:dict(count=len(v),mean=float(np.mean(v)),p50=float(np.median(v))) for k,v in timing.items()},
               peaks=dict(peaks),archived_D0_reference=job=="E4"))
        seal(folder,cid,[*names,"METRICS.json"])
    final={name:hashes(model) for name,model in models.items()}
    if final!=initial or any(m.training or any(p.requires_grad for p in m.parameters()) for m in models.values()):
        raise ValueError("Frozen parameters or BN buffers changed")
    write(stage/"FROZEN_WEIGHT_AUDIT.json",dict(before=initial,after=final,checkpoint=contract["refs"]))
    write(stage/"BASELINE_REPLAY_AUDIT.json",{w:read(stage/w/"METRICS.json")["replay"] for w in WEATHER})
    write(stage/"MEMORY_RUNTIME_REPORT.json",{w:{k:v for k,v in read(stage/w/"METRICS.json").items() if k!="scores"} for w in WEATHER})
    seal(stage,stage_id,["FROZEN_WEIGHT_AUDIT.json","BASELINE_REPLAY_AUDIT.json","MEMORY_RUNTIME_REPORT.json",
                         *(f"{w}/COMPLETE.json" for w in WEATHER)])
