"""Replay official O/O*/F metrics with fixed dual-modal GT and frozen routing controls."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from gspr_context_propagation_a7.evaluate import match
from gspr_joint_degradation_diagnostics.scoring import count_scores
from gspr_observation_guided_center_reconstruction.targets import point_membership
from scorw_diagnostics.core import text

from .common import WEATHER,bound,checked,digest,identity,read,require,seal,write
from .data import Dataset
from .losses import AnchorLoss,measure
from .router import route
from .utility_diagnostics import sample


def anchor_truth(processor,gt,anchors,device):
    """Create offline labels on fixed Clean truth using the untouched official anchor assignment."""
    boxes=np.asarray([row["box"] for row in gt],dtype=np.float64).reshape(-1,7)
    labels=processor.generate_label(gt_box_center=boxes,anchors=anchors.cpu().numpy(),mask=np.ones(len(boxes)))
    return {k:v.to(device) for k,v in processor.collate_batch([labels]).items()}


def target_choices(rows,gt,result,cfg):
    values={str(r["object_id"]):r["box"] for r in gt}
    h,w=cfg["grid"]
    choices={}
    for obs in rows:
        xy=values[obs["id"]][:2]
        x,y=(int(np.floor((a-b)/cfg["grid_step"])) for a,b in zip(xy,cfg["lidar_origin"],strict=True))
        if 0<=x<w and 0<=y<h:
            choices[obs["id"]]={k:int(z[0,y,x]) for k,z in result["selected"].items()}
    return choices


def observations(rows,gt):
    boxes=np.asarray([r["box"] for r in gt]).reshape(-1,7)
    points={k:[] for k in ("lidar","radar")}
    for row in rows:
        for k in points:
            v=row[k]
            mask=np.arange(v["voxel_features"].shape[1])[None]<v["voxel_num_points"][:,None]
            if k=="lidar":
                mask &= row["labels"]==1
            points[k].append([int(len(i)) for i in point_membership(v["voxel_features"][mask],boxes)])
    return [dict(id=str(g["object_id"]),distance=float(np.linalg.norm(boxes[i,:2])),
                 **{k:[v[i] for v in p] for k,p in points.items()}) for i,g in enumerate(gt)]


def modes(job,scope):
    if scope=="fixed20":
        return ("00","10","01","11")
    if scope=="full20" and job=="D3":
        return ("full","off","shared","soft","mask11")
    if scope=="full20" and job=="D2":
        return ("full","off")
    return ("full",)


def predict(model,output,mode):
    if mode=="full":
        return output["prediction"]
    return route(output["pack"],model.variant=="D2",mode)[0]


def payload(path,value=None):
    if value is not None:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.name+".partial")
        with gzip.open(tmp,"wt",encoding="utf8") as f:
            json.dump(value,f,allow_nan=False,separators=(",",":"))
        os.replace(tmp,path)
        return value
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def summarize_records(folder,scope,weather,rows):
    combos=list(rows[0]["arms"])
    scores=[]
    for name in combos:
        for protocol in ("F","O","O*"):
            values=[]
            for r in rows:
                entry=r["arms"][name]
                hits=entry["fixed"] if protocol=="F" else entry["official"]
                if protocol=="O" and entry["none"]:
                    hits={q:v|{"gt":0} for q,v in hits.items()}
                values.append(dict(matches=hits))
            for q,v in count_scores(values,True).items():
                scores.append(dict(scope=scope,weather=weather,arm=name,protocol=protocol,iou=q,frames=len(rows),**v))
    return scores


@torch.inference_mode()
def evaluate(root,hypes,setup,model,criterion,epoch,weight,scope,resume,freq=None):
    from predict import live_gt_observer
    from support import compare_gt,corner_array
    from opencood.tools import train_utils
    from v2xr_lidar_radar_baseline.metrics import valid_nms_candidates

    model.eval()
    cfg=setup["config"]
    if scope=="smoke":
        indices=setup["pilot"][:3]
    elif scope in ("pilot","fixed20"):
        indices=setup["pilot"]
    else:
        indices=list(range(cfg["validation_frames"]))
    weathers=("clean",) if scope=="clean" else WEATHER
    arms=modes(model.variant,scope)
    path=root/"evaluation"/model.variant/f"{epoch:02d}"/scope
    result_scores=[]
    for w in weathers:
        folder=path/w
        cid=bound(folder,dict(code=setup["source"], data=setup["payload"],fixed=setup["payload"]["fixed_gt"],
                              epoch=epoch,weight=weight,scope=scope,weather=w,indices=indices,arms=list(arms),freq=freq,
                              validation_shuffle="native shuffle at validation_seed plus official frame index"),
                  resume or (scope=="clean" and (folder/"CONTRACT.json").is_file()))
        if checked(folder):
            result_scores.extend(read(folder/"METRICS.json")["scores"])
            continue
        ds=Dataset(hypes,setup,"validate",w,indices)
        if [list(k) for k in ds.keys]!=setup["validation_keys"]:
            raise ValueError("Official evaluation keys differ from sealed validation")
        parity=ds.parity(0) if scope=="smoke" else None
        nworkers=2 if scope=="smoke" else cfg["workers"]
        loader=DataLoader(ds,batch_size=1,num_workers=nworkers,shuffle=False,collate_fn=ds.collate)
        items,names=[],[]
        rejected=Counter()
        processor=ds.native.post_processor
        orig_gt=processor.generate_gt_bbx
        for n,(batch,point,trace,sources) in enumerate(loader):
            i=indices[n]
            fname=f"frames/{i:04d}.json.gz"
            f=folder/fname
            meta=dict(contract=cid, frame=setup["validation_keys"][i], input=trace["batch"])
            if f.is_file():
                record=payload(f)
                if record["key"]!=meta or identity(record["payload"])!=record["id"]:
                    raise ValueError(f"Stored evaluation data differs: {f}")
                item=record["payload"]
            else:
                live=train_utils.to_device(batch,torch.device("cuda:0"))
                result=model(live["ego"],epoch=epoch,diagnostics=scope=="full20")
                _,official=live_gt_observer(processor,live,orig_gt)
                fixed=setup["fixed_gt"][i]
                ids={str(x["object_id"]) for x in official}
                if w=="clean":
                    compare_gt(official,fixed,f"Clean dual-modal GT {meta['frame']}")
                else:
                    compare_gt(official,[x for x in fixed if str(x["object_id"]) in ids],str(meta["frame"]))
                gt_np,fg_np=corner_array(official),corner_array(fixed)
                item=dict(frame=meta["frame"],roster=trace["samples"][0]["roster"],arms={})
                for arm in arms:
                    p=predict(model,result,arm)
                    with valid_nms_candidates(rejected):
                        box,score=processor.post_process(live,{"ego":p})
                    if any(t is not None and not torch.isfinite(t).all() for t in (box,score)):
                        raise ValueError("Nonfinite native detection")
                    item["arms"][arm]=dict(none=box is None,boxes=[] if box is None else box.cpu().tolist(),
                       scores=[] if score is None else score.cpu().tolist(),
                       fixed=match(box,score,fixed,fg_np),official=match(box,score,official,gt_np))
                if scope=="clean":
                    num=criterion(result["prediction"],live["ego"]["label_dict"])
                    if not torch.isfinite(num):
                        raise ValueError("Nonfinite official validation loss")
                    item["validation_loss"]=float(num)
                if scope=="full20":
                    item["targets"]=observations(sources[0],fixed)
                    if "pack" in result:
                        labels=anchor_truth(processor,fixed,batch["ego"]["anchor_box"],live["ego"]["record_len"].device)
                        prep=AnchorLoss(criterion,labels,(1,*cfg["grid"]))
                        measure_out=measure(prep,result["pack"],model.loss_scale,cfg)
                        utility=sample(result["pack"],measure_out,result["selected"],result["probability"],cfg,
                                       freq=freq,keep_raw=True,shared_policy=model.variant=="D2")
                        utility["composition"]=measure_out["composition"]
                        item["target_choices"]=target_choices(item["targets"],fixed,result,cfg)
                        raw={k:v.pop("raw") for k,v in utility.items() if "raw" in v}
                        raw_path=folder/f"utility/{i:04d}.json.gz"
                        payload(raw_path,raw)
                        item["utility"]=utility
                        item["utility_sha"]=digest(raw_path)
                payload(f,dict(key=meta,payload=item,id=identity(item)))
            if "utility_sha" in item:
                raw_name=f"utility/{i:04d}.json.gz"
                require(folder/raw_name,item["utility_sha"])
                names.append(raw_name)
            names.append(fname)
            items.append(item)
            if (n+1)%50==0 or n+1==len(indices):
                print(f"EVAL {model.variant} epoch={epoch} {scope}/{w} {n+1}/{len(indices)}",flush=True)
        if len(items)!=len(indices):
            raise ValueError("Incomplete official evaluation")
        expect=sum(len(setup["fixed_gt"][i]) for i in indices)
        scores=summarize_records(folder,scope,w,items)
        if any(x["GT"]!=expect for x in scores if x["protocol"]=="F"):
            raise ValueError("Evaluation fixed target total changed")
        write(folder/"METRICS.json",dict(scores=scores,geometry_filter=dict(rejected),native_parity=parity,
                                        validation_loss=(sum(r["validation_loss"] for r in items)/len(items)
                                                         if scope=="clean" else None)))
        seal(folder,cid,[*names,"METRICS.json"])
        result_scores.extend(scores)
    write(path/"METRICS.json",result_scores)
    return result_scores
