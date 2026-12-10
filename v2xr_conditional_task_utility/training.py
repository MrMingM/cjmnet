"""Train the four matched detectors and commit resumable full-state epochs."""
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from gspr_context_propagation_a7.common import array_sha
from gspr_stage2_supervision_validation.training import epochs_on_disk

from .baseline import official_hypes,make
from .common import WEATHER,bound,checked,digest,identity,read,require,seal,write
from .data import Dataset
from .evaluate import evaluate
from .losses import AnchorLoss,components
from .utility_diagnostics import sample


def hashes(module):
    return identity({n:array_sha(t.detach().cpu().contiguous().numpy()) for n,t in module.state_dict().items()})


def train_setup(info,job,indices=None):
    from checkpoint import seed
    from opencood.tools import train_utils
    from observe import module_inventory
    from v2xr_raygen_e0e3.stable_crop import configure

    cfg=info["config"]
    configure(torch)
    seed(cfg["seed"])
    h=official_hypes(info)
    dataset=Dataset(h,info,"train",indices=indices)
    if [list(k) for k in dataset.keys]!=info["train_keys"]:
        raise ValueError("Official Train key order differs")
    parity=[dataset.parity(i) for i in (0, 16, 31)] if indices is not None else None
    loader=DataLoader(dataset,batch_size=cfg["batch_size"],drop_last=True,shuffle=True,pin_memory=True,
                      num_workers=cfg["workers"] if indices is None else 2,prefetch_factor=4,
                      collate_fn=dataset.collate)
    model,criterion,before,after=make(h,job,cfg)
    initial=dict(native=hashes(model.native),rng_before=array_sha(before.numpy()),rng_after=array_sha(after.numpy()),
                 gspr=hashes(model.gspr) if model.gspr else None,
                 extras={k:hashes(getattr(model,k)) for k in ("lidar","radar","router")} if model.router else {},
                 native_input_parity=parity)
    model.to("cuda:0")
    criterion.to("cuda:0")
    opt=train_utils.setup_optimizer(h,model)
    sch=train_utils.setup_lr_schedular(h,opt,n_iter_per_epoch=len(loader))
    module_inventory(Path(info["paths"]["runtime"]))
    return h,loader,model,criterion,opt,sch,initial


def families(model):
    fields={"native":model.native}
    if model.gspr is not None:
        fields["gspr"]=model.gspr
    if model.router is not None:
        fields["router"]=model.router
        for k in ("lidar","radar"):
            b=getattr(model,k)
            fields.update({f"{k}_{name}":getattr(b,name) for name in ("encoder","classifier","regressor")})
    return {k:tuple(v.parameters()) for k,v in fields.items()}


def gradient_path(terms,groups,epoch):
    params=tuple(p for ps in groups.values() for p in ps if p.requires_grad)
    result={}
    for name in ("official","gspr_regularizer","point_supervision","explore","route"):
        if name not in terms:
            continue
        all_grads=torch.autograd.grad(terms[name],params,allow_unused=True,retain_graph=True)
        mapped={id(p):g for p,g in zip(params,all_grads,strict=True)}
        out={}
        for group,ps in groups.items():
            grads=[mapped[id(p)] for p in ps if mapped.get(id(p)) is not None]
            out[group]=sum(float(g.detach().float().square().sum()) for g in grads)**0.5
        result[name]=out
    if "explore" in result:
        v=result["explore"]
        if any(v[k] for k in ("gspr","native","router")) or not all(v[f"{m}_{h}"]>0 for m in ("lidar","radar") for h in ("classifier","regressor")):
            raise ValueError("Exploration gradients do not match isolated prediction-correction paths")
        if epoch>=4:
            v=result["route"]
            if not v["router"] or any(n for k,n in v.items() if k!="router") or not result["official"]["router"]:
                raise ValueError("Utility or official gradient did not take the isolated route")
    for name in ("gspr_regularizer","point_supervision"):
        if name in result and (result[name]["native"] or not result[name]["gspr"]):
            raise ValueError(f"Unexpected real smoke gradient for {name}")
    if not all(np.isfinite(v) for row in result.values() for v in row.values()):
        raise ValueError("Nonfinite decomposed gradients")
    return result


def fold(total,row):
    for k,v in row.items():
        if isinstance(v,dict):
            fold(total.setdefault(k,{}),v)
        elif isinstance(v,list):
            out=total.setdefault(k,[0]*len(v))
            for i,item in enumerate(v):
                out[i]+=item
        else:
            total[k]=total.get(k,0)+v


def candidate_frequency(rows):
    if not rows or "utility" not in rows[-1] or not rows[-1]["utility"]:
        return None
    return {k:int(np.argmax(rows[-1]["utility"][k]["best"])) for k in ("cls","reg")}


def snapshot(groups):
    return {n:[p.detach().cpu().clone() for p in params] for n,params in groups.items()}


def updates(groups,before):
    result={}
    for k,ps in groups.items():
        a=before[k]
        d=sum(float((p.detach().cpu()-t).double().square().sum()) for p,t in zip(ps,a,strict=True))**0.5
        base=sum(float(t.double().square().sum()) for t in a)**0.5
        result[k]=dict(l2=d,relative_l2=d/max(base,1e-12))
    return result


def empty_probe(model,criterion,batch,labels,cfg):
    """Two all-batch-empty sensor controls derived from the same real smoke inputs."""
    result={}
    for name in ("lidar","radar"):
        ego=batch.copy()
        key="processed_"+name
        ego[key]={k:v[:0] for k,v in ego[key].items()}
        model.train()
        out=model(ego,epoch=4)
        targets=labels[:0] if name=="lidar" else labels
        terms,_=components(model,criterion,out,ego["label_dict"],targets,cfg,4)
        terms["total"].backward()
        if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError("Nonfinite gradient in all-empty modality control")
        if "pack" in out and out["pack"]["valid"][:,[1 if name=="lidar" else 2,3]].any():
            raise ValueError("All-empty modality was routed")
        result[name]=dict(loss=float(terms["total"].detach()),roster=ego["record_len"].tolist())
        model.zero_grad(set_to_none=True)
    return result


def execute(root,setup,job,smoke,resume):
    from checkpoint import rng,restore,restore_rng,save,seed,state
    from opencood.tools import train_utils

    cfg=setup["config"]
    stage="smoke" if smoke else "train"
    folder=root/stage/job
    job_info=dict(source=setup["source"],job=job,stage=stage,contract=identity(setup),
                  torch=str(torch.__version__),hip=torch.version.hip,device=torch.cuda.get_device_name(0),
                  physical=os.environ["ROCR_VISIBLE_DEVICES"],hash_seed=os.environ["PYTHONHASHSEED"])
    cid=bound(folder,job_info,resume)
    if checked(folder):
        return
    picks=np.linspace(0,cfg["train_frames"]-1,32,dtype=int).tolist() if smoke else None
    h,loader,model,criterion,opt,sch,initial=train_setup(setup,job,picks)
    groups=families(model)
    count=4 if smoke else cfg["updates_per_epoch"]
    epochs=2 if smoke else cfg["epochs"]
    if len(loader)!=count:
        raise ValueError("Physical batch=8 update count differs")
    rows=epochs_on_disk(folder,cid,epochs)
    if rows:
        restore(folder/"epochs"/f"{len(rows):02d}"/"state.pth",model,opt,sch,criterion,cid,len(rows))
    if smoke and not rows:
        saved=rng()
        try:
            seed(cfg["validation_seed"])
            evaluate(root,h,setup,model,criterion,1,hashes(model),"smoke",resume)
        finally:
            restore_rng(saved)
    for n in range(len(rows)+1,epochs+1):
        epoch=4 if smoke and n==2 else n
        dest=folder/"epochs"/f"{n:02d}"
        dest.mkdir(parents=True,exist_ok=True)
        partial=dest/"TRAIN_BATCHES.partial"
        batch_path=dest/"TRAIN_BATCHES.jsonl.gz"
        staged=dest/"TRAIN_COMMIT.json"
        before_eval=dest/"before_validation.pth"
        if staged.is_file() and not smoke:
            row=read(staged)
            if row["contract"]!=cid or row["epoch"]!=n:
                raise ValueError("Uncommitted Train epoch differs")
            for name,sha in row["hashes"].items():
                require(dest/name,sha)
            before_eval=dest/"before_validation.pth"
            restore(before_eval,model,opt,sch,criterion,cid,n)
        else:
            torch.cuda.reset_peak_memory_stats()
            start=monotonic()
            model.train()
            model.set_stage(epoch)
            prev=snapshot(groups)
            finished,summary,utility,timing=Counter(),Counter(),{},[]
            stream=sha256()
            gradient_norms=Counter()
            smoke_grad={}
            with gzip.open(partial,"wt",encoding="utf8") as output:
                for step,(batch,lab,audit,_) in enumerate(loader,1):
                    started=monotonic()
                    opt.zero_grad(set_to_none=True)
                    ego=train_utils.to_device(batch["ego"],torch.device("cuda:0"))
                    tags=lab.to("cuda:0",non_blocking=True)
                    out=model(ego,epoch)
                    if smoke and step==1:
                        raw=criterion(out["prediction"],ego["label_dict"])
                        x=out["prediction"]["psm"]
                        p=AnchorLoss(criterion,ego["label_dict"],(len(x),*x.shape[-2:]))
                        a,b=p.reduce(out["prediction"])
                        torch.testing.assert_close(raw,a+b,atol=1e-6,rtol=1e-6)
                        torch.testing.assert_close(criterion.loss_dict["conf_loss"],a,atol=1e-6,rtol=1e-6)
                        torch.testing.assert_close(criterion.loss_dict["reg_loss"],b,atol=1e-6,rtol=1e-6)
                        smoke_grad["loss_equivalence"]=dict(cls=float(a.detach()),reg=float(b.detach()))
                        if n==1:
                            smoke_grad["first_heads"]={k:array_sha(t.detach().cpu().numpy()) for k,t in out["prediction"].items()}
                    terms,measured=components(model,criterion,out,ego["label_dict"],tags,cfg,epoch)
                    log={k:float(t.detach()) for k,t in terms.items()}
                    summary.update(log)
                    batch_utility=None
                    if measured is not None:
                        batch_utility=sample(out["pack"],measured,out["selected"],out["probability"],cfg,shared_policy=job=="D2")
                        batch_utility["composition"]=measured["composition"]
                        fold(utility,batch_utility)
                    if smoke and step==2:
                        smoke_grad["paths"]=gradient_path(terms,groups,epoch)
                    terms["total"].backward()
                    grads=[p.grad for p in model.parameters() if p.grad is not None]
                    if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all():
                        raise ValueError("Missing or nonfinite train gradients")
                    for k,params in groups.items():
                        norm=[p.grad.detach().float().square().sum() for p in params if p.grad is not None]
                        gradient_norms[k]+=float(torch.stack(norm).sum().sqrt()) if norm else 0.
                    opt.step()
                    if smoke and n==1:
                        smoke_grad.setdefault("stage_a_updates",[]).append(
                            dict(step=step,native=hashes(model.native),gspr=hashes(model.gspr) if model.gspr else None))
                    stream.update(bytes.fromhex(audit["batch"]))
                    finished.update(samples=len(audit["samples"]),steps=1,retained=int((tags==1).sum()),
                                    added=int((tags==0).sum()),unknown=int((tags<0).sum()))
                    for item in audit["samples"]:
                        finished.update(item["weather"])
                        finished["multi_cav"]+=len(item["roster"])>1
                    output.write(json.dumps(dict(step=step,audit=audit,loss=log,utility=batch_utility),allow_nan=False)+"\n")
                    timing.append(monotonic()-started)
                    if step==1 or step%25==0 or step==count:
                        print(f"TRAIN {job} epoch={epoch} step={step}/{count} loss={log['total']:.5f}",flush=True)
                    del out,terms,measured,tags,grads
            os.replace(partial,batch_path)
            if finished["steps"]!=count or finished["samples"]!=count*cfg["batch_size"] or not all(finished[w] for w in WEATHER) or not finished["multi_cav"]:
                raise ValueError(f"Actual Train update/weather roster coverage differs: {finished}")
            delta=updates(groups,prev)
            if "router" in delta and epoch<4 and (delta["router"]["l2"]!=0 or gradient_norms["router"]!=0):
                raise ValueError("Frozen router was changed by optimizer or weight decay")
            memory=dict(peak_allocated=int(torch.cuda.max_memory_allocated()),peak_reserved=int(torch.cuda.max_memory_reserved()),
                        mean_step_s=float(np.mean(timing)),seconds=monotonic()-start,parameters=sum(p.numel() for p in model.parameters()))
            row=dict(contract=cid,epoch=n,logical_stage=epoch,initial=initial,input_sha=stream.hexdigest(),counts=dict(finished),
                     loss={k:v/count for k,v in summary.items()},utility=utility,native=hashes(model.native),
                     gspr=hashes(model.gspr) if model.gspr else None,gradient_norm={k:v/count for k,v in gradient_norms.items()},
                     updates=delta,memory=memory,smoke=smoke_grad,lrs=[float(g["lr"]) for g in opt.param_groups],
                     ema=model.loss_scale.ema.tolist() if model.router else None)
            save(dest/"weights.pth",model.state_dict())
            save(before_eval,state(model,opt,sch,criterion,n,cid))
            row["hashes"]={k:digest(dest/k) for k in ("weights.pth","before_validation.pth",batch_path.name)}
            if not smoke:
                write(staged,row)
            if smoke and n==2:
                model.set_stage(4)
                row["smoke"]["empty"]=empty_probe(model,criterion,ego,lab.to("cuda:0"),cfg)
                restore(before_eval,model,opt,sch,criterion,cid,n)
                row["smoke"]["restored"]=True
        saved=rng()
        try:
            seed(cfg["validation_seed"])
            torch.cuda.empty_cache()
            if not smoke:
                evaluate(root,h,setup,model,criterion,n,row["hashes"]["weights.pth"],"clean",True)
                if n in cfg["pilot_epochs"]:
                    seed(cfg["validation_seed"])
                    evaluate(root,h,setup,model,criterion,n,row["hashes"]["weights.pth"],"pilot",True)
        finally:
            restore_rng(saved)
        sch.step(n-1)
        save(dest/"state.pth",state(model,opt,sch,criterion,n,cid))
        row["hashes"]["state.pth"]=digest(dest/"state.pth")
        if not smoke:
            summary_file=root/"evaluation"/job/f"{n:02d}"/"clean"/"METRICS.json"
            row["clean_report_sha"]=digest(summary_file)
        write(dest/"EPOCH.json",row)
        rows.append(row)
        print(f"PASS {job}/{stage} epoch={n}/{epochs} committed",flush=True)
    names={"TRAINING_HISTORY.json":rows,"SHARED_INITIALIZATION_AUDIT.json":initial,
           "MEMORY_RUNTIME_REPORT.json":[r["memory"] for r in rows],
           "BYPASS_GRADIENT_REPORT.json":[r["gradient_norm"] for r in rows],
           "GRADIENT_PATH_REPORT.json":[r["smoke"].get("paths",{}) for r in rows]}
    if smoke:
        names["SMOKE_TEST_REPORT.json"]=dict(checks=[r["smoke"] for r in rows],steps=count,physical_batch=8)
        names["LOSS_EQUIVALENCE_REPORT.json"]=[r["smoke"]["loss_equivalence"] for r in rows]
    for name,data in names.items():
        write(folder/name,data)
    seal(folder,cid,[*names,*(f"epochs/{r['epoch']:02d}/{k}" for r in rows for k in (*r["hashes"],"EPOCH.json"))])


def final_evaluation(root,info,job,resume):
    from checkpoint import seed
    train=root/"train"/job
    if not checked(train):
        raise ValueError(f"{job} requires the completed 20-round training contract")
    cfg=info["config"]
    rows=read(train/"TRAINING_HISTORY.json")
    if len(rows)!=20 or rows[-1]["epoch"]!=20:
        raise ValueError("Missing fixed last-epoch checkpoint")
    h=official_hypes(info)
    model,criterion,_,_=make(h,job,cfg)
    model.to("cuda:0").eval()
    criterion.to("cuda:0")
    path=train/"epochs/20/weights.pth"
    sha=rows[-1]["hashes"]["weights.pth"]
    require(path,sha)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    before=hashes(model)
    seed(cfg["validation_seed"])
    evaluate(root,h,info,model,criterion,20,sha,"full20",resume,candidate_frequency(rows))
    if job=="D3":
        seed(cfg["validation_seed"])
        evaluate(root,h,info,model,criterion,20,sha,"fixed20",resume)
    if before!=hashes(model):
        raise ValueError("Frozen evaluation modified weights, BN or EMA")
