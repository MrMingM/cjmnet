"""Frozen D3 four-option comparisons on the original aggregated anchor losses."""
import numpy as np
import torch
from torch.nn.functional import one_hot

from v2xr_conditional_task_utility.evaluate import anchor_truth, target_choices
from v2xr_conditional_task_utility.losses import AnchorLoss, candidate_predictions, masks, utilities
from v2xr_conditional_task_utility.router import TASKS, masked_logits, route, routed

COSTS = (0., .01, .02, .05, .10, .15)
BETAS = (0., .5, 1., 1.5, 2., 2.5, 3.)


def cost_name(c):
    return f"Cost{round(c*100):03d}"


def beta_name(b):
    return f"Bias{round(b*10):02d}"


def selected(values, legal, active):
    # torch.argmax preserves the original fixed combination order (00, 10, 01, 11).
    return masked_logits(values, legal).argmax(1).masked_fill(~active, 0)


def gather_heads(pack, choices):
    heads={}
    for key,name in zip(TASKS,("psm","rm"),strict=True):
        weights=one_hot(choices[key],4).permute(0,3,1,2).to(pack["joint"][name])
        heads[name]=routed(pack["joint"][name],pack["left"][name],pack["right"][name],weights)
    return heads


def measured(pack, point_model, criterion, processor, gt, anchors, cfg):
    data=anchor_truth(processor,gt,anchors,pack["joint"]["psm"].device)
    prep=AnchorLoss(criterion,data,(1,*cfg["grid"]))
    active,composition=masks(prep,pack,cfg["hard_negative"])
    maps=[prep.maps(row,cfg["batch_size"]) for row in candidate_predictions(pack)]
    losses={k:torch.stack([row[k] for row in maps],1) for k in TASKS}
    if any(not values.isfinite().all() for values in losses.values()):
        raise ValueError("Nonfinite candidate losses")
    scale=point_model.loss_scale
    if scale.training or not scale.seen.all() or not scale.ema.isfinite().all():
        raise ValueError("Expected the D3 checkpoint's initialized frozen EMA")
    denom={k:scale.use(i,losses[k][:,0],active[k],cfg,update=False) for i,k in enumerate(TASKS)}
    raw={k:values[:,:1]-values for k,values in losses.items()}
    normalized={k:raw[k]/denom[k] for k in TASKS}
    return raw,normalized,active,prep.pos.any(-1),composition


def oracle(pack,raw,gain,active,cfg):
    legal=pack["valid"]
    zero={k:torch.zeros_like(active[k],dtype=torch.long) for k in TASKS}
    indep={k:selected(raw[k],legal,active[k]) for k in TASKS}
    shared_gain=torch.where(active["reg"][:,None],.5*(gain["cls"]+gain["reg"]),gain["cls"])
    shared=selected(shared_gain,legal,active["cls"])
    clipped=selected(utilities(shared_gain,legal,cfg|{"utility_cost":0}),legal,active["cls"])
    clipped_differences={k:int(((shared!=clipped)&active[k]).sum()) for k in TASKS}
    return {
        "OracleSharedZeroCost":{k:shared.masked_fill(~active[k],0) for k in TASKS},
        "OracleIndependentZeroCost":indep,
        "OracleClsOnly":zero|{"cls":indep["cls"]},
        "OracleRegOnly":zero|{"reg":indep["reg"]},
        "OracleIndependentCost015":{k:selected(utilities(gain[k],legal,cfg),legal,active[k]) for k in TASKS},
    },clipped_differences


def biased(pack,beta):
    return {k:masked_logits(torch.cat((v[:,:1]-beta,v[:,1:]),1),pack["valid"]).argmax(1)
            for k,v in pack["logits"].items()}


def counts(ids, active, positive):
    def bins(t):
        return torch.bincount(t.reshape(-1),minlength=4).tolist()
    return {k:dict(all=bins(ids[k]),active=bins(ids[k][active[k]]),
                   positive=bins(ids[k][active[k]&positive]),negative=bins(ids[k][active[k]&~positive]))
            for k in TASKS}|{"different_at_positive":int(((ids["cls"]!=ids["reg"])&positive).sum()),
                              "different_all":int((ids["cls"]!=ids["reg"]).sum())}


def vectors(pack,gain,active,positive):
    raw={}
    for k in TASKS:
        use=active[k]
        legal=pack["valid"].expand_as(pack["logits"][k])
        for key,value in (("gain",gain[k]),("legal",legal),("logits",pack["logits"][k])):
            raw[f"{k}_{key}"]=value.permute(0,2,3,1)[use].cpu().numpy()
        raw[f"{k}_positive"]=positive[use].cpu().numpy()
    if np.count_nonzero(raw["cls_positive"]) != len(raw["reg_positive"]) or not raw["reg_positive"].all():
        raise ValueError("Regression and positive classification cells do not align")
    return raw


def interventions(job,model,result,criterion,processor,gt,anchors,cfg,targets):
    pack=result["pack"]
    raw,gain,active,positive,composition=measured(pack,model,criterion,processor,gt,anchors,cfg)
    baseline="Learned" if job=="E1" else beta_name(0)
    ema=model.loss_scale.ema.tolist()
    metadata=dict(composition=composition,ema=dict(zip(TASKS,ema,strict=True)),ema_floor=cfg["ema_floor"],
                  floor_applied={k:v<cfg["ema_floor"] for k,v in zip(TASKS,ema,strict=True)})
    choices={baseline:result["selected"]}
    if job=="E1":
        for option in ("00","10","01","11"):
            _,ids,_=route(pack,False,option)
            choices["Fixed"+option]=ids
        other,metadata["shared_clipped_choice_difference"]=oracle(pack,raw,gain,active,cfg)
        choices.update(other)
        vectors_out=None
    else:
        for c in COSTS:
            choices[cost_name(c)]={k:selected(utilities(gain[k],pack["valid"],cfg|{"utility_cost":c}),
                                               pack["valid"],active[k]) for k in TASKS}
        for b in BETAS[1:]:
            choices[beta_name(b)]=biased(pack,b)
        if any(not torch.equal(num,result["selected"][k]) for k,num in biased(pack,0).items()):
            raise ValueError("Zero-bias D3 routing differs from native")
        vectors_out=vectors(pack,gain,active,positive)
    metadata["choices"]={name:counts(ids,active,positive) for name,ids in choices.items()}
    if job=="E1":
        metadata["target_choices"]={name:target_choices(targets,gt,{"selected":ids},cfg) for name,ids in choices.items()}
    return ((name,gather_heads(pack,ids)) for name,ids in choices.items() if name!=baseline),metadata,vectors_out
