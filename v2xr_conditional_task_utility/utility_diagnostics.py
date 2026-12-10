"""Summarize the options learned by the router using frozen loss scales."""
import torch
from .router import TASKS


@torch.no_grad()
def sample(pack, measurement, selected, probability, cfg, freq=None, keep_raw=False, shared_policy=False):
    valid=pack["valid"].expand_as(pack["logits"]["cls"])
    active=measurement["active"]
    u=measurement["utility"]
    raw=measurement["raw_gain"]
    summary={}
    for k in TASKS:
        mask=active[k]
        loss=measurement["losses"][k].permute(0,2,3,1)[mask]
        net=u[k].permute(0,2,3,1)[mask]
        gain=raw[k].permute(0,2,3,1)[mask]
        allowed=valid.permute(0,2,3,1)[mask]
        best=net.argmax(1)
        actual=selected[k][mask]
        indexes=torch.arange(len(actual),device=actual.device)
        picked=net[indexes,actual]
        optimum=net[indexes,best]
        inter=measurement["interaction"][k][mask]
        has_gain=((gain[:,1:]>0)&allowed[:,1:]).any(1)
        passed=optimum>0
        row=dict(n=len(actual), best=torch.bincount(best,minlength=4).tolist(),
                 selected=torch.bincount(actual,minlength=4).tolist(), correct=int((best==actual).sum()),
                 combined_utility=float(picked.sum()), best_utility=float(optimum.sum()), regret=float((optimum-picked).sum()),
                 negative_choice=int((gain[indexes,actual]<0).sum()), missed_positive=int((has_gain&(gain[indexes,actual]<=0)).sum()),
                 any_gain=int(has_gain.sum()), passed_threshold=int(passed.sum()),
                 chosen_11=int((actual==3).sum()), eligible=allowed.sum(0).tolist(),
                 candidate_loss=(loss*allowed).sum(0).tolist(),
                 probability=probability[k].permute(0,2,3,1)[mask].sum(0).tolist(),
                 target_probability=(u["shared" if shared_policy else k]/cfg["temperature"]).softmax(1).permute(0,2,3,1)[mask].sum(0).tolist(),
                 interaction_groups={})
        for name,inside in (("valid",allowed[:,3]),("gain",allowed[:,3]&has_gain),
                            ("threshold",allowed[:,3]&passed),("chosen11",actual==3)):
            vals=inter[inside]
            row["interaction_groups"][name]=dict(n=len(vals),positive=int((vals>0).sum()),negative=int((vals<0).sum()),
                                                  exactly_zero=int((vals==0).sum()),sum=float(vals.sum()))
        counter={}
        for name,i in [("00",0),("10",1),("01",2),("11",3)]+([("train_frequency",freq[k])] if freq else []):
            take=torch.where(allowed[:,i],i,0)
            counter[name]=float((optimum-net[indexes,take]).sum())
        row["counterfactual_regret"]=counter
        side=0 if k=="cls" else 1
        name=("psm","rm")[side]
        row["correction_by_occupancy"]={}
        for source,correction in (("lidar","left"),("radar","right")):
            occupancy=pack["e_l" if source=="lidar" else "e_r"][:,0]>0
            norm=pack[correction][name].detach().square().sum(1).sqrt()
            for state,local in (("occupied",occupancy),("empty",~occupancy)):
                row["correction_by_occupancy"][f"{source}_{state}"]=dict(cells=int(local.sum()),l2_sum=float(norm[local].sum()))
        if keep_raw:
            # Preserve every supervised cell and its valid counterfactuals for post hoc strata.
            row["raw"]=dict(cell=mask.nonzero().tolist(),loss=loss.tolist(),selected=actual.tolist(),
                            valid=allowed.tolist(),utility=torch.where(allowed,net,0).tolist(),
                            logits=pack["logits"][k].permute(0,2,3,1)[mask].tolist(),
                            probability=probability[k].permute(0,2,3,1)[mask].tolist(), interaction=inter.tolist())
        summary[k]=row
    pos=active["reg"] & active["cls"]
    left,right=(u[t].argmax(1) for t in TASKS)
    joint=u["shared"].argmax(1)
    independent=torch.zeros_like(pos,dtype=u["cls"].dtype)
    co=torch.zeros_like(independent)
    for k,top in zip(TASKS,(left,right),strict=True):
        key=measurement["losses"][k]
        independent+=key.gather(1,top[:,None]).squeeze(1)
        co+=key.gather(1,joint[:,None]).squeeze(1)
    summary["divergence"]=dict(n=int(pos.sum()),optimal_different=int(((left!=right)&pos).sum()),
          actual_different=int(((selected["cls"]!=selected["reg"])&pos).sum()),raw_shared_minus_independent=float((co-independent)[pos].sum()))
    return summary
