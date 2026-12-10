"""Recompute cost/bias diagnostics from native saved per-cell logits and gains."""
from collections import defaultdict
import itertools

import numpy as np

COSTS=(0.,.01,.02,.05,.10,.15)
BETAS=(0.,.5,1.,1.5,2.,2.5,3.)
COMBINATIONS=("00","10","01","11")


def net_values(gain,valid,cost):
    out=np.clip(gain,-1,1)
    out[:,1:]-=cost
    out[:,0]=0
    return np.where(valid,out,-np.inf)


def ranked(scores,positive):
    if not len(scores):
        return dict(ranked_n=0,positive_n=0,base_rate=None,auroc=None,auprc=None)
    order=np.argsort(-scores,kind="stable")
    y=positive[order]
    score=scores[order]
    cuts=np.r_[np.flatnonzero(score[:-1]!=score[1:])+1,len(y)]
    offsets=np.r_[0,cuts[:-1]]
    totp=np.cumsum(y)[cuts-1]
    pos=totp[-1]
    neg=len(y)-pos
    p=np.diff(np.r_[0,totp])
    n=cuts-offsets-p
    f=cuts-totp
    # Rank ties receive half credit. AP is the precision-recall step integral at distinct scores.
    auc=float(np.sum(p*(neg-f+n/2),dtype=np.float64)/(pos*neg)) if pos and neg else None
    ap=float(np.sum(p/pos*totp/cuts,dtype=np.float64)) if pos else None
    return dict(ranked_n=len(y),positive_n=int(pos),base_rate=float(pos/len(y)),auroc=auc,auprc=ap)


def predictability(logits,gain,legal,best,active):
    has_alt=legal[:,1:].any(1)&active
    best_gt=best.max(1)>0
    masked=np.where(legal[:,1:],logits[:,1:],-np.inf)
    margin=masked.max(1)-logits[:,0]
    eligible=has_alt&best_gt
    top_pred=np.argmax(masked[eligible],axis=1)+1
    top_true=best[eligible].argmax(1)
    correct=int((top_pred==top_true).sum())
    concordance=0.
    comparable=0
    for a,b in itertools.combinations((1,2,3),2):
        keep=eligible&legal[:,a]&legal[:,b]&(gain[:,a]!=gain[:,b])
        p=np.sign(logits[keep,a]-logits[keep,b])
        g=np.sign(gain[keep,a]-gain[keep,b])
        concordance+=int((p==g).sum())+.5*int((p==0).sum())
        comparable+=len(p)
    return ranked(margin[has_alt],best_gt[has_alt])|dict(
        active=int(active.sum()),no_legal_non00=int((active&~has_alt).sum()),
        ranked_positive=correct,expected_best_non00=int(eligible.sum()),valid_pairs=comparable,
        ranking_top1_accuracy=correct/int(eligible.sum()) if eligible.any() else None,
        ranking_pair_accuracy=concordance/comparable if comparable else None)


class Scan:
    def __init__(self):
        self.parts=defaultdict(list)

    def collect(self,path):
        with np.load(path,allow_pickle=False) as package:
            for k in package.files:
                self.parts[k].append(package[k])

    def finish(self,weather,choices,ema):
        arr={k:np.concatenate(v,axis=0) for k,v in self.parts.items()}
        if not arr:
            return [],[],[]
        costs,biases,rank=[],[],[]
        for cost in COSTS:
            options={k:net_values(arr[k+"_gain"],arr[k+"_legal"],cost) for k in ("cls","reg")}
            targets=arr["cls_positive"]
            disagreement=int((options["cls"][targets].argmax(1)!=options["reg"].argmax(1)).sum())
            for task,(vals) in options.items():
                g,l=arr[task+"_gain"],arr[task+"_legal"]
                raw=(np.where(l[:,1:],g[:,1:],-np.inf).max(1)>0)
                best=vals.max(1)
                winning=vals.argmax(1)
                for name,mask in splits(arr[task+"_positive"]):
                    win=winning[mask]
                    v=best[mask]
                    pos=v[v>0]
                    ratios=dict(n=len(v),raw_positive=int(raw[mask].sum()),net_positive=len(pos),
                         net_positive_fraction=float(len(pos)/len(v)) if len(v) else None,
                         raw_ema=ema["ema"][task],ema_floor=ema["ema_floor"],floor_applied=ema["floor_applied"][task],
                         actual_ema_denominator=max(ema["ema"][task],ema["ema_floor"]),
                         positive_task_differences=disagreement,positive_task_cells=len(options["reg"]))
                    q=[.1,.5,.9,.99]
                    for prefix,x in (("best_net",v),("positive_net",pos)):
                        vals_q=np.quantile(x,q).tolist() if len(x) else [None]*len(q)
                        ratios.update({f"{prefix}_p{round(p*100)}":s for p,s in zip(q,vals_q,strict=True)})
                    costs.append(dict(weather=weather,task=task,population=name,cost=cost,**ratios,
                                      **{k:int(n) for k,n in zip(COMBINATIONS,np.bincount(win,minlength=4),strict=True)}))
        for task in ("cls","reg"):
            gain,valid,logits,p=(arr[f"{task}_{k}"] for k in ("gain","legal","logits","positive"))
            for cost in (0.,.15):
                vals=net_values(gain,valid,cost)
                best=vals.max(1)
                positive=best>0
                for group,mask in splits(p):
                    rank.append(dict(weather=weather,task=task,population=group,cost=cost,
                                     **predictability(logits,gain,valid,vals,mask)))
                for beta in BETAS:
                    layer=np.where(valid,logits,-np.inf)
                    layer[:,0]-=beta
                    actual=layer.argmax(1)
                    picked=vals[np.arange(len(vals)),actual]
                    nonzero=actual!=0
                    for group,mask in splits(p):
                        n=int(mask.sum())
                        above=int((positive&mask).sum())
                        used=int((nonzero&mask).sum())
                        false=int((nonzero&~positive&mask).sum())
                        captured=int(((picked>0)&mask).sum())
                        biases.append(dict(weather=weather,task=task,population=group,cost=cost,beta=beta,
                              active=n,non00=used,non00_fraction=used/n if n else None,
                              all_grid_non00=sum(choices[f"Bias{round(beta*10):02d}"][task]["all"][1:]),
                              all_grid_n=sum(choices[f"Bias{round(beta*10):02d}"][task]["all"]),
                              opportunities=above,captured=captured,captured_fraction=captured/above if above else None,
                              false_open=false,false_open_fraction=false/used if used else None,
                              false_open_among_no_opportunity=false/(n-above) if n>above else None,
                              regret=float((best[mask]-picked[mask]).mean(dtype=np.float64)) if n else None,
                              regret_00=float(best[mask].mean(dtype=np.float64)) if n else None))
        return costs,biases,rank


def splits(p):
    return (("all",np.ones_like(p,dtype=bool)),("positive",p),("negative",~p))
