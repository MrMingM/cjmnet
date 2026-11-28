"""Scene-isolated statistical probes and paired frame-block uncertainty."""
from collections import Counter, defaultdict
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS=("both_fail","harm","help","both_success")


def metric(y,p):
    if len(set(y))<2:
        return None
    return dict(roc=float(roc_auc_score(y,p)),pr=float(average_precision_score(y,p)))


def scene_interval(differences,seed=27):
    x=np.asarray(differences,float)
    if not len(x):
        return dict(n_scenes=0,mean=None,ci95=None)
    sim=np.random.default_rng(seed).choice(x,size=(2000,len(x)),replace=True).mean(1)
    return dict(n_scenes=len(x),mean=float(x.mean()),
                ci95=np.quantile(sim,(.025,.975)).tolist() if len(x)>=4 else None)


def increment(rows,views,predictions):
    if not rows:
        return dict(n=0,counts={},metrics={},increments={})
    y=np.asarray([LABELS.index(r["outcome"]) for r in rows])
    scenes=np.asarray([r["scene"] for r in rows])
    finite=np.logical_and.reduce([np.isfinite(p).all(1) for p in predictions.values()])
    result=dict(n=len(rows),evaluated=int(finite.sum()),not_evaluated=int((~finite).sum()),
                counts=dict(Counter(r["outcome"] for r in rows)),metrics={},increments={})
    for kind,cls in (("help",2),("harm",1)):
        result["metrics"][kind]={}
        by={}
        for v,p in predictions.items():
            result["metrics"][kind][v]=metric(y[finite]==cls,p[finite,cls])
            by[v]={s:metric(y[(scenes==s)&finite]==cls,p[(scenes==s)&finite,cls])
                   for s in np.unique(scenes)}
        for old,new in zip(views[:-1],views[1:],strict=True):
            table={}
            for m in ("roc","pr"):
                vals=[by[new][s][m]-by[old][s][m] for s in np.unique(scenes)
                      if by[new][s] is not None and by[old][s] is not None]
                table[m]=scene_interval(vals)
            result["increments"][f"{kind}/{new}-{old}"]=table
    return result


def probes(rows):
    views=("C0","C1","C2","C3")
    if not rows:
        return dict(status="insufficient",n=0,experiments={})
    weather=np.asarray([r["weather"] for r in rows])
    scenes=np.asarray([r["scene"] for r in rows])
    y=np.asarray([LABELS.index(r["outcome"]) for r in rows])
    design={v:np.asarray([sum((r["features"][k] for k in views[:i+1]),[]) for r in rows],float)
            for i,v in enumerate(views)}
    report={}
    for target in ("clean","fog","snow"):
        for source in (("clean",) if target=="clean" else ("fog","snow")):
            use=weather==target
            pred={v:np.full((len(rows),4),np.nan) for v in views}
            folds={}
            for s in np.unique(scenes[use]):
                fit=(weather==source)&(scenes!=s)
                test=use&(scenes==s)
                folds[s]=dict(train_n=int(fit.sum()),test_n=int(test.sum()),
                              train_scenes=sorted(set(scenes[fit])),
                              missing_classes=[LABELS[k] for k in range(4) if k not in set(y[fit])])
                if min(np.count_nonzero(y[fit]==1),np.count_nonzero(y[fit]==2))==0:
                    folds[s]["status"]="no_help_or_harm_training_class"
                    continue
                for v,x in design.items():
                    net=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
                    with warnings.catch_warnings():
                        warnings.simplefilter("error",ConvergenceWarning)
                        net.fit(x[fit],y[fit])
                    pp=net.predict_proba(x[test])
                    block=np.zeros((int(test.sum()),4))
                    block[:,net[-1].classes_]=pp
                    pred[v][test]=block
            key=f"{source}_to_{target}"
            result=increment([r for r,k in zip(rows,use) if k],views,{v:p[use] for v,p in pred.items()})
            result["folds"]=folds
            report[key]=result
    return dict(status="complete",n=len(rows),experiments=report,model="standardized multinomial logistic C=1",
                class_order=LABELS)


def frame_blocks(rows):
    groups=defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(rows):
        groups[row["scene"]][row["index"]].append(i)
    blocks=[]
    for frames in groups.values():
        ordered=sorted(frames)
        blocks.append([[i for k in ordered[start:start+16] for i in frames[k]]
                       for start in range(0,len(ordered),16)])
    return blocks


def paired(rows,fields):
    if not rows:
        return dict(n=0,n_scenes=0)
    x=np.asarray([[r[k] for k in fields] for r in rows],float)
    require_finite=np.isfinite(x).all()
    if not require_finite:
        raise ValueError("Nonfinite paired effect")
    blocks=frame_blocks(rows)
    rng=np.random.default_rng(27)
    values=[]
    for _ in range(500):
        ids=[i for b in blocks for j in rng.integers(len(b),size=len(b)) for i in b[j]]
        values.append(x[ids].mean(0))
    ci=np.quantile(values,(.025,.975),axis=0).T
    scenes={}
    for s in sorted({r["scene"] for r in rows}):
        a=x[[r["scene"]==s for r in rows]]
        scenes[s]=dict(n=len(a),mean=dict(zip(fields,a.mean(0).tolist(),strict=True)))
    return dict(n=len(rows),n_scenes=len(scenes),scenes=scenes,
                mean=dict(zip(fields,x.mean(0).tolist(),strict=True)),
                sums=dict(zip(fields,x.sum(0).tolist(),strict=True)),
                ci95=dict(zip(fields,ci.tolist(),strict=True)),draws=500,block_frames=16)


def positive(report,key,metrics=("roc","pr")):
    value=report.get("increments",{}).get(key,{})
    return all(value.get(k,{}).get("ci95") and value[k]["ci95"][0]>0 for k in metrics)


def sufficient(rows):
    counts=Counter(r["outcome"] for r in rows)
    return len(rows)>=50 and len({r["scene"] for r in rows})>=4 and counts["help"]+counts["harm"]>=10
