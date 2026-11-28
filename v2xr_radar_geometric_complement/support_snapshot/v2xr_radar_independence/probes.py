"""Fixed four-outcome counts and scene-held-out, cross-weather statistics."""
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WEATHERS=("fog","snow")


def control(rows, results):
    report={}
    for w,d in results.items():
        items=[r for r in rows if r["weather"]==w]
        targets=[r for r in items if r["matched"]]
        outcomes=Counter(r["outcome"] for r in targets)
        n=len(targets)
        scenes=len({r["scene"] for r in targets})
        flips=outcomes["help"]+outcomes["harm"]
        report[w]=dict(n=n,scenes=scenes,sufficient=n>=50 and scenes>=4 and flips>=10,
                       outcomes=outcomes, all_eligible_outcomes=Counter(r["outcome"] for r in items),
                       net=outcomes["help"]-outcomes["harm"], point_control_frames=d["point_control"],
                       paired=d["paired"].get("eq2-eq1"),fp=d["targets"].get("eq2-eq1",{}).get("all"))
    return dict(weather=report, matching="within-target same point, occupied-cell and minimum-range bands",
                angle="horizontal angle using F0 per-CAV LiDAR pose as Radar origin proxy")


def measure(y,p):
    return dict(roc=float(roc_auc_score(y,p)),pr=float(average_precision_score(y,p))) if len(set(y))==2 else None


def comparisons(y, views, scene):
    common=np.logical_and.reduce([np.isfinite(p) for p in views.values()])
    if not common.any():
        return dict(n=0,positive=0,metrics={},scenes={},increment={})
    yy, ss = y[common],scene[common]
    score={v:p[common] for v,p in views.items()}
    table={v:measure(yy,p) for v,p in score.items()}
    by={s:{v:measure(yy[ss==s],p[ss==s]) for v,p in score.items()} for s in np.unique(ss)}
    rng=np.random.default_rng(20261116)
    inc={}
    for h,l in (("B","A"),("C","B")):
        inc[h+"-"+l]={}
        for k in ("roc","pr"):
            ds=[d[h][k]-d[l][k] for d in by.values() if d[h] and d[l]]
            inc[h+"-"+l][k]=dict(pooled=table[h][k]-table[l][k] if table[h] and table[l] else None,
                 scenes=len(ds),mean=float(np.mean(ds)) if ds else None,
                 ci95=np.quantile(rng.choice(ds,size=(4000,len(ds)),replace=True).mean(1),(.025,.975)).tolist()
                 if len(ds)>=4 else None)
    return dict(n=len(yy),positive=int(yy.sum()),metrics=table,scenes=by,increment=inc)


def cross_weather(rows):
    def test(source,target,outcome):
        if not rows:
            return dict(n=0,increment={})
        scene=np.asarray([r["scene"] for r in rows])
        weather=np.asarray([r["weather"] for r in rows])
        y=np.asarray([r["outcome"]==outcome for r in rows],dtype=int)
        block={v:np.asarray([r[v] for r in rows],dtype=float) for v in "ABC"}
        x={v:np.column_stack([block[x] for x in "ABC"[:i+1]]) for i,v in enumerate("ABC")}
        prediction={v:np.full(len(y),np.nan) for v in x}
        holdout=weather==target
        fold={}
        for s in sorted(set(scene[holdout])):
            all_fit=(weather==source)&(scene!=s)
            tested=holdout&(scene==s)
            fold[s]=dict(fit_n=int(all_fit.sum()),test_n=int(tested.sum()),fit_scenes=sorted(set(scene[all_fit])))
            if len(set(y[all_fit]))<2:
                continue
            for v,design in x.items():
                pipe=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
                pipe.fit(design[all_fit],y[all_fit])
                if pipe.steps[-1][1].n_iter_[0]>=1000:
                    raise ValueError(f"Probe did not converge {source}/{target}/{s}/{v}")
                prediction[v][tested]=pipe.predict_proba(design[tested])[:,1]
        return dict(**comparisons(y,prediction,scene),folds=fold)
    if not rows:
        return dict(angle_pass=False,directions={},reason="No eligible point-controlled target pairs")
    report={f"{a}_to_{b}":{kind:test(a,b,kind) for kind in ("help","harm")}
            for a,b in (WEATHERS,WEATHERS[::-1])}
    def acceptable(x):
        ci=x.get("increment",{}).get("C-B",{})
        return all(ci.get(m,{}).get("ci95") and ci[m]["ci95"][0]>0 for m in ("roc","pr"))
    return dict(directions=report,angle_pass=all(acceptable(r["help"]) for r in report.values()),
                outcome_labels=["help","harm","both_success","both_fail"],
                input_features={"A":["single_n","double_n","second_n","anchor_range","min_pair_range",
                                      "second_range","lidar_n","available_vehicle_slots"],
                                "B":["single_coverage","double_coverage","second_only_coverage"],
                                "C":["horizontal_pair_angle"]},
                note="Fit by outcome on matched frame budgets; positives and other outcomes counted separately in D4-2. Missing class or fewer than 4 metric-bearing scenes yields no interval.")
