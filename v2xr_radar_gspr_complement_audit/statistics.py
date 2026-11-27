"""Train-group-only linear probes and paired block statistics."""
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,log_loss,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def nullable(v):
    return float(v) if np.isfinite(v) else None


def scores(y,p):
    if len(y)==0:
        return dict(n=0,positive=0,auc=None,pr=None,bce=None)
    return dict(n=len(y),positive=int(y.sum()),auc=float(roc_auc_score(y,p)) if np.unique(y).size==2 else None,
                pr=float(average_precision_score(y,p)) if y.any() else None,
                bce=float(log_loss(y,np.clip(p.astype(float),1e-7,1-1e-7),labels=[0,1])))


def matrix(x):
    x=np.asarray(x,np.float32)
    return np.concatenate([np.nan_to_num(x,nan=0),~np.isfinite(x)],axis=1)


def block_delta(y,base,new,scenes,index,draws=120):
    rng=np.random.default_rng(20261017)
    key=np.array([f'{s}/{i//16}' for s,i in zip(scenes,index)])
    by=defaultdict(list)
    order=np.argsort(key,kind='stable')
    start=np.r_[0,np.flatnonzero(key[order][1:]!=key[order][:-1])+1,len(order)]
    for i,j in zip(start[:-1],start[1:]):
        sl=order[i:j]
        by[scenes[sl[0]]].append(sl)
    values=[]
    for _ in range(draws):
        ix=np.concatenate([b[i] for b in by.values() for i in rng.integers(len(b),size=len(b))])
        yt=y[ix]
        if np.unique(yt).size==2:
            values.append(roc_auc_score(yt,new[ix])-roc_auc_score(yt,base[ix]))
    return np.quantile(values,[.025,.975]).tolist() if values else None


def train_probe(train, y, dev, dy, test):
    if np.unique(y).size<2 or np.unique(dy).size<2:
        return None,None
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=350,random_state=20261017))
    model.fit(matrix(train),y)
    p=model.predict_proba(matrix(dev))[:,1]
    thresholds=np.unique(p)
    neg=p[dy==0]
    possible=thresholds[thresholds>=np.quantile(neg,.90)]
    threshold=float(possible.min()) if len(possible) else 1.
    return model.predict_proba(matrix(test))[:,1],threshold


def metrics(y,p,threshold,groups):
    if p is None:
        return dict(status='insufficient class coverage')
    result={}
    for k,m in groups.items():
        yt,pt=y[m],p[m]
        out=scores(yt,pt)
        out.update(tp=int(((pt>threshold)&yt).sum()),fp=int(((pt>threshold)&~yt).sum()),
                   fn=int(((pt<=threshold)&yt).sum()),threshold=threshold)
        result[k]=out
    return result


def comparison(y,models,groups,scenes,index,base,new,smoke):
    p,q=models.get(base),models.get(new)
    if p is None or q is None:
        return {}
    out={}
    for k,f in groups.items():
        if f.sum()<6 or np.unique(y[f]).size<2:
            continue
        sa,sb=scores(y[f],p[f]),scores(y[f],q[f])
        out[k]=dict(auc=sb['auc']-sa['auc'],pr=sb['pr']-sa['pr'],bce=sa['bce']-sb['bce'])
        if k in ('all','degraded','low_reliability','no_lidar') and f.sum()>=20 and not smoke:
            out[k]['block95']=block_delta(y[f],p[f],q[f],scenes[f],index[f],draws=60 if f.sum()>200000 else 120)
    return out


def quantiles(x):
    x=x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x,[.1,.5,.9])] if len(x) else None
