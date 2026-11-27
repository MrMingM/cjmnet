"""Strict proposal quality probes controlling candidate source and omitting F0 scores."""
import numpy as np
from v2xr_radar_gspr_complement_audit.common import GRIQ,a,read,sha
from v2xr_radar_gspr_complement_audit.statistics import metrics,train_probe
from v2xr_griq_experiments.features import BASE,GSPR,RADAR,indices


def local_quality(smoke):
    j=a()
    frozen=read(GRIQ/'CONTRACT.json')
    if j['contract']!=sha(GRIQ/'CONTRACT.json') or j['weight']!=frozen['weight']:
        raise ValueError('Candidate cache identity differs')
    split=j['split']
    feat={}
    for group in ('fit','select','validate'):
        rows=[r for r in j['files'] if (r['split']=='validate' if group=='validate'
             else r['split']=='train' and r['scene'] in split[group]
             and r['index'] in j['sampling']['s32'][r['scene']])]
        if smoke:
            rows=rows[::max(1,len(rows)//18)]
        xx,yy,ss,ww,ee=[],[],[],[],[]
        for r in rows:
            if sha(r['npz'])!=r['npz_sha256']:
                raise ValueError('Frozen proposal data changed')
            with np.load(r['npz'],allow_pickle=False) as d:
                mask=(d['prob']>d['native_threshold'])|((d['prob']>j['policy']['floor'])&(d['raw_rank']<j['policy']['cap']))
                f=d['x'][mask]
                iou=d['iou'][mask]
                if not len(f):
                    continue
                # Fixed equal subsampling only for tractable fit; retain all validation proposals.
                if group!='validate' and len(f)>128:
                    sub=np.random.default_rng(419+r['index']).choice(len(f),128,replace=False)
                    f,iou=f[sub],iou[sub]
            draw=np.random.default_rng(827+r['index'])
            e=f.copy()
            rr=indices(RADAR)
            for band in np.unique((f[:,2]//10).astype(int)):
                ix=np.flatnonzero((f[:,2]//10).astype(int)==band)
                e[ix[:,None],rr]=f[draw.permutation(ix)[:,None],rr]
            xx.append(f)
            yy.append(iou>=.7)
            ss.append(np.repeat(r['scene'],len(f)))
            ww.append(np.repeat(r['weather'],len(f)))
            ee.append(e)
        feat[group]=tuple(np.concatenate(v) for v in (xx,yy,ss,ww,ee))
    tr,ty,_,_,tr_e=feat['fit']
    dev,dy,_,_,dv_e=feat['select']
    test,y,s,w,test_e=feat['validate']
    base=BASE[2:]
    options={'A':base,'B':base+GSPR,'C':base+RADAR,'D':base+GSPR+RADAR,'E':base+GSPR+RADAR}
    masks={'all':np.ones(len(y),bool),'no_lidar':test[:,8]==0,'sparse':test[:,8]<=5,
           'far':test[:,2]>=60,**{k:w==k for k in np.unique(w)},**{k:s==k for k in np.unique(s)}}
    report={}
    for name,fields in options.items():
        k=indices(fields)
        tf,df,vf=(tr_e,dv_e,test_e) if name=='E' else (tr,dev,test)
        p,t=train_probe(tf[:,k],ty,df[:,k],dy,vf[:,k])
        report[name]=metrics(y,p,t,masks)
    return dict(train=len(ty),dev=len(dy),validate=len(y),models=report,
                endpoint='max fixed GT BEV IoU >= .7; original F0 proposal geometry used to define the pool; no F0 scores in features',
                sha256=sha(GRIQ/'DATA_AUDIT.json'))
