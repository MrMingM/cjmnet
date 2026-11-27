"""D0 observation validity and D1 incremental information."""
import argparse
from collections import Counter
import numpy as np

from v2xr_radar_gspr_complement_audit.common import (
    REGION_FIELDS,WEATHERS,a,bind,cache_path,committed,read,root,save,sha,
)
from v2xr_radar_gspr_complement_audit.collect import decode,payload
from v2xr_radar_gspr_complement_audit.statistics import comparison,metrics,quantiles,train_probe


def data_for(out,split,weather):
    p=out/f'OBS_{split}_{weather}.json'
    return read(p)['indices']


def blobs(out,split,weather,index):
    p=cache_path(out,split,weather,index)
    if not committed(p):
        raise ValueError(f'Uncommitted observation {p}')
    frame=payload(p)
    return frame,decode(frame['meta'])


def group_masks(l,r,dist,cl,cut,radar,weather,index,scenes,group=True):
    categories={'all':np.ones(len(l),bool),'degraded':(cl>=5)&(l<=cl*.5),
         'low_reliability':(l>0)&np.isfinite(r)&(r<cut),
         'high_reliability':(l>0)&np.isfinite(r)&(r>=cut),
         'gspr_unknown':(l>0)&~np.isfinite(r),'no_lidar':l==0,'no_clean_lidar':cl==0,
         'dropped_to_zero':(l==0)&(cl>0),'0-30m':dist<30,'30-60m':(dist>=30)&(dist<60),'60m+':dist>=60,
         'lidar_1_5':(l>0)&(l<=5),'lidar_6_20':(l>5)&(l<=20),'lidar_21_plus':l>20,
         'radar_on':radar>0,'radar_off':radar==0}
    for k in ('low_reliability','high_reliability','no_lidar','degraded'):
        for q in ('radar_on','radar_off'):
            categories[f'{k}/{q}']=categories[k]&categories[q]
    if group:
        categories.update({w:weather==w for w in np.unique(weather)})
        categories.update({f'scene/{s}':scenes==s for s in np.unique(scenes)})
        for w in np.unique(weather):
            for k in ('degraded','low_reliability','no_lidar','60m+'):
                categories[f'{w}/{k}']=(weather==w)&categories[k]
    return categories


def flags(x,clean,cut):
    l,cl,r=x[:,0],clean[:,0],x[:,3]
    return np.select([(l==0)&(cl==0),l==0,(cl>=5)&(l<=cl*.5),
        np.isfinite(r)&(r<cut),np.isfinite(r)&(r>=cut)],
        ['E_clean_empty','D_no_current','C_major_loss','B_low_r','A_high_r'],default='U_no_gspr')


def radar_and_pairs(out,smoke):
    all_indices={s:data_for(out,s,'clean') for s in ('train','validate')}
    sha_list=[]
    issues=[]
    rows=[]
    target={}
    points=Counter()
    for split,inds in all_indices.items():
        target[split]={}
        conditions=WEATHERS if split=='validate' else ('clean','fog')
        for weather in conditions:
            if data_for(out,split,weather)!=inds:
                raise ValueError('Paired weather frame index inventory differs')
            target[split][weather]=0
        for i in inds:
            initial=None
            hashes={}
            for w in conditions:
                f,m=blobs(out,split,w,i)
                p=cache_path(out,split,w,i)
                sha_list.append((str(p.relative_to(out)),sha(p)))
                target[split][w]+=len(m['fixed'])
                points[f'{split}/{w}']+=m['radar']['points']
                hashes[w]={'projected':m['radar']['projected'],'voxel_points':m['radar']['voxel_points'],
                           'voxel_layout':m['radar']['voxel_layout'],'points':m['radar']['points']}
                if initial is None:
                    initial=(f,m)
                else:
                    a0,b0=initial
                    if (m['key']!=b0['key'] or m['fixed']!=b0['fixed'] or
                        not np.array_equal(a0['owner'],f['owner']) or not np.array_equal(a0['background'],f['background'])):
                        raise ValueError('Weather alignment or fixed box identity changed')
                    diff=[k for k in ('projected','voxel_points','voxel_layout') if hashes[w][k]!=hashes['clean'][k]]
                    if diff:
                        issues.append(dict(split=split,index=i,key=m['key'],weather=w,types=diff))
            rows.append(dict(split=split,index=i,key=initial[1]['key'],radar=hashes))
    if not smoke and (len(all_indices['validate'])!=829 or set(target['validate'].values())!={6235}):
        raise ValueError('Formal fixed GT count changed')
    save(out/'RADAR_PAIRS.json',dict(rows=rows,issues=issues))
    save(out/'DATA_AUDIT.json',dict(contract=sha(out.parent/'CONTRACT.json' if smoke else out/'CONTRACT.json'),
        frames={k:len(v) for k,v in all_indices.items()},targets=target,
        radar_point_totals=dict(points),projected_differences=sum('projected' in i['types'] for i in issues),
        voxel_content_differences=sum('voxel_points' in i['types'] for i in issues),
        fields=['x','y','z','existing fourth-channel encoding'],coordinate='ego, per-CAV',
        correction='D1 uses native projected Radar features and excludes changed projections. D2 reports cross-weather effects on an exact projected-and-effective-voxel-matched subset and reports mismatches separately.',
        observations=sha_list))
    return {(r['split'],r['weather'],r['index']) for r in issues if 'projected' in r['types']}


def gather(out,mode,bad):
    result={}
    for split in ('train','validate'):
        chunks=[]
        conditions=WEATHERS if split=='validate' else ('clean','fog')
        for i in data_for(out,split,'clean'):
            f,m=blobs(out,split,'clean',i)
            n=len(m['fixed'])
            for w in conditions:
                if (mode!='d1' and w=='clean') or (mode=='d1' and (split,w,i) in bad):
                    continue
                current,meta=(f,m) if w=='clean' else blobs(out,split,w,i)
                if mode=='grid':
                    x=current['grid'][:,[0,1,3,4,8,9,10,5,6,2,2,2,2,2,2,2,7]]
                    x[:,10]=x[:,9]/2.56
                    x[:,11:16]=np.nan
                    x=np.column_stack([x,np.full(len(x),2.56)])
                    c=f['grid'][:,[0,1]]
                    keep=(c[:,0]>0)|(x[:,0]>0)|(x[:,9]>0)
                    # Fixed deterministic subsample for statistical probes; full grids remain on disk.
                    keep &= np.arange(len(x))%4==(i%4)
                    x,c=x[keep],c[keep]
                    y=np.zeros(len(x),bool)
                    pair=np.empty((0,2),int)
                else:
                    x,c=current['regions'],f['regions']
                    if mode=='d1':
                        pair=np.column_stack([current['owner'],n+np.arange(len(current['owner']))])
                        ids=pair.reshape(-1)
                        x,c=x[ids],c[ids,:2]
                        y=(ids<n)
                    else:
                        x,c=x[:n],c[:n,:2]
                        y=np.zeros(n,bool)
                        pair=np.empty((0,2),int)
                if len(x):
                    chunks.append((x,c,y,np.repeat(w,len(x)),np.repeat(meta['key'][0],len(x)),np.repeat(i,len(x))))
        result[split]=tuple(np.concatenate(v) for v in zip(*chunks))
    return result


def summarize(out,smoke):
    bad=radar_and_pairs(out,smoke)
    dev=a()['split']
    tr,_,_,_,sc,_=gather(out,'target',bad)['train']
    eligible=np.isin(sc,dev['fit'])&np.isfinite(tr[:,3])
    if not eligible.any():
        raise ValueError('No fitted GSPR threshold can be estimated')
    cut=float(np.quantile(tr[eligible,3],.25))
    bind(out/'GSPR_THRESHOLD.json',dict(threshold=cut,source='Fog training fit scenes only',n=int(eligible.sum())))
    results={}
    for mode in ('target','grid','d1'):
        data=gather(out,mode,bad)
        tx,tc,ty,tw,ts,ti=data['train']
        vx,vc,vy,vw,vs,vi=data['validate']
        nc=len(REGION_FIELDS)
        if tx.shape[1]!=nc or vx.shape[1]!=nc:
            raise ValueError(f'Region field schema changed: {mode} {tx.shape}, {vx.shape}, expected {nc}')
        fit=np.isin(ts,dev['fit'])
        valid=np.isin(ts,dev['select']+dev['calibrate'])
        groups=group_masks(vx[:,0],vx[:,3],vx[:,16],vc[:,0],cut,vx[:,9],vw,vi,vs)
        if mode!='d1':
            # Primary endpoint is coverage collapse among regions with usable initial
            # coverage. It is not computed from current point count alone.
            f=(tc[:,0]>=5)&(tc[:,1]>0)
            v=(vc[:,0]>=5)&(vc[:,1]>0)
            ty=(tx[:,1]<=.5*tc[:,1])
            vy=(vx[:,1]<=.5*vc[:,1])
            fit &= f
            valid &= f
            models={'points':[0],'gspr':[3,4,5,6,2],'uncertainty':[7,2],
                    'points_distance':[0,16],'points_distance_gspr':[0,16,3,4,5,6,7,8,2]}
            groups={k:m&v for k,m in groups.items()}
            groups['observed_gspr']=v&(vx[:,0]>0)&np.isfinite(vx[:,3])
            # Primary null separates missing observations from within-observation GSPR signal.
            models_observed=True
        else:
            models={'A':[0,1,16,17],'B':[0,1,16,17,2,3,4,5,6,7,8],
                    'C':[0,1,16,17,*range(9,16)],'D':[0,1,16,17,*range(2,16)],
                    'E':[0,1,16,17,*range(2,16)]}
            models_observed=False
        preds={}
        report={}
        for name,cols in models.items():
            tr,te=tx.copy(),vx.copy()
            if name=='E':
                # Target and matched background swap Radar content within the same frame/range.
                for data,seed in ((tr,20261017),(te,20261018)):
                    paired=data.reshape(-1,2,nc)
                    flips=np.random.default_rng(seed).random(len(paired))<.5
                    paired[flips,:,9:16]=paired[flips,::-1,9:16]
            full,tau=train_probe(tr[fit][:,cols],ty[fit],tr[valid][:,cols],ty[valid],te[:,cols])
            preds[name]=full
            report[name]=metrics(vy,full,tau,groups)
        pairs=[('points_distance','points_distance_gspr')] if mode!='d1' else [('A','B'),('A','C'),('B','D'),('D','E')]
        comparisons={f'{b}_minus_{a0}':comparison(vy,preds,groups,vs,vi,a0,b,smoke) for a0,b in pairs}
        state=flags(vx,vc,cut)
        stat={}
        ratio=np.divide(vc[:,0]-vx[:,0],vc[:,0],out=np.full(len(vx),np.nan),where=vc[:,0]>0)
        cover=np.divide(vc[:,1]-vx[:,1],vc[:,1],out=np.full(len(vx),np.nan),where=vc[:,1]>0)
        for k,v in groups.items():
            full=state[v]
            stat[k]=dict(n=int(v.sum()),positive=int(vy[v].sum()),
                         observed_gspr=int((v&np.isfinite(vx[:,3])).sum()),observed_radar=int((v&(vx[:,9]>0)).sum()),
                         negative_radar=int((v&~vy&(vx[:,9]>0)).sum()),
                         positive_radar=int((v&vy&(vx[:,9]>0)).sum()),
                         states=dict(Counter(full.tolist())),point_loss=quantiles(ratio[v]),cover_loss=quantiles(cover[v]),
                         fields={name:quantiles(vx[v,i]) for i,name in enumerate(REGION_FIELDS)})
        observed={}
        if models_observed:
            m=(tx[:,0]>0)&np.isfinite(tx[:,3])
            sub={}
            for name in ('points_distance','points_distance_gspr'):
                cols=models[name]
                p,tau=train_probe(tx[fit&m][:,cols],ty[fit&m],tx[valid&m][:,cols],ty[valid&m],vx[:,cols])
                sub[name]=p
                observed[name]=metrics(vy,p,tau,{'observed_gspr':groups['observed_gspr']}) 
            observed['increment']=comparison(vy,sub,{'observed_gspr':groups['observed_gspr']},vs,vi,
                                             'points_distance','points_distance_gspr',smoke)
        results[mode]=dict(features=REGION_FIELDS,train=int(fit.sum()),dev=int(valid.sum()),test=len(vx),
            stats=stat,models=report,contrasts=comparisons,observed_only=observed)
    from v2xr_radar_gspr_complement_audit.localization import local_quality
    localization=local_quality(smoke)
    bind(out/'SPATIAL_EVIDENCE.json',dict(cut=cut,region_results=results,localization=localization,shuffled='seeded random same-frame equal-range swap of Radar between half of matched pairs'))
    d0=['# D0 GSPR 与配对退化','',
        '退化主标签是 Clean 有效覆盖格的损失达到 50%，参考区域起初至少有 5 点。分层中的 C 另用点数损失。'
        '无观测、Clean 原本无点和有点但无 GSPR 均单列。距离和点数控制模型对比仅在训练场景拟合。','',
        '| 分析 | 观测内 Δ AUC | 场景块 95% 区间 |','|---|---:|---|']
    for k in ('target','grid'):
        d=results[k]['observed_only']['increment'].get('observed_gspr',{})
        if d:
            d0.append(f'| {k} | {d["auc"]:+.4f} | {d.get("block95")} |')
    d1=['# D1 Radar 独立信息','',
        '每个正样本配一个同帧等距离、与已知真值无重叠的背景框。背景可能包含未标注目标。'
        'A/B/C/D/E 使用同一场景划分和正负配比、同一线性探针训练预算。F0 分数从输入排除。','',
        '| 证据 | 样本 | ROC-AUC | PR-AUC | FP |','|---|---:|---:|---:|---:|']
    for k,m in results['d1']['models'].items():
        d=m.get('all')
        if d and d['auc'] is not None:
            d1.append(f'| {k} | {d["n"]} | {d["auc"]:.4f} | {d["pr"]:.4f} | {d["fp"]} |')
    d1+=['','Radar 位置负对照在同一帧和距离内互换前景与背景统计。同一冻结候选池的严格定位预测及无 F0 分数的输入对照见 SPATIAL_EVIDENCE.json 的 localization。']
    for n,s in [('D0_GSPR_VALIDITY.md',d0),('D1_RADAR_INFORMATION.md',d1)]:
        (out/n).write_text('\n'.join(s)+'\n',encoding='utf8')
    print('COMPLETE D0 D1',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    q=p.parse_args()
    summarize(root(q.smoke),q.smoke)
