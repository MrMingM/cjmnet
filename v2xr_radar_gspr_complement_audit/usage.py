"""Use the repository's frozen matching to audit R0–R3 by target and scene."""
import argparse
from collections import Counter,defaultdict
import gzip
import json

import numpy as np
import torch

from v2xr_griq_v2.evaluate import paired,summary
from v2xr_radar_gspr_complement_audit.common import IOU,WEATHERS,bind,cache_path,committed,expected,import_runtime,read,root,sha
from v2xr_radar_gspr_complement_audit.collect import decode,payload
from v2xr_radar_gspr_complement_audit.evidence import blobs,flags,group_masks

MODES=('R0','R1','R2','R3')


def gt(pred,rows,trace):
    from evaluate import official_match_trace,statistics
    from opencood.utils.eval_utils_opv2v import caluclate_tp_fp
    from support import corner_array
    box=None if pred['none'] else torch.tensor(pred['boxes'],dtype=torch.float32).reshape(-1,8,3)
    score=None if box is None else torch.tensor(pred['scores'],dtype=torch.float32)
    g=torch.from_numpy(corner_array(rows))
    stat=statistics()
    hits={}
    fps={}
    for t in IOU:
        if trace:
            pairs,_=official_match_trace(box,score,g,[str(x['object_id']) for x in rows],stat,t)
            hits[t]={p['object_id']:dict(iou=p['iou'],prediction=p['prediction_index']) for p in pairs}
            used={v['prediction'] for v in hits[t].values()}
            fps[t]=[] if box is None else [i for i in range(len(box)) if i not in used]
            if len(fps[t])!=sum(stat[t]['fp']):
                raise ValueError('Prediction-level FP trace differs')
        else:
            caluclate_tp_fp(box,score,g,stat,t)
    return stat,hits,fps


def fp_transition(a,b,ap,bp):
    """One-to-one spatial FP matching. IoU >= 0.5 means the FP persists."""
    from collect import iou_matrix
    aa=np.asarray(a['boxes']).reshape(-1,8,3)[ap]
    bb=np.asarray(b['boxes']).reshape(-1,8,3)[bp]
    sim=iou_matrix(aa,bb)
    x,y=set(),set()
    order=sorted(zip(*np.where(sim>=.5)),key=lambda z:(-sim[z],*z))
    for i,j in order:
        if i not in x and j not in y:
            x.add(i)
            y.add(j)
    return dict(persistent=len(x),new=len(ap)-len(x),removed=len(bp)-len(y))


def aggregate(out,smoke):
    import_runtime()
    from evaluate import statistics
    cut=read(out/'GSPR_THRESHOLD.json')['threshold']
    radar=read(out/'RADAR_PAIRS.json')
    radar_bad={(r['weather'],r['index']) for r in radar['issues'] if r['split']=='validate'}
    stats={}
    by_key={}
    cases={}
    tmp=out/'TARGET_ROWS.tmp.gz'
    with gzip.open(tmp,'wt',encoding='utf8') as f:
        for w in WEATHERS:
            trials=defaultdict(list)
            trackers=defaultdict(Counter)
            fp_sets=defaultdict(Counter)
            indexes=read(out/f'D2_{w}.json')['indices']
            shape_rows={}
            err=[]
            for idx in indexes:
                file=cache_path(out,'D2',w,idx)
                if not committed(file):
                    raise ValueError('D2 frame commit missing')
                d=decode(payload(file)['meta'])
                o,meta=blobs(out,'validate',w,idx)
                if d['observations']!=sha(cache_path(out,'validate',w,idx)) or d['key']!=meta['key']:
                    raise ValueError('D2 provenance mismatch')
                scene,timestamp=d['key']
                err.append(d['replay_error'])
                shapes=d['shapes']
                shape_rows[str(idx)]={'shapes':shapes,'permutation':d['permutation'],'inputs':d['inputs']}
                n=len(meta['fixed'])
                m=o['regions'][:n]
                cold,_=blobs(out,'validate','clean',idx)
                c=cold['regions'][:n]
                masks=group_masks(m[:,0],m[:,3],m[:,16],c[:,0],cut,m[:,9],np.repeat(w,n),
                                  np.repeat(idx,n),np.repeat(scene,n),group=False)
                states=flags(m,c,cut)
                by_mode={}
                for mode in MODES:
                    pred=d['predictions'][mode]
                    fstat,hits,fps=gt(pred,meta['fixed'],True)
                    weather_gt,_,_=gt(pred,meta['native'],False)
                    trials[mode].append(dict(scene=scene,F=fstat,O=statistics() if pred['none'] else weather_gt,
                                             **{'O*':weather_gt},none=pred['none']))
                    by_mode[mode]=(hits,fps)
                for t in IOU:
                    for control in ('R1','R2','R3'):
                        a,b=d['predictions']['R0'],d['predictions'][control]
                        counts=fp_transition(a,b,by_mode['R0'][1][t],by_mode[control][1][t])
                        for key in ('all',f'scene/{scene}'):
                            fp_sets[f'{control}/{t}/{key}'].update(counts)
                for j,g in enumerate(meta['fixed']):
                    oid=str(g['object_id'])
                    groups=['all',f'scene/{scene}',states[j],*[k for k,v in masks.items() if k!='all' and v[j]]]
                    losses=(c[j,0]>=5 and m[j,0]<=c[j,0]*.5)
                    evidence=dict(state=states[j],lidar=int(m[j,0]),clean_lidar=int(c[j,0]),
                        radar=int(m[j,9]),distance=float(m[j,16]),degraded=bool(losses),
                        reliability=None if not np.isfinite(m[j,3]) else float(m[j,3]),
                        radar_pair_same=w=='clean' or (w,idx) not in radar_bad)
                    statuses={}
                    for t in IOU:
                        matched={mode:by_mode[mode][0][t].get(oid) for mode in MODES}
                        statuses[str(t)]=matched
                        for k in ('R1','R2','R3'):
                            a0,b0=matched['R0'],matched[k]
                            state='R0_only' if a0 and not b0 else 'control_only' if b0 and not a0 else 'both' if a0 else 'neither'
                            for group in groups:
                                r=trackers[f'{k}/{t}/{group}']
                                r.update({state:1,'n':1})
                                if a0 and b0:
                                    r['iou_delta_sum']+=a0['iou']-b0['iou']
                    by_key[w,idx,oid]=dict(evidence=evidence,matched=statuses)
                    f.write(json.dumps(dict(weather=w,index=idx,key=[scene,timestamp],object_id=oid,
                                            **by_key[w,idx,oid]),separators=(',',':'))+'\n')
                    if w!='clean':
                        mm=statuses['0.7']
                        diff=bool(mm['R0'])-bool(mm['R1'])
                        kind=('low-Radar-help' if diff>0 and evidence['radar'] and states[j]=='B_low_r'
                              else 'no-LiDAR-Radar-help' if diff>0 and states[j]=='D_no_current'
                              else 'high-Radar-hurt' if diff<0 and states[j]=='A_high_r'
                              else 'both-sparse-missed' if not mm['R0'] and not evidence['lidar'] and not evidence['radar']
                              else 'degraded-Radar-still-missed' if losses and evidence['radar'] and not mm['R0']
                              else None)
                        if kind and (w,kind) not in cases:
                            cases[w,kind]=dict(weather=w,index=idx,key=[scene,timestamp],object_id=oid,kind=kind)
            base=trials['R0']
            stats[w]=dict(modalities={},comparisons={k:dict(v) for k,v in trackers.items()},fp_pairs={k:dict(v) for k,v in fp_sets.items()},
                          frames=len(indexes),shapes=shape_rows,max_replay_error=np.max(err,axis=0).tolist())
            for m,rr in trials.items():
                agg={p:summary(rr,p) for p in ('F','O','O*')}
                agg['none']=sum(r['none'] for r in rr)
                agg['scenes']={s:{p:summary([r for r in rr if r['scene']==s],p) for p in ('F','O','O*')}
                              for s in dict.fromkeys(x['scene'] for x in rr)}
                if m!='R0' and not smoke:
                    agg['paired_R0_minus_control']=paired(base,rr)
                stats[w]['modalities'][m]=agg
            if not smoke:
                base_scores=stats[w]['modalities']['R0']
                ref=expected(w)
                for protocol in ('F','O','O*'):
                    for t in IOU:
                        row=base_scores[protocol][str(t)]
                        old=ref['matches'][protocol][str(t)]
                        ref_ap=ref['AP'][protocol][f'ap{int(t*100)}']
                        if any(row[k]!=old[k] for k in ('tp','fp','fn','gt')) or abs(row['ap']-ref_ap)>.0002:
                            raise ValueError(f'Formal R0 differs {w}/{protocol}/{t}: {row} versus {old} / {ref_ap}')
    tmp.replace(out/'TARGET_ROWS.jsonl.gz')
    interactions=defaultdict(Counter)
    for (w,idx,oid),r in by_key.items():
        if w=='clean':
            continue
        b=by_key['clean',idx,oid]
        e=r['evidence']
        partitions=('all','same_radar' if e['radar_pair_same'] else 'changed_radar',
                    e['state'],'degraded' if e['degraded'] else 'other',
                    '0-30m' if e['distance']<30 else '30-60m' if e['distance']<60 else '60m+')
        for t in map(str,IOU):
            def change(x):
                p=x['matched'][t]
                return int(bool(p['R0']))-int(bool(p['R1']))
            x,y=change(r),change(b)
            for g in partitions:
                interactions[f'{w}/{t}/{g}'].update({f'{y}->{x}':1,'n':1,'contrast_sum':x-y})
    indexes=read(out/'D2_clean.json')['indices']
    scene_ids=defaultdict(list)
    for i in indexes:
        row=decode(payload(cache_path(out,'D2','clean',i))['meta'])
        scene_ids[row['key'][0]].append(i)
    probe=sorted({v[x] for v in scene_ids.values() for x in np.linspace(0,len(v)-1,min(40,len(v)),dtype=int)})
    # Qualitative cases do not change the prospective scene-balanced probe subset.
    examples=list({v['index']:v for v in cases.values()}.values())
    bind(out/'STAGE_PLAN.json',dict(indices=sorted(set(probe)|{v['index'] for v in examples}),probe_indices=probe,examples=examples))
    bind(out/'BASELINE_REPLAY.json',dict(smoke=smoke,formal_verified=not smoke,
         frames={w:r['frames'] for w,r in stats.items()},max_error={w:r['max_replay_error'] for w,r in stats.items()}))
    bind(out/'TARGET_LEVEL_RESULTS.json',dict(weather=stats,cross_weather={k:dict(v) for k,v in interactions.items()},
         frames_sha256=sha(out/'TARGET_ROWS.jsonl.gz')))
    rows=['# D2 冻结 F0 对 Radar 的使用','',
          'R1 和 R3 是去掉某路模态的分布外干预。R2 在同车内置换已编码 Radar 柱体特征，保留占用位置。','',
          '| 天气 | 模式 | 协议 | AP30 / 50 / 70 | TP70 / FP70 / FN70 |','|---|---|---|---|---|']
    for w,r in stats.items():
        for m,s in r['modalities'].items():
            for p in ('F','O','O*'):
                vals=' / '.join(f'{100*s[p][str(t)]["ap"]:.3f}' if s[p][str(t)]['ap'] is not None else '—' for t in IOU)
                z=s[p]['0.7']
                rows.append(f'| {w} | {m} | {p} | {vals} | {z["tp"]} / {z["fp"]} / {z["fn"]} |')
    rows+=['','逐目标匹配、雷达状态、距离分组、跨天气同目标对照及逐场景误检在 TARGET_LEVEL_RESULTS.json。']
    (out/'D2_RADAR_USAGE.md').write_text('\n'.join(rows)+'\n',encoding='utf8')
    print('COMPLETE D2',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    q=p.parse_args()
    aggregate(root(q.smoke),q.smoke)
