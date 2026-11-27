"""Reuse native postprocessing and trace official one-to-one target assignments."""
from collections import Counter, defaultdict

import numpy as np
import torch
from math import log

from v2xr_griq_experiments.native import replay
from v2xr_griq_v2.evaluate import IOU, summary


def original(pp,d):
    boxes,s,stage,final = replay(pp,d['decoded'],d['logit'],d['transform'],
                                  float(d['native_threshold']),trace=True)
    return boxes,s,stage,final,{}


def eligible(d):
    return torch.from_numpy(d['logit']).sigmoid().numpy()>d['native_threshold']


def select(d, merit, k, quality_cut=None):
    ix=np.flatnonzero(~eligible(d))
    if quality_cut is not None:
        ix=ix[torch.from_numpy(d['e1_logit'][ix]).sigmoid().numpy()>quality_cut]
    return ix[np.argsort(-merit[ix],kind='stable')[:k]]


def supported(pp,d,merit,k,mode,base,quality_cut=None,priority='e1'):
    from opencood.utils import common_utils

    a=eligible(d)
    chosen=select(d,merit,k,quality_cut)
    if priority=='e1':
        z=d['e1_logit']
    elif priority=='common':
        z=d['logit']+np.where(a,0.,log(2.)).astype(np.float32)
    else:
        raise ValueError('Unexpected priority rule')
    if mode=='compete':
        selected=np.sort(np.r_[np.flatnonzero(a),chosen])
        boxes,s,stage,final=replay(pp,d['decoded'][selected],z[selected],d['transform'],-1.,trace=True)
        full=np.zeros(len(a),np.uint8)
        full[selected]=stage
        final=selected[final]
        # Official greedy NMS suppresses an eligible candidate at the first retained
        # overlapping candidate. Include candidates removed later by range filtering.
        blocked={}
        low_winners=np.flatnonzero(~a & (full>=3))
        old_losers=base[3][full[base[3]]==2]
        if len(low_winners) and len(old_losers):
            winners=np.flatnonzero(full>=3)
            scores=torch.from_numpy(z[winners]).sigmoid().numpy()
            # Trace only unambiguous priority cases and expose ties separately.
            polys=common_utils.convert_format(d['corners'][winners])
            decoded=common_utils.convert_format(d['corners'][old_losers])
            s0=torch.from_numpy(z[old_losers]).sigmoid().numpy()
            for i,loser in enumerate(old_losers):
                clash=common_utils.compute_iou(decoded[i],polys)>pp.params['nms_thresh']
                options=np.flatnonzero(clash & (scores>=s0[i]))
                if len(options):
                    lead=options[scores[options]==max(scores[options])]
                    if np.all(~a[winners[lead]]) and len(lead)==1 and scores[lead[0]]>s0[i]:
                        blocked[int(loser)]=int(winners[lead[0]])
        return boxes,s,full,final,dict(admitted=chosen,blocked=blocked)
    if mode!='protected':
        raise ValueError(f'Unknown suppression mode: {mode}')
    old_boxes,old_scores,stage,old_final,_=base
    full=stage.copy()
    if len(chosen) and len(old_final):
        anchor_polys=common_utils.convert_format(d['corners'][old_final])
        extras=common_utils.convert_format(d['corners'][chosen])
        clash=np.array([np.any(common_utils.compute_iou(p,anchor_polys)>pp.params['nms_thresh']) for p in extras])
    else:
        clash=np.zeros(len(chosen),bool)
    allowed=chosen[~clash]
    full[chosen[clash]]=2
    new,p,stage2,final=replay(pp,d['decoded'][allowed],z[allowed],d['transform'],-1.,trace=True)
    full[allowed]=stage2
    if new is None:
        boxes,s=old_boxes,old_scores
    elif old_boxes is None:
        boxes,s=new,p*float(d['native_threshold'])
    else:
        boxes=torch.cat([old_boxes,new])
        s=torch.cat([old_scores,p*float(d['native_threshold'])])
    final=np.r_[old_final,allowed[final]]
    if not np.array_equal(final[:len(old_final)],old_final):
        raise ValueError('Protected NMS removed the native detection')
    return boxes,s,full,final,dict(admitted=chosen,blocked={},blocked_by_protection=int(clash.sum()))


def replay_arm(pp,d,arm,e1_cut):
    if arm=='P0':
        return original(pp,d)
    if arm=='P1':
        return (*replay(pp,d['decoded'],d['e1_logit'],d['transform'],e1_cut,trace=True),{})
    ids=np.flatnonzero(eligible(d))
    boxes,s,stage,final=replay(pp,d['decoded'][ids],d['e1_logit'][ids],d['transform'],-1.,trace=True)
    full=np.zeros(len(d['ids']),np.uint8)
    full[ids]=stage
    return boxes,s,full,ids[final],{}


def evaluate(d,det,trace=False):
    from evaluate import official_match_trace,statistics
    from opencood.utils.eval_utils_opv2v import caluclate_tp_fp
    from support import corner_array

    boxes,s,stage,final,info=det
    meta=d['meta']
    stats=dict(scene=meta['key'][0],key=meta['key'],hits={},final=final,info=info,
               observations=meta['observations'],none=boxes is None,stage=stage)
    protocols=[('F','fgt')]
    if trace:
        protocols += [('O','ogt'),('O*','ogt')]
    for name,field in protocols:
        g=meta[field]
        stat=statistics()
        stats[name]=stat
        if name=='O' and boxes is None:
            continue
        gt=torch.from_numpy(corner_array(g))
        for t in IOU:
            if trace and name=='F':
                ids=[str(r['object_id']) for r in g]
                pairs,_=official_match_trace(boxes,s,gt,ids,stat,t)
                stats['hits'][t]={r['object_id']:dict(anchor=int(final[r['prediction_index']]),iou=r['iou'])
                                  for r in pairs}
            else:
                caluclate_tp_fp(boxes,s,gt,stat,t)
    return stats


def target_changes(d,row,base):
    a=eligible(d)
    result={}
    trace={}
    for t in IOU:
        hits,old=row['hits'][t],base['hits'][t]
        row_counts=defaultdict(Counter)
        rows=[]
        for oid,obs in row['observations'].items():
            now,prev=hits.get(oid),old.get(oid)
            bg=obs['distance']
            tier='0-30m' if bg<30 else '30-60m' if bg<60 else '60m+'
            blocked=row['info'].get('blocked',{}).get(prev['anchor']) if prev else None
            indicators=dict(gt=1,tp=int(now is not None), preserved_target=int(now is not None and prev is not None),
                      preserved_box=int(now is not None and prev is not None and now['anchor']==prev['anchor']),
                      replaced=int(now is not None and prev is not None and now['anchor']!=prev['anchor']),
                      lost=int(now is None and prev is not None),recovered=int(now is not None and prev is None),
                      recovered_by_low=int(now is not None and prev is None and not a[now['anchor']]),
                      lost_after_low_nms=int(now is None and blocked is not None))
            for name in ('all',tier):
                row_counts[name].update(indicators)
            if indicators['lost'] or indicators['recovered'] or indicators['replaced']:
                rows.append(dict(id=oid,old=prev,new=now,suppressed_by=blocked,distance=bg))
        selected={v['anchor'] for v in hits.values()}
        low=[int(i) for i in row['final'] if not a[i]]
        any_low=np.count_nonzero((row['stage']>0)&~a)
        row_counts['all'].update(low_fp=sum(i not in selected for i in low),
                                 low_final=len(low),low_admitted=int(any_low),
                                 blocked_by_protection=row['info'].get('blocked_by_protection',0))
        matched=set(selected)
        for j in row['final']:
            bg=float(np.linalg.norm(d['decoded'][j,:2]))
            tier='0-30m' if bg<30 else '30-60m' if bg<60 else '60m+'
            if j not in matched:
                row_counts[tier].update(fp=1,low_fp=int(not a[j]))
        result[str(t)]={k:dict(v) for k,v in row_counts.items()}
        trace[str(t)]=rows
    return result,trace
