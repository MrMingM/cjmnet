"""Run a fixed rule, learned selector or simple selector on the immutable shared pool."""
import argparse
from collections import defaultdict
import gzip
import json
import os

import numpy as np
import torch

from v2xr_griq_candidate_protection.data import (
    BUDGETS, F0, MODES, OUT, SOURCE, WEATHERS, bind, import_runtime, load_frame, read, save, sha, work_root,
)
from v2xr_griq_candidate_protection.learning import load_model, merits, train
from v2xr_griq_candidate_protection.post import evaluate, original, replay_arm, supported, target_changes
from v2xr_griq_experiments.native import processor, replay
from v2xr_griq_v2.evaluate import IOU, aps, paired, summary

MAPPING={'P3':'3','P4':'5','P5':'7'}
RAW_CUTS=(.18,.15,.12,.10,.07,.05,.035)


def brief(rows):
    return {p:summary(rows,p) for p in ('F','O','O*') if p in rows[0]}


def calibrate_budget(rows,policy,pp,cut):
    base=[]
    trials={k:[] for k in BUDGETS}
    for r in rows:
        d=load_frame(r,policy)
        old=original(pp,d)
        base.append(evaluate(d,old))
        for k in BUDGETS:
            det=supported(pp,d,d['e1_logit'],k,'protected',old,cut,priority='common')
            trials[k].append(evaluate(d,det))
    ref=summary(base)
    by_k={str(k):summary(trials[k]) for k in BUDGETS}
    def safe(a):
        return (min(a[str(t)]['ap']-ref[str(t)]['ap'] for t in (.3,.5))>=-.005 and
                max(a[str(t)]['fp']-ref[str(t)]['fp'] for t in IOU)<=.10*len(rows))
    ok=[(by_k[str(k)]['macro'],-k) for k in BUDGETS if safe(by_k[str(k)])]
    k=-max(ok)[1] if ok else 0
    return dict(selected=k,rows=len(rows),F0=ref,trials=by_k)


def check_official(arms,weather,expected,smoke):
    if smoke:
        return
    for name,source in [('P0','F0'),('P1','E1-2'),('P2','fixed_native_count')]:
        if name not in arms:
            continue
        want=expected['E1-2'][weather]['fixed_native_count'] if name=='P2' else expected[source][weather]
        for protocol in ('F','O','O*'):
            for t in map(str,IOU):
                a,b=arms[name][protocol][t],want[protocol][t]
                if any(a[k]!=b[k] for k in ('tp','fp','fn','gt')) or abs(a['ap']-b['ap'])>1e-7:
                    raise ValueError(f'{weather} {name} {protocol} {t} official endpoint differs: {a} vs {b}')


def development(rows,policy,arm,pp,budget,ck,net,device):
    traces=[]
    originals=[]
    for r in rows:
        d=load_frame(r,policy)
        old=original(pp,d)
        merit=merits(d,arm,ck,net,device)
        det=supported(pp,d,merit,budget,'protected',old,priority='common')
        traces.append(evaluate(d,det))
        originals.append(evaluate(d,old))
    a,b=summary(traces),summary(originals)
    return dict(F=a,macro=a['macro'],ap30_50_safe=all(a[str(t)]['ap']>=b[str(t)]['ap']-.005 for t in (.3,.5)),
                extra_fp=max(a[str(t)]['fp']-b[str(t)]['fp'] for t in IOU))


def merge_counts(dst,changed,scene):
    for t,groups in changed.items():
        for group,c in groups.items():
            for tag in (group, f'{scene}/{group}'):
                obj=dst.setdefault(t,{}).setdefault(tag,{})
                for k,v in c.items():
                    obj[k]=obj.get(k,0)+v


def run_weather(rows,policy,arm,pp,device,ck,net,k_primary,cut,out,weather,smoke):
    traces=defaultdict(list)
    diagnostics=defaultdict(dict)
    logpath=out/f'{weather}_TARGET_TRANSITIONS.jsonl.gz'
    variants=[]
    for mode in MODES:
        variants.extend((f'{arm}_{mode}_k{k}',mode,k) for k in BUDGETS)
    with gzip.open(logpath.with_suffix('.tmp'),'wt',encoding='utf8') as stream:
        for i,r in enumerate(rows):
            d=load_frame(r,policy)
            old=original(pp,d)
            base=evaluate(d,old,trace=True)
            merit=merits(d,arm,ck,net,device)
            arms={'P0':old}
            if arm=='P3':
                arms.update({n:replay_arm(pp,d,n,cut) for n in ('P1','P2')})
                arms.update({f'F0_threshold_{t}':(*replay(pp,d['decoded'],d['logit'],d['transform'],t,trace=True),{})
                             for t in RAW_CUTS})
            for n,mode,k in variants:
                det=supported(pp,d,merit,k,mode,old,cut if arm=='P3' else None,priority='common')
                arms[n]=det
                if arm=='P3' and k>0:
                    k_matched=len(det[4]['admitted'])
                    arms[f'P3_matched_raw_{mode}_k{k}']=supported(pp,d,d['logit'],k_matched,mode,old,priority='common')
                if arm=='P4' and k>0:
                    arms[f'P4_matched_raw_{mode}_k{k}']=supported(pp,d,d['logit'],k,mode,old,priority='common')
            for n,det in arms.items():
                cur=base if n=='P0' else evaluate(d,det,trace=True)
                traces[n].append(cur)
                changed,event=target_changes(d,cur,base)
                merge_counts(diagnostics[n],changed,cur['scene'])
                if n in ('P0','P1','P2') or n.endswith(f'_k{k_primary}'):
                    # Anchors in this sidecar are stable upstream candidate IDs.
                    anchor=lambda j:int(d['ids'][j])
                    def mapped_match(m):
                        return None if m is None else {**m, 'anchor':anchor(m['anchor'])}
                    mapped={t:[{**x,'old':mapped_match(x['old']),'new':mapped_match(x['new']),
                          'suppressed_by':None if x['suppressed_by'] is None else anchor(x['suppressed_by'])}
                          for x in entries] for t,entries in event.items()}
                    stream.write(json.dumps(dict(frame=cur['key'],arm=n,events=mapped,
                        final=[anchor(j) for j in cur['final']],admitted=[anchor(j) for j in cur['info'].get('admitted',())]),
                        ensure_ascii=False,separators=(',',':'))+'\n')
            if (i+1)%100==0:
                print('EVALUATED',arm,weather,i+1,len(rows),flush=True)
    logpath.with_suffix('.tmp').replace(logpath)
    base=traces['P0']
    for a,b in zip(base,traces[f'{arm}_protected_k0']):
        if any(a[p]!=b[p] for p in ('O','O*','F')) or not np.array_equal(a['final'],b['final']):
            raise ValueError('Zero-budget protected path differs from native F0')
    summary_rows={}
    for name,case in traces.items():
        m=brief(case)
        m['none_frames']=sum(r['none'] for r in case)
        m['counts']=diagnostics[name]
        m['scenes']={s:brief([r for r in case if r['scene']==s]) for s in dict.fromkeys(r['scene'] for r in case)}
        if not smoke and (name in ('P1','P2') or name in (f'{arm}_{mode}_k{k_primary}' for mode in MODES)):
            m['paired_vs_F0']=paired(case,base)
            highs=np.array(aps(m['F']))
            origins=np.array(aps(summary(base)))
            m['delta_pp']=(100*(highs-origins)).tolist()
        summary_rows[name]=m
    check_official(summary_rows,weather,read(SOURCE/'E1/metrics.json')['arms'],smoke)
    return summary_rows


def main(arm,smoke):
    import_runtime()
    root=work_root(smoke)
    out=root/arm
    out.mkdir(exist_ok=True)
    manifest=read(root/'SHARED.json')
    sig=sha(root/'SHARED.json')
    if manifest['contract']!=sha(OUT/'CONTRACT.json'):
        raise ValueError('Shared contract changed')
    if (out/'COMPLETE.json').exists():
        record=read(out/'COMPLETE.json')
        if record['shared']!=sig or any(sha(out/n)!=h for n,h in record['files'].items()):
            raise ValueError('Completed experiment changed')
        return
    if os.environ['ROCR_VISIBLE_DEVICES']!=MAPPING[arm] or not torch.version.hip or torch.cuda.device_count()!=1:
        raise ValueError('Worker physical GPU mapping differs')
    device=torch.device('cuda:0')
    print('DEVICE',arm,MAPPING[arm],torch.cuda.get_device_name(device),flush=True)
    pp=processor(F0/'config.yaml')
    policy=manifest['policy']
    cut=read(OUT/'CONTRACT.json')['cutoff']
    budget=read(root/'BUDGET.json')
    if budget['shared']!=sig:
        raise ValueError('Calibration source differs')
    k=budget['selected']
    ck=net=None
    if arm in ('P4','P5'):
        def choose(ck,net):
            return development(manifest['frames']['select'],policy,arm,pp,max(k,1),ck,net,device)
        ck=train(out,manifest,arm,device,choose,smoke)
        net=load_model(ck,device)
    values={}
    for w in WEATHERS:
        path=out/f'{w}.json'
        trace=out/f'{w}_TARGET_TRANSITIONS.jsonl.gz'
        if not path.exists():
            value=run_weather(manifest['frames'][w],policy,arm,pp,device,ck,net,k,cut,out,w,smoke)
            bind(path,dict(shared=sig,trace=sha(trace),results=value))
        mark=read(path)
        if mark['shared']!=sig or mark['trace']!=sha(trace):
            raise ValueError('Committed weather result differs')
        values[w]=mark['results']
        print('WEATHER_COMPLETE',arm,w,flush=True)
    save(out/'metrics.json',dict(arm=arm,selected_k=k,weather=values,
                                 training={m:v for m,v in ck.items() if m!='weights'} if ck else None))
    files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='COMPLETE.json'}
    bind(out/'COMPLETE.json',dict(shared=sig,files=files))
    print('COMPLETE',arm,flush=True)


def budget_stage(smoke):
    import_runtime()
    root=work_root(smoke)
    manifest=read(root/'SHARED.json')
    cut=read(OUT/'CONTRACT.json')['cutoff']
    path=root/'BUDGET.json'
    sig=sha(root/'SHARED.json')
    if path.exists():
        if read(path)['shared']!=sig:
            raise ValueError('Saved budget has different data source')
        return
    pp=processor(F0/'config.yaml')
    budget=calibrate_budget(manifest['frames']['calibrate'],manifest['policy'],pp,cut)
    bind(path,dict(shared=sig,**budget))
    print('BUDGET',budget['selected'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=(*MAPPING,'budget'))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.arm=='budget':
        budget_stage(args.smoke)
    else:
        main(args.arm,args.smoke)
