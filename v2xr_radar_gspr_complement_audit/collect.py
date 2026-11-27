"""Extract shared observations, detector interventions, and lightweight stage caches."""
import argparse
import json

import numpy as np
import torch

from v2xr_radar_gspr_complement_audit.common import (
    F0,FROZEN,GRIQ,OUT,SEED,WEATHERS, a,bind,cache_path,commit,committed,loader,maybe_limit,npz,read,root,setup,sha,training_indices,
)
from v2xr_radar_gspr_complement_audit.observations import background,checked_radar,grid_rows,matrix_regions,sample_case
from v2xr_radar_gspr_complement_audit.hooks import input_variant,inspect_pillars,shuffle,stages


def payload(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def json_array(value):
    return np.asarray(json.dumps(value,allow_nan=False,separators=(',',':')))


def decode(x):
    return json.loads(x.item())


def live_boxes(batch, fixed):
    from collect import dev_gt
    p,b=batch
    w=dev_gt(p,b)
    a0={str(r['object_id']):r for r in fixed}
    for g in w:
        key=str(g['object_id'])
        if key in a0 and not np.allclose(g['corners'],a0[key]['corners'],atol=1e-4,rtol=0):
            raise ValueError('Frame geometry differs across weather')
    return w


def load_partition(run,config,weather,split,smoke):
    from collect import dev_data
    if split=='train':
        ds,_=dev_data(config,weather)
        indices=training_indices(ds,smoke)
    else:
        ds,_=run.build(config,condition=weather,visualize=True)
        if len(ds)!=829:
            raise ValueError('Wrong official validation size')
        indices=maybe_limit(list(range(len(ds))),smoke)
    if not ds.native.proj_first:
        raise ValueError('Expected already projected ego-frame points')
    return ds,indices


def gt_files():
    return {(r['condition'],r['index']):r for r in read(FROZEN/'prediction_manifest.json')['files']}


def gt_for(files,i,key,weather):
    row=files[weather,i]
    f=FROZEN/'predictions'/weather/f'{i:06d}.json'
    if sha(f)!=row['sha256']:
        raise ValueError('Archived prediction changed')
    ar=read(f)
    if ar['frame_key']!=key:
        raise ValueError(f'Archived frame differs: {key}')
    return ar


def records(model,config,run,weather,split,smoke,out):
    from checkpoint import seed
    from collect import dev_gt,inside
    from v2xr_griq_v2.prepare_shared import gspr_only
    from v2xr_griq_experiments.features import check_voxel_alignment

    ds,indices=load_partition(run,config,weather,split,smoke)
    pf=gt_files() if split=='validate' else None
    pp=ds.native.post_processor
    dvc=torch.device('cuda:0')
    pending=indices
    if split=='train':
        seed(SEED)
    for k,(i,batch) in enumerate(zip(pending,loader(ds,pending,weather,split,smoke)),1):
        path=cache_path(out,split,weather,i)
        if committed(path):
            continue
        key=ds.keys[i]
        live=dev_gt(pp,batch)
        audited=checked_radar(batch)
        if weather=='clean':
            fixed=gt_for(pf,i,key,'clean')['official_gt'] if pf else live
        else:
            baseline=payload(cache_path(out,split,'clean',i))
            if decode(baseline['meta'])['key']!=key:
                raise ValueError('Paired weather frame differs')
            fixed=decode(baseline['meta'])['fixed']
        native=gt_for(pf,i,key,weather)['official_gt'] if pf else live
        if pf:
            x,z=({str(g['object_id']):g['corners'] for g in rows} for rows in (native,live))
            if x.keys()!=z.keys() or any(not np.allclose(x[t],z[t],atol=1e-4,rtol=0) for t in x):
                raise ValueError(f'Official weather GT changed {key}')
        for g in native:
            clean={str(t['object_id']):t['corners'] for t in fixed}
            oid=str(g['object_id'])
            if oid in clean and not np.allclose(clean[oid],g['corners'],atol=1e-4,rtol=0):
                raise ValueError('Paired geometry differs')
        boxes=np.asarray([x['box'] for x in fixed],np.float32).reshape(-1,7)
        if weather=='clean':
            other,owners=background(boxes,SEED+i)
        else:
            other,owners=baseline['background'],baseline['owner']
        with torch.inference_mode():
            ctx=gspr_only(batch,model,dvc)
            check_voxel_alignment(batch['ego'],ctx)
            regions=matrix_regions(np.concatenate([boxes,other]),ctx)
            grid=grid_rows(ctx)
        if len(grid)!=8800:
            raise ValueError('Unexpected metric grid size')
        if split=='validate':
            from v2xr_weather_l012.data import tensor_digest
            lidar_hash=tensor_digest(batch['ego']['processed_lidar'])
            radar_hash=tensor_digest(batch['ego']['processed_radar'])
        else:
            lidar_hash=radar_hash=None
        npz(path,meta=json_array(dict(key=key,weather=weather,index=i,radar=audited,fixed=fixed,native=native,
             lidar_tensor=lidar_hash,radar_tensor=radar_hash)),
             background=other,owner=owners,regions=regions,grid=grid)
        commit(path)
        if k%50==0 or smoke:
            print('OBS',split,weather,k,len(pending),flush=True)
    if not all(committed(cache_path(out,split,weather,i)) for i in indices):
        raise ValueError(f'Incomplete observation collection {split} {weather}')
    bind(out/f'OBS_{split}_{weather}.json',dict(indices=indices,contract=sha(OUT/'CONTRACT.json')))
    print('OBS_COMPLETE',split,weather,len(indices),flush=True)


def detector_payload(pp,ego,output):
    from collect import native_post
    boxes,scores,_=native_post({'ego':ego},output,pp,.2)
    if boxes is None:
        return dict(none=True,boxes=[],scores=[])
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise ValueError('Invalid detector outputs')
    return dict(none=False,boxes=boxes.cpu().tolist(),scores=scores.cpu().tolist())


def baseline_check(got,ar,smoke,key):
    if bool(got['none'])!=bool(ar['prediction_is_none']):
        raise ValueError(f'Baseline missing-frame status changed {key}')
    a=np.asarray(got['boxes']).reshape(-1,8,3)
    b=np.asarray(ar['prediction_boxes'] or []).reshape(-1,8,3)
    if len(a)!=len(b):
        raise ValueError(f'Baseline prediction count differs for {key}: {len(a)} vs {len(b)}')
    cs=float(np.max(np.abs(a-b))) if len(a) else 0.
    ss=float(np.max(np.abs(np.asarray(got['scores'])-np.asarray(ar['scores'])))) if len(a) else 0.
    if cs>.005 or ss>.001:
        raise ValueError(f'Baseline frame replay mismatch {key}: {cs} m, {ss} score')
    return [cs,ss]


def d2(model,config,run,weather,smoke,out):
    from checkpoint import seed
    from opencood.tools.train_utils import to_device
    from v2xr_weather_l012.data import tensor_digest

    ds,indices=load_partition(run,config,weather,'validate',smoke)
    files=gt_files()
    pp=ds.native.post_processor
    dvc=torch.device('cuda:0')
    for k,(i,batch) in enumerate(zip(indices,loader(ds,indices,weather,'validate',smoke)),1):
        path=cache_path(out,'D2',weather,i)
        if committed(path):
            continue
        obs_file=cache_path(out,'validate',weather,i)
        if not committed(obs_file):
            raise ValueError('Missing committed D0/D1 inputs')
        obs=decode(payload(obs_file)['meta'])
        key=ds.keys[i]
        if obs['key']!=key:
            raise ValueError('Detector and observation frame differ')
        ego=to_device(batch['ego'],dvc)
        signatures={s:tensor_digest(ego['processed_'+s]) for s in ('lidar','radar')}
        if any(signatures[s]!=obs[s+'_tensor'] for s in signatures):
            raise ValueError(f'Observations and paired model inputs differ: {key}')
        result={}
        present={}
        permuted={}
        with torch.inference_mode():
            for m in ('R0','R1','R2','R3'):
                variant=input_variant(ego,m)
                sizes,hh=inspect_pillars(model)
                try:
                    if m=='R2':
                        with shuffle(model,SEED+i) as sh:
                            output=model(variant)
                            permuted=dict(sh)
                    else:
                        output=model(variant)
                    result[m]=detector_payload(pp,variant,output)
                    present[m]=dict(pillars=sizes,psm=list(output['psm'].shape),rm=list(output['rm'].shape),
                         scatter_cavs=int(variant['record_len'].sum()))
                finally:
                    for h in hh:
                        h.remove()
                for s in signatures:
                    x=variant['processed_'+s]
                    off=(m,s) in [('R1','radar'),('R3','lidar')]
                    if off:
                        if any(len(v) for v in x.values()) or sizes[s][0]!=[0,64]:
                            raise ValueError('Closed modality did not stay empty')
                    elif tensor_digest(x)!=signatures[s]:
                        raise ValueError('Non-intervened input was modified')
        ar=gt_for(files,i,key,weather)
        error=baseline_check(result['R0'],ar,smoke,key)
        npz(path,meta=json_array(dict(key=key,index=i,weather=weather,inputs=signatures,
                 observations=sha(obs_file),replay_error=error,shapes=present,permutation=permuted,
                 predictions=result)))
        commit(path)
        if k%50==0 or smoke:
            print('D2',weather,k,len(indices),flush=True)
    if not all(committed(cache_path(out,'D2',weather,i)) for i in indices):
        raise ValueError('Incomplete D2 detector replays')
    bind(out/f'D2_{weather}.json',dict(indices=indices,contract=sha(OUT/'CONTRACT.json')))
    print('D2_COMPLETE',weather,len(indices),flush=True)


def d3(model,config,run,weather,split,smoke,out):
    from checkpoint import seed
    from collect import feature_context
    from opencood.tools.train_utils import to_device
    from v2xr_weather_l012.data import tensor_digest

    ds,indices=load_partition(run,config,weather,split,smoke)
    pp=ds.native.post_processor
    dvc=torch.device('cuda:0')
    sample=read(out/'STAGE_PLAN.json')
    if split=='validate':
        indices=[i for i in indices if i in sample['indices']]
    if split=='train':
        seed(SEED)
    # Validation uses all preceding native samples to preserve the loader sequence.
    raw=load_partition(run,config,weather,split,smoke)[1] if split=='validate' else indices
    cases={r['index']:r for r in sample['examples']}
    selected=set(indices)
    for i,batch in zip(raw,loader(ds,raw,weather,split,smoke)):
        if i not in selected:
            continue
        path=cache_path(out,'stage_'+split,weather,i)
        if committed(path):
            continue
        obs_file=cache_path(out,split,weather,i)
        if not committed(obs_file):
            raise ValueError('Missing observation evidence in D3')
        obs=payload(obs_file)
        meta=decode(obs['meta'])
        if ds.keys[i]!=meta['key']:
            raise ValueError('D3 frame identity differs')
        gt=np.array([x['box'] for x in meta['fixed']],dtype=np.float32).reshape(-1,7)
        boxes=np.concatenate([gt,obs['background']])
        ego=to_device(batch['ego'],dvc)
        if split=='validate' and any(tensor_digest(ego['processed_'+q])!=meta[q+'_tensor'] for q in ('lidar','radar')):
            raise ValueError('D3 input differs from D2')
        with torch.inference_mode(),stages(model,boxes,int(ego['record_len'].sum())) as (values,shapes):
            output=model(ego)
            prediction=detector_payload(pp,ego,output)
        audit={}
        if split=='validate':
            d2file=cache_path(out,'D2',weather,i)
            old=decode(payload(d2file)['meta'])
            for m in ('R0','R1','R2'):
                audit[m]=old['predictions'][m]
            baseline_check(prediction,dict(prediction_is_none=audit['R0']['none'],
                prediction_boxes=audit['R0']['boxes'],scores=audit['R0']['scores']),smoke,meta['key'])
        clouds=[]
        case=cases.get(i) if split=='validate' else None
        if case:
            by_id={str(r['object_id']):j for j,r in enumerate(meta['fixed'])}
            j=by_id[case['object_id']]
            clouds=sample_case(feature_context(batch['ego'],model),boxes[j:j+1])
        npz(path,**values,meta=json_array(dict(key=meta['key'],shape=shapes,gt=len(gt),case=case,
             clouds=clouds,predictions=audit,observation_sha=sha(obs_file))))
        commit(path)
    if not all(committed(cache_path(out,'stage_'+split,weather,i)) for i in indices):
        raise ValueError('Incomplete D3 feature inventory')
    bind(out/f'D3_{split}_{weather}.json',dict(indices=indices,contract=sha(OUT/'CONTRACT.json')))
    print('D3_COMPLETE',split,weather,len(indices),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('obs','d2','d3'))
    p.add_argument('weather',choices=WEATHERS)
    p.add_argument('--split',choices=('train','validate'),default='validate')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    out=root(args.smoke)
    model,config,run=setup()
    from v2xr_weather_l012.data import tensor_digest
    before=tensor_digest(model.state_dict())
    if args.stage=='obs':
        records(model,config,run,args.weather,args.split,args.smoke,out)
    elif args.stage=='d2':
        d2(model,config,run,args.weather,args.smoke,out)
    else:
        d3(model,config,run,args.weather,args.split,args.smoke,out)
    if any(p.requires_grad for p in model.parameters()) or model.training or tensor_digest(model.state_dict())!=before:
        raise ValueError('Frozen F0 weights or buffers changed')


if __name__=='__main__':
    main()
