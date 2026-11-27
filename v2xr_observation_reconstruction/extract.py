"""Extract common-grid features using the archived dual-modal F0 runtime."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from v2xr_fusion_hypothesis_audit.shared.input_audit import (
    REPO, VAL_MANIFEST, atomic_json, devices, identity, lr, read_json, sha256, source_contract, verify_gt,
)
from inputs import TRAIN_MANIFEST, TRAIN, VALIDATE, WEATHER, check_dataset
from runtime import GuardedDataset, RUNTIME, loader
from empty_input import allow_empty_observations
from support import patched
from protocol import CAP, SEED, SHAPE, WEATHERS, counts, masked_input, sampled_grid, stable

ROOT=Path(os.environ['RECON_OUT'])
F0=lr.LR0.parent/'v2xr-radar-ra-rb-v1/F0'
WEIGHT=F0/'epochs/20/weights.pth'
DIGEST='a5e12d10cde649c5a198b814277134ae06f8069a5b8e4d32505438c19b1fe8b1'
CARDS={
    1:('0000:0a:00.0','71010022e8ce3841'),
    2:('0000:0f:00.0','7137d9dd68923121'),
    3:('0000:16:00.0','7137d9b2a09238c1'),
    4:('0000:1d:00.0','7137d9b2a09a2061'),
    5:('0000:20:00.0','7137d9aff40e38c1'),
    6:('0000:25:00.0','71010022e8ce1081'),
    7:('0000:2c:00.0','715219ae3dec3841'),
}
devices.DEVICES={g:(int(os.environ['GPU_'+g]),*CARDS[int(os.environ['GPU_'+g])]) for g in ('T1','T2')}


def preflight():
    import shutil
    frozen=read_json(lr.LR0/'CONTRACT.json')
    selected=read_json(F0/'selected.json')
    if (source_contract()!=frozen['sources'] or sha256(F0/'config.yaml')!=frozen['config_sha256']
            or sha256(WEIGHT)!=DIGEST or selected['sha256']!=DIGEST or selected['epoch']!=20
            or read_json(F0/'FINAL_RESULTS.json')['status']!='complete'):
        raise ValueError('Archived F0 weights, runtime or configuration changed')
    receipt=read_json(lr.LR0/'DATA.json')
    if sha256(lr.LR0/'DATA.json')!=frozen['data_sha256']:
        raise ValueError('Dataset inventory receipt changed')
    scenes={}
    for k,path,n in [('train',TRAIN_MANIFEST,8083),('test',VAL_MANIFEST,829)]:
        row=receipt['splits']['train' if k=='train' else 'validate']
        if row['input_manifest_sha256']!=sha256(path) or row['frames']!=n:
            raise ValueError(f'{k}: dataset inventory changed')
        scenes[k]=[s['scene'] for s in read_json(path)['scenes']]
    if set(scenes['train'])&set(scenes['test']):
        raise ValueError('Official train/test-of-probe scene overlap')
    verify_gt(F0/'final_evaluation')
    select=sorted(scenes['train'],key=lambda s:stable((SEED,s)))[:6]
    if len(select)!=6:
        raise ValueError('Insufficient training scenes for a separate selection split')
    if shutil.disk_usage(ROOT).free<14*2**30:
        raise OSError('Cache volume requires 14 GiB free')
    files=[*HERE.glob('*.py'),HERE/'run_all.sh',REPO/'v2xr_radar_ra_rb/model.py',
           REPO/'v2xr_radar_ra_rb/settings.json',REPO/'v2xr_lr1/lr1_model.py',
           REPO/'gspr_ggca/modules.py',REPO/'attfuse_gspr/reliability.py',
           TRAIN_MANIFEST,VAL_MANIFEST,F0/'final_evaluation/gt_manifest.json',
           lr.LR0/'final_evaluation/prediction_manifest.json']
    metadata=dict(weight=DIGEST,config=frozen['config_sha256'],fit=sorted(set(scenes['train'])-set(select)),
                  select=select,test=sorted(scenes['test']),devices=devices.DEVICES,
                  sources={str(p):sha256(p) for p in files})
    file=ROOT/'CONTRACT.json'
    if file.exists() and identity(read_json(file))!=identity(metadata):
        raise ValueError('Existing reconstruction directory uses a different contract')
    atomic_json(file,metadata)
    devices.idle(('T1','T2'))
    print('PREFLIGHT',len(metadata['fit']),len(select),len(metadata['test']),flush=True)


class GeometryDataset:
    """Read the official data once, attaching actual retained vehicle IDs and ego camera geometry."""
    def __init__(self,native,keys):
        self.dataset=GuardedDataset(native,keys)
        self.native=self
        self.keys=keys

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,index):
        import random
        import numpy as np
        native=self.dataset.native
        original=native.get_item_single_car
        cars=[]
        camera={}
        scene,stamp=self.keys[index]
        rng=stable((SEED,scene,stamp))%(2**32)
        random.seed(rng)
        np.random.seed(rng)

        def observe(car,ego_pose,ego_params):
            p=car['params']
            cars.append(dict(id=str(car['id']),ego=bool(car['ego']),
                             pose=np.asarray(p['lidar_pose'],dtype=float),
                             matrix=np.asarray(p['transformation_matrix'],dtype=float)))
            if not camera:
                intrinsic=np.asarray(ego_params['camera0']['intrinsic'],dtype=float)
                camera['projection']=intrinsic@np.linalg.inv(ego_params['c2e_transformation_matrix'])[:3]
                camera['size']=car['camera0'].size
            elif car['camera0'].size!=camera['size']:
                raise ValueError(f'Native camera crop size differs between vehicles: {scene}/{stamp}')
            return original(car,ego_pose,ego_params)

        with patched(native,'get_item_single_car',observe):
            result=self.dataset[index]
        result['sampling_meta']=(index,cars,camera)
        return result

    def collate_batch_test(self,batch):
        result=self.dataset.native.collate_batch_test(batch)
        result['sampling_meta']=batch[0]['sampling_meta']
        return result


def dataset(split,weather):
    from opencood.hypes_yaml import yaml_utils
    from opencood.data_utils.datasets import build_dataset
    cfg=yaml_utils.load_yaml(str(F0/'config.yaml'))
    cfg.update(validate_dir=str(TRAIN if split=='train' else VALIDATE),train_sim=False,
               eval_sim=weather!='clean',sim_weather=WEATHER[weather] or WEATHER['fog'])
    native=build_dataset(cfg,visualize=True,train=False)
    keys=check_dataset(native,split,weather)
    allow_empty_observations(native)
    return GeometryDataset(native,keys),cfg


def model_for(cfg):
    import torch
    from opencood import __file__ as source
    sys.path.insert(0,str(REPO/'v2xr_radar_ra_rb'))
    from v2xr_radar_ra_rb.model import Model
    settings=read_json(REPO/'v2xr_radar_ra_rb/settings.json')['F0']
    if settings['ra'] or settings['rb'] or not Path(source).is_relative_to(RUNTIME):
        raise ValueError('Unexpected F0 structure or OpenCOOD runtime')
    model=Model(cfg['model']['args'],settings).cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(WEIGHT,map_location='cpu',weights_only=True),strict=True)
    return model


def verify_hidden(source,input_,b,feature,predict):
    import torch
    # Change every B Radar payload in a copy of the pre-mask input and replay the mask.
    radar=source['processed_radar']
    selected=radar['voxel_coords'][:,0]==b
    if not bool(selected.any()):
        return False
    modified=dict(source)
    v=radar['voxel_features'].clone()
    v[selected]=42.
    modified['processed_radar']=dict(radar,voxel_features=v)
    replay=masked_input(modified,b,'hidden')
    for sensor in ('lidar','radar'):
        for k in input_['processed_'+sensor]:
            torch.testing.assert_close(input_['processed_'+sensor][k],replay['processed_'+sensor][k],rtol=0,atol=0)
    torch.testing.assert_close(torch.from_numpy(feature),torch.from_numpy(predict(replay)),rtol=0,atol=0)
    return True


def indices(ds,part,w,contract,mode):
    chosen=[]
    counts=Counter()
    for i,(scene,stamp) in enumerate(ds.keys):
        if part=='train' and ('clean' if stable((SEED,scene,stamp))%7<4 else 'fog')!=w:
            continue
        group=('select' if scene in contract['select'] else 'train') if part=='train' else 'test'
        if mode=='smoke' and counts[group,scene]>=3:
            continue
        counts[group,scene]+=1
        chosen.append(i)
    return chosen


def extract(mode):
    import numpy as np
    import torch
    from torch.utils.data import Subset
    from v2xr_weather_l012.data import tensor_digest
    from opencood.tools.train_utils import to_device

    devices.idle(['T1'])
    gpu=devices.device('T1')
    print('CACHE DEVICE',gpu,flush=True)
    contract=read_json(ROOT/'CONTRACT.json')
    signature=identity([contract,mode])
    target=ROOT/mode
    cache=target/'cache'
    cache.mkdir(parents=True,exist_ok=True)
    rows=[]
    test_pairs={}
    dataset_counts=Counter()
    for part,condition in [('train','clean'),('train','fog'),*[('validate',w) for w in WEATHERS]]:
        ds,cfg=dataset(part,condition)
        chosen=indices(ds,part,condition,contract,mode)
        dataset_counts[f'{part}/{condition}']=len(chosen)
        if not rows:
            network=model_for(cfg)
            frozen=tensor_digest(network.state_dict())
        bounds=np.asarray(cfg['model']['args']['lidar_range'])
        voxel=np.asarray(cfg['model']['args']['voxel_size'])
        if not np.allclose(voxel[:2],.4) or list(cfg['model']['args']['base_bev_backbone']['layer_strides'])!=[2,2,2]:
            raise ValueError('Unexpected native F0 stride')
        origin=bounds[:2]+voxel[:2]/2
        cursor={}
        def hook(_,args,result):
            if tuple(result.shape)!=(1,256,*SHAPE):
                raise ValueError(f'Unexpected fused tensor: {tuple(result.shape)}')
            cursor['map']=result[0]
        handle=network.backbone.fuse_modules[1].register_forward_hook(hook)
        try:
            sub=Subset(ds,chosen)
            # Use the native test collator; loader(worker) only sees official frame records.
            sub.native=ds.native
            batches=loader(sub,evaluation=True)
            for j,batch in enumerate(batches):
                i,cars,camera=batch['sampling_meta']
                frame=ds.keys[i]
                scene,stamp=frame
                split=('select' if scene in contract['select'] else 'train') if part=='train' else 'test'
                key=f'{part}_{condition}_{i:06}'
                file=cache/f'{key}.npz'
                if file.exists():
                    with np.load(file,allow_pickle=False) as stored:
                        meta=json.loads(stored['meta'].item())
                    if meta['contract']!=signature or meta['frame']!=frame or meta['split']!=split:
                        raise ValueError(f'Incompatible cache item {file}')
                else:
                    meta=dict(contract=signature,index=i,frame=frame,weather=condition,split=split,
                              cars=[c['id'] for c in cars])
                    ego=batch['ego']
                    poses=np.asarray(ego['lidar_pose'][0])
                    if (len(cars)!=int(ego['record_len'][0]) or not cars[0]['ego']
                            or sum(c['ego'] for c in cars)!=1 or not np.allclose(poses,[c['pose'] for c in cars])
                            or not np.allclose(ego['transformation_matrix'],np.eye(4))):
                        raise ValueError(f'Native vehicle grouping/pose differs: {frame}')
                    if len(cars)<2:
                        meta['excluded']='single_vehicle'
                        arrays={}
                    else:
                        b=min(range(1,len(cars)),key=lambda k:cars[k]['id'])
                        ids,xy,local,eligible=sampled_grid(scene,stamp,cars[b]['id'],origin,cars[b]['matrix'],
                            camera['projection'],camera['size'],CAP[split])
                        meta.update(b=cars[b]['id'],vehicles=len(cars),eligible=eligible,origin=origin.tolist())
                        if not len(ids):
                            meta['excluded']='no_common_grid'
                            arrays={}
                        else:
                            a_lidar=counts(ego['projected_lidar'][0][0],origin)[ids]
                            a_radar=counts(ego['projected_radar'][0][0],origin)[ids]
                            m=cars[b]['matrix']
                            stats=np.column_stack((np.log1p(a_lidar),np.log1p(a_radar),xy/60,local/60,
                                np.linalg.norm(xy,axis=1)/60,np.linalg.norm(local,axis=1)/60,
                                np.broadcast_to(np.r_[m[:2,3]/60,m[1,0],m[0,0]],(len(ids),4))))
                            # Strip all unused fields before copying to GPU. Generate supervision only after inference.
                            with torch.inference_mode():
                                def read_features(inp):
                                    cursor.clear()
                                    dev=to_device(inp,torch.device('cuda:0'))
                                    network(dev)
                                    value=cursor['map'].flatten(1)[:,ids].T
                                    if not torch.isfinite(value).all():
                                        raise ValueError(f'Nonfinite F0 feature: {frame}/{condition}')
                                    return value.float().cpu().numpy().astype(np.float16)
                                single=read_features(masked_input(ego,b,'single'))
                                hidden=masked_input(ego,b,'hidden')
                                multi=read_features(hidden)
                                arrays=dict(grid=ids,xy=xy,stats=stats.astype(np.float32),lidar=a_lidar,
                                            single=single,multi=multi)
                                if split=='test':
                                    arrays['no_b_lidar']=read_features(masked_input(ego,b,'hidden_both'))
                                if j<12:
                                    meta['perturbation_invariant']=verify_hidden(ego,hidden,b,multi,read_features)
                                    complete=read_features(masked_input(ego,b,'full')).astype(np.float32)
                                    change=np.linalg.norm(complete-multi.astype(np.float32))
                                    meta['hide_radar_relative_feature_l2']=float(change/max(np.linalg.norm(complete),1e-12))
                            y=(counts(ego['projected_radar'][0][b],origin)[ids]>0).astype(np.uint8)
                            arrays['label']=y
                            meta.update(cells=len(y),positives=int(y.sum()),
                                        grids_labels=identity([ids.tolist(),y.tolist()]))
                    with file.with_suffix('.tmp').open('wb') as stream:
                        np.savez_compressed(stream,meta=np.array(json.dumps(meta)),**arrays)
                    file.with_suffix('.tmp').replace(file)
                if split=='test':
                    pair={k:meta.get(k) for k in ('cars','b','grids_labels','excluded','eligible')}
                    if condition=='clean':
                        test_pairs[i]=pair
                    elif test_pairs[i]!=pair:
                        raise ValueError(f'Weather changed test A/B or shared grid labels: {frame}')
                rows.append(dict(meta,file=file.name,sha256=sha256(file)))
                if j==0 or (j+1)%100==0:
                    print('CACHE',part,condition,j+1,len(chosen),flush=True)
        finally:
            handle.remove()
    if tensor_digest(network.state_dict())!=frozen:
        raise ValueError('Frozen F0 parameters/BN changed')
    if mode=='full' and (len(test_pairs)!=829 or sum(v for k,v in dataset_counts.items() if k.startswith('train/'))!=8083):
        raise ValueError('Official split frame totals differ')
    counts_summary=Counter()
    for r in rows:
        split,w=r['split'],r['weather']
        counts_summary[f'{split}/{w}/frames']+=1
        if 'excluded' in r:
            counts_summary[f"{split}/{w}/{r['excluded']}"]+=1
        else:
            counts_summary[f'{split}/{w}/cells']+=r['cells']
            counts_summary[f'{split}/{w}/positives']+=r['positives']
    if not any(r.get('perturbation_invariant') for r in rows):
        raise ValueError('No real B Radar perturbation fixture covered')
    atomic_json(target/'CACHE_MANIFEST.json',dict(contract=signature,device=gpu,sampling=counts_summary,
                frozen=frozen,source_frames=dataset_counts,rows=rows))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='preflight': preflight()
    else: extract(mode)
