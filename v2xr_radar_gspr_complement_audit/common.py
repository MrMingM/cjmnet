"""Pinned experiment inputs and the original F0 runtime."""
import hashlib
import os
from pathlib import Path
import numpy as np
from v2xr_griq_experiments.dataset import bind, read, save, sha, import_runtime, F0
from v2xr_griq_v2.dataset import WEIGHT

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
OUT=Path(os.environ.get('COMPLEMENT_OUT','/data/cjm/datasets/logs/v2xr-radar-gspr-complement-audit-v1'))
SOURCE=F0.parent.parent
GRIQ=SOURCE/'v2xr-griq-v2'
WEATHERS=('clean','fog','snow')
IOU=(.3,.5,.7)
SEED=20261016
REGION_FIELDS=('ld','lc','gn','rmean','r10','r50','r90','u','eff','rd','rdensity',
               'rspread','roffset','rbackground','overlap','radar_only','distance','area')
RANGE=(-140.8,-40.,-3.,140.8,40.,1.)
GRID=1.6
FROZEN=F0/'final_evaluation'


def check():
    from v2xr_griq_experiments.dataset import RUNTIME
    import shutil

    if shutil.disk_usage(OUT).free<12*2**30:
        raise ValueError('Need at least 12 GiB on the experiment disk')
    selected=read(F0/'selected.json')
    if selected['epoch']!=20 or selected['sha256']!=WEIGHT or sha(selected['checkpoint'])!=WEIGHT:
        raise ValueError('F0 identity differs')
    old=read(GRIQ/'CONTRACT.json')
    formal=read(FROZEN/'summary.json')
    if a().get('weight')!=WEIGHT or old['config']!=sha(F0/'config.yaml'):
        raise ValueError('GRIQ F0 provenance differs')
    for n in ('prediction_manifest.json','gt_manifest.json'):
        if sha(FROZEN/n)!=formal['artifacts'][n]:
            raise ValueError(f'Historical formal archive differs: {n}')
    inputs=[F0/'selected.json',F0/'config.yaml',F0.parent/'CONTRACT.json',FROZEN/'summary.json',
            FROZEN/'gt_manifest.json',FROZEN/'prediction_manifest.json',GRIQ/'DATA_AUDIT.json',
            GRIQ/'CONTRACT.json',REPO/'v2xr_radar_evidence/collect.py',REPO/'v2xr_griq_experiments/features.py',
            REPO/'v2xr_protocol_audit/evaluate.py',REPO/'v2xr_radar_evidence/context.py',
            REPO/'v2xr_griq_v2/prepare_shared.py',REPO/'v2xr_lidar_radar_baseline/metrics.py']
    for n in ('data_utils/datasets/opv2v/intermediate_fusion_dataset.py',
              'models/point_pillar_intermediate_lrf.py','models/common_modules/att_bev_backbone.py',
              'models/common_modules/self_attn.py','utils/eval_utils_opv2v.py'):
        inputs.append(RUNTIME/'opencood'/n)
    history={}
    for name in ('F0','F1','F2','F3'):
        p=F0.parent/name/'FINAL_RESULTS.json'
        j=read(p)
        if j['status']!='complete' or sha(p)!=read(p.parent/'GROUP_COMPLETE.json')['files']['FINAL_RESULTS.json']:
            raise ValueError(f'Published {name} result differs')
        history[name]={w:j['evaluation']['results'][w]['AP']['F']['ap70'] for w in WEATHERS}
        inputs.extend([p,p.parent/'GROUP_COMPLETE.json'])
    bind(OUT/'CONTRACT.json',dict(weight=WEIGHT,seed=SEED,history=history,
         inputs={str(p):sha(p) for p in inputs},
         code={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*')) if p.suffix in ('.py','.sh')},
         split=a()['split'],dev_frames_per_scene=8,geometry=dict(grid_m=GRID,range=RANGE),
         grouping={'loss_flag':.5,'min_clean_points':5,'reliability_quantile_from_fit':.25},
         controls='R2 permutes frozen encoded Radar pillars within each vehicle and preserves occupied coordinates',
         radar_comparison='per-vehicle sorted projected XYZW and sorted valid voxel rows including their indices'))


def a():
    return read(GRIQ/'DATA_AUDIT.json')


def root(smoke):
    return OUT/'smoke' if smoke else OUT


def expected(weather):
    return read(FROZEN/'summary.json')['results'][weather]


def array_hash(x):
    x=np.ascontiguousarray(x)
    h=hashlib.sha256()
    h.update(repr((x.shape,str(x.dtype))).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def npz(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays)
    tmp.replace(path)


def committed(path):
    mark=path.with_suffix('.done.json')
    if not mark.exists():
        return False
    if read(mark)!=dict(contract=sha(OUT/'CONTRACT.json'),sha256=sha(path)):
        raise ValueError(f'Committed frame hash differs {path}')
    return True


def commit(path):
    bind(path.with_suffix('.done.json'),dict(contract=sha(OUT/'CONTRACT.json'),sha256=sha(path)))


def cache_path(out,stage,weather,i):
    return out/stage/weather/f'{i:04d}.npz'


def maybe_limit(indices,smoke):
    return indices[:12] if smoke else indices


def setup():
    import torch
    from contextlib import nullcontext
    run=import_runtime()
    from context import load
    if not torch.version.hip or torch.cuda.device_count()!=1 or torch.cuda.mem_get_info()[0]<6*2**30:
        raise ValueError('Expected one available HaiGuang physical card')
    m,c,h=load(run,'F0')
    if h!=WEIGHT or m.ra_on or m.rb_on:
        raise ValueError('Unexpected trained model state')
    return m.requires_grad_(False).eval(),c,run


def training_indices(dataset,smoke):
    from collections import defaultdict
    by=defaultdict(list)
    old=a()['sampling']['s32']
    for i,key in enumerate(dataset.keys):
        if i in old[key[0]]:
            by[key[0]].append(i)
    if set(by)!=set(old):
        raise ValueError('Training scene identities differ')
    chosen=sorted(v[j] for v in by.values() for j in np.linspace(0,len(v)-1,8,dtype=int))
    if smoke:
        split=a()['split']
        chosen=sorted(i for name,scenes in split.items() for s in scenes[:2] for i in by[s][:2])
    return chosen


def loader(data,indices,weather,split,smoke):
    import torch
    from torch.utils.data import DataLoader, Subset
    # Reproduce the historical three sequential iterator seeds without repeating
    # the previous weather passes. Worker count is the formal runtime value.
    if split=='validate':
        for _ in range(WEATHERS.index(weather)):
            torch.empty((),dtype=torch.int64).random_()
    return DataLoader(Subset(data,indices),batch_size=1,num_workers=16 if split=='validate' else 6,
                      collate_fn=data.native.collate_batch_test)
