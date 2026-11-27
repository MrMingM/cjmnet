"""Read the immutable E1 experiment and create a shared quality-score cache."""
import os
from pathlib import Path
import numpy as np
import torch

from v2xr_griq_v2.dataset import F0, WEIGHT, WEATHERS, bind, get, import_runtime, read, save, sha
from v2xr_griq_v2.evaluate import cached_logits
from v2xr_griq_v2.train_common import restore

HERE = Path(__file__).resolve().parent
SOURCE = Path('/data/cjm/datasets/logs/v2xr-griq-v2')
OUT = Path(os.environ.get('GRIQ_PROTECT_OUT', '/data/new_disk/cjm_logs/v2xr-griq-candidate-protection-v1'))
MODES = ('compete', 'protected')
BUDGETS = (0,1,2,4,8)
SEED = 20261017


def preflight():
    import shutil
    selected = read(F0/'selected.json')
    if selected['sha256']!=WEIGHT or sha(selected['checkpoint'])!=WEIGHT or selected['epoch']!=20:
        raise ValueError('Wrong frozen F0 checkpoint')
    audits = ['DATA_AUDIT.json','CONTRACT.json','E1/COMPLETE.json','e1-attribution-v1/RESULTS.json']
    a = read(SOURCE/audits[0])
    e1 = read(SOURCE/audits[2])
    if a['contract']!=sha(SOURCE/audits[1]) or e1['data']!=sha(SOURCE/audits[0]) or a['weight']!=WEIGHT:
        raise ValueError('Frozen source contracts differ')
    for name in ('metrics.json','checkpoints/E1-2/best.pt','CALIBRATION.json','evaluations/E1-2.json'):
        p=SOURCE/'E1'/name
        if sha(p)!=e1['files'][name]:
            raise ValueError(f'Frozen E1 artifact differs: {p}')
        audits.append('E1/'+name)
    if read(SOURCE/'CONTRACT.json')['config'] != sha(F0/'config.yaml'):
        raise ValueError('Wrong native F0 configuration')
    attribution=read(SOURCE/audits[3])
    if attribution['smoke'] or attribution['checkpoint']!=e1['files']['checkpoints/E1-2/best.pt']:
        raise ValueError('Frozen E1 attribution identity differs')
    if set(a['split'])!={'fit','select','calibrate'} or sorted(map(len,a['split'].values()))!=[5,5,22]:
        raise ValueError('Unexpected E1 scene partition')
    scene_sets = {k:set(v) for k,v in a['split'].items()}
    if len(set.union(*scene_sets.values())) != sum(map(len,scene_sets.values())):
        raise ValueError('Scene partition overlap')
    val=[r for r in a['files'] if r['split']=='validate']
    if set(r['scene'] for r in val)&set.union(*scene_sets.values()) or any(
            sum(r['weather']==w for r in val)!=829 for w in WEATHERS):
        raise ValueError('Unexpected formal split')
    metrics=read(SOURCE/'E1/metrics.json')['arms']
    for w in WEATHERS:
        for arm,name in [('000','F0'),('111','E1-2')]:
            for t in ('0.3','0.5','0.7'):
                if abs(attribution['weather'][w]['arms'][arm][t]['ap']-metrics[name][w]['F'][t]['ap'])>1e-7:
                    raise ValueError(f'E1 attribution endpoint mismatch: {w}/{name}')
    if sha(F0/'final_evaluation/gt_manifest.json') != read(F0/'final_evaluation/summary.json')['artifacts']['gt_manifest.json']:
        raise ValueError('Frozen ground truth manifest differs')
    cut=read(SOURCE/'E1/CALIBRATION.json')['E1-2']['selected']['threshold']
    if cut!=attribution['cut']:
        raise ValueError('E1 threshold changed')
    if shutil.disk_usage(OUT).free<2*2**30:
        raise RuntimeError('Insufficient output space')
    return bind(OUT/'CONTRACT.json',dict(source={n:sha(SOURCE/n) for n in audits}, f0=WEIGHT,
                cutoff=cut, seed=SEED, budgets=list(BUDGETS), boost_odds=2.,
                score_thresholds=[.18,.15,.12,.10,.07,.05,.035],
                common_budget_rule='P3-protected on calibration scenes; prefer <=0.5 pp AP30/50 loss and <=0.10 extra FP/frame at each IoU, fall back to k=0',
                code={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.sh')}))


def work_root(smoke):
    return OUT/'smoke' if smoke else OUT


def prepare(smoke):
    import_runtime()
    from v2xr_griq_candidate_protection.post import evaluate, original
    from v2xr_griq_experiments.native import processor
    audit=read(SOURCE/'DATA_AUDIT.json')
    root=work_root(smoke)
    path=root/'SHARED.json'
    contract=sha(OUT/'CONTRACT.json')
    if path.exists():
        if read(path)['contract']!=contract:
            raise ValueError('Shared contract changed')
        return
    # CPU executes the same frozen scorer and is checked against the archived GPU outputs.
    device=torch.device('cpu')
    ck=torch.load(SOURCE/'E1/checkpoints/E1-2/best.pt',map_location=device,weights_only=False)
    net=restore(ck,device)
    pp=processor(F0/'config.yaml')
    manifest={}
    for split in ('fit','select','calibrate',*WEATHERS):
        if split in WEATHERS:
            rows=[r for r in audit['files'] if r['split']=='validate' and r['weather']==split]
        else:
            rows=[r for r in audit['files'] if r['split']=='train' and r['scene'] in audit['split'][split]
                  and r['index'] in audit['sampling']['s32'][r['scene']]]
        if smoke:
            rows=[rows[i] for i in np.linspace(0,len(rows)-1,12 if split=='fit' else 4,dtype=int)]
        output=[]
        for i,r in enumerate(rows):
            if any(sha(r[p])!=r[h] for p,h in [('npz','npz_sha256'),('meta','meta_sha256')]):
                raise ValueError(f'Frozen candidate mismatch: {r["npz"]}')
            d=get(r,audit['policy'])
            if d['meta']['key'][0]!=r['scene'] or d['meta']['weather']!=r['weather']:
                raise ValueError('Scene or weather identity differs')
            f=root/'quality'/split/f'{i:04d}.npz'
            f.parent.mkdir(parents=True,exist_ok=True)
            side=f.with_suffix('.json')
            identity=dict(frame=r['npz_sha256'],meta=r['meta_sha256'],contract=contract)
            if side.exists():
                prior=read(side)
                if prior!=identity|dict(sha256=sha(f)):
                    raise ValueError(f'Quality cache changed: {f}')
            else:
                (z,p),=cached_logits([r],audit['policy'],net,ck,device)
                if not np.isfinite(p).all() or np.any(p[:,:-1]<p[:,1:]):
                    raise ValueError('E1 probability order or finiteness failed')
                labels=np.empty((0,3),dtype=np.float32)
                if split=='fit':
                    base=evaluate(d,original(pp,d),trace=True)
                    best=d['gt_index']
                    gt=d['meta']['fgt']
                    labels=np.zeros((len(z),3),np.float32)
                    for j,t in enumerate((.3,.5,.7)):
                        covered=set(base['hits'][t])
                        keep=np.flatnonzero((d['iou']>=t)&(best>=0))
                        for k in keep:
                            labels[k,j]=str(gt[best[k]]['object_id']) not in covered
                temp=f.with_suffix('.tmp.npz')
                np.savez_compressed(temp,ids=d['ids'],logit=z,prob=p,labels=labels)
                temp.replace(f)
                bind(side,identity|dict(sha256=sha(f)))
            output.append(r|dict(quality=str(f),quality_sha256=read(side)['sha256']))
            if (i+1)%100==0:
                print('CACHE',split,i+1,len(rows),flush=True)
        manifest[split]=output
    bind(path,dict(contract=contract,frames=manifest,policy=audit['policy']))
    print('SHARED_READY',{k:len(v) for k,v in manifest.items()},flush=True)


def load_frame(row,policy,labels=False):
    if sha(row['npz'])!=row['npz_sha256'] or sha(row['meta'])!=row['meta_sha256']:
        raise ValueError('Frozen candidate cache changed')
    d=get(row,policy)
    if sha(row['quality'])!=row['quality_sha256']:
        raise ValueError('Frozen quality cache changed')
    with np.load(row['quality'],allow_pickle=False) as q:
        if not np.array_equal(d['ids'],q['ids']):
            raise ValueError('Anchor identity differs')
        d=d|dict(quality=q['prob'],e1_logit=q['logit'])
        if labels:
            d['labels']=q['labels']
    return d
