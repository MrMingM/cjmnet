"""Train analysis heads only, with scene-separated model selection and paired outputs."""
import json
import math
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from extract import ROOT, atomic_json, devices, identity, read_json, sha256
from protocol import SEED

FEATURE={'T0':'stats','T1':'single','T2':'multi'}
BATCH=4096


def streams(mode, split, manifest, feature):
    root=ROOT/mode/'cache'
    for row in manifest['rows']:
        if row['split']!=split or 'excluded' in row:
            continue
        file=root/row['file']
        if sha256(file)!=row['sha256']:
            raise ValueError(f'Cache changed: {file}')
        with np.load(file,allow_pickle=False) as f:
            if json.loads(f['meta'].item())['contract']!=manifest['contract']:
                raise ValueError('Cache contract mismatch')
            x=f[feature]
            if feature=='stats':
                # Fixed geometry/count interactions, then logistic regression.
                x=np.column_stack((x,x[:,:8]**2,x[:,:2]*x[:,6:8],x[:,0]*x[:,1]))
            yield row,x,f['label'],f['grid'],f['xy'],f['lidar'],f['no_b_lidar'] if feature=='multi' and split=='test' else None


def matrices(mode, split, manifest, feature):
    pairs=[(x,y) for _,x,y,*_ in streams(mode,split,manifest,feature)]
    if not pairs:
        raise ValueError(f'Empty {split} split')
    x,y=(np.concatenate(col) for col in zip(*pairs))
    if len(np.unique(y))!=2:
        raise ValueError(f'{split} does not contain both occupied and unoccupied grids')
    return x,y


def measure(y,p,threshold=.5):
    n=int(len(y))
    pos=int(y.sum())
    pred=p>=threshold
    tp=int((pred&(y==1)).sum())
    fp=int((pred&(y==0)).sum())
    return dict(n=n,positives=pos,negatives=n-pos,prevalence=pos/n if n else None,
                pr_auc=float(average_precision_score(y,p)) if pos and n-pos else None,
                roc_auc=float(roc_auc_score(y,p)) if pos and n-pos else None,
                brier=float(np.mean((p-y)**2)) if n else None,
                recall=tp/pos if pos else None,fpr=fp/(n-pos) if n-pos else None)


def head(group,n):
    if group=='T0':
        return nn.Linear(n,1)
    return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,1))


def save_weights(path,record):
    tmp=path.with_suffix('.tmp')
    torch.save(record,tmp)
    tmp.replace(path)


def fit(mode,group):
    root=ROOT/mode/group
    manifest=read_json(ROOT/mode/'CACHE_MANIFEST.json')
    token=identity([manifest['contract'],manifest['rows'],group])
    if (root/'COMPLETE.json').exists():
        state=read_json(root/'COMPLETE.json')
        if state['identity']!=token or any(sha256(root/k)!=v for k,v in state['sha256'].items()):
            raise ValueError('Completed experiment artifacts differ')
        print('REUSE',group,flush=True)
        return
    device='cpu'
    mapping={'device':'cpu'}
    if group!='T0':
        devices.idle([group])
        mapping=devices.device(group)
        device='cuda:0'
    print('START',mode,group,mapping,flush=True)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    x,y=matrices(mode,'train',manifest,FEATURE[group])
    xv,yv=matrices(mode,'select',manifest,FEATURE[group])
    # Compute feature normalization only on fit scenes.
    moments=np.array([np.sum(t,axis=0,dtype=np.float64) for t in np.array_split(x,32)]).sum(0)
    squares=np.array([np.square(t,dtype=np.float32).sum(axis=0,dtype=np.float64)
                      for t in np.array_split(x,32)]).sum(0)
    mean=(moments/len(x)).astype(np.float32)
    std=np.sqrt(np.maximum(squares/len(x)-(moments/len(x))**2,1e-8)).astype(np.float32)
    std=np.maximum(std,1e-4)
    offset=torch.as_tensor(mean,device=device)
    scale=torch.as_tensor(std,device=device)

    def tensor(a):
        return (torch.as_tensor(np.ascontiguousarray(a),device=device,dtype=torch.float32)-offset)/scale

    model=head(group,x.shape[1]).to(device)
    with torch.no_grad():
        last=model if group=='T0' else model[-1]
        prevalence=float(y.mean())
        last.bias.fill_(math.log(prevalence/(1-prevalence)))
    optim=torch.optim.Adam(model.parameters(),lr=.002,weight_decay=1e-5)
    loss_fn=nn.BCEWithLogitsLoss()
    epochs=2 if mode=='smoke' else 8
    history=[]
    best=-np.inf
    selected=None
    epoch_start=0
    checkpoint=root/'resume.pt'
    if checkpoint.exists():
        old=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if old['identity']!=token:
            raise ValueError('Head resume cache identity differs')
        model.load_state_dict(old['model'])
        optim.load_state_dict(old['optimizer'])
        rng.bit_generator.state=old['rng']
        history=old['history']
        best=old['best']
        selected=old['selected']
        epoch_start=len(history)

    @torch.inference_mode()
    def predict(values):
        model.eval()
        out=[]
        for i in range(0,len(values),BATCH):
            out.append(model(tensor(values[i:i+BATCH])).flatten().sigmoid().cpu().numpy())
        result=np.concatenate(out)
        if not np.isfinite(result).all():
            raise ValueError('Non-finite probabilities')
        return result

    for epoch in range(epoch_start,epochs):
        model.train()
        total=0.
        order=rng.permutation(len(y))
        for i in range(0,len(y),BATCH):
            ix=order[i:i+BATCH]
            truth=torch.as_tensor(y[ix],device=device,dtype=torch.float32)
            loss=loss_fn(model(tensor(x[ix])).flatten(),truth)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite reconstruction head loss')
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total+=float(loss)*len(ix)
        v=measure(yv,predict(xv))
        history.append(dict(epoch=epoch+1,loss=total/len(y),selection=v))
        if v['pr_auc']>best:
            best=v['pr_auc']
            selected=dict(identity=token,epoch=epoch+1,
                          model={k:t.detach().cpu().clone() for k,t in model.state_dict().items()},
                          mean=torch.from_numpy(mean),std=torch.from_numpy(std))
        save_weights(checkpoint,dict(identity=token,model=model.state_dict(),optimizer=optim.state_dict(),
                                     history=history,best=best,selected=selected,rng=rng.bit_generator.state))
        atomic_json(root/'HISTORY.json',history)
        print(group,'EPOCH',epoch+1,history[-1],flush=True)
    if selected['identity']!=token or selected['epoch']!=int(np.argmax([r['selection']['pr_auc'] for r in history]))+1:
        raise ValueError('Chosen head disagrees with scene selection history')
    save_weights(root/'head.pt',selected)
    model.load_state_dict(selected['model'])
    del x,xv
    # One shared row order. Main prediction plus same-head B-LiDAR removal and label permutation controls.
    path=root/'PREDICTIONS.npz'
    output={}
    for r,values,labels,grid,xy,lidar,control in streams(mode,'test',manifest,FEATURE[group]):
        prefix=r['file'].removesuffix('.npz')
        output[prefix+'_p']=predict(values)
        if control is not None:
            output[prefix+'_c']=predict(control)
    if not output:
        raise ValueError('No test predictions')
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**output)
    tmp.replace(path)
    config=dict(seed=SEED,epochs=epochs,batch_size=BATCH,optimizer='Adam',lr=.002,weight_decay=1e-5,
                loss='binary cross entropy',parameters=sum(p.numel() for p in model.parameters()),
                fit_cells=len(y),fit_positives=int(y.sum()),selection_cells=len(yv),
                chosen_epoch=selected['epoch'],mapping=mapping,threshold=.5,
                feature=FEATURE[group],identity=token,steps=epochs*math.ceil(len(y)/BATCH))
    atomic_json(root/'CONFIG.json',config)
    atomic_json(root/'COMPLETE.json',dict(identity=token,
                sha256={k:sha256(root/k) for k in ('CONFIG.json','head.pt','HISTORY.json','PREDICTIONS.npz')}))
    print('FIT COMPLETE',group,flush=True)


if __name__=='__main__':
    fit(sys.argv[1],sys.argv[2])
