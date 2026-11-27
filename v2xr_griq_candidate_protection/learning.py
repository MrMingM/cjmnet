"""Small capacity-matched selectors trained only on training-scene low-score anchors."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v2xr_griq_experiments.features import BASE, FEATURES
from v2xr_griq_candidate_protection.data import SEED, load_frame, read, save, sha


def features(d,arm):
    if arm=='P5':
        return d['x'][:,:len(BASE)]
    return np.concatenate([d['x'],d['quality']],1)


def architecture(n,width):
    return nn.Sequential(nn.Linear(2*n,width),nn.ReLU(),nn.Linear(width,3))


def width_for(n,arm):
    if arm=='P4':
        return 16
    target=16*(2*(len(FEATURES)+3)+4)+3
    return min(range(8,100),key=lambda w:abs(w*(2*n+4)+3-target))


def normalize(x,mean,sd):
    valid=np.isfinite(x)
    return np.concatenate([np.where(valid,(x-mean)/sd,0),~valid],1).astype(np.float32)


def save_pt(path,record):
    tmp=path.with_suffix('.tmp')
    torch.save(record,tmp)
    tmp.replace(path)


def load_model(ck,device):
    model=architecture(len(ck['mean']),ck['width']).to(device)
    model.load_state_dict(ck['weights'])
    return model.eval()


@torch.inference_mode()
def merits(d,arm,ck,model,device):
    if arm=='P3':
        return d['e1_logit']
    x=normalize(features(d,arm),np.asarray(ck['mean'],np.float32),np.asarray(ck['sd'],np.float32))
    z=model(torch.from_numpy(x).to(device)).sigmoid().mean(1)
    return z.cpu().numpy()


def train(root,manifest,arm,device,score_on_select,smoke):
    from v2xr_griq_candidate_protection.post import eligible

    path=root/'best.pt'
    sig=sha(root.parent/'SHARED.json')
    if path.exists() and (root/'TRAIN_COMPLETE.json').exists():
        marker=read(root/'TRAIN_COMPLETE.json')
        if marker!=dict(data=sig,checkpoint=sha(path),history=sha(root/'history.json')):
            raise ValueError('Trained scoring checkpoint differs')
        return torch.load(path,map_location='cpu',weights_only=False)
    xx,yy=[],[]
    for r in manifest['frames']['fit']:
        d=load_frame(r,manifest['policy'],labels=True)
        low=~eligible(d)
        xx.append(features(d,arm)[low])
        yy.append(d['labels'][low])
    x,y=np.concatenate(xx),np.concatenate(yy)
    if not len(x) or not y.any():
        raise ValueError('No recoverable training candidates')
    valid=np.isfinite(x)
    count=valid.sum(0).clip(1)
    mean=(np.where(valid,x,0).sum(0)/count).astype(np.float32)
    sd=np.sqrt(np.where(valid,(x-mean)**2,0).sum(0)/count).clip(.01).astype(np.float32)
    width=width_for(len(mean),arm)
    torch.manual_seed(SEED)
    net=architecture(len(mean),width).to(device)
    original=[p.detach().clone() for p in net.parameters()]
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    normalized=torch.from_numpy(normalize(x,mean,sd))
    target=torch.from_numpy(y)
    history=[]
    best=None
    rounds=(1,2) if smoke else (4,8,12)
    for ep in range(1,max(rounds)+1):
        rng=np.random.default_rng(SEED+ep)
        net.train()
        agg=0.
        for ids in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/1024)):
            v=F.binary_cross_entropy_with_logits(net(normalized[ids].to(device)),target[ids].to(device))
            if not torch.isfinite(v):
                raise ValueError('Nonfinite selector loss')
            optimizer.zero_grad()
            v.backward()
            optimizer.step()
            agg+=float(v.item())*len(ids)
        rec=dict(epoch=ep,train_loss=agg/len(x))
        if ep in rounds:
            ck=dict(arm=arm,inputs=len(mean),width=width,parameters=sum(p.numel() for p in net.parameters()),
                    mean=mean.tolist(),sd=sd.tolist(),weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                    epoch=ep,positive=y.sum(0).astype(int).tolist(),candidates=len(x),shared_data=sig)
            net.eval()
            rec['selection']=score_on_select(ck,net)
            a=rec['selection']
            # Significance of all three levels enters one locked operating-point objective.
            order=(a['ap30_50_safe'],a['macro'],-a['extra_fp'],-ep)
            if best is None or order>best[0]:
                best=(order,ck)
        history.append(rec)
        print('TRAIN',arm,rec,flush=True)
    if not any(not torch.equal(p,v) for p,v in zip(net.parameters(),original)):
        raise ValueError('Selector did not update')
    save_pt(path,best[1])
    save(root/'history.json',history)
    save(root/'TRAIN_COMPLETE.json',dict(data=sig,checkpoint=sha(path),history=sha(root/'history.json')))
    return best[1]
