"""Reduce exactly the archived dual-modal criterion and construct detached utilities."""
import torch
from torch import nn

from gspr_stage2_supervision_validation.supervision_loss import point_loss

from .router import TASKS, alternatives, masked_logits


class AnchorLoss:
    def __init__(self, official, labels, shape):
        self.official = official
        b,h,w = shape
        self.shape = (b,h,w,2)
        self.pos = labels["pos_equal_one"].reshape(self.shape)>0
        self.clean = self.pos | (labels["neg_equal_one"].reshape(self.shape)>0)
        self.truth = labels["targets"].reshape(b,-1,7)
        positive = self.pos.reshape(b,-1)
        self.labels = labels["pos_equal_one"].reshape(b,-1)
        if not ((self.labels==0)|(self.labels==1)).all():
            raise ValueError("Official dual-modal target must be binary")
        scale=positive.sum(1,keepdim=True).float().clamp_min(1)
        self.cw=((self.labels==0)|positive).float()/scale
        self.rw=positive.float()/scale

    def cls(self,x):
        b=self.shape[0]
        p=x.permute(0,2,3,1).reshape(b,-1,1)
        out=self.official.cls_loss_func(p,self.labels[...,None].to(p),self.cw)
        return out.reshape(self.shape)

    def reg(self,x):
        p=x.permute(0,2,3,1).reshape(self.shape[0],-1,7)
        a,b=self.official.add_sin_difference(p,self.truth)
        return self.official.reg_loss_func(a,b,weights=self.rw).reshape((*self.shape,7))

    def reduce(self,pred):
        b=self.shape[0]
        return (self.cls(pred["psm"]).sum()/b*self.official.cls_weight,
                self.reg(pred["rm"]).sum()/b*self.official.reg_coe)

    def maps(self,pred, reference_batch):
        return dict(cls=(self.cls(pred["psm"])*self.clean).sum(-1)*(self.official.cls_weight/reference_batch),
                    reg=self.reg(pred["rm"]).sum((-1,-2))*(self.official.reg_coe/reference_batch))


def masks(prepared, pack, cutoff):
    pos=prepared.pos.any(-1)
    occupied=(pack["e_l"][:,0]>0)|(pack["e_r"][:,0]>0)
    hard=pack["joint"]["psm"].detach().sigmoid().amax(1)>=cutoff
    clean=prepared.clean.any(-1)
    return dict(cls=(pos|occupied|hard)&clean,reg=pos),dict(
        positive=int(pos.sum()),occupied_negative=int((~pos&occupied&clean).sum()),
        hard_negative=int((~pos&~occupied&hard&clean).sum()),
        easy_empty=int((~pos&~occupied&~hard).sum()),ambiguous_anchors=int((~prepared.clean).sum()))


class LossScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("ema",torch.zeros(2,dtype=torch.float64))
        self.register_buffer("seen",torch.zeros(2,dtype=torch.bool))

    @torch.no_grad()
    def use(self,index,base,mask,cfg,update):
        if update and self.training and mask.any():
            value=base[mask].double().mean()
            old=self.ema[index]
            self.ema[index].copy_(torch.where(self.seen[index],
                cfg["ema_momentum"]*old+(1-cfg["ema_momentum"])*value,value))
            self.seen[index]=True
        return self.ema[index].clamp_min(cfg["ema_floor"]).to(base)


def utilities(gain, valid, cfg):
    baseline=torch.zeros_like(gain[:,:1])
    return masked_logits(torch.cat((baseline,gain[:,1:].clamp(-1,1)-cfg["utility_cost"]),1),valid)


def candidate_predictions(pack):
    cols=[alternatives(pack["joint"][p].detach(),pack["left"][p],pack["right"][p]) for p in ("psm","rm")]
    for psm,rm in zip(*cols,strict=True):
        yield dict(psm=psm,rm=rm)


@torch.no_grad()
def measure(prepared, pack, scale, cfg, update=False):
    active, composition=masks(prepared,pack,cfg["hard_negative"])
    maps=[prepared.maps(x,cfg["batch_size"]) for x in candidate_predictions(pack)]
    losses={k:torch.stack([v[k] for v in maps],1) for k in TASKS}
    if not all(torch.isfinite(x).all() for x in losses.values()):
        raise ValueError("Nonfinite conditional candidate loss")
    raw={k:v[:,:1]-v for k,v in losses.items()}
    gain={k:raw[k]/scale.use(i,losses[k][:,0],active[k],cfg,update) for i,k in enumerate(TASKS)}
    uti={k:utilities(gain[k],pack["valid"],cfg) for k in TASKS}
    shared=torch.where(active["reg"][:,None],(gain["cls"]+gain["reg"])*0.5,gain["cls"])
    uti["shared"]=utilities(shared,pack["valid"],cfg)
    inter={k:v[:,1]+v[:,2]-v[:,0]-v[:,3] for k,v in losses.items()}
    return dict(active=active,composition=composition,losses=losses,utility=uti,raw_gain=raw,interaction=inter)


def route_loss(pack, measurement, cfg, shared):
    result=[]
    logits=pack["logits"]
    if shared:
        logits=dict.fromkeys(TASKS,(logits["cls"]+logits["reg"])*0.5)
    for k in TASKS:
        valid=measurement["active"][k]
        q=(measurement["utility"]["shared" if shared else k]/cfg["temperature"]).softmax(1)
        logp=masked_logits(logits[k],pack["valid"]).log_softmax(1)
        kl=(q*(q.clamp_min(1e-30).log()-logp)).sum(1)
        result.append((kl*valid).sum()/valid.sum().clamp_min(1))
    return 0.5*sum(result)


def components(model, official, outputs, labels, point_labels, cfg, epoch):
    main=official(outputs["prediction"],labels)
    terms=dict(official=main,classification=official.loss_dict["conf_loss"],
               regression=official.loss_dict["reg_loss"])
    total=main
    if model.gspr is not None:
        point=outputs["point"]
        valid=point["point_valid_mask"]
        settings=model.point_settings
        reg=(settings["keep_weight"]*(point["point_reliability"][valid].mean()-settings["target_keep_rate"]).square()
             +settings["evidence_weight"]*point["point_evidence"][valid].square().mean()) if valid.any() else main*0
        supervised,_=point_loss(point,point_labels)
        terms.update(gspr_regularizer=reg,point_supervision=supervised)
        total=total+reg+cfg["point_weight"]*supervised
    details=None
    if model.router is not None:
        pack=outputs["pack"]
        x=pack["joint"]["psm"]
        prepared=AnchorLoss(official,labels,(len(x),*x.shape[-2:]))
        values=[sum(prepared.reduce(x)) for i,x in enumerate(candidate_predictions(pack)) if i]
        explore=sum(values)/3
        details=measure(prepared,pack,model.loss_scale,cfg,update=True)
        terms["explore"]=explore
        total=total+cfg["explore_weight"]*explore
        if epoch>=4:
            weight=0.05 if epoch==4 else 0.10
            route=route_loss(pack,details,cfg,model.variant=="D2")
            terms["route"]=route
            total=total+weight*route
    terms["total"]=total
    if not all(torch.isfinite(x) for x in terms.values()):
        raise ValueError("Nonfinite official or auxiliary training term")
    return terms,details
