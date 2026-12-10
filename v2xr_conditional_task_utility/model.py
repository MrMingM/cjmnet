"""Keep the official dual-modal detector intact and attach ego-only output corrections."""
from contextlib import ExitStack
import torch
from torch import nn

from attfuse_gspr.reliability import GeometryFirstPillarReliability
from gspr_observation_guided_center_reconstruction.operators import recenter
from v2xr_lidar_radar_baseline.empty_input import preserve_empty_vehicle_slots

from .evidence import ego_indices,lidar_map,radar_map
from .losses import LossScale
from .modality_bypass import Bypass
from .router import Router, route, valid_combinations


class Detector(nn.Module):
    def __init__(self,native,variant,args,cfg,gspr):
        super().__init__()
        self.native,self.variant,self.cfg = native,variant,cfg
        self.point_settings=gspr["loss"]
        self.gspr=self.router=None
        if tuple((native.scatter.ny,native.scatter.nx))!=(200,704) or native.scatter.num_bev_features!=64:
            raise ValueError("Unexpected official dual-modal scatter layout")
        preserve_empty_vehicle_slots(native)
        if variant != "D0":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg["seed"]+11)
                self.gspr=GeometryFirstPillarReliability(gspr["model"],args["voxel_size"],args["lidar_range"])
        if variant in ("D2","D3"):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg["seed"]+23)
                self.lidar=Bypass()
                self.radar=Bypass()
                self.router=Router()
            self.loss_scale=LossScale()

    def set_stage(self,epoch):
        if self.router is not None:
            self.router.requires_grad_(epoch>=4)
            if epoch<4:
                for p in self.router.parameters():
                    p.grad=None

    def forward(self,ego,epoch=20,diagnostics=False):
        stash={}
        data=ego["processed_lidar"]
        record=ego["record_len"]
        vox=data["voxel_features"]
        physical=torch.arange(vox.shape[1],device=vox.device)[None]<data["voxel_num_points"][:,None]
        point=None
        if self.gspr is not None:
            if len(vox):
                point=self.gspr(vox,data["voxel_num_points"],data["voxel_coords"])
            else:
                point=dict(point_valid_mask=physical,point_reliability=vox.new_zeros(vox.shape[:2]),
                           point_evidence=vox.new_zeros((*vox.shape[:2],2)))

        def resize(_,args):
            r=point["point_reliability"]
            return (recenter(args[0]*r.unsqueeze(-1),vox,point["point_valid_mask"],r,
                             self.native.lidar_pillar_vfe.use_absolute_xyz),)

        needs_pack=self.router is not None and (self.training or diagnostics or epoch>=4)
        captures=[]
        starts=ego_indices(record)
        def keep(_,args,value):
            x=value["spatial_features"]
            if x.shape!=(int(record.sum()),64,200,704):
                raise ValueError("Unexpected native per-CAV scatter tensor")
            captures.append(x.detach().index_select(0,starts))
        def backbone(_,args):
            x=args[0]["spatial_features"]
            if x.shape!=(int(record.sum()),128,200,704):
                raise ValueError("Original concatenation or vehicle record changed")
        def cls(_,args):
            stash["joint"]=args[0].detach()

        with ExitStack() as stack:
            if point is not None and len(vox):
                stack.callback(self.native.lidar_pillar_vfe.pfn_layers[0].register_forward_pre_hook(resize).remove)
            if needs_pack:
                stack.callback(self.native.scatter.register_forward_hook(keep).remove)
                stack.callback(self.native.backbone.register_forward_pre_hook(backbone).remove)
                stack.callback(self.native.cls_head.register_forward_pre_hook(cls).remove)
            base=self.native(ego)
        shape=tuple(self.cfg["grid"])
        if base["psm"].shape!=(len(record),2,*shape) or base["rm"].shape!=(len(record),14,*shape):
            raise ValueError("Native dual-modal prediction grid changed")
        out=dict(prediction=base,point=point)
        if not needs_pack:
            return out
        if len(captures)!=2 or stash["joint"].shape!=(len(record),384,*shape):
            raise ValueError("Native dual-modal feature layout changed")
        e_l=lidar_map(data,point,record,(200,704),physical)
        e_r=radar_map(ego["processed_radar"],record,(200,704),self.cfg["lidar_origin"],self.cfg["grid_step"])
        l,r=(x[:,0].flatten(1).any(1) for x in (e_l,e_r))
        z_l,left=self.lidar(captures[0],l)
        z_r,right=self.radar(captures[1],r)
        logits=self.router(stash["joint"],z_l,z_r,e_l,e_r)
        pack=dict(joint=base,left=left,right=right,e_l=e_l,e_r=e_r,logits=logits,
                  valid=valid_combinations(l,r))
        heads,selected,probs=route(pack,self.variant=="D2","off" if epoch<4 else "full")
        if epoch>=4:
            out["prediction"]=heads
        return out|dict(pack=pack,selected=selected,probability=probs)
