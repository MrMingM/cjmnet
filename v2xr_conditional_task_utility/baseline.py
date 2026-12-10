"""Bind the published LRF configuration and instantiate the official model and loss."""
import torch

from .common import REPO,read,require
from .model import Detector

YAML="opencood/hypes_yaml/V2X-R/L_4DR_Fusion/V2XR_AttFuse.yaml"


def official_hypes(info):
    from opencood.hypes_yaml import yaml_utils
    p=info["paths"]
    from pathlib import Path
    y=Path(p["runtime"])/YAML
    require(y,info["official_yaml"])
    h=yaml_utils.load_yaml(str(y))
    for key in ("eps","weight_decay"):
        h["optimizer"]["args"][key]=float(h["optimizer"]["args"][key])
    if (h["model"]["core_method"]!="point_pillar_intermediate_lrf"
        or h["loss"]!={"core_method":"point_pillar_loss","args":{"cls_weight":1.0,"reg":2.0}}
        or h["optimizer"]!={"core_method":"Adam","lr":0.002,"args":{"eps":1e-10,"weight_decay":1e-4}}
        or h["lr_scheduler"]!={"core_method":"multistep","gamma":0.1,"step_size":[10,15]}
        or h["train_params"]["epoches"]!=30):
        raise ValueError("Pinned dual-modal detection/optimizer config differs")
    args=h["model"]["args"]
    if (list(args["point_pillar_scatter"]["grid_size"])!=[704,200,1] or list(args["voxel_size"])!=[.4,.4,4]
        or list(args["lidar_range"][:2])!=info["config"]["lidar_origin"]
        or args["base_bev_backbone"]["layer_strides"]!=[2,2,2] or args["anchor_num"]!=2):
        raise ValueError("Dual-modal grid or anchor config differs")
    h["train_params"]["epoches"]=20
    h.update(root_dir=str(Path(p["train"])/"train"),validate_dir=p["validation"],train_sim=True,eval_sim=False)
    return h


def make(hypes,job,cfg):
    from opencood.models.point_pillar_intermediate_lrf import PointPillarIntermediateLRF
    from opencood.loss.point_pillar_loss import PointPillarLoss

    before=torch.random.get_rng_state().clone()
    native=PointPillarIntermediateLRF(hypes["model"]["args"])
    replay_rng=torch.random.get_rng_state().clone()
    model=Detector(native,job,hypes["model"]["args"],cfg,read(REPO/"v2xr_gspr_clean/settings.json"))
    if not torch.equal(torch.random.get_rng_state(),replay_rng):
        raise ValueError("Extra registration changed the common worker RNG")
    return model, PointPillarLoss(hypes["loss"]["args"]), before, replay_rng
