"""Exact AttFuse no-recenter path and a LiDAR-only L4DR adapter."""
import ast
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
from torch import nn

from attfuse_gspr.reliability import GeometryFirstPillarReliability
from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_conditional_task_utility.losses import components
from v2xr_ctu_failure_diagnostics.geometry import transformed_method
from v2xr_formal20_evidential_pipeline.models import check_recenter_call
from v2xr_formal20_geometry_cooperation.models import (build as attfuse_build, init_stream, shared_state,
                                                      state_sha)
from v2xr_geometry_ambiguity_resolution.sensor_coordinates import sensor_method
from v2xr_lidar_radar_baseline.empty_input import preserve_empty_vehicle_slots

from .contract import JOBS, PROTOCOL, REPO, digest, read, require

YAML = "opencood/hypes_yaml/V2X-R/L_4DR_Fusion/V2XR_L4DR.yaml"
ATTFUSE_YAML = "opencood/hypes_yaml/V2X-R/L_4DR_Fusion/V2XR_AttFuse.yaml"
L4DR_FILES = (YAML, "opencood/models/point_pillar_L4DR.py", "opencood/models/l4dr_modules/att_bev_backbone.py",
              "opencood/models/common_modules/pillar_vfe.py", "opencood/models/common_modules/point_pillar_scatter.py",
              "opencood/models/common_modules/self_attn.py")
SETTINGS = read(REPO / "v2xr_gspr_clean/settings.json")


def yaml_value(value):
    if isinstance(value, dict):
        return {k: yaml_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [yaml_value(v) for v in value]
    return value.tolist() if hasattr(value, "tolist") else value


def config(info, scope):
    from opencood.hypes_yaml import yaml_utils

    h = official_hypes(info)
    root = Path(info["paths"]["runtime"])
    if scope != "l4dr":
        original = yaml_value(yaml_utils.load_yaml(str(root / ATTFUSE_YAML)))
        resolved = yaml_value(h)
        return h, dict(host=h["model"]["core_method"], yaml=info["official_yaml"], resolved=resolved,
                       official_to_resolved={k: {"official": original.get(k), "resolved": v}
                                             for k, v in resolved.items() if original.get(k) != v})
    pins = read(REPO / "v2xr_official_repro/UPSTREAM.json")
    checked = {}
    for name in L4DR_FILES:
        path = root / name
        require(path.resolve() == path and digest(path) == pins["files"][name], f"Unpinned L4DR source: {path}")
        checked[name] = pins["files"][name]
    variant = yaml_utils.load_yaml(str(root / YAML))
    require(variant["model"]["core_method"] == "point_pillar_L4DR", "Unexpected L4DR entry")
    for key in ("eps", "weight_decay"):
        variant["optimizer"]["args"][key] = float(variant["optimizer"]["args"][key])
    for key in ("optimizer", "loss", "lr_scheduler"):
        require(variant[key] == h[key], f"L4DR {key} differs from the shared training recipe")
    original = {k: yaml_value(v) for k, v in variant.items()}
    variant["train_params"] = variant["train_params"] | {"epoches": 20, "batch_size": 8}
    for key in ("root_dir", "validate_dir", "train_sim", "eval_sim"):
        variant[key] = h[key]
    require(variant["data_augment"] == h["data_augment"], "L4DR augmentation differs")
    resolved = yaml_value(variant)
    return variant, dict(host="point_pillar_L4DR", upstream=pins["commit"], yaml=checked,
                         resolved=resolved, official_to_resolved={k: {"official": original[k], "resolved": v}
                         for k, v in resolved.items() if k in original and v != original[k]},
                         attfuse_to_l4dr={k: {"attfuse": yaml_value(h[k]), "l4dr": v}
                         for k, v in resolved.items() if k in h and v != yaml_value(h[k])})


class L4DR(nn.Module):
    def __init__(self, args, seed, enabled):
        super().__init__()
        from opencood.models.point_pillar_L4DR import PointPillarL4DR

        self.native = PointPillarL4DR(args)
        preserve_empty_vehicle_slots(self.native)
        self.gspr, self.router = None, None
        self.point_settings = SETTINGS["loss"]
        if enabled:
            with init_stream("init_gspr", seed):
                self.gspr = GeometryFirstPillarReliability(SETTINGS["model"], args["voxel_size"], args["lidar_range"])
            self.correct_sensor = sensor_method(self.gspr)

    def forward(self, ego, xyz, bypass=False, trace=None):
        voxels, counts, coords = (ego["processed_lidar"][k] for k in (
            "voxel_features", "voxel_num_points", "voxel_coords"))
        point = None
        with ExitStack() as stack:
            if self.gspr is not None and not bypass:
                require(xyz.shape == voxels[..., :3].shape, "LiDAR and sensor slots differ")
                if len(voxels):
                    point = self.correct_sensor(voxels, counts, coords, xyz)
                    pfn = self.native.lidar_pillar_vfe.pfn_layers[0]

                    def weight(_, args):
                        result = args[0] * point["point_reliability"].unsqueeze(-1)
                        if trace is not None:
                            trace(args[0], result, point["point_reliability"])
                        return (result,)

                    stack.callback(pfn.register_forward_pre_hook(weight).remove)
                else:
                    point = dict(point_valid_mask=voxels.new_zeros(voxels.shape[:2], dtype=torch.bool),
                                 point_evidence=voxels.new_zeros((*voxels.shape[:2], 2)),
                                 point_reliability=voxels.new_zeros(voxels.shape[:2]))
            prediction = self.native(ego)
        return dict(prediction=prediction, point=point)


def bypass_recenter(function):
    check_recenter_call(function)
    call = next(n for n in ast.walk(function) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "recenter")
    # The archived intervention returns exactly this decorated, weighted tensor.
    class Edit(ast.NodeTransformer):
        def visit_Call(self, node):
            return node.args[0] if node is call else self.generic_visit(node)
    Edit().visit(function)


def build(hypes, info, task):
    from opencood.loss.point_pillar_loss import PointPillarLoss

    spec = JOBS[task]
    seed = PROTOCOL["seeds"][spec["seed"]]
    if spec["gspr"]:
        loss = SETTINGS["loss"]
        require((info["config"]["point_weight"], loss["keep_weight"], loss["evidence_weight"])
                == (.1, .02, .0001), "Historical GSPR loss coefficients differ")
    if spec["scope"] == "l4dr":
        torch.manual_seed(seed)
        return L4DR(hypes["model"]["args"], seed, spec["gspr"]), PointPillarLoss(hypes["loss"]["args"])
    model, criterion = attfuse_build(hypes, info, "G0", seed)
    model.forward = partial(transformed_method(model.forward, bypass_recenter), sensor_corrected=spec["sensor"])
    if spec["scope"] == "a1":
        from .a1 import new_module
        with init_stream("init_ggca_a1", seed):
            model.phase2_a1 = new_module()
    return model, criterion


def forward(model, ego, xyz, anchor, epoch, force_zero=False):
    if isinstance(model, L4DR):
        return model(ego, xyz, bypass=force_zero)
    if hasattr(model, "phase2_a1") and not force_zero:
        from .a1 import attach
        with attach(model, xyz):
            return model(ego, xyz, anchor, epoch)
    return model(ego, xyz, anchor, epoch)


def loss_terms(model, criterion, output, ego, labels, info, epoch, force_zero=False):
    shared = model if isinstance(model, L4DR) else model.shared
    if force_zero and isinstance(model, L4DR):
        native = criterion(output["prediction"], ego["label_dict"])
        return dict(official=native, classification=criterion.loss_dict["conf_loss"],
                    regression=criterion.loss_dict["reg_loss"], total=native)
    return components(shared, criterion, output, ego["label_dict"], labels, info["config"], epoch)[0]


def roles(model):
    units = shared_state(model)
    if isinstance(model, L4DR) and model.gspr is not None:
        units["gspr"] = model.gspr
    if hasattr(model, "phase2_a1"):
        units["a1"] = model.phase2_a1
    return {name: state_sha(module) for name, module in units.items()}
