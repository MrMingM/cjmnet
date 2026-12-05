"""Additional deterministic edge cases from real Train data; no changes to optimizer or sampler."""
import numpy as np
import torch

from .adapter import Adapter
from .losses import auxiliary
from .operators import masses


@torch.no_grad()
def real_edges(model, native, physical, sides, teacher, cfg):
    model.eval()
    try:
        index = next((i for i, side in enumerate(sides) if not side["fallback"][0]), None)
        if index is None:
            raise ValueError("Smoke batch has no physical ego sample for the single-source check")
        side = sides[index]
        start = int(native["record_len"][:index].sum())
        lidar = native["processed_lidar"]
        rows = lidar["voxel_coords"][:, 0] == start
        one = {k: v[rows].clone() for k, v in lidar.items()}
        one["voxel_coords"][:, 0] = 0
        isolated = dict(processed_lidar=one, record_len=native["record_len"].new_tensor([1]))
        with Adapter(model, cfg, physical[rows]) as adapter:
            pred = model(isolated)
            (scene,) = adapter.scenes
            if "feedback" in scene and scene["feedback"].any():
                raise ValueError("Isolated real ego received cross-vehicle feedback")
            valid = pred["point_valid_mask"]
            br, bn, u = masses(pred["point_evidence"], valid)
            torch.testing.assert_close((br + bn + u)[valid], torch.ones_like(br[valid]))
            if not torch.isfinite(pred["psm"]).all():
                raise ValueError("Real single-source forward returned nonfinite predictions")
        result = dict(
            actual_frame=side["frame"],
            ego_id=side["rosters"][0],
            original_sources=len(side["rosters"]),
            single_ego_forward=True,
            naturally_single=len(side["rosters"]) == 1,
            source="real Train ego isolated from the actual successful item",
        )
        if teacher:
            clear_side = next((s for s in sides if len(s["clean_ego"]["voxel_coords"]) > 1), None)
            if clear_side is None:
                raise ValueError("No physical clean ego for empty-missing-mask acceptance")
            clear = clear_side["clean_ego"]
            coords = torch.as_tensor(np.pad(clear["voxel_coords"], ((0, 0), (1, 0))), device=physical.device)
            features = {k: torch.as_tensor(v, device=physical.device) for k, v in clear.items()}
            features["voxel_coords"] = coords
            with Adapter(model, cfg) as adapter:
                model(dict(processed_lidar=features, record_len=isolated["record_len"]))
                ref = clear_side["clear"][0]
                self_pair = dict(clear_side, student=[ref], clear=[ref], conditions=["clean"])
                losses, totals = auxiliary(adapter.scenes, [self_pair], teacher, cfg)
                if (
                    totals["clean_missing_cells"]
                    or totals["supervised_targets"]
                    or float(losses["reconstruction"]) != 0
                ):
                    raise ValueError("Identical observed clean structures received missing-cell supervision")
            result["clean_self_pair_zero_missing"] = True
        return result
    finally:
        model.train()
