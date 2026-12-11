"""All-CAV physical evidence maps, aligned with official stride-two features."""
import math

import torch
from torch.nn import functional as F

from gspr_evidential_geometry_cooperation.models.degradation_encoder import masses
from v2xr_radar_ra_rb.enhancement import point_statistics


def paint(values, modality, n_cav):
    c = modality["voxel_coords"].long()
    fine = values.new_zeros((n_cav, values.shape[1], 200, 704))
    fine[c[:, 0], :, c[:, 2], c[:, 3]] = values
    return fine


@torch.no_grad()
def build(ego, point, anchors, n_cav, cfg):
    lidar = ego["processed_lidar"]
    radar = ego["processed_radar"]
    valid = point["point_valid_mask"] & (
        torch.arange(lidar["voxel_features"].shape[1], device=anchors.device)[None]
        < lidar["voxel_num_points"][:, None])
    br, bn, u = masses(point["point_evidence"].float(), valid)
    fine = paint(torch.stack((br.amax(1), bn.sum(1), u.sum(1), valid.sum(1)), 1), lidar, n_cav)
    reliable = F.max_pool2d(fine[:, :1], 2)
    noise, unc, count = F.avg_pool2d(fine[:, 1:], 2, divisor_override=1).split(1, 1)
    laser = ((count > 0).to(count), reliable, noise / count.clamp_min(1),
             unc / count.clamp_min(1), count.log1p())
    n, mean, spread = point_statistics(radar)
    fine = paint(torch.cat((n[:, None], (n * spread)[:, None], n[:, None] * mean[:, :2]), 1), radar, n_cav)
    count, spread, x, y = F.avg_pool2d(fine, 2, divisor_override=1).split(1, 1)
    cx, cy = anchors[:, :, 0, :2].unbind(-1)
    offset = torch.hypot(x / count.clamp_min(1) - cx, y / count.clamp_min(1) - cy)
    present = count > 0
    radar_map = (present.to(count), count.log1p(), spread / count.clamp_min(1),
                 torch.where(present, offset / (0.4 * math.sqrt(2)), 0))
    raw_support = ((laser[0] > 0) & (reliable > cfg["lidar_support_threshold"])) | present
    mask = F.max_pool2d(raw_support.float(), 3, stride=1, padding=1)[:, 0].bool()
    quality = F.max_pool2d(torch.maximum(reliable, cfg["radar_support"] * radar_map[0]), 3,
                           stride=1, padding=1)[:, 0]
    return torch.cat((*laser, *radar_map), 1), mask, quality
