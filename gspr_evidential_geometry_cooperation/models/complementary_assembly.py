"""Assemble peer evidence on the actual registered BEV grid."""
import torch
from torch import nn
from torch.nn import functional as F


def source_grids(coords, features, shape, count):
    out = features.new_zeros((count, features.shape[1], *shape))
    if not len(coords):
        return out
    car, z, y, x = coords.long().unbind(-1)
    if (z != 0).any() or (car < 0).any() or (car >= count).any():
        raise ValueError('Wrong registered CAV or vertical pillar index')
    out[car, :, y, x] = features
    return out


def aligned_grid(grid, target):
    h, w = target.shape[-2:]
    sh, sw = grid.shape[-2]//h, grid.shape[-1]//w
    if not (sh == sw and (h*sh, w*sw) == grid.shape[-2:]):
        raise ValueError('Evidence grid is not an integer-aligned native pyramid level')
    return F.max_pool2d(grid, kernel_size=sh, stride=sh) if sh > 1 else grid


def complementary(x, evidence):
    if len(x) != len(evidence) or len(x) == 0:
        raise ValueError('Evidence and native CAV order disagree')
    ego, peers = evidence[:1], evidence[1:]
    occupied = peers[:, :1] > 0
    reliability = peers[:, 1:2].clamp(0, 1)
    new = (1-ego[:, :1]) + ego[:, :1]*(.55*(reliability-ego[:, 1:2]).clamp_min(0) +
                                      .45*(peers[:, 3:4]-ego[:, 3:4]).clamp_min(0))
    useful = occupied * reliability * (1-peers[:, 2:3]) * new
    weight = useful / useful.sum(0, keepdim=True).clamp_min(1.)
    # The sum has the scale of one source. Empty voxels contribute exactly zero.
    increment = ((x[1:]-x[:1]) * weight).sum(0)
    return increment, weight


def write_ego(x, starts, replacement):
    if len(starts) != len(replacement):
        raise ValueError('A fused ego tensor is not a full-vehicle tensor')
    return x.index_copy(0, starts, torch.stack(replacement))


class Assembly(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.dirac_(self.project.weight)
        self.gate = nn.Parameter(torch.tensor(-1.1))

    def forward(self, delta):
        return self.gate.sigmoid() * self.project(delta[None])[0]


def pooled_injection_ratio(ratio, shape):
    height, width = ratio.shape[-2:]
    h, w = shape
    if h > height or w > width or height % h or width % w:
        raise ValueError('Injection map is not aligned to the native fusion grid')
    scale = (height // h, width // w)
    return F.avg_pool2d(ratio[:, None], scale, stride=scale)[:, 0]
