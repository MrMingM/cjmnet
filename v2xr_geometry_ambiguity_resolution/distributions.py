"""Operations on four bounded continuous marginals and one circular marginal."""
import math

import torch
from torch.nn import functional as F

SIZES = (17, 17, 17, 17, 12)
NAMES = ("offset_x", "offset_y", "log_length", "log_width", "axis")


def axes(widths, device):
    return tuple(torch.linspace(-w, w, 17, device=device) for w in widths) + (
        torch.arange(12, device=device) * (math.pi / 12),)


def probabilities(logits):
    return tuple(x.float().softmax(-1) for x in logits.split(SIZES, dim=-1))


def circular_support(grid):
    return torch.stack(((2 * grid).cos(), (2 * grid).sin()), -1)


def estimate(p, grid, circular=False):
    return p @ circular_support(grid) if circular else p @ grid


def axis_angle(vector):
    return 0.5 * torch.atan2(vector[..., 1], vector[..., 0]).remainder(2 * math.pi)


def entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1) / math.log(p.shape[-1])


def collapse(ps, grids):
    results = []
    for i, (p, grid) in enumerate(zip(ps, grids, strict=True)):
        if i < 4:
            mu = estimate(p, grid)
            score = -0.5 * ((grid - mu[..., None]) / (grid[1] - grid[0])).square()
        else:
            vector = estimate(p, grid, True)
            norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
            score = 4 * (vector / norm.clamp_min(1e-4)) @ circular_support(grid).T
            score = torch.where(norm >= 1e-4, score, 0)
        results.append(score.softmax(-1))
    return tuple(results)


def interpolation(target, grid, circular=False):
    spacing = grid[1] - grid[0]
    valid = torch.isfinite(target)
    if circular:
        u = target.remainder(math.pi) / spacing
    else:
        valid = valid & (target >= grid[0]) & (target <= grid[-1])
        u = (target - grid[0]) / spacing
    u = torch.where(valid, u, 0)
    base = u.floor()
    a = base.long()
    b = a + 1
    if circular:
        a, b = a % len(grid), b % len(grid)
    else:
        a, b = a.clamp(0, len(grid) - 1), b.clamp(0, len(grid) - 1)
    return a, b, u - base, valid


def attribute_loss(p, t, grid, circular=False):
    a, b, frac, valid = interpolation(t, grid, circular)
    log = p.clamp_min(1e-30).log()
    ce = -(1 - frac) * log.gather(-1, a[:, None])[:, 0] - frac * log.gather(-1, b[:, None])[:, 0]
    t = torch.where(valid, t, 0)
    pred = estimate(p, grid, circular)
    if circular:
        real = torch.stack(((2 * t).cos(), (2 * t).sin()), -1)
        reg = F.smooth_l1_loss(pred, real, reduction="none").mean(-1)
    else:
        scale = grid[-1] if len(grid) == 17 else 1.
        reg = F.smooth_l1_loss(pred / scale, t / scale, reduction="none")
    return ce + reg, valid
