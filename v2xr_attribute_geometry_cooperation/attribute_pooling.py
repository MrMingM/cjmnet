"""Detached weight predictors with live probability pooling on multi-source cells."""
import torch
from torch import nn
from torch.nn import functional as F

from v2xr_geometry_ambiguity_resolution.cooperative_pooling import pool
from v2xr_geometry_ambiguity_resolution.distributions import entropy, estimate


@torch.no_grad()
def physical_features(maps, quality, foreground):
    maps = maps.detach()
    def maximum(v):
        return F.max_pool2d(v, 3, stride=1, padding=1)

    def total(v):
        return F.avg_pool2d(v, 3, stride=1, padding=1, divisor_override=1)

    lidar = maps[:, 4:5].expm1()
    radar = maps[:, 6:7].expm1()
    lidar_n, radar_n = total(lidar), total(radar)
    near = (maximum(maps[:, :2]),
            total(maps[:, 2:4] * lidar) / lidar_n.clamp_min(1), lidar_n.log1p(),
            maximum(maps[:, 5:6]), radar_n.log1p(),
            total(maps[:, 7:8] * radar) / radar_n.clamp_min(1))
    return torch.cat((maps, quality.detach()[:, None], foreground.detach()[:, None], *near), dim=1)


@torch.no_grad()
def relation(p, grid, gamma, circular):
    p = p.detach()
    if circular:
        dispersion = 1 - torch.linalg.vector_norm(estimate(p, grid, True), dim=-1).clamp(0, 1)
    else:
        centered = grid - (p @ grid)[..., None]
        dispersion = (p * centered.square()).sum(-1).sqrt() / grid[-1]
    root = p.sqrt().transpose(0, 1)
    overlap = torch.bmm(root, root.transpose(1, 2))
    offdiag = ~torch.eye(len(p), dtype=torch.bool, device=p.device)
    peer = gamma.T[:, None, :] * offdiag
    total = peer.sum(-1)
    consensus = ((overlap * peer).sum(-1) / torch.where(total > 0, total, 1)).T
    count = ((gamma.gt(0).sum(0) - 2) / 5).clamp(0, 1).expand_as(gamma)
    return torch.stack((entropy(p), dispersion, p.amax(-1), consensus, count), dim=-1)


class AttributeWeights(nn.Module):
    def __init__(self):
        super().__init__()
        self.physical = nn.Sequential(nn.Linear(19, 16), nn.SiLU())
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(21, 16), nn.SiLU(), nn.Linear(16, 1))
                                   for _ in range(5))
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, distributions, grids, gamma, evidence):
        gamma = gamma.detach()
        baseline, sources, alpha = pool(distributions, gamma)
        cells = (sources.flatten() >= 2).nonzero(as_tuple=True)[0]
        if not cells.numel():
            return baseline, sources, alpha, None
        selected = gamma.flatten(1).index_select(1, cells)
        active = selected > 0
        physical = evidence.detach().flatten(2).transpose(1, 2).index_select(1, cells)
        shared = self.physical(physical[active])
        outputs, corrections, weights = [], [], []
        for d, (p, old, grid, head) in enumerate(zip(distributions, baseline, grids, self.heads, strict=True)):
            original = p.flatten(1, -2).index_select(1, cells)
            stats = relation(original, grid, selected, d == 4)
            adjusted = head(torch.cat((shared, stats[active].to(shared)), dim=-1)).squeeze(-1).tanh()
            delta = torch.zeros_like(selected).masked_scatter(active, adjusted.to(selected))
            gamma_attr = selected * delta.exp()
            alpha_attr = gamma_attr / gamma_attr.sum(0)
            posterior = (alpha_attr[..., None] * (original + 1e-8).log()).sum(0).softmax(-1)
            outputs.append(old.flatten(0, -2).index_copy(0, cells, posterior).reshape_as(old))
            corrections.append(delta)
            weights.append(alpha_attr)
        return tuple(outputs), sources, alpha, dict(cells=cells, delta=torch.stack(corrections),
                                                     alpha=torch.stack(weights), active=active)
