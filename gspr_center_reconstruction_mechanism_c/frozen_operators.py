"""Single-variable alternatives around the authenticated historical voting operations."""
import math

import torch
from torch.nn import functional as F

from gspr_observation_guided_center_reconstruction.operators import bounded

from .vote_scatter import scatter


def anchor_cache(module, src, grid, cfg):
    encoded = module.encoder(torch.cat((src, grid[:, :3]), 1))
    logits = module.foreground(encoded)
    unit = module.offset(encoded).tanh()
    offsets = cfg["offset_m"] * unit / unit.norm(dim=1, keepdim=True).clamp_min(1)
    indices = grid[:, 0].nonzero(as_tuple=True)
    cav, y, x = indices
    offset = offsets[cav, :, y, x]
    xy = torch.stack((x, y), 1).to(src.dtype) + offset / offset.new_tensor(cfg["step_xy"])
    anchor = src[cav, :, y, x]
    projected = F.linear(anchor, module.project.weight[:, :, 0, 0])
    local = F.max_pool2d((src.norm(dim=1) * grid[:, 0]).amax(0)[None], 3, stride=1, padding=1)
    return dict(
        prob=logits.sigmoid(), indices=indices, xy=xy, anchor=anchor, projected=projected, local=local
    )


def anchors(cache, grid, threshold=None, oracle=None):
    cav, y, x = cache["indices"]
    prob = cache["prob"]
    weight = grid[:, :1] * grid[:, 1:2] * prob
    if threshold is not None:
        weight = weight * (prob >= threshold)
    if oracle is not None:
        keep = torch.zeros_like(weight, dtype=torch.bool)
        keep[cav, 0, y, x] = oracle
        weight = weight * keep
    weight = weight / weight.sum(0, keepdim=True).clamp_min(1)
    return weight[cav, 0, y, x]


def aggregate(cache, grid, cfg, threshold=None, oracle=None):
    weight = anchors(cache, grid, threshold, oracle)
    # A zero weight is never counted as a participating anchor. Keep the pinned
    # scatter ordering to preserve the exact arithmetic of the historical path.
    numerator, mass = scatter(cache["projected"], cache["xy"], weight, grid.shape[-2:], cfg["voting"])
    return weight, numerator, mass


def protection(grid, theta, mode):
    ego = grid[0, 1:2]
    peer = grid[1:, 1:2].amax(0) if len(grid) > 1 else torch.zeros_like(ego)
    union = grid[:, 1:2].amax(0)
    strength = (union, union, ego, torch.maximum(ego, 0.5 * peer))[mode]
    hard = union if mode == 0 else ego
    if mode == 3:
        hard = strength
    return (1 - strength) * (hard < theta), ego, peer, union


def reconstruct(module, cache, grid, cfg, combined, options):
    weight, numerator, mass = combined
    floor = cfg["mass_floor"] if options.get("normalized") else 1
    voted = numerator / mass.clamp_min(floor)
    soft = F.max_pool2d(mass.clamp(0, 1), 3, stride=1, padding=1)
    support = (soft > 0).to(soft.dtype) if options.get("spatial") else soft
    guard, ego, peer, union = protection(grid, cfg["strong_quality"], options.get("protection", 0))
    gate = guard * support
    raw = module.refine(voted[None])[0]
    reference = cache["local"] + voted.norm(dim=0, keepdim=True)
    clipped = bounded(raw, reference)
    delta = module.gain.sigmoid() * gate * clipped
    if (delta[:, (support[0] == 0) | (ego[0] >= cfg["strong_quality"])] != 0).any():
        raise ValueError("Reconstruction changed a protected ego or unsupported cell")
    if not torch.isfinite(delta).all() or not torch.isfinite(voted).all():
        raise ValueError("Nonfinite vote mechanism")
    return dict(
        weight=weight,
        numerator=numerator,
        mass=mass,
        voted=voted,
        support=support,
        soft=soft,
        ego=ego,
        peer=peer,
        union=union,
        gate=gate,
        raw=raw,
        reference=reference,
        bounded=clipped,
        delta=delta,
        local=cache["local"],
    )


def feedback_trace(module, src, grid):
    attention = (src * src[:1]).sum(1, keepdim=True).div(math.sqrt(src.size(1))).softmax(0)
    contribution = attention[1:] * grid[1:, 1:2]
    raw = (contribution * (src[1:] - src[:1])).sum(0, keepdim=True)
    clipped = bounded(module.project(raw), raw.norm(dim=1, keepdim=True))
    return attention, contribution, raw[0], clipped[0]
