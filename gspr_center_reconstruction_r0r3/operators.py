"""R1 binary support and R2–R3 confidence-aware differentiable splatting."""
import torch
from torch import nn
from torch.nn import functional as F

from gspr_center_reconstruction_mechanism_c.vote_scatter import scatter
from gspr_observation_guided_center_reconstruction.operators import Reconstruction, bounded


def accumulate(z, xy, weight, shape, method):
    # The extra feature is the source weight: scatter already multiplies by K*w.
    numerator, mass = scatter(torch.cat((z, weight[:, None]), dim=1), xy, weight, shape, method)
    return numerator[:-1], mass, numerator[-1:]


def confidence(numerator, mass, quadratic, epsilon):
    denominator = mass.clamp_min(epsilon)
    return numerator / denominator, (quadratic / denominator).clamp(0, 1)


def feature_projection(module, anchor, offset, limit, switches):
    projected = F.linear(anchor, module.project.weight[:, :, 0, 0])
    residual = None
    if hasattr(module, "offset_mlp") and "no_geometry" not in switches:
        geometry = torch.cat((offset, offset.norm(dim=-1, keepdim=True)), dim=-1).detach() / limit
        if "zero_geometry" in switches:
            geometry = torch.zeros_like(geometry)
        residual = module.offset_mlp(torch.cat((anchor, geometry), dim=-1))
    return projected, residual


def stages(module, src, grid, base, step, cfg, ramp, switches, mode, trace):
    encoded = module.encoder(torch.cat((src, grid[:, :3]), 1))
    logits = module.foreground(encoded)
    unit = module.offset(encoded).tanh()
    offsets = cfg["offset_m"] * unit / unit.norm(dim=1, keepdim=True).clamp_min(1)
    weight = grid[:, :1] * grid[:, 1:2] * logits.sigmoid()
    weight = weight / weight.sum(0, keepdim=True).clamp_min(1)
    cav, y, x = grid[:, 0].nonzero(as_tuple=True)
    offset = offsets[cav, :, y, x]
    xy = torch.stack((x, y), 1).to(src.dtype) + offset / offset.new_tensor(step)
    anchor = src[cav, :, y, x]
    projected, transform = feature_projection(module, anchor, offset, cfg["offset_m"], switches)
    z = projected if transform is None else projected + transform
    w = weight[cav, 0, y, x]
    if mode in ("R0", "R1"):
        numerator, mass = scatter(z, xy, w, src.shape[-2:], cfg["voting"])
        voted = numerator / mass.clamp_min(1)
        source_confidence = None
        support = F.max_pool2d(mass.clamp(0, 1), 3, stride=1, padding=1)
        if mode == "R1":
            support = (support > 0).to(support.dtype)
    else:
        numerator, mass, quadratic = accumulate(z, xy, w, src.shape[-2:], cfg["voting"])
        voted, source_confidence = confidence(numerator, mass, quadratic, cfg["epsilon"])
        support = F.max_pool2d(source_confidence, 3, stride=1, padding=1)
    quality = grid[:, 1:2].amax(0)
    gate = (1 - quality) * (quality < cfg["strong_quality"]) * support
    raw = module.refine(voted[None])[0]
    local = F.max_pool2d((src.norm(dim=1) * grid[:, 0]).amax(0)[None], 3, stride=1, padding=1)
    reference = local + voted.norm(dim=0, keepdim=True)
    limited = bounded(raw, reference)
    delta = ramp * module.gain.sigmoid() * gate * limited
    result = dict(
        logits=logits,
        offsets=offsets,
        xy=xy,
        weight=weight,
        mass=mass,
        support=support,
        quality=quality,
        delta=delta,
        indices=(cav, y, x),
    )
    if trace:
        result["stages"] = dict(
            anchor=anchor,
            projected=projected,
            transform=transform,
            transformed=z,
            numerator=numerator,
            voted=voted,
            confidence=source_confidence,
            raw=raw,
            bounded=limited,
            reference=reference,
            local=local,
            gate=gate,
        )
    return base + delta, result


class Repair(Reconstruction):
    def __init__(self, channels, cfg, variant, seed_offset):
        super().__init__(channels, cfg["foreground_prior"], cfg["initial_gain"])
        self.variant = variant
        self.trace = False
        if variant == "R3":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg["seed"] + seed_offset)
                self.offset_mlp = nn.Sequential(
                    nn.Linear(channels + 3, 32), nn.SiLU(), nn.Linear(32, channels)
                )
                nn.init.zeros_(self.offset_mlp[-1].weight)
                nn.init.zeros_(self.offset_mlp[-1].bias)

    def forward(self, src, grid, base, step, cfg, ramp, switches):
        return stages(self, src, grid, base, step, cfg, ramp, switches, self.variant, self.trace)
