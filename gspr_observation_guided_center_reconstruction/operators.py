"""First-scale operations. Coordinates are (x,y), tensors are [vehicle,channel,y,x]."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from gspr_evidential_geometry_cooperation.models.degradation_encoder import centroid, masses


def recenter(decorated, voxels, valid, reliability, absolute_xyz):
    xyz = voxels[..., :3]
    first = voxels.shape[-1] if absolute_xyz else voxels.shape[-1] - 3
    delta = (centroid(xyz, valid) - centroid(xyz, valid, reliability)) * reliability[..., None]
    return torch.cat(
        (decorated[..., :first], decorated[..., first : first + 3] + delta, decorated[..., first + 3 :]),
        dim=-1,
    )


@torch.no_grad()
def evidence_grid(coords, output, physical, shape, stride, vehicles):
    physical = physical[:, None] if physical.ndim == 1 else physical
    valid = output["point_valid_mask"] & physical
    br, _, uncertain = masses(output["point_evidence"].detach().float(), valid)
    count = valid.float().sum(1)
    rows = torch.stack((valid.any(1).float(), br.amax(1), uncertain.sum(1), count), 1)
    fine = rows.new_zeros((vehicles, 4, *shape))
    cav, z, y, x = coords.long().unbind(1)
    if (z != 0).any() or any(k % stride for k in shape):
        raise ValueError("Unsupported scatter grid or height")
    fine[cav, :, y, x] = rows
    oq = F.max_pool2d(fine[:, :2], stride)
    sums = F.avg_pool2d(fine[:, 2:], stride, divisor_override=1)
    return torch.cat((oq, sums[:, :1] / sums[:, 1:].clamp_min(1), sums[:, 1:]), 1)


def bounded(residual, reference):
    norm = residual.norm(dim=-3, keepdim=True)
    return residual * (reference.detach() / norm.clamp_min(1e-8)).clamp(max=1)


def identity_projection(channels):
    layer = nn.Conv2d(channels, channels, 1, bias=False)
    nn.init.dirac_(layer.weight)
    return layer


class Feedback(nn.Module):
    def __init__(self, channels, gain):
        super().__init__()
        self.project = identity_projection(channels)
        self.gain = nn.Parameter(torch.tensor(math.log(gain / (1 - gain))))

    def forward(self, sources, quality, switches):
        weights = (sources * sources[:1]).sum(1, keepdim=True).div(math.sqrt(sources.size(1))).softmax(0)[1:]
        if "plain" not in switches:
            weights = weights * quality[1:]
        raw = (weights * (sources[1:] - sources[:1])).sum(0, keepdim=True)
        residual = bounded(self.project(raw), raw.norm(dim=1, keepdim=True))
        need = 1 if "no_need" in switches else 1 - 0.5 * quality[:1]
        return self.gain.sigmoid() * need * residual, weights


def bilinear_vote(z, xy, weight, shape, method):
    """One scene only. Discard endpoints outside the physical grid, then discard invalid corners."""
    h, w = shape
    x, y = xy.unbind(1)
    keep = (x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5)
    z, weight, x, y = z[keep], weight[keep], x[keep], y[keep]
    ix, iy = x.floor().long(), y.floor().long()
    dx, dy = x - ix, y - iy
    idx, values = [], []
    packed = torch.cat((z, torch.ones_like(weight[:, None])), 1)
    for ox, oy, fraction in (
        (0, 0, (1 - dx) * (1 - dy)),
        (1, 0, dx * (1 - dy)),
        (0, 1, (1 - dx) * dy),
        (1, 1, dx * dy),
    ):
        px, py = ix + ox, iy + oy
        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        idx.append((py * w + px)[valid])
        values.append(packed[valid] * (fraction * weight)[valid, None])
    idx, values = torch.cat(idx), torch.cat(values)
    result = values.new_zeros((h * w, values.shape[1]))
    if method == "native":
        result = result.index_add(0, idx, values)
    elif method == "sorted":
        # Pairwise reductions within sorted segments. No floating-point prefix sum
        # or atomic collision is needed, including in the gather backward.
        order = torch.argsort(idx, stable=True)
        keys, sums = idx[order], values[order]
        while len(keys) > 1:
            _, counts = torch.unique_consecutive(keys, return_counts=True)
            if len(counts) == len(keys):
                break
            starts = (counts.cumsum(0) - counts).repeat_interleave(counts)
            take = ((torch.arange(len(keys), device=keys.device) - starts) % 2 == 0).nonzero().flatten()
            right = (take + 1).clamp_max(len(keys) - 1)
            paired = (right != take) & (keys[right] == keys[take])
            other = torch.zeros_like(sums[take]).index_copy(
                0, paired.nonzero().flatten(), sums[right[paired]]
            )
            keys, sums = keys[take], sums[take] + other
        result = result.index_copy(0, keys, sums)
    else:
        raise ValueError("Unknown voting implementation")
    packed = result.T.reshape(-1, h, w)
    mass = packed[-1:]
    return packed[:-1] / mass.clamp_min(1), mass


class Reconstruction(nn.Module):
    def __init__(self, channels, prior, gain):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(channels + 3, 32, 3, padding=1), nn.SiLU())
        self.foreground = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.foreground.bias, math.log(prior / (1 - prior)))
        self.offset = nn.Conv2d(32, 2, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.project = identity_projection(channels)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.gain = nn.Parameter(torch.tensor(math.log(gain / (1 - gain))))

    def forward(self, src, grid, base, step, cfg, ramp, switches):
        encoded = self.encoder(torch.cat((src, grid[:, :3]), 1))
        logits = self.foreground(encoded)
        unit = self.offset(encoded).tanh()
        offsets = cfg["offset_m"] * unit / unit.norm(dim=1, keepdim=True).clamp_min(1)
        if "no_offset" in switches:
            offsets = offsets * 0
        weight = grid[:, :1] * grid[:, 1:2] * logits.sigmoid()
        if "no_normalize" not in switches:
            weight = weight / weight.sum(0, keepdim=True).clamp_min(1)
        cav, y, x = grid[:, 0].nonzero(as_tuple=True)
        offset = offsets[cav, :, y, x]
        xy = torch.stack((x, y), 1).to(src.dtype) + offset / offset.new_tensor(step)
        anchor = src[cav, :, y, x]
        z = F.linear(anchor, self.project.weight[:, :, 0, 0])
        voted, mass = bilinear_vote(z, xy, weight[cav, 0, y, x], src.shape[-2:], cfg["voting"])
        support = F.max_pool2d(mass.clamp(0, 1), 3, stride=1, padding=1)
        quality = grid[:, 1:2].amax(0)
        gate = (1 - quality) * (quality < cfg["strong_quality"])
        if "no_support" not in switches:
            gate = gate * support
        delta = voted if "no_refine" in switches else self.refine(voted[None])[0]
        local = F.max_pool2d((src.norm(dim=1) * grid[:, 0]).amax(0)[None], 3, stride=1, padding=1)
        delta = ramp * self.gain.sigmoid() * gate * bounded(delta, local + voted.norm(dim=0, keepdim=True))
        return base + delta, dict(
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
