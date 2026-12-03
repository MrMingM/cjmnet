"""Impose separate geometry and encoding weights on the official PFN input."""
import torch
from torch import nn
from torch.nn import functional as F


def masses(evidence, valid):
    total = evidence.sum(-1) + 2
    return tuple(torch.where(valid, x / total, 0.) for x in (*evidence.unbind(-1), torch.full_like(total, 2)))


def centroid(xyz, valid, weights=None, minimum=0.1):
    keep = valid[..., None]
    points = xyz.masked_fill(~keep, 0.)
    origin = points.sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1)
    if weights is None:
        return origin
    w = weights.masked_fill(~valid, 0.)[..., None]
    total = w.sum(1, keepdim=True)
    return torch.where(total >= minimum, (points*w).sum(1, keepdim=True)/total.clamp_min(minimum), origin)


def masked_pool(activations, valid):
    masked = activations.masked_fill(~valid[..., None], -torch.inf).amax(dim=1, keepdim=True)
    return torch.where(valid.any(1)[:, None, None], masked, 0.)


def fixed_bn(norm, x, moment=None):
    mean, var = moment if moment is not None else (norm.running_mean, norm.running_var)
    return F.batch_norm(x, mean, var, norm.weight, norm.bias, training=False, eps=norm.eps)


def valid_pfn(layer, inputs, valid, moment=None):
    # Invalid rows enter neither linear projection nor normalization. Scatter
    # their replacements with a constant, so their gradients are identically zero.
    values = layer.linear(inputs[valid])
    if layer.use_norm and values.numel():
        values = fixed_bn(layer.norm, values, moment)
    dense = values.new_zeros((*valid.shape, layer.linear.out_features))
    dense[valid] = F.relu(values)
    return masked_pool(dense, valid)


class DegenerationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.center_logit = nn.Parameter(torch.tensor(-1.5))
        self.calibration_logit = nn.Parameter(torch.tensor(-1.5))
        self.conditions = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 1))
        with torch.no_grad():
            self.conditions[-1].weight.mul_(.02)
            self.conditions[-1].bias.fill_(-1.5)

    def weight(self, br, bn, u, source_distance, xyzi, valid, floor):
        count = valid.sum(1, keepdim=True).clamp_min(1)
        observed = (br.sum(1, keepdim=True) / count).expand_as(br)
        intensity = xyzi[..., 3].clamp(0, 1)
        strength = ((intensity * valid).sum(1, keepdim=True) / count).expand_as(br)
        local = (xyzi[..., :3] - centroid(xyzi[..., :3], valid)).square().sum(-1).clamp_max(4.)
        metrics = torch.stack((br, bn, u, observed, source_distance / 120, intensity, strength, local), -1)
        # Ambiguity receives extra mass only in the presence of reliable evidence
        # in the same observed pillar and only when explicit noise support is low.
        eta = .5 + .5 * self.conditions(metrics).squeeze(-1).sigmoid() * observed * (1 - bn)
        return torch.where(valid, floor + (1-floor)*(br+eta*u), 0.)

    def calibrate(self, baseline, alternative, valid, br, u):
        count = valid.sum(1).clamp_min(1)
        non_noise = ((br + u).sum(1) / count).clamp(0, 1)
        quality = non_noise * (u.sum(1) / count)
        gate = self.calibration_logit.sigmoid() * quality * (1 - count / valid.shape[1])
        return baseline + gate[:, None, None] * (alternative - baseline)
