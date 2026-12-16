"""Point-estimate control with G0 inference and the original H0 reduction functions."""
import math
from datetime import datetime, timezone

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from v2xr_geometry_ambiguity_resolution import evidence
from v2xr_geometry_ambiguity_resolution.distributions import axes, interpolation
from v2xr_geometry_ambiguity_resolution.geometry_encoder import body, select_geometry_input
from v2xr_geometry_ambiguity_resolution.losses import balanced, focal, mean_attributes, split_mean
from .contract import PROTOCOL, write


def normalize_axial(value):
    return value / torch.sqrt(1 + value.square().sum(-1, keepdim=True))


def pool(values, gamma):
    gamma = gamma.detach()
    total = gamma.sum(0)
    alpha = gamma / torch.where(total > 0, total, 1)
    mixed = (alpha[..., None] * values).sum(0)
    return mixed, total == 0


def valid_targets(truth, grid):
    return torch.stack([interpolation(truth[:, i], value, i == 4)[-1]
                        for i, value in enumerate(grid)], -1)


def targets_tensor(truth, valid):
    safe = torch.where(valid, truth, 0.)
    normalized = safe[:, :4] / safe.new_tensor((2., 2., 1., 1.))
    return torch.cat((normalized, (2 * safe[:, 4:]).cos(), (2 * safe[:, 4:]).sin()), -1)


def regress(output, target):
    losses = F.smooth_l1_loss(output, target, reduction="none", beta=1.)
    return torch.cat((losses[..., :4], losses[..., 4:].mean(-1, keepdim=True)), -1)


class PointGeometry(nn.Module):
    job = "D5"

    def __init__(self, base, seed):
        super().__init__()
        from .models import init_stream

        self.base = base
        with init_stream("init_geo_shared", seed):
            self.encoder = body(137, 32, True)
            self.foreground = nn.Conv2d(32, 1, 1)
        with init_stream("init_geo_heads", seed):
            self.linear = nn.Conv2d(32, 4, 1)
            self.axial = nn.Conv2d(32, 2, 1)

    @property
    def shared(self):
        return self.base.shared

    def forward(self, ego, xyz, anchor, epoch, arm="Full", **kwargs):
        if not self.training:
            return self.base(ego, xyz, anchor, epoch, arm, **kwargs)
        features = []
        first = self.shared.native.backbone.fuse_modules[0]
        handle = first.register_forward_pre_hook(lambda _, args: features.append(args[0]))
        try:
            out = self.base(ego, xyz, anchor, epoch, arm)
        finally:
            handle.remove()
        if len(features) != 1:
            raise ValueError("Expected one native first-scale fusion input")
        counts = ego["record_len"].tolist()
        maps, mask, quality = evidence.build(ego, out["point"], anchor, sum(counts), PROTOCOL)

        def encode(values, physical):
            z = self.encoder(torch.cat((select_geometry_input(values, counts), physical.to(values)), 1))
            lin = self.linear(z).permute(0, 2, 3, 1)
            angle = normalize_axial(self.axial(z).permute(0, 2, 3, 1))
            return self.foreground(z)[:, 0], torch.cat((lin, angle), -1)

        fg, values = checkpoint(encode, features[0], maps, use_reentrant=False)
        return out | dict(foreground=fg, values=values, mask=mask, quality=quality,
                          axes=axes(PROTOCOL["range_half_widths"], anchor.device))


def masks(target, physical, grid):
    dev = physical.device
    y, x, owner, truth, background, seen = (
        torch.as_tensor(target[k], device=dev) for k in ("y", "x", "owner", "values", "background", "support"))
    observed = seen & physical[:, y, x]
    valid = valid_targets(truth, grid)
    return y, x, owner, truth, background, observed, valid


def auxiliary(out, targets, counts):
    rows = []
    zero_cells = 0
    for fg, parameters, m, quality, target in zip(out["foreground"].split(counts), out["values"].split(counts),
            out["mask"].split(counts), out["quality"].split(counts), targets, strict=True):
        y, x, owner, truth, background, observed, valid = masks(target, m, out["axes"])
        target_values = targets_tensor(truth, valid)
        count = len(target["ids"])
        per_fg, per_single = [], []
        for j, (logit, estimate, shall_use) in enumerate(zip(fg, parameters, observed, strict=True)):
            logits = logit[y, x]
            positive, has = balanced(focal(logits, torch.ones_like(logits)), owner, shall_use, count)
            negative_cells = background & m[j]
            negative = focal(logit[negative_cells], torch.zeros_like(logit[negative_cells]))
            fg_value = (positive + negative.sum() / max(1, negative.numel())) / (
                has.float() + float(negative.numel() > 0)).clamp_min(1)
            per_fg.append((fg_value, has | negative_cells.any()))
            error = regress(estimate[y, x], target_values)
            per_single.append(mean_attributes([balanced(error[:, i], owner, shall_use & valid[:, i], count)
                                              for i in range(5)]))
        gamma = (m[:, y, x] * fg[:, y, x].sigmoid() * quality[:, y, x]).detach()
        mixed, zero = pool(parameters[:, y, x], gamma)
        supervised = observed.any(0)
        zero_cells += int((zero & supervised & valid.any(-1)).sum())
        error = regress(mixed, target_values)
        coop, _ = mean_attributes([balanced(error[:, i], owner, supervised & valid[:, i], count)
                                   for i in range(5)])
        fg_values, fg_active = (torch.stack(values) for values in zip(*per_fg, strict=True))
        single_values, single_active = (torch.stack(values) for values in zip(*per_single, strict=True))
        rows.append(dict(foreground=split_mean(fg_values, fg_active), single=split_mean(single_values, single_active),
                         cooperative=coop))
    out["zero_weight_supervised_cells"] = zero_cells
    return {k: torch.stack([row[k] for row in rows]).mean() for k in rows[0]}


def synthetic(device="cpu"):
    dtype = torch.float32
    v = torch.zeros((1, 2), device=device, dtype=dtype, requires_grad=True)
    F.smooth_l1_loss(normalize_axial(v), v.new_tensor([[1., 0.]])).backward()
    if not v.grad.isfinite().all() or not v.grad.norm() > 0:
        raise ValueError("D5 probe 1: zero-vector gradient")
    values = torch.tensor([[[0., 0.]], [[1., 0.]], [[-1., 0.]]], device=device, requires_grad=True)
    gamma = values.new_ones((3, 1))
    y, _ = pool(normalize_axial(values), gamma)
    swapped = values.detach()[[0, 2, 1]].requires_grad_()
    replay, _ = pool(normalize_axial(swapped), gamma)
    grad = torch.autograd.grad(y.sum(), values)[0]
    other = torch.autograd.grad(replay.sum(), swapped)[0]
    if y.count_nonzero() or not torch.equal(y, replay) or not torch.equal(grad[[0, 2, 1]], other):
        raise ValueError("D5 probe 2: axial cancellation / peer swap")
    angles = values.new_tensor([[0., 0., 0., 0., 0.], [0., 0., 0., 0., math.pi]])
    truth = targets_tensor(angles, torch.ones_like(angles, dtype=torch.bool))
    logits = truth.new_zeros((2, 6), requires_grad=True)
    error = regress(logits, truth).sum()
    gradients = torch.autograd.grad(error, logits)[0]
    torch.testing.assert_close(truth[0], truth[1], atol=4e-7, rtol=0)
    torch.testing.assert_close(gradients[0], gradients[1], atol=4e-7, rtol=0)
    tiny = values.new_tensor([[0.], [1e-16], [2e-16]])
    small, zero = pool(values, tiny)
    torch.testing.assert_close(small, values.new_tensor([[-1/3, 0.]]))
    if zero.any() or not torch.equal(pool(values, values.new_tensor([[0.], [1.], [0.]]))[0], values[1]):
        raise ValueError("D5 probe 4: single or tiny source")
    mixed, zero = pool(values, torch.zeros_like(gamma))
    if not zero.all() or mixed.count_nonzero() or torch.autograd.grad(mixed.sum(), values)[0].count_nonzero():
        raise ValueError("D5 probe 5: zero-weight constant")
    owners = torch.tensor([0, 0, 1], device=device)
    uses = torch.tensor([True, True, False], device=device)
    value, eligible = balanced(values.new_tensor([2., 4., 100.]), owners, uses, 2)
    if value != 3 or not eligible or mean_attributes([(value, eligible), (value*0, ~eligible)])[0] != 3:
        raise ValueError("D5 probe 5: owner and invalid attribute reduction")
    if split_mean(torch.stack([value, value * 2]), torch.stack([eligible, ~eligible])) != value:
        raise ValueError("D5 probe 5: empty peers denominator")
    return dict(verified=[1, 2, 3, 4, 5], zero_vector_gradient=float(v.grad.norm()))


def accept(root, info, source):
    from opencood.tools import train_utils
    from .models import forward
    from .preflight import actual_samples
    from .training import prepare

    proof = synthetic("cuda:0")
    seed = PROTOCOL["seeds"]["a"]
    h, h0, _, _, _ = prepare(info, "H0", seed)
    _, d5, _, _, _ = prepare(info, "D5", seed)
    anchor, iterator = actual_samples(h, info, "H0", seed, 1, 1)
    batch, _, _, xyz, _, targets, _ = next(iterator)
    ego = train_utils.to_device(batch["ego"], torch.device("cuda:0"))
    xyz = xyz.to("cuda:0")
    h0.train()
    d5.train()
    with torch.no_grad():
        a, b = (forward(model, ego, xyz, anchor, 1) for model in (h0, d5))
        if not a["mask"].equal(b["mask"]):
            raise ValueError("D5 probe 6: physical masks differ")
        denominator = []
        counts = ego["record_len"].tolist()
        for target, source_h0, source_d5 in zip(targets, a["mask"].split(counts), b["mask"].split(counts), strict=True):
            aa = masks(target, source_h0, a["axes"])
            bb = masks(target, source_d5, b["axes"])
            if any(not x.equal(y) for x, y in zip(aa, bb, strict=True)):
                raise ValueError("D5 probe 6: owner/attribute/sample denominators differ")
            owner, observed, valid = aa[2], aa[-2], aa[-1]
            denominator.append(dict(positive_cells=len(owner), owners=len(owner.unique()),
                                    per_car_attr=(observed[..., None] & valid).sum(1).tolist(),
                                    cooperative_attr=(observed.any(0)[..., None] & valid).sum(0).tolist()))
        proof["verified"].append(6)
        d5.eval()
        def forbidden(*args):
            raise ValueError("D5 probe 7: production eval executed the auxiliary head")
        handles = [m.register_forward_pre_hook(forbidden) for m in (d5.encoder, d5.linear, d5.axial)]
        try:
            forward(d5, ego, xyz, anchor, 20)
        finally:
            for handle in handles:
                handle.remove()
        proof["verified"].append(7)
    write(root / "preflight" / "D5_READY.json", proof | dict(status="READY", source=source, denominator=denominator,
          completed_utc=datetime.now(timezone.utc).isoformat()))
