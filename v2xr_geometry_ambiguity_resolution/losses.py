"""Keep D1 losses intact and balance new geometry terms by target and vehicle."""
import torch
from torch.nn import functional as F

from v2xr_conditional_task_utility.losses import components as d1_losses

from .distributions import attribute_loss, probabilities


def balanced(loss, owner, use, count):
    values = loss.new_zeros(count).scatter_add(0, owner, torch.where(use, loss, 0))
    weights = loss.new_zeros(count).scatter_add(0, owner, use.to(loss))
    return (values / weights.clamp_min(1)).sum() / (weights > 0).sum().clamp_min(1), (weights > 0).any()


def focal(logit, target):
    ce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    alpha = .25 * target + .75 * (1 - target)
    return alpha * (-torch.expm1(-ce)).square() * ce


def geo_loss(ps, truth, grids):
    terms, valids = zip(*(attribute_loss(p, truth[:, i], grid, circular=i == 4)
                         for i, (p, grid) in enumerate(zip(ps, grids, strict=True))))
    return torch.stack(terms, -1), torch.stack(valids, -1)


def split_mean(values, active):
    active = active.to(values)
    return values[0] + .5 * (values[1:] * active[1:]).sum() / active[1:].sum().clamp_min(1)


def auxiliary(out, targets, counts, job):
    rows = []
    values = out["center"] if job == "G1" else out["parameters"]
    for s, (fg, params, m, target) in enumerate(zip(out["foreground"].split(counts), values.split(counts),
                                                      out["mask"].split(counts), targets, strict=True)):
        dev = fg.device
        y, x, owner, truth, background, seen = (
            torch.as_tensor(target[k], device=dev) for k in ("y", "x", "owner", "values", "background", "support"))
        physical = m[:, y, x]
        count = len(target["ids"])
        fg_values, fg_has, single_values, single_has = [], [], [], []
        for j, (score, raw, support) in enumerate(zip(fg, params, seen & physical, strict=True)):
            pos = score[y, x]
            positive, ph = balanced(focal(pos, torch.ones_like(pos)), owner, support, count)
            neg_cells = background & m[j]
            negatives = focal(score[neg_cells], torch.zeros_like(score[neg_cells]))
            neg = negatives.sum() / max(1, negatives.numel())
            fg_values.append((positive + neg) / (ph.float() + float(negatives.numel() > 0)).clamp_min(1))
            fg_has.append(ph | neg_cells.any())
            if job == "G1":
                terms = F.smooth_l1_loss(raw[y, x], truth[:, :2], reduction="none").mean(-1)
                value, has = balanced(terms, owner, support, count)
            else:
                term, active = geo_loss(probabilities(raw[y, x]), truth, out["axes"])
                by_attr = [balanced(term[:, i], owner, support & active[:, i], count) for i in range(5)]
                value, has = mean_attributes(by_attr)
            single_values.append(value)
            single_has.append(has)
        foreground = split_mean(torch.stack(fg_values), torch.stack(fg_has))
        single = split_mean(torch.stack(single_values), torch.stack(single_has))
        result = dict(foreground=foreground, center=single) if job == "G1" else dict(foreground=foreground, single=single)
        if job != "G1":
            coop = tuple(p[y, x] for p in out["pooled"][s])
            term, active = geo_loss(coop, truth, out["axes"])
            # Supervision eligible only with a locally observed matching target and actual aggregate support.
            supervised = (seen & physical).any(0)
            result["cooperative"], _ = mean_attributes([
                balanced(term[:, i], owner, supervised & active[:, i], count) for i in range(5)])
        rows.append(result)
    return {k: torch.stack([r[k] for r in rows]).mean() for k in rows[0]}


def mean_attributes(pairs):
    means, exists = (torch.stack(x) for x in zip(*pairs, strict=True))
    return (means * exists).sum() / exists.sum().clamp_min(1), exists.any()


def compute(model, criterion, out, ego, point, targets, info, epoch):
    labels = ego["label_dict"]
    terms, _ = d1_losses(model.shared, criterion, out, labels, point, info["config"], epoch)
    terms["point_weighted"] = terms["point_supervision"] * info["config"]["point_weight"]
    if model.job != "G0":
        extra = auxiliary(out, targets, ego["record_len"].tolist(), model.job)
        weights = dict(foreground=.1, center=.2, single=.2, cooperative=.3)
        terms.update(extra)
        for name, value in extra.items():
            scaled = weights[name] * value
            terms[name + "_weighted"] = scaled
            terms["total"] = terms["total"] + scaled
    if not torch.stack([t.detach().isfinite() for t in terms.values()]).all():
        raise ValueError("Nonfinite training loss")
    return terms
