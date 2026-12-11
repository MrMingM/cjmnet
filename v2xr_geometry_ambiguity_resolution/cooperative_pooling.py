"""Normalize observation weights within each scene before pooling evidence."""
import torch

from .distributions import entropy, estimate


def pool(ps, gamma):
    gamma = gamma.detach()
    active = gamma > 0
    sources = active.sum(0)
    total = gamma.sum(0)
    alpha = gamma / torch.where(total > 0, total, 1)
    output = []
    for p in ps:
        log = (alpha[..., None] * (p + 1e-8).log()).sum(0)
        posterior = log.softmax(-1)
        exact = torch.where(active[..., None], p, 0).sum(0)
        output.append(torch.where((sources == 1)[..., None], exact, posterior))
    return tuple(output), sources, alpha


def descriptor(ps, grids, sources, fg, gamma):
    linear = [estimate(p, grid) / grid[-1] for p, grid in zip(ps[:4], grids[:4], strict=True)]
    vector = estimate(ps[-1], grids[-1], True)
    valid = sources > 0
    fields = [
        *linear, *vector.unbind(-1), *(entropy(p) for p in ps),
        torch.where(gamma > 0, fg, 0).amax(0), gamma.amax(0),
        sources / 7, torch.linalg.vector_norm(vector, dim=-1), valid.to(vector),
    ]
    desc = torch.stack(fields, dim=0)
    return torch.where(valid[None], desc, 0)
