"""Ego row of official scaled dot-product attention, with an optional geometry offset."""
import torch

from .distributions import entropy


def bias(ps, mask, fg, scalars):
    information = 1 - torch.stack([entropy(p) for p in ps]).mean(0)
    overlap = torch.stack([(p[0:1] * p).clamp_min(1e-30).sqrt().sum(-1) for p in ps]).mean(0)
    both = mask[0:1] * mask * information[0:1] * information * (overlap - 0.5)
    peer_only = (~mask[0:1]) * mask * fg
    delta = 2 * (scalars[0].tanh() * both + scalars[1].tanh() * peer_only)
    return torch.cat((torch.zeros_like(delta[:1]), delta[1:]), dim=0)


def fuse(x, adjustment, scale, diagnostics=False):
    n, c, h, w = x.shape
    values = x.reshape(n, c, -1).permute(2, 0, 1)
    logits = torch.bmm(values[:, :1], values.transpose(1, 2)) / scale
    modified = (logits + adjustment.reshape(n, -1).T[:, None, :]).softmax(-1)
    output = torch.bmm(modified, values)[:, 0].T.reshape(c, h, w)
    change = (modified.detach() - logits.detach().softmax(-1)).abs().sum(-1).mean() if diagnostics else None
    return output, change
