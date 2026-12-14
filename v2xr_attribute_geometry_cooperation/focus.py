"""Fixed detached support modulation and equal-energy frozen control."""
import torch


@torch.no_grad()
def focus_support(ps, grids, gamma, foreground, kernel=True):
    raw = gamma.amax(0)
    fg = torch.where(gamma > 0, foreground, 0).amax(0)
    kx = (ps[0] * (-grids[0].square() / 2).exp()).sum(-1)
    ky = (ps[1] * (-grids[1].square() / 2).exp()).sum(-1)
    spatial = (kx * ky).clamp(0, 1) if kernel else torch.ones_like(raw)
    gate = .5 + .5 * fg * spatial
    return raw, fg, spatial, gate, (raw * gate).detach()


def norm(residual):
    return residual.float().square().sum((1, 2, 3)).sqrt()


def uniform_residual(raw, focused):
    old, new = norm(raw), norm(focused)
    scale = torch.where(old > 0, new / torch.where(old > 0, old, 1), 0)
    result = raw * scale[:, None, None, None]
    torch.testing.assert_close(norm(result), new, rtol=2e-5, atol=1e-7)
    return result, scale
