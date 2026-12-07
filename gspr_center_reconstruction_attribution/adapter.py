"""Geometry-only heads keep inspection and supervision separate from detection."""
import torch

from gspr_center_reconstruction_r0r3.adapter import Adapter, register as original_register

__all__ = ["Adapter", "register"]


class Geometry(torch.nn.Module):
    def __init__(self, original):
        # Reuse the registered R2 initialization by moving only the required submodules.
        super().__init__()
        self.encoder = original.encoder
        self.foreground = original.foreground
        self.offset = original.offset

    def forward(self, src, grid, base, step, cfg, ramp, switches):
        x = self.encoder(torch.cat((src, grid[:, :3]), 1))
        logits = self.foreground(x)
        unit = self.offset(x).tanh()
        offsets = cfg["offset_m"] * unit / unit.norm(dim=1, keepdim=True).clamp_min(1)
        return base, dict(logits=logits, offsets=offsets, quality=grid[:, 1:2].amax(0))


def register(model, variant, cfg):
    if variant not in ("R4", "R5", "R6", "D-R2"):
        raise ValueError(f"Invalid attribution group {variant}")
    original_register(model, "R2", cfg)
    if variant in ("R4", "R5"):
        model.og_vote = Geometry(model.og_vote)
