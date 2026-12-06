"""Use the historical feature hooks and identical shared parameter initialization."""
import torch

from gspr_observation_guided_center_reconstruction.adapter import Adapter, register as original_register

from .common import GROUPS
from .operators import Repair

__all__ = ["Adapter", "register"]


def register(model, variant, cfg):
    if variant not in GROUPS:
        raise ValueError(f"Unknown R group: {variant}")
    original_register(model, "M2", cfg)
    if variant == "R0":
        return
    source = model.og_vote.state_dict()
    with torch.random.fork_rng(devices=[]):
        replacement = Repair(model.scatter.num_bev_features, cfg, variant, cfg["geometry_seed_offset"])
    loaded = replacement.load_state_dict(source, strict=False)
    expected = {k for k in replacement.state_dict() if k.startswith("offset_mlp.")}
    if loaded.unexpected_keys or set(loaded.missing_keys) != expected:
        raise ValueError("Shared vote structure differs from M2")
    model.og_vote = replacement
