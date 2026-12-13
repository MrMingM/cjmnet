"""Encode the pooled marginals in the fixed G attribute order."""
import torch

from v2xr_geometry_ambiguity_resolution.distributions import SIZES


def embedding_input(descriptor, pooled, valid, spectrum_on=True):
    if tuple(p.shape[-1] for p in pooled) != SIZES:
        raise ValueError("Expected five marginals in the published bucket order")
    if descriptor.shape != (16, *valid.shape) or any(p.shape[:-1] != valid.shape for p in pooled):
        raise ValueError("Probability grid does not align with the geometry descriptor")
    spectrum = torch.cat(pooled, dim=-1).movedim(-1, 0).to(descriptor)
    spectrum = torch.where(valid[None], spectrum, 0) if spectrum_on else torch.zeros_like(spectrum)
    return torch.cat((descriptor, spectrum), dim=0)
