"""Frozen clean-ego teacher. The only executed backbone block is block zero."""
from copy import deepcopy

import torch

from .operators import recenter


class Teacher:
    def __init__(self, student):
        self.model = deepcopy(student).requires_grad_(False).eval()
        if hasattr(self.model, "og_vote") or hasattr(self.model, "og_feedback"):
            raise ValueError(
                "Teacher must be built from the authenticated S1 before registering student modules"
            )
        model = self.model

        def weighted(_, args):
            out = model._point_outputs
            return (
                recenter(
                    args[0],
                    model._raw["voxel_features"],
                    out["point_valid_mask"],
                    out["point_reliability"],
                    model.pillar_vfe.use_absolute_xyz,
                ),
            )

        model.pillar_vfe.pfn_layers[0].register_forward_pre_hook(weighted)
        self.versions = tuple(p._version for p in model.parameters())
        self.buffers = {k: v.clone() for k, v in model.named_buffers()}

    def verify(self):
        if (
            any(m.training for m in self.model.modules())
            or any(p.requires_grad for p in self.model.parameters())
            or self.versions != tuple(p._version for p in self.model.parameters())
            or any(not torch.equal(v, self.buffers[k]) for k, v in self.model.named_buffers())
        ):
            raise ValueError("Frozen clean teacher parameters or buffers changed")

    @torch.no_grad()
    def __call__(self, features):
        m = self.model
        if not len(features["voxel_coords"]):
            return None
        device = next(m.parameters()).device
        data = {k: torch.as_tensor(v, device=device) for k, v in features.items()}
        data["voxel_coords"] = torch.nn.functional.pad(data["voxel_coords"], (1, 0))
        data["record_len"] = torch.ones(1, device=device, dtype=torch.long)
        data = m.pillar_vfe(data)
        data["pillar_features"] = data["pillar_features"].reshape(len(data["voxel_coords"]), -1)
        spatial = m.scatter(data)["spatial_features"]
        out = m.backbone.blocks[0](spatial)[0]
        m._point_outputs, m._raw = None, None
        return out
