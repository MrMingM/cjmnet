"""Install hooks after the official GSPR hook. Never replace native fused detection output."""
from contextlib import ExitStack

import torch

from .operators import Feedback, Reconstruction, evidence_grid, recenter


def register(model, variant, cfg):
    channels = model.scatter.num_bev_features
    if variant not in ("M0", "M1", "M2", "M3") or channels != 64:
        raise ValueError("Unsupported model")
    for active, name, seed, factory in (
        (variant in ("M1", "M3"), "og_feedback", 11, lambda: Feedback(channels, cfg["initial_gain"])),
        (
            variant in ("M2", "M3"),
            "og_vote",
            23,
            lambda: Reconstruction(channels, cfg["foreground_prior"], cfg["initial_gain"]),
        ),
    ):
        if active:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg["seed"] + seed)
                model.add_module(name, factory())


class Adapter(ExitStack):
    def __init__(self, model, cfg, physical=None, switches=(), ramp=1.0):
        super().__init__()
        self.model, self.cfg, self.physical = model, cfg, physical
        self.switches, self.ramp = set(switches), ramp
        self.scenes = []

    def __enter__(self):
        model = self.model
        (pfn,) = model.pillar_vfe.pfn_layers
        self.callback(model.pillar_vfe.register_forward_pre_hook(self.raw).remove)
        self.callback(model.pillar_vfe.register_forward_hook(self.keep_pillar_axis).remove)
        if "no_center" not in self.switches:
            self.callback(pfn.register_forward_pre_hook(self.pfn).remove)
        self.callback(model.backbone.fuse_modules[0].register_forward_hook(self.mix).remove)
        self.callback(model.backbone.blocks[1].register_forward_pre_hook(self.inject).remove)
        return self

    def raw(self, _, args):
        self.voxels = args[0]
        self.point = self.model._point_outputs

    @staticmethod
    def keep_pillar_axis(_, args, output):
        # The native encoder squeezes the row dimension when exactly one pillar survives.
        if output["pillar_features"].ndim == 1:
            output["pillar_features"] = output["pillar_features"].unsqueeze(0)

    def pfn(self, _, args):
        return (
            recenter(
                args[0],
                self.voxels["voxel_features"],
                self.point["point_valid_mask"],
                self.point["point_reliability"],
                self.model.pillar_vfe.use_absolute_xyz,
            ),
        )

    def mix(self, _, args, fused):
        features, record = args
        shape = (self.model.scatter.ny, self.model.scatter.nx)
        h, w = features.shape[-2:]
        stride = self.cfg["stride"]
        if shape != (h * stride, w * stride) or sum(record.tolist()) != len(features):
            raise ValueError("Native first-scale grid or source roster differs")
        coords = self.voxels["voxel_coords"]
        physical = (
            self.physical if self.physical is not None else torch.ones_like(coords[:, 0], dtype=torch.bool)
        )
        grid = evidence_grid(coords, self.point, physical, shape, stride, len(features))
        self.grid = grid
        self.starts = torch.cat((record.new_zeros(1), record.cumsum(0)[:-1])).long()
        self.scenes, replacements = [], []
        for src, obs in zip(features.split(record.tolist()), grid.split(record.tolist()), strict=True):
            base = src[0]
            row = dict(grid=obs, source=src)
            if hasattr(self.model, "og_feedback") and "no_feedback" not in self.switches:
                delta, weight = self.model.og_feedback(src, obs[:, 1:2], self.switches)
                row.update(feedback=delta, contribution=weight)
                base = base + delta[0]
            if hasattr(self.model, "og_vote") and "no_reconstruction" not in self.switches:
                multi = hasattr(self.model, "og_feedback") and "ego_votes" not in self.switches
                source_count = len(src) if multi else 1
                base, row["vote"] = self.model.og_vote(
                    src[:source_count],
                    obs[:source_count],
                    base,
                    self.cfg["step_xy"],
                    self.cfg,
                    self.ramp,
                    self.switches,
                )
            replacements.append(base)
            row["out"] = base
            self.scenes.append(row)
        self.replacements = torch.stack(replacements)

    def inject(self, _, args):
        return (args[0].index_copy(0, self.starts, self.replacements),)
