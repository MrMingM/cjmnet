"""Read geometry from the original source tensor and replace only the ego suffix input."""
import torch

from gspr_center_reconstruction_attribution.adapter import register as register_r4
from gspr_context_propagation_a7.common import array_sha
from gspr_observation_guided_center_reconstruction.adapter import Adapter as Historical, register as register_m
from gspr_observation_guided_center_reconstruction.operators import evidence_grid

POLICY = {"J2": ("all", False), "J3": ("all", True), "J4": ("ego", True)}


def register(model, job, geometry_cfg, feedback_cfg):
    scope, active = POLICY[job]
    before = torch.random.get_rng_state().clone()
    register_r4(model, "R4", geometry_cfg)
    if active:
        register_m(model, "M1", feedback_cfg)
    if not torch.equal(before, torch.random.get_rng_state()):
        raise ValueError("Historical auxiliary registration changed shared RNG")
    return scope, active


def tensor_hashes(model, prefix=""):
    return {k: array_sha(v.detach().cpu().contiguous().numpy()) for k, v in model.state_dict().items()
            if k.startswith(prefix) and (prefix or not k.startswith("og_"))}


class Adapter(Historical):
    def __init__(self, model, cfg, physical, *, geometry_scope=None, feedback_enabled=False):
        super().__init__(model, cfg, physical)
        if geometry_scope not in (None, "ego", "all"):
            raise ValueError("Invalid geometry scope")
        self.scope = geometry_scope
        self.feedback_enabled = feedback_enabled
        if geometry_scope is not None and not hasattr(model, "og_vote"):
            raise ValueError("Requested geometry without the registered R4 head")
        if feedback_enabled and not hasattr(model, "og_feedback"):
            raise ValueError("Requested feedback without historical M1 parameters")

    def mix(self, _, args, fused):
        features, record = args
        lengths = record.tolist()
        shape = (self.model.scatter.ny, self.model.scatter.nx)
        h, w = features.shape[-2:]
        stride = self.cfg["stride"]
        if (any(n < 1 for n in lengths) or sum(lengths) != len(features)
                or shape != (h * stride, w * stride)
                or tuple(features.shape[1:]) != (64, self.cfg["height"], self.cfg["width"])):
            raise ValueError("Native grid or source roster differs")
        self.starts = torch.cat((record.new_zeros(1), record.cumsum(0)[:-1])).long()
        if self.scope is None and not self.feedback_enabled:
            self.scenes = [{"source": src, "out": src[0]} for src in features.split(lengths)]
            self.replacements = None
            return
        coords = self.voxels["voxel_coords"]
        self.grid = evidence_grid(coords, self.point, self.physical, shape, stride, len(features))
        self.scenes = []
        for src, obs in zip(features.split(lengths), self.grid.split(lengths), strict=True):
            row = dict(source=src, grid=obs, out=src[0])
            if self.scope is not None:
                n = len(src) if self.scope == "all" else 1
                _, row["vote"] = self.model.og_vote(
                    src[:n], obs[:n], src[0], self.cfg["step_xy"], self.cfg, 1.0, ()
                )
            if self.feedback_enabled:
                delta, weight = self.model.og_feedback(src, obs[:, 1:2], ())
                row.update(feedback=delta, contribution=weight, out=src[0] + delta[0])
            self.scenes.append(row)
        self.replacements = torch.stack([s["out"] for s in self.scenes]) if self.feedback_enabled else None

    def inject(self, module, args):
        if self.replacements is not None:
            return super().inject(module, args)
        # With feedback off, the original tensor descends to blocks[1] unchanged.
        return None


class Capture(Adapter):
    """Preserve the native fusion branch and capture the exact suffix input."""
    def __enter__(self):
        super().__enter__()
        self.heads = {}
        for key, head in (("psm", self.model.cls_head), ("rm", self.model.reg_head)):
            self.callback(head.register_forward_hook(self.save_head(key)).remove)
        self.callback(self.model.backbone.deblocks[0].register_forward_hook(self.save_first).remove)
        self.callback(self.model.backbone.blocks[1].register_forward_pre_hook(self.save_input).remove)
        return self

    def mix(self, module, args, fused):
        self.record = args[1]
        super().mix(module, args, fused)

    def save_head(self, key):
        def save(module, args, output):
            self.heads[key] = output
        return save

    def save_first(self, module, args, output):
        self.first = output

    def save_input(self, module, args):
        self.block1_input = args[0]
