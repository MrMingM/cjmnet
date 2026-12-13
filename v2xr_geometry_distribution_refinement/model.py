"""Use D1's official model and change its physical coordinates and two scale-zero paths."""
from contextlib import ExitStack

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from gspr_context_propagation_a7.common import patched
from gspr_observation_guided_center_reconstruction.operators import recenter
from v2xr_conditional_task_utility.baseline import make as make_d1

from v2xr_geometry_ambiguity_resolution import evidence
from v2xr_geometry_ambiguity_resolution.cooperative_pooling import descriptor, pool
from v2xr_geometry_ambiguity_resolution.distributions import axes, collapse, estimate, probabilities
from v2xr_geometry_ambiguity_resolution.geometry_attention import bias, fuse
from v2xr_geometry_ambiguity_resolution.geometry_embedding import inject, response
from v2xr_geometry_ambiguity_resolution.geometry_encoder import body, select_geometry_input
from .interventions import JOBS, switches
from .spectrum import embedding_input
from v2xr_geometry_ambiguity_resolution.sensor_coordinates import sensor_method


class Model(nn.Module):
    def __init__(self, shared, job, cfg):
        super().__init__()
        self.shared, self.job, self.cfg = shared, job, cfg
        self.correct_sensor = sensor_method(shared.gspr)
        if job not in JOBS:
            raise ValueError(f"Unknown H group: {job}")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["seed"] + 87)
            self.encoder = body(137, 32, True)
            self.foreground = nn.Conv2d(32, 1, 1)
            self.attributes = nn.ModuleList(nn.Conv2d(32, n, 1) for n in (17, 17, 17, 17, 12))
            if job != "H0":
                self.scales = nn.Parameter(torch.zeros(2))
            if job in ("H1", "H2"):
                self.embed = body(96, 128, False)

    def stage(self, epoch):
        parameters = []
        if hasattr(self, "scales"):
            parameters.append(self.scales)
        if hasattr(self, "embed"):
            parameters.extend(self.embed.parameters())
        for p in parameters:
            p.requires_grad_(epoch > 1)
            if epoch == 1:
                p.grad = None

    def encode(self, x, maps):
        z = self.encoder(torch.cat((x, maps.to(x)), 1))
        fg = self.foreground(z)[:, 0]
        return fg, torch.cat([head(z) for head in self.attributes], 1).permute(0, 2, 3, 1)

    def forward(self, ego, sensor_xyz, anchors, epoch, arm="Full", diagnostics=False, probes=False,
                geometry_targets=None, sensor_corrected=True, _native_reference=False):
        shared = self.shared
        native = shared.native
        lidar = ego["processed_lidar"]
        vox = lidar["voxel_features"]
        record = ego["record_len"]
        counts = record.tolist()
        n = sum(counts)
        if sensor_xyz.shape != (*vox.shape[:2], 3) or anchors.shape != (100, 352, 2, 7):
            raise ValueError("Unexpected sensor slots or real anchor grid")
        inputs = (vox, lidar["voxel_num_points"], lidar["voxel_coords"])
        if len(vox):
            point = self.correct_sensor(*inputs, sensor_xyz) if sensor_corrected else shared.gspr(*inputs)
        else:
            point = dict(point_valid_mask=vox.new_zeros(vox.shape[:2], dtype=torch.bool),
                         point_evidence=vox.new_zeros((*vox.shape[:2], 2)),
                         point_reliability=vox.new_zeros(vox.shape[:2]))
        out = dict(point=point, shapes={})
        option = switches(self.job, epoch, arm)
        if _native_reference and (self.job != "H0" or torch.is_grad_enabled() or not probes):
            raise ValueError("Native reference is restricted to the H0 smoke probe")
        needs_geometry = not _native_reference and (self.training or diagnostics or option["attention"] or option["embed"])
        out["inference_paths"] = {name: option[name] for name in ("attention", "embed")}
        if needs_geometry:
            maps, mask, quality = evidence.build(ego, point, anchors, n, self.cfg)
            grids = axes(self.cfg["range_half_widths"], vox.device)
            out.update(mask=mask, axes=grids)
        state = {}

        def reweight(_, args):
            r = point["point_reliability"]
            return (recenter(args[0] * r.unsqueeze(-1), vox, point["point_valid_mask"], r,
                             native.lidar_pillar_vfe.use_absolute_xyz),)

        def shape(name, expected):
            def observe(_, args, result):
                actual = tuple(result.shape)
                if actual != expected:
                    raise ValueError(f"Native {name} shape {actual}, expected {expected}")
                out["shapes"][name] = actual
            return observe

        def scatter(_, args, result):
            actual = tuple(result["spatial_features"].shape)
            if actual != (n, 64, 200, 704):
                raise ValueError(f"Native modality scatter shape differs: {actual}")

        def joint(_, args):
            actual = tuple(args[0]["spatial_features"].shape)
            if actual != (n, 128, 200, 704):
                raise ValueError(f"Native joint input differs: {actual}")

        def first(x, record_len):
            if not torch.equal(record, record_len):
                raise ValueError("Scale-zero fusion CAV roster differs")
            if probes:
                out["raw_scale0"] = x
            def encode_native_features(values, physical):
                # Recreate the detached peer view within checkpoint recomputation.
                return self.encode(select_geometry_input(values, counts), physical)
            fg, parameters = (checkpoint(encode_native_features, x, maps, use_reentrant=False)
                              if self.training and not probes else encode_native_features(x, maps))
            out["foreground"] = fg
            out["parameters"] = parameters
            desc, supports, assessments, pooled, probes_raw, alpha_values = [], [], [], [], [], []
            for (feature, scores, local_fg, m, q) in zip(x.split(counts), parameters.split(counts),
                                                        fg.split(counts), mask.split(counts), quality.split(counts), strict=True):
                local_fg = local_fg.sigmoid()
                raw = probabilities(scores)
                p = collapse(raw, grids) if option["collapse"] else raw
                gamma = (m * local_fg * q).detach()
                use = slice(0, 1) if option["ego_only"] else slice(None)
                a, sources, alpha = pool(tuple(v[use] for v in p), gamma[use])
                pooled.append(a)
                support = gamma[use].amax(0)
                if option["embed"]:
                    summary = descriptor(a, grids, sources, local_fg[use], gamma[use])
                    desc.append(embedding_input(summary, a, sources > 0, option["spectrum"]))
                    supports.append(support)
                if option["attention"]:
                    adj = bias(p, m, local_fg, self.scales)
                    assessment, change = fuse(feature, adj, fusion.att.sqrt_dim, diagnostics)
                    assessments.append(assessment)
                    if diagnostics:
                        state.setdefault("attention_change", []).append(float(change))
                if diagnostics:
                    if not self.training or probes:
                        probes_raw.append(dict(raw=raw, input=p, pooled=a, gamma=gamma, alpha=alpha, mask=m))
                    with torch.no_grad():
                        active = sources > 0
                        alpha_values.append(dict(supported_cells=int(active.sum()),
                            support_mass=alpha.sum((1, 2)).tolist(),
                            multi_source=int((sources > 1).sum()),
                            dominated=int((alpha.amax(0) > .9).logical_and(sources > 1).sum()),
                            unstable_direction=int((torch.linalg.vector_norm(estimate(raw[-1], grids[-1], True), dim=-1) < 1e-4).sum())))
            out.update(pooled=pooled, geometry=probes_raw, contributions=alpha_values)
            if option["embed"]:
                state.update(desc=torch.stack(desc), support=torch.stack(supports))
            return torch.stack(assessments) if option["attention"] else original(x, record_len)

        def add_embed(_, args, ups):
            changed, residual = inject(ups, self.embed, state["desc"], state["support"],
                                       .5 if epoch == 2 else 1.)
            if diagnostics:
                out["embed_response"] = response(residual, ups, counts, mask, geometry_targets)
            return changed

        backbone = native.backbone
        fusion = backbone.fuse_modules[0]
        original = fusion.forward
        with ExitStack() as stack:
            if len(vox):
                stack.callback(native.lidar_pillar_vfe.pfn_layers[0].register_forward_pre_hook(reweight).remove)
            stack.callback(native.scatter.register_forward_hook(scatter).remove)
            stack.callback(backbone.register_forward_pre_hook(joint).remove)
            for i, (c, h, w) in enumerate(((128, 100, 352), (256, 50, 176), (512, 25, 88))):
                stack.callback(backbone.blocks[i].register_forward_hook(shape(f"block{i}", (n, c, h, w))).remove)
            if needs_geometry:
                stack.enter_context(patched(fusion, "forward", first))
            if option["embed"]:
                stack.callback(backbone.deblocks[0].register_forward_hook(add_embed).remove)
            def check_head(_, args):
                if tuple(args[0].shape) != (len(counts), 384, 100, 352):
                    raise ValueError("Native shared detection feature layout changed")
            stack.callback(native.cls_head.register_forward_pre_hook(check_head).remove)
            prediction = native(ego)
        for name, channels in (("psm", 2), ("rm", 14)):
            if prediction[name].shape != (len(counts), channels, 100, 352):
                raise ValueError(f"Native head {name} differs")
        out.update(prediction=prediction, attention_change=state.get("attention_change", []))
        return out


def build(hypes, info, cfg, job):
    shared, criterion, _, _ = make_d1(hypes, "D1", info["config"])
    return Model(shared, job, cfg), criterion
