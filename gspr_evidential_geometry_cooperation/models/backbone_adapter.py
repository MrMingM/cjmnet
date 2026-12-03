"""Register per-instance adapters while retaining the official model and heads."""
from contextlib import ExitStack

import numpy as np
import torch
from torch.nn import functional as F

from .complementary_assembly import Assembly, aligned_grid, complementary, pooled_injection_ratio, source_grids, write_ego
from .degradation_encoder import DegenerationEncoder, centroid, fixed_bn, masses, masked_pool, valid_pfn


def source_origins(poses):
    from shared_weather_benchmark.geometry import inverse, pose_matrix

    origins = []
    for frame in poses:
        if torch.is_tensor(frame):
            frame = frame.detach().cpu().numpy()
        else:
            frame = [p.detach().cpu().numpy() if torch.is_tensor(p) else p for p in frame]
        reference = np.asarray(inverse(pose_matrix(frame[0])))
        origins.extend((reference @ np.asarray(pose_matrix(p)))[:3, 3] for p in frame)
    return np.asarray(origins)


def add_modules(model, variant):
    with torch.random.fork_rng(devices=[]):
        if variant in ('T1', 'T3'):
            model.add_module('gec_degradation', DegenerationEncoder())
        if variant in ('T2', 'T3'):
            first = model.backbone.blocks[0]
            channels = next(x.out_channels for x in first.modules() if isinstance(x, torch.nn.Conv2d))
            model.add_module('gec_assembly', Assembly(channels))


def pfn_full(layer, inputs):
    rows = torch.cat([layer.linear(rows) for rows in inputs.split(layer.part)])
    return F.relu(fixed_bn(layer.norm, rows.transpose(1, 2)).transpose(1, 2) if layer.use_norm else rows)


class Adapter:
    def __init__(self, model, *, origins=None, point_rule=None, center_rule=None, pool=None, moments=None,
                 feedback=None, gain=0., seed=0, train_variant=None, switches=(), trace=False, reference=None):
        self.model, self.origins, self.point_rule, self.center_rule = model, origins, point_rule, center_rule
        self.pool, self.moments, self.feedback, self.gain, self.seed = pool, moments, feedback, gain, seed
        self.train_variant, self.switches, self.trace = train_variant, set(switches), trace
        self.degrade = getattr(model, 'gec_degradation', None) if train_variant else None
        self.assembly = getattr(model, 'gec_assembly', None) if train_variant else None
        self.snapshot = {}
        self.reference = reference or {}
        self.samples = {}
        self.layer_calls = {}
        self.stack = ExitStack()

    def __enter__(self):
        model = self.model
        self.pfn, = model.pillar_vfe.pfn_layers
        if not self.pfn.last_vfe or not model.pillar_vfe.use_absolute_xyz or model.backbone.compress:
            raise ValueError('Unregistered official PFN or compressed backbone')
        try:
            if self.origins is None and self.degrade:
                self.stack.callback(model.register_forward_pre_hook(self._batch).remove)
            self.stack.callback(model.pillar_vfe.register_forward_pre_hook(self._raw).remove)
            if self.point_rule or self.center_rule or self.degrade:
                # Registered after the original GSPR/PFN hook, which remains active.
                self.stack.callback(self.pfn.register_forward_pre_hook(self._pfn_input).remove)
            if self.pool or self.degrade:
                original = self.pfn.forward
                self.pfn.forward = lambda x: self._pool(original, x)
                self.stack.callback(setattr, self.pfn, 'forward', original)
            if self.trace:
                self._observers()
            if self.assembly or self.feedback:
                backbone = model.backbone
                self.stack.callback(backbone.register_forward_pre_hook(self._backbone).remove)
                self.stack.callback(backbone.fuse_modules[0].register_forward_hook(self._fusion).remove)
                self.stack.callback(backbone.blocks[1].register_forward_pre_hook(self._inject).remove)
                if self.assembly:
                    for fusion in backbone.fuse_modules[1:]:
                        self.stack.callback(fusion.register_forward_hook(self._deduplicate).remove)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *args):
        self.stack.__exit__(*args)

    def _batch(self, _, args):
        # Stage 2 supplies the official collated LiDAR poses in Train.
        self.origins = source_origins(args[0]['lidar_pose'])

    def _raw(self, _, args):
        self.voxels = args[0]
        self.output = self.model._point_outputs
        self.xyz = self.voxels['voxel_features']
        self.valid = self.output['point_valid_mask']
        self.br, self.bn, self.u = masses(self.output['point_evidence'], self.valid)
        self.r = self.output['point_reliability']
        self.effective_w = self.r
        self.floor = self.model.gspr.reliability_floor
        self.snapshot.clear()
        self.samples.clear()
        self.layer_calls.clear()
        r0 = torch.where(self.valid, self.floor+(1-self.floor)*(self.br+.5*self.u), 0.)
        if self.trace and not torch.allclose(r0, self.r, atol=2e-7, rtol=2e-7):
            raise ValueError('eta=0.5 is not equivalent to the native GSPR weights')

    def distance(self):
        if self.origins is None:
            raise ValueError('Source sensor positions required for source-vehicle range')
        coords = self.voxels['voxel_coords'][:, 0].long()
        locations = torch.as_tensor(self.origins, dtype=self.xyz.dtype, device=self.xyz.device)[coords]
        return torch.linalg.vector_norm(self.xyz[..., :3]-locations[:, None], dim=-1)

    def _pfn_input(self, _, args):
        x, = args
        if self.center_rule or self.degrade and 'center' not in self.switches:
            mean = centroid(self.xyz[..., :3], self.valid)
            weights, scale = (self.center_rule(self), 1.) if self.center_rule else (self.r, self.degrade.center_logit.sigmoid())
            weighted = centroid(self.xyz[..., :3], self.valid, weights)
            shift = scale*(mean-weighted)*self.r[..., None]
            x = torch.cat((x[..., :4], x[..., 4:7]+shift, x[..., 7:]), dim=-1)
            if self.trace:
                self.snapshot['center_shift_norm'] = float(torch.linalg.vector_norm(mean-weighted, dim=-1).mean())
        if self.point_rule or self.degrade and 'uncertainty' not in self.switches:
            w = (self.point_rule(self) if self.point_rule else
                 self.degrade.weight(self.br, self.bn, self.u, self.distance(), self.xyz, self.valid, self.floor))
            self.effective_w = w
            # The original hook already applied r. Its positive floor makes
            # this scaling exact on the valid support and safe on padding.
            r = torch.where(self.valid, self.r, 1.)
            x = x * torch.where(self.valid, w/r, 0.)[..., None]
            if self.trace:
                self.snapshot['weight_gain'] = float((w-self.r).sum())
        return (x,)

    def _pool(self, original, inputs):
        if self.pool == 'masked':
            return masked_pool(pfn_full(self.pfn, inputs), self.valid)
        if self.pool in ('valid', 'calibrated'):
            return valid_pfn(self.pfn, inputs, self.valid, self.moments)
        baseline = original(inputs)
        if self.degrade and 'calibration' not in self.switches:
            alternative = valid_pfn(self.pfn, inputs, self.valid)
            return self.degrade.calibrate(baseline, alternative, self.valid, self.br, self.u)
        return baseline

    def _stat(self, name, data):
        count = self.layer_calls.get(name, 0)
        self.layer_calls[name] = count+1
        if count:
            name = f'{name}[{count}]'
        x = data.detach().float()
        if not torch.isfinite(x).all():
            raise ValueError(f'Nonfinite observation at {name}')
        row = dict(n=x.numel(), sum=float(x.sum()), sum_sq=float(x.square().sum()))
        if x.numel():
            indices = torch.linspace(0, x.numel()-1, min(2048, x.numel()), dtype=torch.int64, device=x.device)
            sampled = x.reshape(-1)[indices].cpu()
            self.samples[name] = (x.numel(), sampled)
            if name in self.reference and self.reference[name][0] == x.numel():
                diff = sampled-self.reference[name][1]
                row.update(sampled_pairs=len(diff), paired_rms=float(diff.square().mean().sqrt()), paired_max=float(diff.abs().max()))
        self.snapshot[name] = row

    def _observers(self):
        model = self.model
        hooks = [('PFN_linear', self.pfn.linear), ('PFN_pool', self.pfn), ('head', model.cls_head)]
        hooks += [(f'backbone_{i}', m) for i, m in enumerate(model.backbone.blocks)]
        for name, layer in hooks:
            self.stack.callback(layer.register_forward_hook(lambda _, a, out, name=name: self._stat(name, out)).remove)
        if self.pfn.use_norm:
            self.stack.callback(self.pfn.norm.register_forward_hook(lambda _, a, out: self._stat('PFN_BN', out)).remove)
        self.stack.callback(model.scatter.register_forward_hook(lambda _, a, out: self._stat('Scatter', out['spatial_features'])).remove)

    def _backbone(self, _, args):
        data, = args
        self.spatial, self.record = data['spatial_features'], data['record_len']
        self.starts = torch.cat((self.record.new_zeros(1), self.record.cumsum(0)[:-1])).long()
        if self.record.sum() != len(self.spatial) or (self.record < 1).any():
            raise ValueError('Invalid actual backbone record_len')
        count = self.valid.sum(1).clamp_min(1)
        support = ((self.xyz[..., :3]-centroid(self.xyz[..., :3], self.valid)).square().sum(-1)*self.valid).amax(1).sqrt().clamp(0, 1)
        # Frozen D4 retains its original reliability and uncertainty evidence.
        weight, exclusion = (self.effective_w, self.bn) if self.assembly else (self.r, self.u)
        stats = torch.stack((self.valid.any(1).float(), weight.sum(1)/count, exclusion.sum(1)/count, support), 1)
        self.evidence = source_grids(self.voxels['voxel_coords'], stats, self.spatial.shape[-2:], len(self.spatial))
        self.feedback_delta, self.lineage = [], []
        self.direct_ego = None

    def _fusion(self, module, args, fused):
        x, record = args
        if self.gain == 0 and not self.assembly:
            return fused
        if self.assembly is not None and 'assembly' in self.switches:
            return fused
        e = aligned_grid(self.evidence, x)
        if len(fused) != len(record):
            raise ValueError('Native first-scale fusion lost batch axis')
        dims = record.tolist()
        random = torch.Generator(device=x.device).manual_seed(self.seed)
        native_bytes = int(x[0].numel()*x.element_size()*sum(n-1 for n in dims))
        traffic = dict(original_feature_bytes=native_bytes, materialized_peer_feature_bytes=native_bytes,
                       extra_feature_bytes=0, mask_bytes=0, evidence_bytes=0, extra_feature_values=0,
                       repeat_source_cells=0, modified_cells=0, delta_sq=0., measured_wire_bytes=None)
        for i, (features, grid) in enumerate(zip(x.split(dims), e.split(dims), strict=True)):
            delta, w = complementary(features, grid)
            plain = fused[i] - features[0]
            evidence_cells = grid[1:, :1] > 0
            if self.assembly:
                if 'complement' in self.switches:
                    occupied = evidence_cells.any(0)
                    delta = plain * occupied
                    native_scores = (features.detach() * features[0].detach()).sum(1, keepdim=True) / module.att.sqrt_dim
                    w = native_scores.softmax(0)[1:] * occupied
                delta = self.assembly(delta)
            elif self.feedback in ('plain', 'residual'):
                delta, w = plain, evidence_cells.float()
            elif self.feedback == 'matched':
                ordinary = plain * (w > 0).any(0)
                delta = ordinary * (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(ordinary).clamp_min(1e-12))
            elif self.feedback == 'occupied':
                reliable = (grid[:, :1] > 0) & (grid[:, 1:2] >= .65)
                delta, w = plain * reliable.any(0) * evidence_cells.any(0), evidence_cells.float()
            elif self.feedback == 'random':
                # Permute placements, holding both the residual vector set and norm constant.
                flat = delta.flatten(1)
                delta = flat[:, torch.randperm(flat.shape[1], generator=random, device=x.device)].reshape_as(delta)
                w = torch.zeros_like(w)
            if len(features) == 1:
                delta = torch.zeros_like(delta)
            if not self.assembly:
                delta = self.gain * delta
            selected = w[:, 0] > 0
            changed = delta.detach().ne(0).any(0)
            traffic['modified_cells'] += int(changed.sum())
            traffic['repeat_source_cells'] += int(selected.sum())
            traffic['delta_sq'] += float(delta.detach().float().square().sum())
            traffic['mask_bytes'] += (selected.numel()+7)//8
            traffic['evidence_bytes'] += grid[1:].numel()*grid.element_size()
            traffic['extra_feature_values'] += int(selected.sum())*delta.shape[0]
            traffic['extra_feature_bytes'] += int(selected.sum())*delta.shape[0]*delta.element_size()
            self.feedback_delta.append(delta)
            if self.assembly:
                # Track the gated source mixture, before the learned projection.
                ratio = self.assembly.gate.sigmoid().detach() * w[:, 0].detach()
                self.lineage.append(ratio.clamp(0, .95) * changed)
        self.snapshot['communication'] = traffic
        if self.feedback == 'plain':
            self.direct_ego = fused
        if self.feedback == 'branch' or 'feedback' in self.switches:
            return fused + torch.stack(self.feedback_delta)
        return fused

    def _inject(self, _, args):
        if not self.feedback_delta or self.feedback == 'branch' or 'feedback' in self.switches:
            return args
        x, = args
        if self.direct_ego is not None:
            use = torch.where((self.record > 1)[:, None, None, None], self.direct_ego, x[self.starts])
            return (x.index_copy(0, self.starts, use),)
        replacements = [state+delta for state, delta in zip(x[self.starts], self.feedback_delta, strict=True)]
        return (write_ego(x, self.starts, replacements),)

    def _deduplicate(self, module, args, output):
        if not self.lineage or self.switches.intersection(('feedback', 'assembly', 'deduplicate')):
            return output
        x, record = args
        result = []
        for group, original, lineage in zip(x.split(record.tolist()), output, self.lineage, strict=True):
            h, w = group.shape[-2:]
            if not bool(lineage.any()):
                result.append(original)
                continue
            ratio = pooled_injection_ratio(lineage.float(), (h, w))
            cells = (ratio > 0).any(0).flatten()
            tokens = group.flatten(2).permute(2, 0, 1)[cells]
            score = torch.bmm(tokens[:, :1], tokens.transpose(1, 2)) / module.att.sqrt_dim
            prior = torch.log1p(-ratio.flatten(1).T[cells]).to(score.dtype)
            score = torch.cat((score[:, :, :1], score[:, :, 1:] + prior[:, None]), -1)
            fused = torch.bmm(score.softmax(-1), tokens).squeeze(1)
            corrected = original.flatten(1).clone()
            corrected[:, cells] = fused.T
            result.append(corrected.reshape(-1, h, w))
        return torch.stack(result)
