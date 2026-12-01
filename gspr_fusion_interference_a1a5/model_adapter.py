"""Cache native single-car features and verify replay against full frozen B0."""
from contextlib import contextmanager
from functools import partial
from time import perf_counter

from .fusion_interventions import Fusion
from .reference.common import array_sha
from .reference.evaluate import postprocess
from .reference.model_adapter import Runtime as FrozenRuntime


def heads_only(row):
    return {k: row[k] for k in ('psm', 'rm')}


def tensor_hashes(row):
    return {k: array_sha(v.cpu().numpy()) for k, v in row.items()}


def require_predictions(a, b):
    keys = ('boxes', 'scores', 'matches', 'targets')
    if any(a.get(k) != b.get(k) for k in keys):
        raise ValueError('Cached replay and full model differ at native detection or assignment')


class Runtime(FrozenRuntime):
    def empty_forward(self, data):
        raw = super().empty_forward(data)
        self.latest_heads = heads_only(raw)
        return raw

    @contextmanager
    def capture(self, layers, base=None, maps=None):
        handles = []

        def fuse(i, module, args, output):
            x, record_len = args
            if record_len.tolist() != [len(x)] or output.shape != (1, *x.shape[1:]):
                raise ValueError('Unexpected live AttFuse batch, roster or BEV shape')
            if base is None:
                layers[i] = Fusion(x, output, module.att.sqrt_dim)
            else:
                if not self.torch.equal(x, base[i].x) or not self.torch.equal(output, base[i].output):
                    raise ValueError('A fusion edit modified native single-car features flowing to another scale')
                layers[i] = True
                return maps[i]
            return None

        def raw(_, __, output):
            self.latest_heads = heads_only(output)

        try:
            handles.append(self.model.register_forward_hook(raw))
            for i, module in enumerate(self.model.backbone.fuse_modules):
                handles.append(module.register_forward_hook(partial(fuse, i)))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def replay_heads(self, maps):
        backbone = self.model.backbone
        if len(backbone.deblocks) not in (len(maps), len(maps)+1):
            raise ValueError('Unexpected number of native upsampling blocks')
        z = self.torch.cat([layer(value) for layer, value in zip(backbone.deblocks, maps)], dim=1)
        if len(backbone.deblocks) > len(maps):
            z = backbone.deblocks[-1](z)
        return dict(psm=self.model.cls_head(z), rm=self.model.reg_head(z))

    def require_heads(self, actual, expected):
        if not all(self.torch.equal(actual[k], expected[k]) for k in ('psm', 'rm')):
            raise ValueError('Cached attention replay does not reproduce both native head tensors exactly')

    def baseline(self, dataset, sample, *, verify_full=False, trace=True):
        by_scale = {}
        row = self.infer(dataset, sample, sample['slots'], hooks=(self.capture(by_scale),),
                         candidate_trace=trace, fingerprint=True)
        layers = [by_scale[i] for i in range(len(self.strides))]
        with self.torch.inference_mode():
            self.require_heads(self.replay_heads([x.output for x in layers]), self.latest_heads)
        if verify_full:
            base = self.infer(dataset, sample, sample['slots'], candidate_trace=trace, fingerprint=True)
            require_predictions(row, base)
            if row['tensor_hashes'] != base['tensor_hashes']:
                raise ValueError('Observation hooks changed the unmodified model')
            native_eligible = (all(not s.fallback and len(v.features['voxel_coords']) > 0
                                   for s, v in zip(sample['scans'], sample['slots'], strict=True))
                               and sum(len(v.ids) for v in sample['slots']) > 1)
            if native_eligible:
                original = dataset.read_frame(sample['index'], sample['weather'], audited=False)
                if any(not v.equal(original['processed_lidar'][k]) for k, v in sample['ego']['processed_lidar'].items()):
                    raise ValueError('Audited official loader differs from the unobserved loader')
                native = self.infer(dataset, {**sample, 'ego': original}, sample['slots'], candidate_trace=trace, fingerprint=True, native=True)
                require_predictions(row, native)
                if row['tensor_hashes'] != native['tensor_hashes']:
                    raise ValueError('Reconstructed physical slots changed original unmodified prediction')
            row['engineering'] = dict(exact_native_replay=True, exact_unmodified_forward=True,
                                      native_without_placeholder_verified=native_eligible)
        return row, layers

    def intervention(self, dataset, sample, operator, plans, layers, *, verify_full=False):
        with self.torch.inference_mode():
            start = perf_counter()
            maps, stats = [], {}
            for i, (layer, stride) in enumerate(zip(layers, self.strides, strict=True)):
                out, info = layer.edit(operator, plans[i]) if i in plans else (layer.output, None)
                maps.append(out)
                if info is not None:
                    stats[str(stride)] = info
            heads = self.replay_heads(maps)
            if not all(self.torch.isfinite(v).all() for v in heads.values()):
                raise ValueError('Nonfinite replay heads')
            self.torch.cuda.synchronize()
            elapsed = perf_counter() - start
            post = {k: sample['ego'][k].to(self.device) for k in ('anchor_box', 'transformation_matrix')}
            row = postprocess(dataset.models['clean'].post_processor, post, heads, sample['fixed'], sample['corners'])
            row.update(forward_seconds=elapsed, attention=stats, tensor_hashes=tensor_hashes(heads))
        if verify_full:
            visited = {}
            full = self.infer(dataset, sample, sample['slots'], hooks=(self.capture(visited, layers, maps),), fingerprint=True)
            if len(visited) != len(layers) or any(row['tensor_hashes'][k] != full['tensor_hashes'][k] for k in heads):
                raise ValueError('Edited replay disagrees with the full frozen model forward')
            require_predictions(row, full)
        return row
