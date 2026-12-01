"""Observe one representative frame at a time and keep only sufficient statistics."""
from contextlib import ExitStack

import numpy as np


def region_xy(xy, boxes):
    """Point inside any fixed GT bottom-face footprint, in the common ego grid."""
    result = np.zeros(len(xy), dtype=bool)
    for box in boxes[:, :4, :2]:
        candidates = np.flatnonzero(~result & ((xy >= box.min(0)) & (xy <= box.max(0))).all(axis=1))
        delta = xy[candidates, None, :] - box
        edges = np.roll(box, -1, axis=0) - box
        cross = edges[:, 0] * delta[..., 1] - edges[:, 1] * delta[..., 0]
        result[candidates] = (cross >= -1e-6).all(axis=1) | (cross <= 1e-6).all(axis=1)
    return result


def vector_stats(left, right):
    if left.shape != right.shape:
        raise ValueError('Feature comparison requires equal shapes after alignment')
    a, b = left.ravel().astype(np.float64), right.ravel().astype(np.float64)
    delta = a - b
    return dict(elements=a.size, sum_left2=float(np.dot(a, a)), sum_right2=float(np.dot(b, b)),
                sum_difference2=float(np.dot(delta, delta)), dot=float(np.dot(a, b)))


def add_stats(target, value):
    for key, item in value.items():
        target[key] = target.get(key, 0) + item


def metric(stats):
    n = stats['elements']
    a, b = np.sqrt(stats['sum_left2']), np.sqrt(stats['sum_right2'])
    return dict(elements=n, candidate_rms=float(a / np.sqrt(n)) if n else None,
                reference_rms=float(b / np.sqrt(n)) if n else None,
                rms_change=float((a - b) / np.sqrt(n)) if n else None,
                cosine=float(np.clip(stats['dot'] / (a * b), -1, 1)) if a and b else None,
                relative_l2=float(np.sqrt(stats['sum_difference2']) / b) if b else None)


class Observer:
    def __init__(self, model):
        self.model = model
        self.stack = ExitStack()
        self.values = {}
        self.gspr = None

    def _take(self, name, tensor):
        self.values[name] = tensor.detach().cpu().contiguous().numpy()
        if not np.isfinite(self.values[name]).all():
            raise ValueError(f'Nonfinite intermediate feature at {name}')

    def _hook(self, module, call, pre=False):
        create = module.register_forward_pre_hook if pre else module.register_forward_hook
        self.stack.callback(create(call).remove)

    def __enter__(self):
        model = self.model
        self._hook(model.gspr, lambda m, a, out: setattr(self, 'gspr', out))
        self._hook(model.pillar_vfe, lambda m, a, out: self._take('pillar_vfe', out['pillar_features']))
        self._hook(model.scatter, lambda m, a, out: self._take('scatter', out['spatial_features']))
        # Fusion inputs are exactly the single-vehicle maps passed to AttFuse.
        for i, module in enumerate(model.backbone.fuse_modules):
            self._hook(module, lambda m, args, k=i: self._take(f'backbone_scale_{k}', args[0]), pre=True)
            self._hook(module, lambda m, a, out, k=i: self._take(f'attfuse_scale_{k}', out))
        self._hook(model.backbone, lambda m, a, out: self._take('attfuse_decoded', out['spatial_features_2d']))
        self._hook(model.cls_head, lambda m, a, out: self._take('head_classification', out))
        self._hook(model.reg_head, lambda m, a, out: self._take('head_regression', out))
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)


class Comparison:
    def __init__(self, gt, low, size, grid, anchor_xy=None):
        self.gt, self.low, self.size, self.grid = gt, np.asarray(low), np.asarray(size), np.asarray(grid)
        self.anchor_xy = anchor_xy
        self.masks = {}

    def _cell_xy(self, y, x, stride):
        return self.low[:2] + (np.column_stack((x, y)) * stride + 0.5) * self.size[:2]

    def _mask(self, h, w, head):
        key = (h, w, head)
        if key not in self.masks:
            if head:
                if self.anchor_xy is None or self.anchor_xy.shape != (h, w, 2):
                    raise ValueError('Detection head shape disagrees with anchor lattice')
                self.masks[key] = region_xy(self.anchor_xy.reshape(-1, 2), self.gt)
                return self.masks[key]
            if self.grid[0] // w != self.grid[1] // h:
                raise ValueError(f'Cannot align BEV grid {self.grid} to feature map {(h, w)}')
            # Strided odd kernels with symmetric padding are aligned to input index 0.
            stride = self.grid[0] // w
            if stride < 1 or (self.grid[:2] != (w * stride, h * stride)).any():
                raise ValueError(f'Unexpected noninteger feature-map stride {(h, w)}')
            y, x = np.indices((h, w))
            self.masks[key] = region_xy(self._cell_xy(y.ravel(), x.ravel(), stride), self.gt)
        return self.masks[key]

    def _dense(self, a, b, head):
        if a.shape != b.shape or a.ndim != 4:
            raise ValueError(f'Dense maps do not have the same B,C,H,W geometry: {a.shape}, {b.shape}')
        batch, channels, h, w = a.shape
        mask = self._mask(h, w, head)
        a, b = a.reshape(batch, channels, -1), b.reshape(batch, channels, -1)
        stats = {'target': {}, 'background': {}}
        for start in range(0, h * w, 4096):
            stop = start + 4096
            indices = np.arange(start, min(stop, h * w))
            for name, take in (('target', mask[indices]), ('background', ~mask[indices])):
                sel = indices[take]
                add_stats(stats[name], vector_stats(a[..., sel], b[..., sel]))
        return stats

    def _pillars(self, a, b):
        coords_a, features_a = a['coords'], a['features']['pillar_vfe']
        coords_b, features_b = b['coords'], b['features']['pillar_vfe']
        nx, ny, nz = self.grid
        def key(coords):
            agent, z, y, x = coords.T.astype(np.int64)
            return ((agent * nz + z) * ny + y) * nx + x
        ka, kb = key(coords_a), key(coords_b)
        union = np.union1d(ka, kb)
        left = np.zeros((len(union), features_a.shape[1]), dtype=features_a.dtype)
        right = np.zeros_like(left)
        left[np.searchsorted(union, ka)] = features_a
        right[np.searchsorted(union, kb)] = features_b
        mask = region_xy(self._cell_xy(union // nx % ny, union % nx, 1), self.gt)
        return dict(target=vector_stats(left[mask], right[mask]),
                    background=vector_stats(left[~mask], right[~mask]))

    def _points(self, a, b, clean_pair):
        ids, ai, bi = np.intersect1d(a['point_ids'], b['point_ids'], assume_unique=True, return_indices=True)
        if clean_pair:
            keep = (a['origins'][ai] == 0) & (b['origins'][bi] == 0)
            ai, bi, ids = ai[keep], bi[keep], ids[keep]
        mask = region_xy(a['point_xy'][ai], self.gt)
        result = {}
        for k, name in enumerate(('gspr_reliability', 'gspr_uncertainty')):
            x, y = a['point_values'][ai, k], b['point_values'][bi, k]
            result[name] = dict(target=vector_stats(x[mask], y[mask]), background=vector_stats(x[~mask], y[~mask]))
        return result, dict(matched=int(len(ids)), candidate=len(a['point_ids']), reference=len(b['point_ids']))

    def compare(self, candidate, reference, clean_pair=False):
        stats, support = self._points(candidate, reference, clean_pair)
        for name, value in candidate['features'].items():
            stats[name] = (self._pillars(candidate, reference) if name == 'pillar_vfe'
                           else self._dense(value, reference['features'][name], name.startswith('head_')))
        return dict(stages=stats, point_support=support)
