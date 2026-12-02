"""Read the actual branch boundaries without changing the frozen forward."""
from contextlib import ExitStack

import numpy as np


class Observer:
    def __init__(self, runtime, geo, post):
        self.rt, self.geo = runtime, geo
        self.anchors = post['anchor_box'][:, :, 0, :2].cpu().numpy()
        self.stack = ExitStack()
        self.maps, self.attention = {}, {}
        self.coords = None

    def _arr(self, value, name):
        view = value.detach().cpu().contiguous().numpy()
        if not np.isfinite(view).all():
            raise ValueError(f'Nonfinite feature at {name}')
        return view

    def _map(self, name, tensor):
        self.maps[name] = self._arr(tensor, name)

    def _gspr(self, _, args, result):
        self.coords = args[2].detach().cpu().numpy().copy()
        self.point_valid = result['point_valid_mask'].cpu().numpy()
        self.points = np.stack([self._arr(result[k], k) for k in ('point_reliability', 'point_uncertainty')], axis=-1)

    def _attention(self, scale, module, args, output):
        torch = self.rt.torch
        q, k, v = args
        pre = self.maps[f'backbone_{scale}']
        stride = self.rt.strides[scale]
        y, x = np.indices(pre.shape[-2:])
        mask = self.geo.focus_mask(self.geo.xy(y, x, stride), self.geo.pad*stride).ravel()
        slices = torch.from_numpy(np.flatnonzero(mask)).to(q.device)
        weights = (torch.bmm(q[slices, :1], k[slices].transpose(1, 2)) / module.sqrt_dim).softmax(-1)
        by = self._arr(weights.squeeze(1), 'attention weights')
        if by.size and not torch.allclose(torch.bmm(weights, v[slices]), output[slices, :1], atol=2e-5, rtol=2e-5):
            raise ValueError('Attention weights do not replay the live ego attention output')
        self.attention[str(scale)] = dict(target_cells=len(by), vehicles=by.shape[1],
            ego_query_rms=float(np.sqrt(np.mean(pre[0, :, mask.reshape(pre.shape[-2:])]**2))) if mask.any() else None,
            weight_mean=by.mean(0).tolist() if len(by) else None,
            entropy_mean=float(-(by*np.log(np.maximum(by, 1e-12))).sum(1).mean()) if len(by) else None,
            histogram=[np.histogram(by[:, i], bins=np.linspace(0, 1, 11))[0].tolist() for i in range(by.shape[1])])

    def __enter__(self):
        model = self.rt.model
        self.stack.callback(model.gspr.register_forward_hook(self._gspr).remove)
        self.stack.callback(model.pillar_vfe.register_forward_hook(
            lambda m, a, out: self._map('pillar_vfe', out['pillar_features'])).remove)
        self.stack.callback(model.scatter.register_forward_hook(
            lambda m, a, out: self._map('scatter', out['spatial_features'])).remove)
        for i, layer in enumerate(model.backbone.fuse_modules):
            self.stack.callback(layer.register_forward_pre_hook(
                lambda m, args, k=i: self._map(f'backbone_{k}', args[0])).remove)
            self.stack.callback(layer.register_forward_hook(
                lambda m, a, out, k=i: self._map(f'attfusion_{k}', out)).remove)
            self.stack.callback(layer.att.register_forward_hook(
                lambda m, a, out, k=i: self._attention(k, m, a, out)).remove)
        self.stack.callback(model.backbone.register_forward_hook(
            lambda m, a, out: self._map('fusion_final', out['spatial_features_2d'])).remove)
        self.stack.callback(model.cls_head.register_forward_hook(lambda m, a, out: self._map('head_cls', out)).remove)
        self.stack.callback(model.reg_head.register_forward_hook(lambda m, a, out: self._map('head_reg', out)).remove)
        return self

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)

    def capture_empty(self, grid, weights):
        dtype = np.float32
        self.coords = np.empty((0, 4), dtype=np.int32)
        self.point_valid = np.empty((0, weights.shape[1]), dtype=bool)
        self.points = np.empty((0, weights.shape[1], 2), dtype=dtype)
        self.maps['pillar_vfe'] = np.empty((0, grid.shape[1]), dtype=dtype)
        self._map('scatter', grid)


def channel_stats(a, b, epsilon, threshold):
    """Columns are channels and rows are registered spatial cells or slots."""
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('Feature matrices differ after coordinate alignment')
    a, b = a.astype(np.float64), b.astype(np.float64)
    delta = a - b
    left, right = np.linalg.norm(a), np.linalg.norm(b)
    mean = np.abs(delta).mean(0) if len(a) else np.zeros(a.shape[1])
    return dict(cells=len(a), relative_l2=float(np.linalg.norm(delta)/(right+epsilon)) if len(a) else None,
                cosine=float(np.clip(np.sum(a*b)/(left*right), -1, 1)) if left > epsilon and right > epsilon else None,
                candidate_rms=float(left/np.sqrt(a.size)) if a.size else None,
                reference_rms=float(right/np.sqrt(b.size)) if b.size else None,
                difference_rms=float(np.sqrt(np.mean(delta**2))) if a.size else None,
                near_zero_reference_cells=int(np.sum(np.linalg.norm(b, axis=1) <= epsilon)),
                changed_cells=int(np.sum(np.linalg.norm(delta, axis=1) > threshold*np.sqrt(a.shape[1]))),
                channel_mean_absolute_change=mean.tolist())


def compare(candidate, ref, geo, strides, changed, cfg, candidate_slots=None, reference_slots=None):
    from scipy.ndimage import distance_transform_edt

    eps, threshold = cfg['feature_eps'], cfg['feature_change_rms']
    shape = geo.protected.shape
    def maps(run):
        coords = run.coords
        a, _, y, x = coords.T.astype(np.int64)
        n = run.maps['scatter'].shape[0]
        data = dict(run.maps)
        vfe = run.maps['pillar_vfe']
        dense = np.zeros((n, vfe.shape[1], *shape), dtype=np.float32)
        dense[a, :, y, x] = vfe
        data['pillar_vfe'] = dense
        means = (run.points * run.point_valid[..., None]).sum(1) / run.point_valid.sum(1).clip(1)[:, None]
        point = np.zeros((n, 2, *shape), dtype=np.float32)
        point[a, :, y, x] = means
        data['gspr_pillar_mean'] = point
        return data
    left, right = maps(candidate), maps(ref)
    base_rings = cfg['propagation_edges_m']
    per_agent = [distance_transform_edt(~mask, sampling=geo.step[:2][::-1]) if mask.any()
                 else np.full(shape, np.inf) for mask in changed]
    joint = np.min(per_agent, axis=0)
    result = dict(layers={}, attention_candidate=candidate.attention, attention_reference=ref.attention)
    for name, a in left.items():
        b = right[name]
        if a.shape != b.shape or a.ndim != 4:
            raise ValueError(f'Unregistered feature shape at {name}')
        n, c, h, w = a.shape
        stride = shape[0] // h
        if (h*stride, w*stride) != shape:
            raise ValueError(f'Unexpected feature stride at {name}')
        if name.startswith(('backbone_', 'attfusion_')) and strides[int(name.rsplit('_', 1)[1])] != stride:
            raise ValueError(f'Observed feature window does not match the official stride: {name}')
        yy, xx = np.indices((h, w))
        xy = candidate.anchors if name.startswith('head_') else geo.xy(yy, xx, stride)
        target = geo.focus_mask(xy, geo.pad*stride)
        item = []
        # Single-agent feature maps have one row per vehicle before fusion, fused maps have one ego row.
        single = name.startswith(('backbone_', 'gspr_', 'pillar_', 'scatter'))
        for i in range(n):
            ac, bc = a[i], b[i]
            roles = 'ego' if single and i == 0 else ('peer' if single else 'fused')
            step = channel_stats(ac[:, target].T, bc[:, target].T, eps, threshold)
            difference = np.zeros((h, w), dtype=np.float32)
            reference = np.zeros_like(difference)
            for j in range(0, c, 16):
                difference += np.square(ac[j:j+16] - bc[j:j+16]).sum(0)
                reference += np.square(bc[j:j+16]).sum(0)
            diff = difference > threshold**2*c
            distance = (per_agent[i] if single else joint)[::stride, ::stride]
            finite = np.isfinite(distance)
            observed = distance[diff & finite]
            ring = np.searchsorted(base_rings[1:], distance.ravel(), side='right')
            item.append(dict(agent=i if single else None, role=roles, target=step,
                background_rms=float(np.sqrt(difference[~target].sum(dtype=float) / (c*(~target).sum()))) if (~target).any() else None,
                background_near_zero_reference_cells=int(((reference <= eps**2) & ~target).sum()),
                changed_total=int(diff.sum()), changed_without_directly_edited_vehicle=int(np.sum(diff & ~finite)),
                spread_distance_p90_m=float(np.quantile(observed, .9)) if len(observed) else None,
                spread_distance_max_m=float(observed.max()) if len(observed) else None,
                distance_bin_cells=np.bincount(ring[finite.ravel()], minlength=len(base_rings)).tolist(),
                distance_bin_changed=np.bincount(ring[(diff & finite).ravel()], minlength=len(base_rings)).tolist()))
        result['layers'][name] = item
    if candidate_slots is not None and reference_slots is not None:
        def point_records(observer, slots):
            y, x = observer.coords[:, 2], observer.coords[:, 3]
            target = geo.focus_mask(geo.xy(y, x, 1), geo.pad)
            selected = observer.point_valid & target[:, None]
            ids = np.concatenate([np.where(s.ids >= 0, s.ids + (i << 40), -1) for i, s in enumerate(slots)])
            if not np.array_equal(ids >= 0, observer.point_valid):
                raise ValueError('GSPR valid mask changed the native slot support')
            return ids[selected], observer.points[selected]
        ai, ap = point_records(candidate, candidate_slots)
        bi, bp = point_records(ref, reference_slots)
        _, a, b = np.intersect1d(ai, bi, assume_unique=True, return_indices=True)
        result['gspr_matched_target_points'] = channel_stats(ap[a], bp[b], eps, threshold)
    return result
