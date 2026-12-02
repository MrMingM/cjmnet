"""Scoped intervention hooks for target reliability, Scatter and the two scale paths."""
from contextlib import contextmanager

import numpy as np


@contextmanager
def installed(module, observer, pre=False):
    handle = (module.register_forward_pre_hook if pre else module.register_forward_hook)(observer)
    try:
        yield
    finally:
        handle.remove()


def lock_target_reliability(runtime, geo, base, candidate, base_slots, candidate_slots):
    torch = runtime.torch
    protected = geo.protected
    def mask(observation, all_slots):
        y, x = observation.coords[:, 2], observation.coords[:, 3]
        rows = protected[y, x]
        ids = np.concatenate([s.ids for s in all_slots])
        return rows, ids[rows]
    a, ids_a = mask(base, base_slots)
    b, ids_b = mask(candidate, candidate_slots)
    if not np.array_equal(ids_a, ids_b) or not np.array_equal(base.coords[a], candidate.coords[b]):
        raise ValueError('D2 cannot align native protected slot identities')

    def lock(_, args, output):
        coords = args[2].cpu().numpy()
        if not np.array_equal(coords, candidate.coords) or not np.array_equal(output['point_valid_mask'].cpu(), candidate.point_valid):
            raise ValueError('D2 live slot alignment changed')
        r = output['point_reliability'].clone()
        mask = torch.from_numpy(b).to(r.device)
        r[mask] = torch.as_tensor(base.points[a, :, 0], device=r.device, dtype=r.dtype)
        if not torch.equal(r[~mask], output['point_reliability'][~mask]):
            raise ValueError('D2 modified reliability outside the protected region')
        return dict(output, point_reliability=r)
    return installed(runtime.model.gspr, lock)


def scatter_background(runtime, geo, region, base, restored):
    torch = runtime.torch
    if (region & geo.protected).any():
        raise ValueError('D3 area overlaps protected Scatter features')

    def swap(_, __, output):
        x = output['spatial_features']
        before = torch.as_tensor(base.maps['scatter'], device=x.device, dtype=x.dtype)
        donor = torch.as_tensor(restored.maps['scatter'], device=x.device, dtype=x.dtype)
        if not torch.equal(x, before) or before.shape != donor.shape:
            raise ValueError('D3 live baseline Scatter is not exact')
        mask = torch.as_tensor(region, device=x.device)
        replacement = torch.where(mask[None, None], donor, before)
        if not torch.equal(replacement[..., ~mask], before[..., ~mask]):
            raise ValueError('D3 touched protected or distant feature cells')
        return dict(output, spatial_features=replacement, spatial_features_3d=replacement.unsqueeze(2))
    return installed(runtime.model.scatter, swap)


def scale_patch(runtime, geo, scale, owners, donor, route):
    torch, backbone = runtime.torch, runtime.model.backbone
    if route == 'fusion':
        layer = backbone.fuse_modules[scale]
    elif route == 'continuation' and scale < len(backbone.blocks)-1:
        layer = backbone.blocks[scale+1]
    else:
        raise ValueError('Scale does not have the requested route')

    def swap(_, args):
        x = args[0]
        a = torch.as_tensor(donor.maps[f'backbone_{scale}'], device=x.device, dtype=x.dtype)
        if x.shape != a.shape:
            raise ValueError('D4 scale inputs are not registered')
        yy, xx = np.indices(x.shape[-2:])
        stride = runtime.strides[scale]
        roi = torch.as_tensor(geo.focus_mask(geo.xy(yy, xx, stride), geo.pad*stride), device=x.device)
        edited = x.clone()
        for i in owners:
            edited[i, :, roi] = a[i, :, roi]
        return (edited, *args[1:])
    return installed(layer, swap, pre=True)
