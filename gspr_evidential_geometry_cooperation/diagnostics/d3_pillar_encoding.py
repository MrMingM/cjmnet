"""Frozen centroid, padding competition, and Train-only moment probes."""
import numpy as np

from ..models.degradation_encoder import centroid


def shuffled(adapter, seed):
    import torch

    generator = torch.Generator(device=adapter.r.device).manual_seed(seed)
    priority = torch.rand(adapter.r.shape, device=adapter.r.device, generator=generator)
    order = priority.masked_fill(~adapter.valid, 2).argsort(dim=1)
    return adapter.r.gather(1, order)


def centroid_summary(adapter, tags):
    import torch

    labels = torch.as_tensor(tags, device=adapter.valid.device)
    valid = adapter.valid
    xyz = adapter.xyz[..., :3]
    clean = (labels == 0) & valid
    has_clean = clean.any(1)
    count = valid.sum(1)
    ideal = centroid(xyz, valid, clean.float())
    base = torch.linalg.vector_norm(centroid(xyz, valid)-ideal, dim=-1).squeeze(1)
    weighted = torch.linalg.vector_norm(centroid(xyz, valid, adapter.r)-ideal, dim=-1).squeeze(1)
    shift = torch.linalg.vector_norm(centroid(xyz, valid, adapter.r)-centroid(xyz, valid), dim=-1).squeeze(1)
    cohorts = [('single', count == 1), ('multi', count > 1), ('mixed', (labels == 1).any(1) & has_clean)]
    return {name: dict(pillars=int(use.sum()), original_error_sum=float(base[use].sum()),
                       weighted_error_sum=float(weighted[use].sum()),
                       ret_points=int(clean[use].sum()), retained_geometry_shift_sum=float((shift*clean.sum(1))[use].sum()))
            for name, group in cohorts for use in (group & has_clean,)}


def padding_wins(normalized, valid):
    values = normalized.detach().relu()
    best_real = values.masked_fill(~valid[..., None], -float('inf')).amax(1)
    best_pad = values.masked_fill(valid[..., None], -float('inf')).amax(1)
    density = valid.sum(1)
    result = {}
    for n in density.unique().tolist():
        keep = density == n
        result[str(n)] = dict(channels=int(best_real[keep].numel()),
            padding_tied_or_won=int((best_pad[keep] >= best_real[keep]).sum()),
            padding_strictly_won=int((best_pad[keep] > best_real[keep]).sum()))
    return result


def calibrate(runtime, dataset, count, context):
    import torch
    from opencood.tools import train_utils
    from checkpoint import seed

    seed(20261017)
    result = []
    model = runtime.model
    model.eval()
    marker = np.linspace(0, len(dataset)-1, count, dtype=int)
    with torch.inference_mode(), context as adapter:
        def moments(_, args):
            inputs, = args
            x = adapter.pfn.linear(inputs[adapter.valid]).double()
            result.append((len(x), x.sum(0), x.square().sum(0)))

        handle = adapter.pfn.register_forward_pre_hook(moments)
        try:
            for batch in np.array_split(marker, max(1, count//8)):
                native, _, _ = dataset.collate([dataset[int(i)] for i in batch])
                model(train_utils.to_device(native, runtime.device)['ego'])
        finally:
            handle.remove()
    n = sum(x[0] for x in result)
    if n < 2 or not adapter.pfn.use_norm:
        raise ValueError('Independent valid-slot BN Train calibration has insufficient samples')
    mean = sum(x[1] for x in result)/n
    var = (sum(x[2] for x in result)/n-mean.square()).clamp_min(0)
    return (mean.float(), var.float()), dict(indices=marker.tolist(), slots=n, mean=mean.tolist(), population_variance=var.tolist())
