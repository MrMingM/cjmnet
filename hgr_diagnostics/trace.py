"""Read the original A1 locals from its own chunk and reduce them in place."""
import ast
from contextlib import contextmanager
import inspect
import sys
import textwrap
from types import MethodType

import numpy as np

from hgr_diagnostics.common import CFG


@contextmanager
def cpu_a1_log_histograms(model):
    """Move only the four detached, list-valued A1 log histograms to CPU."""
    import torch
    if not torch.are_deterministic_algorithms_enabled():
        yield
        return

    original_histc = torch.histc
    logging_functions = {type(model).forward.__code__, type(model.ggca).forward.__code__}

    def histc(tensor, *args, **kwargs):
        if sys._getframe(1).f_code in logging_functions and tensor.device.type == "cuda":
            if kwargs.get("out") is not None:
                raise ValueError("Expected a read-only A1 histogram")
            tensor = tensor.detach().cpu()
        return original_histc(tensor, *args, **kwargs)

    torch.histc = histc
    try:
        yield
    finally:
        torch.histc = original_histc


def geometry(rel, mask, attention, query_prior, neighbor_prior, messages, valid):
    import torch
    horizontal = rel[..., :2].square().sum(-1).sqrt()
    vertical = rel[..., 2].abs()
    pair = (query_prior[..., None] * neighbor_prior).sqrt()
    weights = torch.stack((mask, attention * mask, pair * mask), dim=1)
    halves = []
    for values, edges in ((horizontal, CFG["horizontal_edges_m"]), (vertical, CFG["vertical_edges_m"])):
        bins = (values[..., None] >= values.new_tensor(edges)).sum(-1)
        hist = torch.stack([(weights * (bins == i)[:, None]).sum((-1, -2)) for i in range(4)], dim=-1)
        halves.append(hist / hist.sum(-1, keepdim=True).clamp_min(1e-12))
    hist = torch.cat(halves, dim=-1)
    enough = (valid.sum(1) >= CFG["minimum_geometry_points"]) & mask.any((1, 2))
    validity = enough[:, None] & (hist.sum(-1) > 0)
    count = valid.sum(1, keepdim=True).clamp_min(1)
    mean = (messages * valid[..., None]).sum(1) / count
    std = (((messages - mean[:, None]).square() * valid[..., None]).sum(1) / count).sqrt()
    return hist, torch.cat((mean, std), dim=1), torch.cat((validity, enough[:, None]), dim=1)


def _chunk_with_observer(chunk, collect):
    # The caller first verifies the original file hash. Only one expression is inserted,
    # before its original return, against the original function's globals.
    tree = ast.parse(textwrap.dedent(inspect.getsource(chunk)))
    function, = tree.body
    last = function.body[-1]
    if not isinstance(last, ast.Return) or ast.unparse(last.value) != "(result, diag)":
        raise ValueError("A1 chunk return changed")
    function.body.insert(-1, ast.parse(
        "_hgr_observe(indices, rel, distance, attention, messages, valid, mask, "
        "r, u, ranges, base, pooled, residual, result)").body[0])
    namespace = dict(chunk.__globals__, _hgr_observe=collect)
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(chunk), "exec"), namespace)
    return namespace[function.name]


@contextmanager
def observe_model(model, capture_example=False):
    import torch
    if model.training or model.level != 1 or model.ggca.force_zero or any(p.requires_grad for p in model.parameters()):
        raise ValueError("HGR requires frozen evaluation A1")
    if hasattr(model.ggca, "_hgr_observing"):
        raise ValueError("Nested diagnostic observer")
    chunks, captured = [], {}

    def collect(indices, rel, distance, attention, messages, valid, mask, r, u,
                ranges, base, pooled, residual, enhanced):
        prior = r * (1-u) * valid
        neighbors = prior[torch.arange(len(prior), device=prior.device)[:, None, None], indices]
        hist, message_stats, ok = geometry(rel, mask, attention, prior, neighbors, messages, valid)
        n = valid.sum(1)
        mass = prior.sum(1)
        denom = prior.square().sum(1)
        effective = torch.where(denom > 0, mass.square()/denom.clamp_min(1e-20), 0)
        n_float = n.clamp_min(1)
        quality = torch.stack((r.sum(1)/n_float, u.sum(1)/n_float, mass/n_float,
                               mass, effective, (ranges * valid).sum(1)/n_float), dim=1)
        # One small transfer per chunk. High-dimensional neighbor data stays on the device.
        values = (quality, hist.flatten(1), message_stats, base, pooled, residual, enhanced,
                  ok.float(), (mask * distance).sum((1, 2))[:, None], mask.sum((1, 2))[:, None])
        if capture_example and "example" not in captured:
            captured["example"] = {f"example_{key}": value[:2].detach().cpu().numpy() for key, value in (
                ("indices", indices), ("relative", rel), ("distance", distance), ("attention", attention),
                ("messages", messages), ("valid", valid), ("neighbor_valid", mask))}
        chunks.append(torch.cat(values, dim=1).detach().cpu().numpy())

    def scatter_hook(module, args, output):
        coords = output["voxel_coords"].long()
        agent, z, y, x = coords.T
        bev = output["spatial_features"]
        features = bev[agent, :, y, x]
        if (torch.any(z != 0) or not torch.equal(features, output["pillar_features"].reshape(-1, 64))):
            raise ValueError("Scatter/voxel coordinate mismatch")
        captured.update(scatter=features.detach().cpu().numpy(), shape=list(bev.shape))

    chunk = model.ggca.chunk
    instrumented = _chunk_with_observer(chunk, collect)
    model.ggca._hgr_observing = True
    model.ggca.chunk = MethodType(instrumented, model.ggca)
    hook = model.scatter.register_forward_hook(scatter_hook)
    try:
        yield chunks, captured
    finally:
        hook.remove()
        del model.ggca.chunk
        del model.ggca._hgr_observing


def finish_trace(chunks, captured):
    data = np.concatenate(chunks, axis=0)
    if data.shape[1] != 420 or not np.isfinite(data).all() or not np.isfinite(captured["scatter"]).all():
        raise ValueError("Invalid A1 intermediate trace")
    result = dict(zip(("quality", "hist", "g4", "base", "pooled", "residual", "enhanced", "geometry_valid",
                       "edge_distance_sum", "edge_count"), np.split(data, [6, 30, 158, 222, 286, 350, 414, 418, 419], axis=1)))
    hist = result.pop("hist").reshape(-1, 3, 8)
    for i in range(3):
        result[f"g{i+1}"] = hist[:, i]
    result["geometry_valid"] = result["geometry_valid"].astype(bool)
    result["scatter"] = captured["scatter"]
    result["bev_shape"] = np.asarray(captured["shape"], dtype=np.int32)
    if not np.array_equal(result["scatter"], result["enhanced"]):
        raise ValueError("Observed enhanced features do not equal scatter values")
    for i in range(3):
        rows = hist[result["geometry_valid"][:, i], i]
        if not np.allclose(rows.reshape(-1, 2, 4).sum(2), 1, atol=1e-5, rtol=0):
            raise ValueError("Geometry histogram failed normalization")
    return result
