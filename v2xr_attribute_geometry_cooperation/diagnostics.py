"""Read-only gate and attribute records. GT enters only through this audit."""
import numpy as np
import torch

from v2xr_geometry_ambiguity_resolution.geometry_diagnostics import capture

GATE_FIELDS = ("raw_support", "foreground_max", "kernel", "gate", "effective_support",
               "raw_energy", "focused_energy", "applied_energy")


@torch.no_grad()
def gate_audit(fields, raw, focused, applied, targets, enabled, uniform):
    rows = []
    for i, (f, target) in enumerate(zip(fields, targets, strict=True)):
        device = raw.device
        on = f["sources"] > 0
        cells = lambda v: torch.as_tensor(v, device=device)
        pos = torch.zeros_like(on)
        y, x = (cells(target[k]) for k in ("y", "x"))
        pos[y, x] = True
        bg = cells(target["background"])
        inside = cells(target["footprint"])
        masks = {"positive": pos, "background": bg, "ignored": ~(pos | bg),
                 "inside": inside, "outside": ~inside, "zero_source": ~on, "supported": on,
                 "one_source": f["sources"] == 1, "multiple_sources": f["sources"] > 1,
                 "peer_only": f["peer_only"]}
        for label, values, bounds, names in (
            ("offset_m", np.linalg.norm(target["values"][:, :2], axis=1), (.4,.8,1.2), ("0-.4",".4-.8",".8-1.2","1.2+")),
            ("observed_points_3x3", target["local"][:, :, 0].sum((0,1)), (1,5,21), ("0","1-4","5-20","21+")),
            ("source_count", f["sources"][y,x].cpu().numpy(), (1,2,3), ("0","1","2","3+")),
        ):
            groups = np.searchsorted(bounds, values, side="right")
            for n, title in enumerate(names):
                mask = torch.zeros_like(on)
                take = groups == n
                mask[y[cells(take)], x[cells(take)]] = True
                masks[f"positive/{label}/{title}"] = mask
        # Include both counts and totals so aggregation never averages per-frame means.
        coefficient = uniform[i] if uniform is not None else None
        gate = f["gate"] if enabled else torch.ones_like(f["gate"])
        if coefficient is not None:
            gate = torch.ones_like(gate) * coefficient
        values = torch.stack((f["raw"], f["fg"], f["kernel"], gate, f["raw"] * gate,
                              *(z[i].float().square().sum(0) for z in (raw, focused, applied))))
        matrix = torch.stack(list(masks.values())).flatten(1).float()
        sums = (matrix @ values.flatten(1).float().T).cpu().tolist()
        counts = matrix.sum(1).int().cpu().tolist()
        rows.append(dict(regions={name: dict(count=count, **dict(zip(GATE_FIELDS, total, strict=True)))
                                  for name,count,total in zip(masks,counts,sums,strict=True)},
                         uniform_scale=float(coefficient) if coefficient is not None else None))
    return rows


@torch.no_grad()
def attributes(observed, target, cars):
    geometry = capture(observed, target)
    if not geometry:
        return []
    data = observed["geometry"][0]
    gamma, alpha = data["gamma"], data["alpha"]
    cells = torch.tensor([r["grid"] for r in geometry], device=gamma.device)
    y, x = cells.unbind(1)
    base = alpha[:,y,x].T
    actual = base[:,None].expand(-1,5,-1).clone()
    delta = torch.zeros_like(actual)
    weights = data["weights"]
    if weights is not None:
        target_cells = y * gamma.shape[-1] + x
        chosen = weights["cells"]
        loc = torch.searchsorted(chosen, target_cells).clamp_max(len(chosen)-1)
        use = chosen[loc] == target_cells
        actual[use] = weights["alpha"][:,:,loc[use]].permute(2,0,1)
        delta[use] = weights["delta"][:,:,loc[use]].permute(2,0,1)
    signals = gamma[:,y,x].T
    expected = signals.gt(0).any(1)[:,None].expand(-1,5).to(actual)
    torch.testing.assert_close(actual.sum(2), expected, atol=1e-6, rtol=1e-6)
    if actual.masked_select(~signals.gt(0)[:,None]).count_nonzero() or not torch.isfinite(delta).all():
        raise ValueError("Attribute source roster or weights are invalid")
    ids = [str(car["cav"]) for car in cars]
    for row, g, b, d, a in zip(geometry, signals.tolist(), base.tolist(), delta.tolist(), actual.tolist(), strict=True):
        row.update(gamma_base=g, alpha_base=b, delta_attribute=d, alpha_attribute=a, source_ids=ids)
    return geometry
