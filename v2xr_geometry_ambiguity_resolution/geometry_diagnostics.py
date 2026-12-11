"""Store full marginal distributions at deterministic matched target anchors."""
import math

import numpy as np
import torch

from .distributions import NAMES


@torch.no_grad()
def capture(observed, target):
    if not observed.get("geometry"):
        return []
    data = observed["geometry"][0]
    chosen = []
    for k, key in enumerate(target["ids"]):
        ix = np.flatnonzero(target["owner"] == k)
        if len(ix):
            delta = target["values"][ix, :2]
            chosen.append(ix[np.square(delta).sum(-1).argmin()])
    chosen = np.asarray(chosen, dtype=np.int64)
    y, x = target["y"][chosen], target["x"][chosen]
    single = [p[:, y, x].cpu().numpy().transpose(1, 0, 2).tolist() for p in data["raw"]]
    inputs = [p[:, y, x].cpu().numpy().transpose(1, 0, 2).tolist() for p in data["input"]]
    cooperative = [p[y, x].cpu().tolist() for p in data["pooled"]]
    alpha = data["alpha"][:, y, x].T.cpu().tolist()
    return [
        dict(id=target["ids"][k], grid=[int(y[i]), int(x[i])], truth=target["values"][c].tolist(),
             local=target["local"][:, :, 0, c].tolist(), local5=target["local"][:, :, 1, c].tolist(),
             whole=target["counts"][:, :, k].tolist(), distance=float(np.linalg.norm(target["boxes"][k, :2])),
             raw=[s[i] for s in single], inputs=[s[i] for s in inputs],
             coop=[s[i] for s in cooperative], alpha=alpha[i])
        for i, (c, k) in enumerate(zip(chosen, target["owner"][chosen], strict=True))
    ]


def peak_count(ps, periodic):
    p = np.asarray(ps)
    left = np.roll(p, 1)
    right = np.roll(p, -1)
    if not periodic:
        left[0], right[-1] = -1, -1
    candidates = np.flatnonzero((p >= .10) & (p >= left) & (p >= right) & ((p > left) | (p > right)))
    chosen = []
    for i in candidates[np.argsort(-p[candidates], kind="stable")]:
        distances = np.abs(np.asarray(chosen, dtype=int) - i)
        if periodic:
            distances = np.minimum(distances, len(p)-distances)
        if (distances >= 2).all():
            chosen.append(i)
    return len(chosen)


def quality(probabilities, truth, grid, circular):
    p = np.asarray(probabilities, dtype=np.float64)
    values = np.asarray(grid, dtype=np.float64)
    spacing = float(values[1] - values[0])
    information = float(-np.dot(p, np.log(np.maximum(p, 1e-30))) / math.log(len(p)))
    if circular:
        u = truth % math.pi / spacing
        direction = math.atan2(p @ np.sin(2 * values), p @ np.cos(2 * values)) / 2
        error = abs((direction - truth + math.pi/2) % math.pi - math.pi/2)
    else:
        u = (truth - values[0]) / spacing
        error = abs(p @ values - truth)
    legal = circular or values[0] <= truth <= values[-1]
    left = math.floor(u)
    frac = u - left
    a = left % len(p) if circular else min(max(left, 0), len(p)-1)
    b = (left+1) % len(p) if circular else min(max(left+1, 0), len(p)-1)
    first = a if frac <= .5 else b
    ranked = np.argsort(-p, kind="stable")
    cumulative = np.cumsum(p[ranked])
    rank = int(np.where(ranked == first)[0][0])
    before = cumulative[rank - 1] if rank else 0.
    # The highest-probability set includes the first bin that reaches each mass threshold.
    return dict(error=float(error), error_bins=float(error / spacing), entropy=information,
                ce=float(-((1-frac)*np.log(max(p[a],1e-30)) + frac*np.log(max(p[b],1e-30)))) if legal else None,
                truth_probability=float(p[first]) if legal else None,
                covered_50=int(before < .5) if legal else None, covered_80=int(before < .8) if legal else None,
                covered_90=int(before < .9) if legal else None,
                peaks=peak_count(p, circular), nearly_uniform=information >= .98,
                overconfident=information <= .25 and error > 2 * spacing)


def records(row, grids):
    target = np.asarray(row["local"])
    alpha = np.asarray(row["alpha"])
    n_input = int((alpha > 0).sum())
    target_support = target.sum(1) > 0
    target_contributors = int(((alpha > 0) & target_support[:len(alpha)]).sum())
    l, r = target.sum(0)
    same_radar = not l and (target[:, 1] > 0).sum() > 1
    li, ra = (np.flatnonzero(target[:, i] > 0) for i in (0,1))
    heterogeneous = bool(np.any(li[:,None] != ra[None,:]))
    for d, (grid, truth) in enumerate(zip(grids, row["truth"], strict=True)):
        for c, p in enumerate(row["raw"][d]):
            l_count, r_count = target[c]
            current = "both" if l_count and r_count else "lidar_only" if l_count else "radar_only" if r_count else "neither"
            single = quality(p, truth, grid, d == 4)
            yield "single", dict(vehicle=c, attribute=NAMES[d], modality=current,
                points=int(l_count + r_count), distance=row["distance"], **single)
        if not n_input:
            continue
        coop = quality(row["coop"][d], truth, grid, d == 4)
        comparisons = [("ego_raw", row["raw"][d][0]), ("ego_fusion_input", row["inputs"][d][0])]
        comparisons += [(f"peer_{i}_raw", p) for i, p in enumerate(row["raw"][d]) if i]
        for label, p in comparisons:
            prior = quality(p, truth, grid, d == 4)
            yield "cooperative", dict(attribute=NAMES[d], compared_to=label, sources=n_input,
                ego_target_observation=bool(target[0].sum()), radar_homogeneous=bool(same_radar),
                target_observing_vehicles=int(target_support.sum()), target_contributors=target_contributors,
                heterogeneous=heterogeneous, ego_input_support=bool(alpha[0] > 0),
                entropy_delta=coop["entropy"] - prior["entropy"], error_delta=coop["error"] - prior["error"],
                error_bins_delta=coop["error_bins"] - prior["error_bins"],
                truth_probability_delta=(coop["truth_probability"] - prior["truth_probability"]
                                         if coop["truth_probability"] is not None else None),
                before_overconfident=prior["overconfident"], after_overconfident=coop["overconfident"])
