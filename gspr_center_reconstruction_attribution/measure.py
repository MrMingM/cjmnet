"""Use true source ownership for spatial coverage and keep content comparisons separate."""
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from gspr_center_reconstruction_mechanism_c.spatial import (
    array,
    flat_norm,
    footprint,
    owners,
    pool_sites,
    separate_targets,
    vote_parts,
)


def anchor_counts(sensor, count, grid):
    if not len(sensor["cell"]):
        return np.zeros(count, int)
    cells = sensor["cell"]
    occupied = array(grid[0, 0]).ravel()[cells] > 0
    owner = sensor["owner"]
    return np.bincount(owner[(owner >= 0) & occupied], minlength=count)


@torch.no_grad()
def coverage(scene, boxes, sensor, regions, teacher, cfg, detail=True):
    base, out = scene["source"][0], scene["out"]
    vote = scene["vote"]
    has_vote = "mass" in vote
    by_target = {}
    if has_vote:
        source, _, _, _ = owners(vote, [sensor], cfg["width"])
        idx = vote["indices"]
        weights = array(vote["weight"][idx[0], 0, idx[1], idx[2]])
        by_target = separate_targets(vote_parts(vote["xy"], weights, cfg), source)
        supported = array(vote["support"]).ravel() > 0
        actual = flat_norm(vote["delta"])
    else:
        supported = np.zeros(cfg["height"] * cfg["width"], dtype=bool)
        actual = np.zeros_like(supported, dtype=np.float32)
    local = vote.get("stages", {}).get("local")
    if local is None:
        observed = base.norm(dim=0) * scene["grid"][0, 0]
        local = F.max_pool2d(observed[None], 3, stride=1, padding=1)
    local_norm = array(local).ravel()
    rel = actual / np.maximum(local_norm, cfg["epsilon"])
    if teacher is not None:
        s = base.new_tensor(cfg["channel_scale"])[:, None, None]
        before = array(F.smooth_l1_loss(base / s, teacher / s, reduction="none").mean(0)).ravel()
        after = array(F.smooth_l1_loss(out / s, teacher / s, reduction="none").mean(0)).ravel()
    rows, totals = [], Counter()
    for i in range(len(boxes)):
        g = regions[i]
        n = len(g.final)
        cells, mass = by_target.get(i, (np.empty(0, int), 0.0))
        own = pool_sites(cells, cfg)
        hit = np.isin(g.final, own)
        written = actual[g.final] > 0
        support = supported[g.final]
        counts = dict(
            targets=1,
            original=len(g.old),
            added=len(g.added),
            final=n,
            footprint_candidates=g.candidate,
            ambiguous_rejected=g.blocked,
            center_added=g.center_added,
            area_m2=float(n * np.prod(cfg["step_xy"])),
            supervised_targets=int(n > 0),
            with_new_targets=int(len(g.added) > 0),
            own_vote_mass=mass,
            own_supported=int(hit.sum()),
            own_written=int((hit & written).sum()),
            scene_supported=int(support.sum()),
            written=int(written.sum()),
            no_own_support=int(n > 0 and not hit.any()),
            weight=g.weight if n else 0.0,
            below_own_support=int((~hit).sum()),
            error_before=float(before[g.final].sum()) if n else 0.0,
            error_after=float(after[g.final].sum()) if n else 0.0,
            weighted_before=float(g.weight * before[g.final].mean()) if n else 0.0,
            weighted_after=float(g.weight * after[g.final].mean()) if n else 0.0,
        )
        for threshold in (0.001, 0.01, 0.05):
            counts[f"effective_{threshold}"] = int((rel[g.final] >= threshold).sum())
            counts[f"own_effective_{threshold}"] = int((hit & (rel[g.final] >= threshold)).sum())
        for name, cells in (("old", g.old), ("new", g.added)):
            own_here = np.isin(cells, own)
            counts[name + "_own_supported"] = int(own_here.sum())
            counts[name + "_scene_supported"] = int(supported[cells].sum())
            counts[name + "_written"] = int((actual[cells] > 0).sum())
            counts[name + "_local_ref_zero"] = int((local_norm[cells] == 0).sum())
            counts[name + "_error_before"] = float(before[cells].sum()) if len(cells) else 0.0
            counts[name + "_error_after"] = float(after[cells].sum()) if len(cells) else 0.0
            for threshold in (0.001, 0.01, 0.05):
                counts[f"{name}_effective_{threshold}"] = int((rel[cells] >= threshold).sum())
                counts[f"{name}_own_effective_{threshold}"] = int((own_here & (rel[cells] >= threshold)).sum())
        totals.update(counts)
        if n:
            totals[f"support_decile_{min(9,int(g.weight*10))}"] += 1
        if detail:
            rows.append(
                counts
                | dict(
                    region=g.final.tolist(),
                    old_region=g.old.tolist(),
                    added_region=g.added.tolist(),
                    own_supported_grid=g.final[hit].tolist(),
                    before_by_cell=before[g.final].tolist() if n else [],
                    after_by_cell=after[g.final].tolist() if n else [],
                )
            )
    return rows, totals


def region_summary(vectors, mask):
    part = np.asarray(vectors)[mask]
    n = len(part)
    return dict(
        n=n,
        sum=float(part.sum(dtype=np.float64)),
        mean=float(part.mean()) if n else None,
        median=float(np.median(part)) if n else None,
        q=np.quantile(part, [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).tolist() if n else [],
    )


def content_measure(scene, boxes, labels, cfg, interventions):
    vote = scene["vote"]
    st = vote["stages"]
    delta = vote["delta"]
    real, zero = st["raw"], interventions["D2"]["raw"]
    r, z = flat_norm(real), flat_norm(zero)
    diff = flat_norm(real - zero)
    eps = cfg["epsilon"]
    cosine = array(F.cosine_similarity(real[None], zero[None], dim=1)).ravel()
    relation = diff / (r + eps)
    allowed = array(st["gate"]).ravel() > 0
    write_differences = {k: flat_norm(delta - v["delta"]) for k, v in interventions.items()}
    grid = np.zeros(r.shape, bool)
    target = []
    counts = anchor_counts(labels, len(boxes), scene["grid"])
    for i, b in enumerate(boxes):
        f = footprint(b, cfg)
        grid[f] = True
        mask = f[allowed[f]]
        target.append(
            dict(
                anchors=int(counts[i]),
                grid=len(f),
                allowed=len(mask),
                content=region_summary(relation, mask),
                differences={k: region_summary(d, f) for k, d in write_differences.items()},
            )
        )
    masks = dict(
        all=np.ones_like(grid),
        landing=array(vote["mass"]).ravel() > 0,
        support=array(vote["support"]).ravel() > 0,
        allowed=array(st["gate"]).ravel() > 0,
        target=grid,
        background=~grid,
    )
    masks["target_allowed"] = masks["allowed"] & grid
    masks["background_allowed"] = masks["allowed"] & ~grid
    values = dict(
        real=r,
        zero=z,
        content=diff,
        relative_content=relation,
        cosine=cosine,
        baseline_final=flat_norm(delta),
        voted=flat_norm(st["voted"]),
        baseline_clipped=flat_norm(st["bounded"]),
        baseline_clip_removed=np.maximum(r - flat_norm(st["bounded"]), 0),
    )
    for k, v in interventions.items():
        values[k + "_raw"] = flat_norm(v["raw"])
        values[k + "_bounded"] = flat_norm(v["limited"])
        values[k + "_delta"] = flat_norm(v["delta"])
        values[k + "_raw_diff"] = flat_norm(real - v["raw"])
        values[k + "_bounded_diff"] = flat_norm(st["bounded"] - v["limited"])
        values[k + "_delta_diff"] = write_differences[k]
    defined = (r > 0) & (z > 0)
    return dict(
        regions={
            name: {k: region_summary(x, mask & defined if k == "cosine" else mask) for k, x in values.items()}
            for name, mask in masks.items()
        },
        target=target,
    )
