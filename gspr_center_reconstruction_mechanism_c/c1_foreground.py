"""Measure admission separately from weights landing on the spatial grid."""
import numpy as np

from .spatial import array, flat_norm, ratio, separate_targets, vote_parts


def measure(cache, state, meta, boxes, footprints, cfg):
    owner, added, cav, cells = meta
    weight = array(state["weight"])
    keep = weight > 0
    parts = vote_parts(cache["xy"], weight, cfg)
    _, destinations, mass = parts
    region = np.zeros(cfg["height"] * cfg["width"], dtype=bool)
    for f in footprints:
        region[f] = True
    d = flat_norm(state["delta"])
    origin, step = np.asarray(cfg["origin_xy"]), np.asarray(cfg["step_xy"])
    end = (array(cache["xy"]) + 0.5) * step + origin
    by_target = separate_targets(parts, owner)
    groups = {}
    for key, mask in (
        ("foreground", owner >= 0),
        ("background", owner == -1),
        ("added_only", added),
        ("unknown_or_ambiguous", owner == -2),
    ):
        groups[key] = ratio((mask & keep).sum(), mask.sum())
    targets = []
    for i, b in enumerate(boxes):
        own = owner == i
        active = own & keep
        target_mass = by_target.get(i, ([], 0))[1]
        targets.append(
            dict(
                anchors=int(own.sum()),
                retained=int(active.sum()),
                landed_mass=target_mass,
                unique_cells=int(np.unique(cells[own]).size),
                sources=int(np.unique(cav[own]).size),
                center_error=ratio(np.linalg.norm(end[active] - b[:2], axis=1).sum(), active.sum()),
                lost_votes=bool(own.any() and target_mass == 0),
            )
        )
    return dict(
        candidates=len(weight),
        admitted=int(keep.sum()),
        landed_anchors=int(np.unique(parts[0]).size),
        unique_cells=int(np.unique(cells[keep]).size),
        candidate_unique_cells=int(np.unique(cells).size),
        source_candidates=np.bincount(cav, minlength=len(cache["prob"])).tolist(),
        source_admitted=np.bincount(cav[keep], minlength=len(cache["prob"])).tolist(),
        counts=groups,
        attempt_weight=float(weight.sum()),
        landed=float(mass.sum()),
        lost_at_grid_edge=float(weight.sum() - mass.sum()),
        outside_weight=ratio(mass[~region[destinations]].sum(), mass.sum()),
        inside_weight=ratio(mass[region[destinations]].sum(), mass.sum()),
        foreground_residual=ratio(d[region].sum(), region.sum()),
        background_residual=ratio(d[~region].sum(), (~region).sum()),
        foreground_residual_per_m2=ratio(d[region].sum(), region.sum() * np.prod(cfg["step_xy"])),
        background_residual_per_m2=ratio(d[~region].sum(), (~region).sum() * np.prod(cfg["step_xy"])),
        targets=targets,
    )
