"""Frozen diagnostics from the real evaluation forward; truth is read after prediction."""
import numpy as np

from gspr_center_reconstruction_mechanism_c.c3_teacher_alignment import measure as teacher_measure
from gspr_center_reconstruction_mechanism_c.spatial import (
    array,
    center_neighborhood,
    flat_norm,
    footprint,
    owners,
    separate_targets,
    vote_parts,
)
from gspr_observation_guided_center_reconstruction.evaluate import mechanism

from .operators import stages


def summed(x):
    return dict(sum=float(np.sum(x, dtype=np.float64)), n=int(np.size(x)))


def measures(mod, row, labels, boxes, pred, cfg, roster, clean, teacher):
    score = mechanism(row, labels, boxes, pred, cfg, roster)
    vote = row["vote"]
    base = row["source"][0]
    if "stages" not in vote:
        _, extra = stages(
            mod, row["source"][:1], row["grid"][:1], base, cfg["step_xy"], cfg, 1.0, (), "R0", True
        )
        if not extra["delta"].equal(vote["delta"]):
            raise ValueError("Instrumented R0 did not reproduce the historical residual")
        stage = extra["stages"]
    else:
        stage = vote["stages"]
    owner, added, cav, cell = owners(vote, labels[:1], cfg["width"])
    weight = array(vote["weight"][tuple([vote["indices"][0], 0, *vote["indices"][1:]])])
    prob = array(vote["logits"][tuple([vote["indices"][0], 0, *vote["indices"][1:]])].sigmoid())
    keep = weight > 0
    shape = cfg["height"] * cfg["width"]
    fp = [footprint(b, cfg) for b in boxes]
    area = np.zeros(shape, bool)
    for f in fp:
        area[f] = True
    parts = vote_parts(vote["xy"], weight, cfg)
    src_ids, dest, landed = parts
    per_target = separate_targets(parts, owner)
    low_background = (owner[src_ids] == -1) & (prob[src_ids] < cfg["low_foreground_probability"])
    related = np.unique(dest[low_background])
    residual = flat_norm(vote["delta"])
    anchors = np.linalg.norm(array(stage["anchor"]), axis=1)
    projected = np.linalg.norm(array(stage["projected"]), axis=1)
    transformed = np.linalg.norm(array(stage["transformed"]), axis=1)
    transform = np.linalg.norm(array(stage["transform"]), axis=1) if stage["transform"] is not None else None
    grid = {k: flat_norm(stage[k]) for k in ("voted", "numerator", "raw", "bounded")}
    grid |= {k: array(vote[k]).ravel() for k in ("mass", "support")}
    grid["delta"] = residual
    if stage["confidence"] is not None:
        grid["source_confidence"] = array(stage["confidence"]).ravel()
    possible = array(stage["gate"]).ravel() > 0
    bound = array(stage["reference"]).ravel()
    clipped = grid["raw"] > np.maximum(bound, 1e-8)
    clip_removed = np.maximum(grid["raw"] - grid["bounded"], 0.0)
    local = array(stage["local"]).ravel()
    written = residual > 0
    target_rows = []
    endpoints = (array(vote["xy"]) + 0.5) * np.asarray(cfg["step_xy"]) + np.asarray(cfg["origin_xy"])
    coords = (np.column_stack((cell % cfg["width"], cell // cfg["width"])) + 0.5) * np.asarray(
        cfg["step_xy"]
    ) + np.asarray(cfg["origin_xy"])
    in_grid = (array(vote["xy"]) >= -0.5).all(1) & (
        array(vote["xy"]) < np.asarray([cfg["width"], cfg["height"]]) - 0.5
    ).all(1)
    for i, b in enumerate(boxes):
        f = fp[i]
        own = owner == i
        active = own & keep
        dest_t, mass_t = per_target.get(i, (np.empty(0, int), 0.0))
        center = center_neighborhood(b, cfg)
        geometry = (
            dict(
                base=summed(projected[own]),
                residual=summed(transform[own]),
                final=summed(transformed[own]),
                relative=summed((transform / np.maximum(projected, 1e-8))[own]),
            )
            if transform is not None
            else {}
        )
        target_rows.append(
            dict(
                anchors=int(own.sum()),
                kept=int(active.sum()),
                self_vote_mass=mass_t,
                own_landed_cells=len(dest_t),
                distance_m=float(np.linalg.norm(b[:2])),
                center_error=summed(np.linalg.norm(endpoints[own] - b[:2], axis=1)),
                zero_offset_error=summed(np.linalg.norm(coords[own] - b[:2], axis=1)),
                anchor=summed(anchors[own]),
                projected=summed(projected[own]),
                transform=geometry,
                stages={k: summed(v[f]) for k, v in grid.items()},
                center_mass=summed(grid["mass"][center]),
                clip_cells=summed(clipped[f[possible[f]]]),
                clip_removed=summed(clip_removed[f[possible[f]]]),
                relative_write=summed((residual / np.maximum(local, 1e-4))[f[written[f]]]),
            )
        )
    score["diagnostic"] = dict(
        target=target_rows,
        gain=float(mod.gain.sigmoid()),
        anchor=summed(anchors),
        projected=summed(projected),
        transformed=summed(transformed),
        positive_retained=summed(keep[owner >= 0]),
        background_retained=summed(keep[owner == -1]),
        added_only_retained=summed(keep[added]),
        out_of_grid=summed((~in_grid)[keep]),
        mass_landed=float(landed.sum()),
        outside_mass=float(landed[~area[dest]].sum()),
        background_mass=float(landed[owner[src_ids] == -1].sum()),
        low_background_mass=float(landed[low_background].sum()),
        stages={k: dict(inside=summed(v[area]), outside=summed(v[~area])) for k, v in grid.items()},
        target_area_m2=float(area.sum() * np.prod(cfg["step_xy"])),
        background_area_m2=float((~area).sum() * np.prod(cfg["step_xy"])),
        low_background_overlap_residual=summed(residual[related]),
        clip_trigger=summed(clipped[possible]),
        clip_removed=summed(clip_removed[possible]),
        clip_input=summed(grid["raw"][possible]),
        local_zero=summed((local == 0)[written]),
        relative_write=summed((residual / np.maximum(local, 1e-4))[written]),
        teacher=teacher_measure(
            dict(xy=vote["xy"], prob=vote["logits"]),
            vote
            | dict(
                weight=vote["weight"][cav, 0, cell // cfg["width"], cell % cfg["width"]],
                union=vote["quality"],
            ),
            (owner, added, cav, cell),
            boxes,
            labels,
            clean,
            teacher,
            base,
            row["out"],
            cfg | {"effective_residual_thresholds": cfg["residual_levels"]},
        ),
    )
    return score
