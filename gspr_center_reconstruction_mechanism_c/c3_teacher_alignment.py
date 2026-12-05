"""Offline comparison of teacher masks using frozen S1 and frozen M2/M3 features."""
import numpy as np
import torch
from torch.nn import functional as F

from .spatial import array, center_neighborhood, distribution, flat_norm, footprint, pool_sites, ratio
from .spatial import separate_targets, vote_parts


def intersection(a, b):
    return np.intersect1d(a, b, assume_unique=True)


def overlap(a, b):
    return ratio(len(intersection(a, b)), len(a))


def regions(
    box, cfg, clean, weather, available, teacher_live, active, own_vote, global_vote, support, allowed
):
    missing = np.setdiff1d(clean, weather, assume_unique=True)
    shared = intersection(clean, weather)
    weight = (len(shared) / len(clean)) ** 0.5 if len(clean) else 0.0
    f = footprint(box, cfg)
    local = pool_sites(own_vote, cfg)
    context = np.union1d(np.union1d(f, local), missing)
    # Training uses finite teacher feature availability per frame, including exactly-zero cells.
    eligible = missing[~active[missing]] if weight and available else missing[:0]
    dense = f[teacher_live[f]]
    dense_weak = dense[~active[dense]]
    dense_unoccupied = np.setdiff1d(dense, clean, assume_unique=True)
    dense_missing = np.setdiff1d(dense_weak, weather, assume_unique=True)
    near = center_neighborhood(box, cfg)
    near = near[teacher_live[near]]
    return (
        dict(
            raw=missing,
            eligible=eligible,
            own_vote=own_vote,
            own_support=local,
            global_vote=intersection(context, global_vote),
            support=intersection(context, support),
            allowed=intersection(context, allowed),
            dense=dense,
            weak=dense_weak,
            outside_clean=dense_unoccupied,
            footprint_missing=dense_missing,
            center=near,
            context=context,
            clean_obs=clean,
            covered=shared,
        ),
        weight,
    )


@torch.inference_mode()
def measure(cache, state, meta, boxes, labels, clean, reference, base, after, cfg):
    owner, _, _, _ = meta
    weight = array(state["weight"])
    by_id = separate_targets(vote_parts(cache["xy"], weight, cfg), owner)
    mass = array(state["mass"]).ravel()
    quality = array(state["union"]).ravel()
    active = quality >= cfg["strong_quality"]
    supported = array(state["support"]).ravel() > 0
    allowed = np.flatnonzero(supported & ~active)
    global_vote, support_sites = np.flatnonzero(mass > 0), np.flatnonzero(supported)
    actual = flat_norm(state["delta"])
    local_reference = F.max_pool2d(base.norm(dim=0, keepdim=True)[None], 3, stride=1, padding=1)
    relative = actual / np.maximum(array(local_reference).ravel(), 1e-4)
    live = flat_norm(reference) > 0 if reference is not None else np.zeros_like(active)
    scale = base.new_tensor(cfg["channel_scale"])[:, None, None]
    if reference is not None:
        before = array(F.smooth_l1_loss(base / scale, reference / scale, reduction="none").mean(0)).ravel()
        later = array(F.smooth_l1_loss(after / scale, reference / scale, reduction="none").mean(0)).ravel()
        norms = flat_norm(reference)
    target_rows = []
    for i, box in enumerate(boxes):
        own_vote, own_mass = by_id.get(i, (np.empty(0, int), 0.0))
        observed = np.unique(np.concatenate([r["sites"][i] for r in labels[: len(cache["prob"])]]))
        all_observed = np.unique(np.concatenate([r["sites"][i] for r in labels]))
        clean_cells = clean["sites"][i]
        region, support_weight = regions(
            box,
            cfg,
            clean_cells,
            observed,
            reference is not None,
            live,
            active,
            own_vote,
            global_vote,
            support_sites,
            allowed,
        )
        a, own = region["eligible"], region["own_support"]
        context = region["context"]
        final = context[actual[context] > 0]
        attributed = intersection(own, final)
        levels = {str(p): context[relative[context] >= p] for p in cfg["effective_residual_thresholds"]}
        metrics = {
            "raw_to_total_vote": overlap(region["raw"], region["global_vote"]),
            "supervision_to_total_vote": overlap(a, region["global_vote"]),
            "supervision_to_own_vote": overlap(a, own_vote),
            "supervision_to_allowed": overlap(a, region["allowed"]),
            "supervision_to_final": overlap(a, final),
            "supervision_to_own_final": overlap(a, attributed),
            "final_to_supervision": overlap(final, a),
            "footprint_to_final": overlap(region["dense"], final),
            "missing_footprint_to_own_final": overlap(region["footprint_missing"], attributed),
        }
        metrics.update({f"supervision_to_relative_{k}": overlap(a, b) for k, b in levels.items()})
        fields = dict(
            original=a,
            own_vote=own_vote,
            scene_vote=region["global_vote"],
            intersection=intersection(a, final),
            own_intersection=intersection(a, attributed),
            footprint_missing=region["footprint_missing"],
            center=region["center"],
        )
        errors = {}
        if reference is not None:
            for k, mask in fields.items():
                error = before[mask] - later[mask]
                delta = float(error.mean()) if len(mask) else None
                errors[k] = dict(
                    cells=len(mask),
                    before_sum=float(before[mask].sum()),
                    after_sum=float(later[mask].sum()),
                    before_weighted=float(before[mask].mean() * support_weight) if len(mask) else None,
                    after_weighted=float(later[mask].mean() * support_weight) if len(mask) else None,
                    delta=delta,
                    weighted_targets=int(bool(len(mask) and support_weight)),
                    improved=int(delta is not None and delta > 1e-7),
                    worsened=int(delta is not None and delta < -1e-7),
                    unchanged=int(delta is not None and abs(delta) <= 1e-7),
                    unavailable=int(delta is None),
                    changed_cells=int((actual[mask] > 0).sum()),
                    before_sum_outside_residual=float(before[mask][actual[mask] == 0].sum()),
                )
        target_rows.append(
            dict(
                counts={k: len(v) for k, v in region.items()},
                support_weight=float(support_weight),
                candidate_observed=len(observed),
                any_vehicle_observed=len(all_observed),
                weather_points=int(sum(v["points"][i] for v in labels)),
                nonzero_but_zero_intersection=bool(len(observed) and len(clean_cells) and not support_weight),
                neighbor_observation_without_reference=bool(
                    any(len(v["sites"][i]) for v in labels[1:]) and not len(clean_cells)
                ),
                reference_residual_but_missing_empty=bool(
                    len(clean_cells) and len(observed) and not len(region["raw"])
                ),
                no_vehicle_observation=not len(all_observed),
                own_vote_mass=own_mass,
                metrics=metrics,
                errors=errors,
                feature_valid_footprint=dict(
                    cells=len(region["dense"]),
                    retained_cells=len(intersection(region["dense"], clean_cells)),
                    norm=distribution(norms[region["dense"]]) if reference is not None else None,
                ),
                actual=len(final),
                actual_target_source_supported=len(attributed),
                effective={k: len(v) for k, v in levels.items()},
            )
        )
    return target_rows
