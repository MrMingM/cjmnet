"""Expand only historically eligible targets on rotated, unambiguous missing grids."""
from dataclasses import dataclass

import numpy as np

from gspr_center_reconstruction_mechanism_c.spatial import footprint, array, center_neighborhood
from gspr_observation_guided_center_reconstruction.targets import reference_sites


@dataclass
class Regions:
    old: np.ndarray
    added: np.ndarray
    final: np.ndarray
    weight: float
    candidate: int
    blocked: int
    center_added: int


def forbidden_grid(boxes, excluded, clear, observed, cfg):
    size = cfg["height"] * cfg["width"]
    hits = np.zeros(size, dtype=np.int32)
    shapes = [footprint(b, cfg) for b in boxes]
    for f in shapes:
        hits[f] += 1
    mask = hits > 1
    for b in np.asarray(excluded).reshape(-1, 7):
        mask[footprint(b, cfg)] = True
    for row in (clear, observed):
        mask[row["cell"][row["owner"] == -2]] = True
    return shapes, mask


def supervision(boxes, excluded, clear, observed, quality, teacher, cfg, expanded):
    q = array(quality).ravel()
    if expanded and teacher is not None:
        shapes, forbid = forbidden_grid(boxes, excluded, clear, observed, cfg)
        detached = teacher.detach()
        live = array((detached.isfinite().all(dim=0) & (detached.norm(dim=0) > 0))).ravel()
    result = []
    for i, b in enumerate(boxes):
        missing, weight = reference_sites(clear, [observed], i)
        if weight and not observed["points"][i]:
            raise ValueError("Zero-observation target received a positive original teacher weight")
        old = missing[q[missing] < cfg["strong_quality"]] if weight and teacher is not None else missing[:0]
        candidate = blocked = n_center = 0
        added = old[:0]
        if expanded and len(old):
            f = shapes[i]
            f = f[live[f] & (q[f] < cfg["strong_quality"])]
            f = np.setdiff1d(f, observed["sites"][i], assume_unique=True)
            candidate = len(f)
            blocked = int(forbid[f].sum())
            added = np.setdiff1d(f[~forbid[f]], old, assume_unique=True)
            n_center = len(np.intersect1d(added, center_neighborhood(b, cfg), assume_unique=True))
        result.append(Regions(old, added, np.union1d(old, added), float(weight), candidate, blocked, n_center))
    return result
