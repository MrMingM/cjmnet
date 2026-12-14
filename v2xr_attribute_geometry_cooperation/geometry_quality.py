"""Frozen NumPy metrics from G geometry_diagnostics.py for CPU-only audit."""
import math

import numpy as np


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


