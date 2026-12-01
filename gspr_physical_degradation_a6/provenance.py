"""Decode the SCOR-W sidecar into Fog PCD row order."""
from dataclasses import dataclass

import numpy as np

FIELDS = ('original_index', 'emitted', 'origin', 'integral', 'hard_signal',
          'soft_signal', 'overlap_unknown')


@dataclass
class Provenance:
    original_id: np.ndarray
    origin: np.ndarray
    tau: np.ndarray
    hard_signal: np.ndarray
    soft_signal: np.ndarray
    overlap_unknown: np.ndarray


def align(arrays, original_count, weather_count, expected):
    ids, emitted, origin, tau, hard, soft, overlap = (arrays[key] for key in FIELDS)
    if any(v.shape != (original_count,) for v in (ids, emitted, origin, tau, hard, soft, overlap)):
        raise ValueError('Sidecar columns do not cover all original rows')
    if ids.dtype.kind not in 'iu' or not np.array_equal(np.sort(ids), np.arange(original_count)):
        raise ValueError('Original point identity is missing, duplicated or out of range')
    if emitted.dtype != bool or overlap.dtype != bool or origin.dtype.kind not in 'iu':
        raise ValueError('Invalid sidecar flags')
    if not np.isin(origin, [0, 1, 2]).all() or (overlap & (origin != 2)).any():
        raise ValueError('Invalid or inconsistent return origin')
    for column in (tau, hard, soft):
        if column.dtype.kind != 'f' or not np.isfinite(column).all() or (column < 0).any():
            raise ValueError(f'Invalid sidecar physical values, nonfinite={np.count_nonzero(~np.isfinite(column))}')
    actual = dict(original=original_count, output=int(emitted.sum()), lost=int((~emitted).sum()),
                  unmodelled_near_field=int(overlap.sum()))
    actual.update({name: int((emitted & (origin == kind)).sum())
                   for kind, name in enumerate(('hard', 'weather', 'unknown'))})
    if actual['output'] != weather_count or any(actual[k] != expected[k] for k in actual):
        raise ValueError('Fog row count or origin totals disagree with the generation receipt')
    return Provenance(ids[emitted].astype(np.int64), origin[emitted], tau[emitted], hard[emitted],
                      soft[emitted], overlap[emitted])


def load(path, original_count, weather_count, expected):
    with np.load(path, allow_pickle=False) as archive:
        return align({key: archive[key] for key in FIELDS}, original_count, weather_count, expected)
