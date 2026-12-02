"""Read the complete sidecar while preserving the A6 Fog-row contract."""
from dataclasses import dataclass

import numpy as np

from gspr_physical_degradation_a6.dataset_adapter import Cloud
from gspr_physical_degradation_a6.provenance import FIELDS, align


@dataclass
class FullCloud:
    cloud: Cloud
    emitted: np.ndarray
    origin: np.ndarray
    tau: np.ndarray

    @property
    def replaced(self):
        return self.emitted & (self.origin == 1)

    @property
    def missing(self):
        return (self.origin != 2) & (~self.emitted | self.replaced)


def from_arrays(item, clean, fog, arrays):
    source = align(arrays, item.row['points'], len(fog), item.receipt['stats'])
    original = arrays['original_index']
    if len(clean) != len(original):
        raise ValueError('Complete source rows disagree with the paired Clean scan')
    hard = source.origin == 0
    if not np.allclose(fog[hard, :3], clean[source.original_id[hard], :3], atol=2e-5, rtol=0):
        raise ValueError('Surviving hard returns do not register with original Clean geometry')
    ordered = np.argsort(original)
    return FullCloud(Cloud(item.cav, item.row['pose'], clean, fog, source),
                     arrays['emitted'][ordered], arrays['origin'][ordered], arrays['integral'][ordered])


def load_full(item):
    from scorw_dataset.io import read_points

    clean, fog = read_points(item.clean), read_points(item.fog)
    with np.load(item.sidecar, allow_pickle=False) as archive:
        return from_arrays(item, clean, fog, {key: archive[key] for key in FIELDS})
