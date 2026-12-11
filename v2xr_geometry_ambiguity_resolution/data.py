"""Preserve native sample order and inputs while adding train-only geometry labels."""
from v2xr_conditional_task_utility.data import Dataset as NativeDataset

from .geometry_targets import for_training
from .sensor_coordinates import attach, registered


class Dataset(NativeDataset):
    def __init__(self, *args, geometry=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.geometry = geometry
        attach(self)

    def collate(self, samples):
        batch, point, audit, _ = super().collate(samples)
        source = [r for _, r, _ in samples]
        xyz, sensor = registered(batch["ego"], source)
        targets = [for_training(item, rows, info["frame"]) for item, rows, info in samples] if self.geometry else None
        if self.training:
            source = None
        return batch, point, audit, xyz, sensor, targets, source
