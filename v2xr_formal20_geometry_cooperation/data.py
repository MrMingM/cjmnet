"""Deterministic outer-request seeding, native fallback and separate input hashes."""
from functools import partial
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from gspr_context_propagation_a7.common import array_sha
from v2xr_geometry_ambiguity_resolution.data import Dataset as SensorDataset
from .contract import PROTOCOL, derive_seed, identity


def seed_request(seed, epoch, requested):
    random.seed(derive_seed("sample_py", seed, epoch, requested))
    np.random.seed(derive_seed("sample_np", seed, epoch, requested) & 0xFFFFFFFF)


def worker_seed(worker, *, seed, epoch):
    value = derive_seed("worker", seed, epoch, worker)
    random.seed(value)
    np.random.seed(value & 0xFFFFFFFF)
    torch.random.default_generator.manual_seed(value)


def serialize(value):
    if isinstance(value, torch.Tensor):
        return serialize(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return {"array": array_sha(value), "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serialize(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serialize(v) for v in value]
    return value


class Dataset(SensorDataset):
    def __init__(self, *args, seed, epoch, **kwargs):
        super().__init__(*args, **kwargs)
        self.seed, self.epoch = seed, epoch

    def requested(self, index):
        return index if self.indices is None else self.indices[index]

    def __getitem__(self, index):
        requested = self.requested(index)
        if self.training:
            seed_request(self.seed, self.epoch, requested)
        item, rows, audit = super().__getitem__(index)
        return item, rows, audit | {"requested_key": self.keys[requested],
                                    "resolved": audit["attempts"][-1]["index"]}

    def parity(self, index):
        if not self.training:
            return super().parity(index)
        request = self.requested(index)
        previous = random.getstate(), np.random.get_state()
        try:
            seed_request(self.seed, self.epoch, request)
            seeded = random.getstate(), np.random.get_state()
            native = self.native[request]
            after = identity(serialize((random.getstate(), np.random.get_state())))
            random.setstate(seeded[0])
            np.random.set_state(seeded[1])
            traced, _, trace = super().__getitem__(index)
            replay = identity(serialize((random.getstate(), np.random.get_state())))
            if after != replay:
                raise ValueError(f"Traced RNG differs at outer request {request}")
            keys = ("processed_lidar", "processed_radar", "label_dict", "object_bbx_center",
                    "object_bbx_mask", "object_ids", "ego_flag", "pairwise_t_matrix")
            for key in keys:
                if serialize(native["ego"][key]) != serialize(traced["ego"][key]):
                    raise ValueError(f"Native versus traced {key} differs at outer request {request}")
            return trace
        finally:
            random.setstate(previous[0])
            np.random.set_state(previous[1])

    def collate(self, samples):
        batch, point, audit, xyz, sensor, targets, rows = super().collate(samples)
        ego = batch["ego"]
        keys = ("processed_lidar", "processed_radar", "label_dict", "object_bbx_center",
                "object_bbx_mask", "record_len", "ego_flag", "pairwise_t_matrix")
        fields = {key: identity(serialize(ego[key])) for key in keys}
        # Official training collation returns only the first sample's object IDs.
        fields["object_ids"] = identity(serialize([item["ego"]["object_ids"] for item, _, _ in samples]))
        fields["point_labels"] = identity(serialize(point))
        fields["requests"] = identity(audit["samples"])
        audit.update(fields=fields, common_input_sha=identity(fields), sensor_sha=identity(serialize(xyz)),
                     geometry_sha=identity(serialize(targets)))
        return batch, point, audit, xyz, sensor, targets, rows


def loader(ds, workers=None):
    workers = PROTOCOL["workers"] if workers is None else workers
    return DataLoader(ds, batch_size=PROTOCOL["batch_size"] if ds.training else 1,
                      drop_last=ds.training, shuffle=ds.training, num_workers=workers,
                      generator=torch.Generator().manual_seed(derive_seed("perm", ds.seed, ds.epoch)),
                      worker_init_fn=partial(worker_seed, seed=ds.seed, epoch=ds.epoch) if ds.training else None,
                      collate_fn=ds.collate, pin_memory=True)
