"""Trace actual slots and separate deployable evidence from annotation-only labels."""
import numpy as np
import torch

from gspr_center_reconstruction_mechanism_c.frozen_adapter import Capture as HistoryCapture
from gspr_evidential_geometry_cooperation.models.degradation_encoder import masses
from gspr_observation_guided_center_reconstruction.targets import (
    anchor_targets,
    point_membership,
    traceable_slots,
)


def maps(sample, boxes, excluded, cfg):
    rows = []
    size = cfg["height"] * cfg["width"]
    for cav, slot, source in zip(sample["scans"], sample["slots"], sample["source"], strict=True):
        fs = slot.features
        active = np.arange(fs["voxel_features"].shape[1])[None, :] < fs["voxel_num_points"][:, None]
        historical = traceable_slots(fs, cav.points)
        physical = historical & (slot.ids >= 0)
        tags = np.full(active.shape, -1, np.int8)
        ids = slot.ids >= 0
        lab = np.asarray(source["slots"], dtype=np.int8)
        tags[ids] = np.where(lab >= 0, 1 - lab, -1)
        tags[~physical] = -1
        traced = anchor_targets(fs, tags, boxes, excluded, cfg)
        y, x = fs["voxel_coords"][:, -2:].T // cfg["stride"]
        if (y < 0).any() or (y >= cfg["height"]).any() or (x < 0).any() or (x >= cfg["width"]).any():
            raise ValueError("Coarse slot index outside historical grid")
        cell = np.broadcast_to((y * cfg["width"] + x)[:, None], active.shape)[active]
        cloud = fs["voxel_features"][active]
        labels = tags[active]
        membership = np.full(len(cloud), -1, dtype=int)
        for t, ii in enumerate(point_membership(cloud, boxes)):
            membership[ii] = np.where(membership[ii] != -1, -2, t)
        for ii in point_membership(cloud, excluded):
            membership[ii] = -2
        owner = np.full(size, -1, dtype=int)
        owner[traced["cell"]] = traced["owner"]

        def n(mask):
            return np.bincount(cell[mask], minlength=size)

        count = n(physical[active])
        added = n(labels == 0)
        retained = n(labels == 1)
        bg = n((labels == 1) & (membership == -1))
        unknown = n((labels < 0) | (membership == -2))
        if (retained + added > count).any():
            raise ValueError("Labelled slots exceed eligible physical slots")
        rows.append(
            dict(
                cav=str(cav.cav),
                historical=historical,
                physical=physical,
                owner=owner,
                sites=traced["sites"],
                points=traced["points"],
                count=count,
                retained=retained,
                added=added,
                background=bg,
                unknown=unknown,
                mixed=((bg > 0) & (owner >= 0)) | ((added > 0) & (retained > 0)),
                cloud=cloud[physical[active]],
                sensor_xy=np.asarray(cav.matrix)[:2, 3],
            )
        )
    return rows


def moments(coords, point, physical, cfg, vehicles):
    valid = point["point_valid_mask"] & physical
    br, bn, u = masses(point["point_evidence"].detach().float(), valid)
    c, z, y, x = coords.long().unbind(1)
    h, w = cfg["height"], cfg["width"]
    if (z != 0).any() or (c < 0).any() or (c >= vehicles).any():
        raise ValueError("Unexpected pillar height or source index")
    cell = c * h * w + (y // cfg["stride"]) * w + x // cfg["stride"]
    rows = torch.stack((valid.float().sum(1), br.sum(1), bn.sum(1), u.sum(1)), 1)
    sums = rows.new_zeros((vehicles * h * w, 4)).index_add_(0, cell, rows)
    nonempty = sums[:, 0] > 0
    out = sums[:, 1:] / sums[:, :1].clamp_min(1)
    torch.testing.assert_close(out[nonempty].sum(1), torch.ones_like(out[nonempty, 0]), atol=2e-6, rtol=2e-6)
    if out[~nonempty].any() or not torch.isfinite(out).all():
        raise ValueError("Invalid off-grid or nonfinite evidence")
    return out.reshape(vehicles, h * w, 3), sums[:, 0].reshape(vehicles, h * w)


class Capture(HistoryCapture):
    """Keep historical model inputs intact. Collect new evidence from the same native forward."""

    def __init__(self, model, cfg, physical, diagnostic_physical):
        super().__init__(model, cfg, physical)
        self.diagnostic_physical = diagnostic_physical

    def mix(self, module, args, fused):
        super().mix(module, args, fused)
        self.diagnostic, self.counts = moments(
            self.voxels["voxel_coords"], self.point, self.diagnostic_physical, self.cfg, len(args[0])
        )
        self.first_identity = None

    def cache_first(self, module, args, out):
        super().cache_first(module, args, out)
        self.first_identity = (
            (out.data_ptr(), out._version) if not out.is_inference() else (out.data_ptr(), None)
        )
