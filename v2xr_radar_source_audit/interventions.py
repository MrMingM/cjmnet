"""Only intervene in Radar inputs or the second (Radar) scatter output."""
from contextlib import contextmanager

import numpy as np
import torch


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ego_mask(record_len, flags):
    counts = record_len.detach().cpu().tolist()
    require(len(counts) == len(flags) and bool(counts), "Wrong number of scene flag lists")
    merged = []
    for count, group in zip(counts, flags, strict=True):
        require(len(group) == count and all(isinstance(x, (bool, np.bool_)) for x in group)
                and sum(group) == 1, "Expected one real ego flag in each scene")
        merged.extend(group)
    return torch.tensor(merged, dtype=torch.bool, device=record_len.device)


def alter_bev(x, ego, mode):
    if mode == "A" or mode.startswith("E"):
        return x
    require(mode in ("B", "C", "D", "M"), f"Unknown intervention {mode}")
    if mode == "M":
        result = x.clone()
        result[~ego] = x[~ego].flip(-2)
        return result
    keep = ego if mode == "B" else ~ego if mode == "C" else torch.zeros_like(ego)
    return x.masked_fill(~keep[:, None, None, None], 0)


def equal_points(ego_data, flags, seed):
    radar = ego_data["processed_radar"]
    xyzw, coords, counts = (radar[k] for k in ("voxel_features", "voxel_coords", "voxel_num_points"))
    n, cars = counts.detach().cpu().numpy(), coords[:, 0].detach().cpu().numpy()
    flags = flags.detach().cpu().numpy()
    removed = int(n[~flags[cars]].sum())
    total = int(n.sum())
    available = np.unique(cars)
    valid = np.arange(xyzw.shape[1])[None, :] < n[:, None]
    rng = np.random.default_rng(seed)
    protection = []
    for car in available:
        slots = np.flatnonzero(valid & (cars == car)[:, None])
        protection.append(int(rng.choice(slots)))
    targets = np.setdiff1d(np.flatnonzero(valid), protection, assume_unique=True)
    # Both exact point budget and keeping every nonempty source are required.
    diag = dict(matched=removed <= len(targets), delete=removed, before=total,
                active_sources=len(available), after=None)
    if not diag["matched"]:
        return None, diag
    if removed == 0:
        diag["after"] = total
        return ego_data, diag
    valid.ravel()[rng.choice(targets, size=removed, replace=False)] = False
    keep = torch.as_tensor(valid, device=xyzw.device)
    sizes = keep.sum(1)
    full = sizes > 0
    values = torch.zeros_like(xyzw[full])
    packed = torch.arange(xyzw.shape[1], device=xyzw.device)[None, :] < sizes[full, None]
    values[packed] = xyzw[keep]
    diag["after"] = int(sizes.sum())
    require(diag["after"] == total - removed and
            torch.equal(coords[full, 0].unique(), coords[:, 0].unique()), "Point budget or CAV support drift")
    return dict(ego_data, processed_radar=dict(
        voxel_features=values, voxel_coords=coords[full], voxel_num_points=sizes[full].to(counts.dtype))), diag


@contextmanager
def capture(model, ego_data, mode, audit_details):
    from v2xr_weather_l012.data import tensor_digest

    flags = ego_mask(ego_data["record_len"], ego_data["ego_flag"])
    info = {"ego_slots": torch.where(flags)[0].tolist(), "shapes": {}}
    scatters = []
    handles = []

    def scatter(_, args, result):
        x = result["spatial_features"]
        coords = result["voxel_coords"]
        require(x.ndim == 4 and x.shape[:2] == (len(flags), 64)
                and torch.isfinite(x).all().item(), "Invalid scatter shape or values")
        require(torch.equal(result["record_len"], ego_data["record_len"]), "Scatter grouping drift")
        require(not len(coords) or ((coords[:, 0] >= 0) & (coords[:, 0] < len(flags))).all().item(),
                "Scatter vehicle index out of range")
        present = torch.zeros_like(flags)
        present[coords[:, 0].long().unique()] = True
        require(torch.count_nonzero(x[~present]).item() == 0, "Nonzero scatter for an empty source")
        if not scatters:
            scatters.append(x)
            info["lidar_bev"] = tensor_digest(x)
            return None
        require(len(scatters) == 1, "Unexpected scatter call count")
        y = alter_bev(x, flags, mode)
        if mode in ("B", "C", "D"):
            keep = flags if mode == "B" else ~flags if mode == "C" else torch.zeros_like(flags)
            require(torch.equal(x[keep], y[keep]) and torch.count_nonzero(y[~keep]).item() == 0,
                    "Radar source mask changed a kept source or failed to zero a disabled source")
        if mode == "M":
            require(torch.equal(x[flags], y[flags]) and
                    torch.equal(x[~flags], y[~flags].flip(-2)), "Mirror changed source features")
        if audit_details:
            info["radar_before_by_cav"] = torch.count_nonzero(x, dim=(1,2,3)).tolist()
            info["radar_after_by_cav"] = torch.count_nonzero(y, dim=(1,2,3)).tolist()
            info["radar_bev_before"] = tensor_digest(x)
            info["radar_bev_after"] = tensor_digest(y)
        scatters.append(y)
        if y is not x:
            return dict(result, spatial_features=y, spatial_features_3d=y.unsqueeze(2))
        return None

    def backbone(_, args):
        joint = args[0]["spatial_features"]
        require(len(scatters) == 2 and joint.shape == (len(flags),128,*scatters[0].shape[2:]) and
                torch.equal(joint[:, :64], scatters[0]) and torch.equal(joint[:, 64:], scatters[1]) and
                torch.equal(args[0]["record_len"], ego_data["record_len"]), "Incorrect fusion input")
        info["shapes"]["backbone_input"] = list(joint.shape)

    def watch(name, tensor):
        require(torch.isfinite(tensor).all().item(), f"Nonfinite output at {name}")
        info["shapes"][name] = list(tensor.shape)
        if audit_details:
            info[name] = tensor_digest(tensor)

    handles += [model.scatter.register_forward_hook(scatter),
                model.backbone.register_forward_pre_hook(backbone)]
    for i, module in enumerate(model.backbone.fuse_modules):
        handles.append(module.register_forward_pre_hook(
            lambda _,args,i=i:watch(f"before_attfuse_{i}",args[0])))
    try:
        yield info
        require("backbone_input" in info["shapes"] and
                all(f"before_attfuse_{i}" in info["shapes"]
                    for i in range(len(model.backbone.fuse_modules))), "Missing stage capture")
    finally:
        for hook in handles:
            hook.remove()
