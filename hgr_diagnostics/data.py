"""Observe the official loader, keeping source labels beside the exact same scan."""
from contextlib import ExitStack
import math
from pathlib import Path

import numpy as np


def voxel_xy(xyz, minimum, step, grid):
    ijk = np.floor((xyz[:, :3] - minimum[:3]) / step).astype(np.int32)
    keep = ((ijk >= 0) & (ijk < grid)).all(1)
    return keep, ijk[keep, 1]*grid[0] + ijk[keep, 0]


def slot_source(physical, source, slots):
    """Exact XYZI joins within a single read. Conflicting duplicates stay unknown."""
    if len(slots) == 0:
        return np.zeros(0, dtype=np.int8)
    def view(rows):
        return np.ascontiguousarray(rows, dtype=np.float32).view([
            ("x", "f4"), ("y", "f4"), ("z", "f4"), ("i", "f4")]).reshape(-1)
    points = view(physical)
    sorted_index = points.argsort(kind="stable")
    sorted_points = points[sorted_index]
    retained = view(slots)
    left = np.searchsorted(sorted_points, retained)
    right = np.searchsorted(sorted_points, retained, side="right")
    if np.any(left == right):
        raise ValueError("A physical voxel point does not occur in the original post-FOV scan")
    ordered = source[sorted_index]
    changes = np.r_[0, np.cumsum(np.r_[False, ordered[1:] != ordered[:-1]])]
    return np.where(changes[right] == changes[left+1], ordered[left], -1).astype(np.int8)


class ObservedDataset:
    def __init__(self, dataset, weather, frames, control=False):
        self.dataset, self.weather, self.frames, self.control = dataset, weather, frames, control

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        from opencood.data_utils.datasets.opv2v import intermediate_fusion_dataset as module
        from opencood.utils import pcd_utils
        from predict import live_gt_observer
        from support import patched

        dataset = self.dataset
        expected = self.frames[index]
        frame_key = expected["frame_key"]
        condition = expected["conditions"][self.weather]
        expected_cars = condition["context"]["participating_cavs"]
        if self.control:
            item = dataset.collate_batch_test([dataset[index]])
            return index, item
        scans, reading, context = [], {}, {}
        original_read = pcd_utils.pcd_to_np
        original_retrieve = dataset.retrieve_base_data
        original_car = dataset.get_item_single_car
        original_fov = dataset.mask_ego_fov_flag
        original_shuffle = module.shuffle_points

        def read(path, *args, **kwargs):
            result = original_read(path, *args, **kwargs)
            if kwargs.get("get_weather"):
                points, labels = result
                if (labels.shape != (len(points),) or not np.isfinite(labels).all()
                        or not np.isfinite(points).all() or np.any((labels < 0) | (labels > 1))):
                    raise ValueError(f"Invalid source-label channel or LiDAR points: {path}")
                reading[id(points)] = (str(path), labels)
            return result

        def retrieve(i, *args, **kwargs):
            result = original_retrieve(i, *args, **kwargs)
            data, scene_index, stamp = result
            db = dataset.scenario_database[scene_index]
            scene = Path(next(iter(db.values()))[stamp]["yaml"]).parent.parent.name
            if i != index or [scene, stamp] != frame_key:
                raise ValueError("Official loader changed physical frame")
            context["stamp"] = stamp
            for cav, row in data.items():
                path, labels = reading[id(row["lidar_np"])]
                if (row["time_delay"] != 0 or Path(path) != Path(db[cav][stamp]["lidar"])
                        or not np.array_equal(row["de_lidar_np"], row["lidar_np"][labels == 0])):
                    raise ValueError(f"Wrong timestamp or source channel alignment: {path}")
            return result

        def shuffle(points):
            if id(points) != context.get("active_id"):
                return original_shuffle(points)
            replay = np.random.RandomState(0)
            replay.set_state(np.random.get_state())
            order = replay.permutation(len(points))
            result = original_shuffle(points)
            if not np.array_equal(result, points[order]):
                raise ValueError("Official shuffle did not use the expected point order")
            context.update(indices=order, stage="range")
            return result

        def track_filter(function, stage, next_stage):
            def observe(points, *args):
                result = function(points, *args)
                if context.get("stage") == stage:
                    tagged = np.column_stack((points, context["indices"]))
                    subset = function(tagged, *args)
                    if not np.array_equal(subset[:, :4], result):
                        raise ValueError(f"Point ID audit failed at {stage}")
                    context.update(indices=subset[:, 4].astype(np.int64), stage=next_stage)
                return result
            return observe

        def fov(selected, points, ego_params):
            result = original_fov(selected, points, ego_params)
            if context.get("stage") == "fov":
                # These coordinates have already been projected by the official loader.
                tagged = np.column_stack((points, context["indices"])).astype(points.dtype)
                subset = original_fov(selected, tagged, ego_params)
                if not np.array_equal(subset[:, :4], result):
                    raise ValueError("Point ID audit failed at field-of-view filter")
                context.update(points=result.copy(), indices=subset[:, 4].astype(np.int64), stage="done")
            return result

        def car(selected, ego_pose, ego_params):
            points = selected["lidar_np"]
            context.update(active_id=id(points), stage="shuffle")
            result = original_car(selected, ego_pose, ego_params)
            if context["stage"] != "done":
                raise ValueError("Official LiDAR filter chain changed")
            path, labels = reading[id(points)]
            keep = context["indices"]
            aligned = context["points"]
            source = (labels[keep] != 0).astype(np.int8)
            transform = np.asarray(selected["params"]["transformation_matrix"])
            # Verify the projection against a small set of original sensor-local rows.
            if len(keep):
                sample = np.linspace(0, len(keep)-1, min(16, len(keep)), dtype=int)
                probe = points[keep[sample], :3] @ transform[:3, :3].T + transform[:3, 3]
                if not np.allclose(probe, aligned[sample, :3], rtol=0, atol=3e-5):
                    raise ValueError("Projection and recorded LiDAR transform disagree")
            scans.append(dict(car=str(selected["id"]), points=aligned, source=source,
                              pose=np.asarray(selected["params"]["lidar_pose"]), transform=transform,
                              raw_count=len(points), raw_nonzero=int(np.count_nonzero(labels)),
                              label_levels=np.unique(labels), path=path,
                              fallback=not np.array_equal(aligned, result["projected_lidar"])))
            context["stage"] = None
            return result

        with ExitStack() as stack:
            for obj, name, wrapper in (
                (pcd_utils, "pcd_to_np", read), (dataset, "retrieve_base_data", retrieve),
                (dataset, "get_item_single_car", car), (dataset, "mask_ego_fov_flag", fov),
                (module, "shuffle_points", shuffle),
                (module, "mask_points_by_range", track_filter(module.mask_points_by_range, "range", "self")),
                (module, "mask_ego_points", track_filter(module.mask_ego_points, "self", "fov")),
            ):
                stack.enter_context(patched(obj, name, wrapper))
            raw = dataset[index]
        batch = dataset.collate_batch_test([raw])
        ego = batch["ego"]
        poses = np.asarray(ego["lidar_pose"][0])
        if ([s["car"] for s in scans] != expected_cars or not scans or scans[0]["car"] != condition["context"]["ego"]
                or int(ego["record_len"][0]) != len(scans) or not bool(ego["ego_flag"][0][0])
                or not np.array_equal(poses, np.stack([s["pose"] for s in scans]))):
            raise ValueError(f"Official vehicle membership, order or pose changed: {frame_key}")
        if not np.array_equal(raw["ego"]["pairwise_t_matrix"], np.broadcast_to(np.eye(4), (dataset.max_cav, dataset.max_cav, 4, 4))):
            raise ValueError("Inputs are not in the expected common ego coordinate system")
        _, live_gt = live_gt_observer(dataset.post_processor, batch, dataset.post_processor.generate_gt_bbx)
        return index, batch, scans, live_gt


def choose_smoke(frames):
    # Earliest frame in three distinct scenes. Identical indices for all weathers.
    first_by_scene = {}
    for i, frame in enumerate(frames):
        first_by_scene.setdefault(frame["frame_key"][0], i)
    indices = list(first_by_scene.values())[:3]
    if len(indices) != 3:
        raise ValueError("Three validation scenes are required for the smoke test")
    return indices


def align_raw(scans, voxels, bounds, steps, grid):
    coords = voxels["voxel_coords"].numpy().astype(np.int32)
    features = voxels["voxel_features"].numpy()
    counts = voxels["voxel_num_points"].numpy().astype(np.int32)
    valid = np.arange(features.shape[1])[None] < counts[:, None]
    if (coords.shape != (len(counts), 4) or np.any(coords[:, 1] != 0) or not len(coords)
            or not np.isfinite(features).all() or np.any(counts <= 0) or np.any(counts > features.shape[1])
            or np.any(coords[:, 0] < 0) or np.any(coords[:, 0] >= len(scans))):
        raise ValueError("Invalid official voxel layout")
    ny, nx = grid[1], grid[0]
    if np.any(coords[:, 2:] < 0) or np.any(coords[:, 2:] >= (ny, nx)):
        raise ValueError("Voxel index outside the official scatter shape")
    indices = coords[:, 2]*nx + coords[:, 3]
    raw_cells, pack_points, pack_source = [], [], []
    source = np.full(valid.shape, -1, dtype=np.int8)
    for agent, scan in enumerate(scans):
        points, labels = scan["points"], scan["source"]
        rows = coords[:, 0] == agent
        if not rows.any() or len(np.unique(indices[rows])) != rows.sum():
            raise ValueError("Voxel/car ordering or uniqueness failed")
        keep, raw_ids = voxel_xy(points, bounds, steps, grid)
        cell, inverse = np.unique(raw_ids, return_inverse=True)
        physical = np.bincount(inverse, minlength=len(cell))
        additions = np.bincount(inverse, weights=labels[keep], minlength=len(cell)).astype(np.int32)
        raw_cells.append(np.column_stack((np.full(len(cell), agent), cell, physical, additions)))
        pack_points.append(points)
        pack_source.append(labels)
        if not scan["fallback"]:
            positions = np.searchsorted(cell, indices[rows])
            if (np.any(positions >= len(cell)) or not np.array_equal(cell[positions], indices[rows])
                    or np.any(physical[positions] < counts[rows])):
                raise ValueError("Physical grid does not cover original model voxels")
            select = valid & rows[:, None]
            slots = features[select]
            source[select] = slot_source(points, labels, slots)
            kept, cell_ids = voxel_xy(slots, bounds, steps, grid)
            if not kept.all() or not np.array_equal(cell_ids, np.repeat(indices[rows], counts[rows])):
                raise ValueError("Input point slots and common pillar grid disagree")
    distances = np.stack([s["transform"][:3, 3] for s in scans])
    if not np.allclose(distances[0], 0, rtol=0, atol=1e-8):
        raise ValueError("Ego sensor origin is not at ego origin")
    return dict(coords=coords, cell=indices, count=counts, valid=valid, points=features[valid],
                point_source=source[valid], raw_cells=np.concatenate(raw_cells).astype(np.int32),
                raw_points=np.concatenate(pack_points), raw_source=np.concatenate(pack_source),
                raw_offsets=np.r_[0, np.cumsum([len(p) for p in pack_points])],
                raw_input_count=np.asarray([s["raw_count"] for s in scans]),
                raw_input_nonzero=np.asarray([s["raw_nonzero"] for s in scans]),
                label_levels=np.unique(np.concatenate([s["label_levels"] for s in scans])),
                fallback=np.asarray([s["fallback"] for s in scans]),
                car=np.asarray([s["car"] for s in scans]), poses=np.stack([s["pose"] for s in scans]),
                transforms=np.stack([s["transform"] for s in scans]), origins=distances)
