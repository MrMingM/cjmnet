"""Tie paired clean inputs to the successful native callback after any empty-GT retry."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np

from gspr_context_propagation_a7.common import array_sha, patched
from gspr_stage2_supervision_validation.common import identity, read, require
from gspr_stage2_supervision_validation.labelled_training_dataset import build
from gspr_stage2_supervision_validation.preflight import train_manifest

from gspr_observation_guided_center_reconstruction.targets import anchor_targets, traceable_slots


def dataset(runtime, history, cfg, paired):
    train = Path(history["train"])
    audit = Path(history["train_audit"])
    require(audit, history["train_audit_sha256"])
    levels = read(audit)
    require(train / "manifest.json", levels["manifest_sha256"])
    traced, sampling = build(runtime, train, train_manifest(train, False), levels, cfg["recipe"])
    return Paired(traced, cfg, paired), sampling


def check_pair(key, cav, clean, student, parse):
    clean_id, weather = parse(clean)
    observed, condition = parse(student)
    expected = (key[0], cav, key[1])
    if clean_id != expected or observed != expected or weather != "clean":
        raise ValueError(f"Clean/student frame or source mismatch: {expected}, {clean_id}, {observed}")
    return condition


class Paired:
    def __init__(self, traced, cfg, paired):
        from opencood.data_utils.pre_processor import build_preprocessor

        self.traced, self.cfg, self.paired = traced, cfg, paired
        self.clean_pre = build_preprocessor(traced.native.params["preprocess"], train=True) if paired else None
        self.indices = None

    def __len__(self):
        return len(self.traced) if self.indices is None else len(self.indices)

    def __getitem__(self, index):
        from opencood.data_utils.datasets.opv2v import intermediate_fusion_dataset as module
        from opencood.utils import pcd_utils

        if self.indices is not None:
            index = self.indices[index]
        traced, cfg = self.traced, self.cfg
        native = traced.native
        retrieve, car = native.retrieve_base_data, native.get_item_single_car
        capture, actual, attempts = [], {}, []

        def pick(idx, *args, **kwargs):
            attempts.append(int(idx))
            rows, scene, stamp = retrieve(idx, *args, **kwargs)
            capture.clear()
            key = traced.keys[idx]
            if key[1] != stamp:
                raise ValueError("Actual successful timestamp differs from native loader")
            actual.update(key=key, scene=scene)
            return rows, scene, stamp

        def observe(selected, ego_pose, ego_params):
            row = car(selected, ego_pose, ego_params)
            capture.append(
                (
                    selected,
                    ego_pose,
                    ego_params,
                    row["projected_lidar"],
                    row["object_ids"],
                    row["object_bbx_center"],
                )
            )
            return row

        with ExitStack() as stack:
            stack.enter_context(patched(native, "retrieve_base_data", pick))
            stack.enter_context(patched(native, "get_item_single_car", observe))
            batch = traced[index]
        rows, trace = batch["_stage2"]
        ego = batch["ego"]
        ids = list(map(str, ego["object_ids"]))
        boxes = ego["object_bbx_center"][ego["object_bbx_mask"].astype(bool)]
        if (
            len(boxes) != len(set(ids))
            or len(boxes) != len(ids)
            or ego["ego_flag"] != [True] + [False] * (len(rows) - 1)
        ):
            raise ValueError("Training identity or ego order differs")
        candidates = [(str(name), b) for *_, names, bb in capture for name, b in zip(names, bb, strict=True)]
        if any(
            not any(oid == name and np.array_equal(box, b) for name, b in candidates)
            for oid, box in zip(ids, boxes, strict=True)
        ):
            raise ValueError(
                "Fixed training target geometry or identity differs from unfiltered per-CAV annotations"
            )
        # Native unfiltered annotations protect objects dropped by the weather-dependent scoring filter.
        excluded = [
            b for *_, names, bb in capture for name, b in zip(names, bb, strict=True) if str(name) not in ids
        ]
        side = dict(
            requested=int(index),
            attempts=attempts,
            frame=actual["key"],
            ids=ids,
            boxes=boxes,
            excluded_boxes=np.asarray(excluded, dtype=float).reshape(-1, 7),
            student_trace=trace,
            student=[],
            clear=[],
            files=[],
            clean_ego=None,
            fallback=[],
            rosters=[],
            conditions=[],
            physical=[],
        )
        for i, (entry, snapshot) in enumerate(zip(rows, capture, strict=True)):
            cav, rel, features, labels, fallback = entry
            selected, ego_pose, ego_params, post_fov, names, bb = snapshot
            physical = traceable_slots(features, post_fov, fallback)
            if ((labels < 0) & physical).any():
                raise ValueError("Unclassified slot entered an unambiguous physical anchor")
            side["physical"].append(physical)
            scene, stamp = actual["key"]
            record = native.scenario_database[actual["scene"]][cav][stamp]
            clear_path = Path(record["lidar"]).resolve(strict=True)
            weather = check_pair((scene, stamp), cav, clear_path, Path(rel), traced.pair_key)
            matrix = np.asarray(selected["params"]["transformation_matrix"])
            from opencood.utils.transformation_utils import x1_to_x2

            pose = selected["params"]["lidar_pose"]
            if not np.allclose(matrix, x1_to_x2(pose, ego_pose), rtol=0, atol=3e-5):
                raise ValueError("Source-to-ego projection disagrees with source and ego poses")
            if (
                str(selected["id"]) != cav
                or not np.array_equal(pose, ego["lidar_pose"][i])
                or selected["time_delay"]
                or (i == 0 and not np.allclose(matrix, np.eye(4), atol=1e-5))
                or not np.allclose(matrix, selected["params"]["gt_transformation_matrix"], atol=1e-5)
            ):
                raise ValueError("Teacher/student source, pose or synchronous transform mismatch")
            side["fallback"].append(fallback)
            side["rosters"].append(cav)
            side["conditions"].append(weather)
            if not self.paired:
                continue
            clean_rel = clear_path.relative_to(traced.root).as_posix()
            require(clear_path, traced.hashes[clean_rel])
            yaml = Path(record["yaml"]).resolve(strict=True)
            yaml_rel = yaml.relative_to(traced.root).as_posix()
            require(yaml, traced.hashes[yaml_rel])
            raw, green = pcd_utils.pcd_to_np(str(clear_path), get_weather=True)
            if (green != 0).any() or not np.isfinite(raw).all():
                raise ValueError("Invalid Train clean reference")
            seed = int.from_bytes(sha256(clean_rel.encode()).digest()[:4], "little")
            points = raw[np.random.RandomState(seed).permutation(len(raw))]
            points = module.mask_ego_points(
                module.mask_points_by_range(points, native.params["preprocess"]["cav_lidar_range"])
            )
            points[:, :3] = module.box_utils.project_points_by_matrix_torch(points[:, :3], matrix)
            points = native.mask_ego_fov_flag(selected, points, ego_params)
            clear = {k: v.copy() for k, v in self.clean_pre.preprocess(points).items()}
            clear_physical = traceable_slots(clear, points)
            side["clear"].append(
                anchor_targets(clear, np.where(clear_physical, 1, -1).astype(np.int8), boxes, excluded, cfg)
            )
            side["student"].append(
                anchor_targets(features, np.where(physical, labels, -1), boxes, excluded, cfg, fallback)
            )
            if i == 0:
                side["clean_ego"] = clear
            side["files"].append(
                dict(
                    clean=clean_rel,
                    student=rel,
                    yaml=yaml_rel,
                    sha256=[traced.hashes[k] for k in (clean_rel, rel, yaml_rel)],
                    pose=list(map(float, pose)),
                    transform=matrix.tolist(),
                    clean_slots=array_sha(
                        clear["voxel_features"], clear["voxel_coords"], clear["voxel_num_points"]
                    ),
                )
            )
        side["pair_hash"] = identity(
            dict(
                frame=list(actual["key"]),
                roster=side["rosters"],
                files=side["files"],
                ids=ids,
                gt=array_sha(boxes),
                student_trace=trace,
            )
        )
        batch["_paired"] = side
        return batch

    def collate(self, samples):
        sides = [v.pop("_paired") for v in samples]
        native, labels, audit = self.traced.collate(samples)
        # Physical provenance of placeholders comes from preprocessing, independent of weather classes.
        import torch

        physical = torch.from_numpy(np.concatenate([v for side in sides for v in side.pop("physical")]))
        keep = ("processed_lidar", "record_len", "label_dict")
        minimal = {"ego": {k: native["ego"][k] for k in keep}}
        return minimal, labels, audit, sides, physical
