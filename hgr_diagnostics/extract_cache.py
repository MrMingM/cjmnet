"""Server-only frozen A1 extraction and paired cache acceptance."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import os
from pathlib import Path
import random
import shutil
import zipfile
import torch
import numpy as np

from hgr_diagnostics.common import CFG, WEATHERS, checked, digest, identity, read_json, sealed, write_json
from hgr_diagnostics.data import ObservedDataset, align_raw, choose_smoke
from hgr_diagnostics.equivalence import acceptance_errors, differences
from hgr_diagnostics.inputs import Inputs, environment, gpu_idle, paths_for_original, verify_sources
from hgr_diagnostics.trace import cpu_a1_log_histograms, finish_trace, geometry, observe_model


def seed(value=CFG["seed"]):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def setup(inputs):
    from observe import bootstrap, module_inventory, normalize_state
    bootstrap(inputs.runtime)
    from models import Model
    from opencood.hypes_yaml import yaml_utils

    seed()
    hypes = yaml_utils.load_yaml(str(inputs.config))
    args = hypes["model"]["args"]
    if (hypes["model"]["core_method"] != "point_pillar_intermediate"
            or args["use_modality"] != "processed_lidar"
            or list(args["point_pillar_scatter"]["grid_size"]) != [704, 200, 1]
            or args["voxel_size"] != [0.4, 0.4, 4]
            or hypes["preprocess"]["args"]["max_points_per_voxel"] != 32
            or hypes["postprocess"]["order"] != "hwl"):
        raise ValueError("Config is not the historical LiDAR-only A1 evaluation config")
    state = normalize_state(torch.load(inputs.weight, map_location="cpu", weights_only=True))
    model = Model(args, "A1")
    expected = model.state_dict()
    if (len(state) != 192 or state.keys() != expected.keys()
            or any(state[k].shape != expected[k].shape or state[k].dtype != expected[k].dtype for k in expected)):
        raise ValueError("A1 checkpoint does not match all 192 original state tensors")
    model.load_state_dict(state, strict=True)
    if any(not torch.equal(v, state[k]) for k, v in model.state_dict().items()):
        raise ValueError("A1 checkpoint tensor mismatch")
    model.requires_grad_(False).eval().to("cuda:0")
    for name, module in module_inventory(inputs.runtime).items():
        if module["path"].endswith(".so"):
            print(f"Loaded native operator {name}: {module['sha256']}", flush=True)
    return hypes, model


def dataset_for(inputs, hypes, weather, train_bins=False):
    from opencood.data_utils.datasets import build_dataset
    from common import jsonable
    h = deepcopy(hypes)
    h["validate_dir"] = str(inputs.train / "train" if train_bins else inputs.overlay)
    h["eval_sim"] = weather != "clean"
    if weather != "clean":
        h["sim_weather"] = CFG["weather_suffix"][weather]
    if not train_bins:
        reference = deepcopy(inputs.validate_protocol["evaluated_configs"][weather])
        reference["validate_dir"] = h["validate_dir"]
        if jsonable(h) != reference:
            raise ValueError(f"Parsed evaluation config differs from D-1B: {weather}")
    dataset = build_dataset(h, visualize=True, train=False)
    if (dataset.max_cav != 7 or not dataset.fov or not dataset.proj_first or not dataset.use_Lidar
            or dataset.use_Radar or dataset.use_DeLidar or dataset.training or dataset.train):
        raise ValueError("Wrong official evaluation dataset path")
    if not train_bins:
        if len(dataset) != CFG["frames"] or len(dataset.scenario_database) != CFG["scenes"]:
            raise ValueError("Official validation scale differs")
        for i, scene in enumerate(inputs.scenes):
            db = dataset.scenario_database[i]
            if list(db) != scene["agents"] or not db[scene["ego"]]["ego"]:
                raise ValueError("Validation ego/CAV database differs")
            for car, frames in db.items():
                if [key for key in frames if key != "ego"] != scene["timestamps"]:
                    raise ValueError("Validation timestamps differ across vehicles")
                for stamp in scene["timestamps"]:
                    expected = inputs.overlay / scene["scene"] / car / (stamp + CFG["weather_suffix"][weather] + ".pcd")
                    if Path(frames[stamp]["lidar"]) != expected:
                        raise ValueError(f"Official weather suffix mismatch: {expected}")
    return dataset


def numpy(tensor):
    return tensor.detach().cpu().numpy()


def move_inference_inputs(batch):
    from opencood.tools.train_utils import to_device
    # Only these fields are read by the official base and A1. GT stays in the
    # batch used by the independent observer, and is not passed to the detector.
    ego = batch["ego"]
    input_fields = ("processed_lidar", "record_len", "ego_flag", "lidar_pose")
    model_input = to_device({key: ego[key] for key in input_fields}, torch.device("cuda:0"))
    post = to_device({"ego": {k: ego[k] for k in ("anchor_box", "transformation_matrix")}}, torch.device("cuda:0"))
    return model_input, post


def assert_same_loader(left, right, context):
    if type(left) is not type(right):
        raise ValueError(f"Observed loader input type changed: {context}")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError(f"Observed loader fields changed: {context}")
        for key in left:
            assert_same_loader(left[key], right[key], f"{context}/{key}")
        return
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise ValueError(f"Observed loader input length changed: {context}")
        for i, (first, second) in enumerate(zip(left, right)):
            assert_same_loader(first, second, f"{context}/{i}")
        return
    if isinstance(left, torch.Tensor):
        same = left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        same = left.dtype == right.dtype and np.array_equal(left, right)
    else:
        same = left == right
    if not same:
        raise ValueError(f"Observed loader inputs changed: {context}")


@contextmanager
def original_backend():
    prior = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(False)
    try:
        yield
    finally:
        torch.set_deterministic_debug_mode(prior)


def forward(device_inputs, dataset, model, observe=False, capture_example=False):
    model_input, post = device_inputs
    observer = observe_model(model, capture_example) if observe else nullcontext()
    with cpu_a1_log_histograms(model), observer as observed:
        output = model(model_input)
    if any(not torch.isfinite(value).all() for value in output.values()):
        raise ValueError("Nonfinite original detector outputs")
    # Reuse native final-box processing. Anchor boxes and identity transform are sufficient.
    boxes, scores = dataset.post_processor.post_process(post, {"ego": output})
    if boxes is not None and (scores is None or boxes.shape != (len(scores), 8, 3)
                              or not torch.isfinite(boxes).all() or not torch.isfinite(scores).all()):
        raise ValueError("Nonfinite or malformed final predictions")
    trace = None
    if observed is not None:
        chunks, captured = observed
        trace = finish_trace(chunks, captured)
        trace.update(captured.get("example", {}))
    return output, boxes, scores, trace


def fixed_matches(boxes, scores, fixed):
    from evaluate import official_match_trace, statistics
    from opencood.utils import common_utils
    from support import corner_array
    targets = torch.from_numpy(corner_array(fixed))
    ids = [r["object_id"] for r in fixed]
    boxes = None if boxes is None else boxes.detach().cpu()
    scores = None if scores is None else scores.detach().cpu()
    pred = np.empty((0, 8, 3), dtype=np.float32) if boxes is None else numpy(boxes)
    confidence = np.zeros(0, dtype=np.float32) if scores is None else numpy(scores)
    stat = statistics()
    matches, iou = [], np.zeros(len(ids), dtype=np.float32)
    for threshold in stat:
        pairs, _ = official_match_trace(boxes, scores, targets, ids, stat, threshold)
        pairs = {p["object_id"]: p for p in pairs}
        matches.append([pairs[k]["prediction_index"] if k in pairs else -1 for k in ids])
        if threshold == .7:
            iou[:] = [pairs[k]["iou"] if k in pairs else 0 for k in ids]
    best_iou = np.zeros(len(ids), dtype=np.float32)
    if len(pred) and len(ids):
        polygons = common_utils.convert_format(pred)
        for i, polygon in enumerate(common_utils.convert_format(numpy(targets))):
            best_iou[i] = np.max(common_utils.compute_iou(polygon, polygons))
    if not np.isfinite(best_iou).all():
        raise ValueError("Nonfinite fixed-box overlap")
    return dict(gt_ids=np.asarray(ids, dtype=str), gt_corners=numpy(targets), prediction=pred,
                confidence=confidence, prediction_none=np.asarray(boxes is None),
                matches=np.asarray(matches, dtype=np.int32), match_iou=iou, best_iou=best_iou,
                tp=np.asarray([v["tp"] for v in stat.values()], dtype=np.int8),
                sorted_scores=np.asarray(stat[.7]["score"], dtype=np.float32))


def roi_membership(payload, fixed):
    from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from opencood.utils.box_utils import corner_to_center
    centers = np.asarray([r["box"] for r in fixed], dtype=np.float32).reshape(-1, 7)
    pcenters = corner_to_center(payload["prediction"], order="hwl")
    boxes = np.concatenate((centers, pcenters))[:, [0, 1, 2, 5, 4, 3, 6]].astype(np.float32)
    agents = len(payload["car"])
    roi = np.zeros((len(boxes), agents, 5), dtype=np.int32)
    point_pillar = np.repeat(np.arange(len(payload["coords"]), dtype=np.int32), payload["count"])
    point_agent = payload["coords"][point_pillar, 0]
    membership = []
    for car in range(agents):
        if not len(boxes):
            break
        start, stop = payload["raw_offsets"][car:car+2]
        if stop > start:
            raw = points_in_boxes_cpu(payload["raw_points"][start:stop, :3], boxes)
            labels = payload["raw_source"][start:stop]
            roi[:, car, 0] = raw.sum(1)
            roi[:, car, 1] = raw @ (labels == 0).astype(np.int32)
        if payload["fallback"][car]:
            continue
        active = point_agent == car
        points = payload["points"][active, :3]
        if len(points):
            network = points_in_boxes_cpu(points, boxes)
            checked_binary = payload["point_source"][active]
            roi[:, car, 2] = network.sum(1)
            roi[:, car, 3] = network @ (checked_binary == 0).astype(np.int32)
            roi[:, car, 4] = network @ (checked_binary < 0).astype(np.int32)
            object_index, point_index = np.nonzero(network)
            membership.append(np.unique(np.column_stack((object_index, point_pillar[active][point_index])), axis=0))
    return dict(roi=roi, roi_pillars=np.concatenate(membership).astype(np.int32) if membership else np.zeros((0, 2), dtype=np.int32),
                roi_centers=np.concatenate((centers, pcenters)).astype(np.float32))


def snapshot(result):
    output, boxes, scores, _ = result
    return {**{k: numpy(v) for k, v in output.items()},
            "boxes": None if boxes is None else numpy(boxes), "scores": None if scores is None else numpy(scores)}


def smoke_forward(item, control_batch, dataset, model, fixed, review):
    context = f"{review['weather']}/{review['frame_key']}"
    gpu_input = move_inference_inputs(item[1])
    reference = move_inference_inputs(control_batch)
    assert_same_loader(reference, gpu_input, context)
    review["step"] = "original_repeat"
    with original_backend():
        first = snapshot(forward(gpu_input, dataset, model))
        second = snapshot(forward(gpu_input, dataset, model))
    comparisons = review["comparisons"]
    comparisons["original_repeat"] = differences(first, second)
    review["step"] = "deterministic_repeat"
    strict_first = snapshot(forward(gpu_input, dataset, model))
    strict_second = snapshot(forward(gpu_input, dataset, model))
    comparisons["deterministic_repeat"] = differences(strict_first, strict_second)
    comparisons["backend_first"] = differences(first, strict_first)
    comparisons["backend_second"] = differences(second, strict_first)
    review["step"] = "deterministic_observer"
    observed = forward(gpu_input, dataset, model, observe=True, capture_example=True)
    assert_same_loader(reference, gpu_input, f"{context}/after_forward")
    attached = snapshot(observed)
    comparisons["deterministic_observer"] = differences(strict_first, attached)
    review["step"] = "fixed_target_assignment"

    def fixed_assignments(result):
        boxes, scores = (None if result[k] is None else torch.from_numpy(result[k]) for k in ("boxes", "scores"))
        return fixed_matches(boxes, scores, fixed)["matches"]

    exact_pairs = fixed_assignments(strict_first)
    matches_equal = all(np.array_equal(fixed_assignments(result), exact_pairs) for result in (first, second))
    limits = dict(max_box_delta_m=CFG["backend_box_delta_max_m"], max_score_delta=CFG["backend_score_delta_max"])
    errors = acceptance_errors(comparisons, matches_equal, **limits)
    review.update(step="complete", limits=limits, fixed_matches_vs_original_equal=matches_equal,
                  passed=not errors, errors=errors)
    return observed


def extract_item(inputs, hypes, weather, item, dataset, model, contract_id, result=None):
    from support import compare_gt
    index, batch, scans, live = item
    frame = inputs.frames[index]
    fixed = frame["conditions"]["clean"]["final_gt"]
    compare_gt(live, frame["conditions"][weather]["final_gt"], f"{weather}/{frame['frame_key']}")
    if result is None:
        result = forward(move_inference_inputs(batch), dataset, model, observe=True)
    output, boxes, scores, trace = result
    args = hypes["model"]["args"]
    minimum = np.asarray(args["lidar_range"], dtype=np.float32)
    steps = np.asarray(args["voxel_size"], dtype=np.float32)
    grid = np.asarray(args["point_pillar_scatter"]["grid_size"], dtype=np.int32)
    payload = align_raw(scans, batch["ego"]["processed_lidar"], minimum, steps, grid)
    valid = numpy(output["point_valid_mask"])
    if not np.array_equal(valid, payload["valid"]) or len(trace["quality"]) != len(payload["coords"]):
        raise ValueError("A1 point slot and chunk order mismatch")
    r, u = numpy(output["point_reliability"]), numpy(output["point_uncertainty"])
    if np.any((r < 0) | (r > 1) | (u < 0) | (u > 1)):
        raise ValueError("Invalid point reliability/uncertainty")
    p = r * (1-u)
    expected = np.column_stack((r.sum(1)/payload["count"], u.sum(1)/payload["count"], p.sum(1)/payload["count"]))
    if not np.allclose(trace["quality"][:, :3], expected, rtol=0, atol=2e-6):
        raise ValueError("Chunk quality and GSPR outputs disagree")
    trace["geometry_valid"] &= ~payload["fallback"][payload["coords"][:, 0], None]
    start = np.r_[0, np.cumsum(payload["count"][:-1])]
    trace["pillar_source"] = np.column_stack([
        np.add.reduceat(payload["point_source"] == source, start, dtype=np.int32) for source in (0, 1, -1)])
    payload.update(trace, point_r=r[valid], point_u=u[valid], point_prior=p[valid], bounds=minimum, steps=steps,
                   grid=grid, occupied=np.ones(len(payload["count"]), dtype=bool), key=np.asarray(frame["frame_key"]),
                   observation_state=np.where(payload["fallback"][payload["coords"][:, 0]], 3,
                       np.where(trace["quality"][:, 2] >= CFG["prior_threshold"], 2, 1)).astype(np.uint8),
                   weather=np.asarray(weather), contract_id=np.asarray(contract_id))
    payload.update(fixed_matches(boxes, scores, fixed))
    payload.update(roi_membership(payload, fixed))
    if any(value.dtype.kind == "f" and not np.isfinite(value).all() for value in payload.values()):
        raise ValueError(f"Nonfinite cache values: {weather}/{index}")
    return payload


def paired_check(rows):
    clean = rows["clean"]
    for weather, other in rows.items():
        for key in ("key", "car", "poses", "transforms", "origins", "gt_ids", "gt_corners", "bounds", "steps", "grid"):
            if not np.array_equal(clean[key], other[key]):
                raise ValueError(f"Paired coordinate, vehicle or fixed GT changed: {weather}/{key}")


def training_bins(inputs, hypes):
    """Check the locked bins on three evenly spaced official Clean frames per train scene."""
    dataset = dataset_for(inputs, hypes, "clean", train_bins=True)
    manifest = read_json(inputs.train / "manifest.json")
    if (not manifest["full_train"] or not manifest["integrity_complete"] or len(dataset) != 8083
            or len(dataset.scenario_database) != 32 or len(manifest["scenes"]) != 32):
        raise ValueError("Training-only bin audit requires the accepted 8,083-frame train view")
    if {r["scene"] for r in manifest["scenes"]} & {r["scene"] for r in inputs.scenes}:
        raise ValueError("Train/validation scene overlap")
    seed()
    rows = []
    for i, end in enumerate(dataset.len_record):
        start = dataset.len_record[i-1] if i else 0
        db = dataset.scenario_database[i]
        db_cars = list(db)
        first_stamp = next(k for k in db[db_cars[0]] if k != "ego")
        scene = Path(db[db_cars[0]][first_stamp]["lidar"]).parent.parent.name
        accepted = next(r for r in manifest["scenes"] if r["scene"] == scene)
        if (end - start != len(accepted["timestamps"]) or
                [k for k in db[db_cars[0]] if k != "ego"] != accepted["timestamps"]):
            raise ValueError(f"Training frame inventory differs: {scene}")
        hist = np.zeros(8, dtype=np.float64)
        pillars, eligible, edges = 0, 0, 0
        frame_indices = np.linspace(start, end-1, min(3, end-start), dtype=int).tolist()
        for index in frame_indices:
            voxels = dataset.collate_batch_test([dataset[index]])["ego"]["processed_lidar"]
            xyz = voxels["voxel_features"][..., :3]
            counts = voxels["voxel_num_points"]
            pillars += len(counts)
            for points, n in zip(xyz.split(256), counts.split(256)):
                keep = n >= CFG["minimum_geometry_points"]
                points, n = points[keep], n[keep]
                t = points.shape[1]
                valid = torch.arange(t)[None] < n[:, None]
                delta = points[:, None] - points[:, :, None]
                allowed = valid[:, :, None] & valid[:, None, :] & ~torch.eye(t, dtype=torch.bool)[None]
                indices = delta.square().sum(-1).masked_fill(~allowed, float("inf")).topk(4, largest=False).indices
                mask = allowed.gather(-1, indices)
                rel = delta.gather(2, indices[..., None].expand(-1, -1, -1, 3))
                values, _, _ = geometry(rel, mask, mask.float(), valid.float(), mask.float(), points, valid)
                hist += numpy((values[:, 0] * mask.sum((1, 2))[:, None]).sum(0))
                eligible += len(n)
                edges += int(mask.sum())
        rows.append(dict(scene=scene, frames=frame_indices, pillars=pillars, eligible=eligible,
                         edges=edges, bin_counts=hist.round().astype(int).tolist()))
        print(f"Training-only bin audit scene {i+1}/{len(dataset.len_record)}", flush=True)
    counts = np.sum([r["bin_counts"] for r in rows], axis=0).reshape(2, 4)
    if np.any(counts.sum(1) == 0):
        raise ValueError("Training-only geometry bin audit has no edges")
    fraction = counts / counts.sum(1, keepdims=True)
    return dict(horizontal=CFG["horizontal_edges_m"], vertical=CFG["vertical_edges_m"], rows=rows,
                proportions=fraction.tolist(), bins_below_one_percent=(fraction < .01).tolist(),
                decision="Kept the locked initial bins. Low-frequency bins are reported.")


def save_shard(path, payload):
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temp.replace(path)


def compact_read(path, contract_id, key, weather):
    select = ("key", "car", "poses", "transforms", "origins", "gt_ids", "gt_corners", "bounds", "steps", "grid",
              "raw_input_count", "raw_input_nonzero", "label_levels", "tp", "sorted_scores", "fallback", "prediction_none")
    with np.load(path, allow_pickle=False) as data:
        if str(data["contract_id"]) != contract_id or list(data["key"]) != key or str(data["weather"]) != weather:
            raise ValueError(f"Bad cache shard identity: {path}")
        return {k: data[k] for k in select}


@torch.inference_mode()
def run(run_dir, smoke_only=False):
    from hgr_diagnostics.common import cache_manifest
    root = run_dir / "cache"
    root.mkdir(exist_ok=True)
    paths_for_original()
    inputs = Inputs()
    sources = verify_sources(inputs.runtime)
    input_contract = inputs.verify(run_dir)
    hardware = gpu_idle(int(os.environ["ROCR_VISIBLE_DEVICES"]))
    if hardware["bus"] != os.environ["HGR_EXPECTED_GPU_BUS"]:
        raise RuntimeError("Selected card identity changed during data verification")
    torch.use_deterministic_algorithms(True, warn_only=False)
    machine = environment(run_dir)
    contract = dict(inputs=input_contract, machine=machine, sources=sources,
                    settings=CFG, loader_workers=16, stage="HGR-stage-1", model="LiDAR-only A1", protocol="F")
    hypes, model = setup(inputs)
    from observe import module_inventory
    # Load the native dataset before binding extension identities to this cache.
    dataset_for(inputs, hypes, "clean")
    contract["runtime_imports"] = module_inventory(inputs.runtime)
    contract_id = identity(contract)
    path = root / "contract.json"
    if path.exists() and read_json(path) != contract:
        raise ValueError("Cache contract changed. Use a fresh HGR_RUN for a new environment or source")
    if (root / "COMPLETE.json").exists():
        cache_manifest(run_dir)
        print("Cache already accepted", flush=True)
        return
    if not path.exists():
        write_json(path, contract)
    smoke_path = root / "SMOKE.json"
    if smoke_path.exists():
        checked(smoke_path, contract_id)
    else:
        indices = choose_smoke(inputs.frames)
        smoke = {i: {} for i in indices}
        equivalence = []
        for weather in WEATHERS:
            dataset = dataset_for(inputs, hypes, weather)
            observed = ObservedDataset(dataset, weather, inputs.frames)
            control = ObservedDataset(dataset, weather, inputs.frames, control=True)
            for index in indices:
                frame = inputs.frames[index]
                review = dict(weather=weather, frame_key=frame["frame_key"], step="loader",
                              comparisons={}, passed=False)
                equivalence.append(review)
                try:
                    seed(CFG["seed"] + index)
                    _, baseline_batch = control[index]
                    seed(CFG["seed"] + index)
                    item = observed[index]
                    fixed = frame["conditions"]["clean"]["final_gt"]
                    result = smoke_forward(item, baseline_batch, dataset, model, fixed, review)
                except Exception as exc:
                    review["runtime_error"] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    write_json(root / "smoke_equivalence.json", equivalence)
                if not review["passed"]:
                    raise ValueError(f"Smoke equivalence failed at {weather}/{index}: {review['errors']}. "
                                     f"See {root / 'smoke_equivalence.json'}")
                print(f"Exact deterministic observer off/on smoke passed: {weather}/{index}", flush=True)
                payload = extract_item(inputs, hypes, weather, item, dataset, model, contract_id, result)
                smoke[index][weather] = payload
        for paired in smoke.values():
            paired_check(paired)
        examples = {f"{w}_{i}_{name}": value for i, paired in smoke.items() for w, payload in paired.items()
                    for name, value in payload.items() if name.startswith("example_")}
        save_shard(root / "smoke_neighbors.npz", examples)
        write_json(root / "smoke_frames.json", dict(indices=indices, frame_keys=[inputs.frames[i]["frame_key"] for i in indices],
                                                   deterministic_model_and_loader_exact=True, paired_equal=True))
        del smoke
        try:
            bins = training_bins(inputs, hypes)
        except Exception as exc:
            raise RuntimeError("Training-only bin audit failed. Check the restored official train view and its auxiliary files") from exc
        write_json(root / "train_bins.json", bins)
        sealed(smoke_path, ("smoke_frames.json", "smoke_equivalence.json", "smoke_neighbors.npz", "train_bins.json"), contract_id)
    if smoke_only:
        return
    if not any((root / w / "entries.json").exists() for w in WEATHERS):
        if shutil.disk_usage(run_dir).free < CFG["minimum_disk_gib"] * 2**30:
            raise ValueError(f"Initial full extraction requires {CFG['minimum_disk_gib']} GiB free")

    files_by_weather = {}
    for weather in WEATHERS:
        folder = root / weather
        folder.mkdir(exist_ok=True)
        journal_path = folder / "entries.json"
        journal = read_json(journal_path) if journal_path.exists() else {}
        known = {}
        for index, frame in enumerate(inputs.frames):
            key = str(index)
            shard = folder / f"{index:06d}.npz"
            if key in journal:
                if digest(shard) != journal[key]:
                    raise ValueError(f"Committed cache bytes changed: {shard}")
                compact_read(shard, contract_id, frame["frame_key"], weather)
                known[key] = journal[key]
            elif shard.exists():
                # A previous process may have atomically written a shard just before
                # its journal commit. Validate all archive members before adoption.
                with zipfile.ZipFile(shard) as archive:
                    if archive.testzip() is not None:
                        raise ValueError(f"Uncommitted shard failed CRC verification: {shard}")
                compact_read(shard, contract_id, frame["frame_key"], weather)
                known[key] = digest(shard)
        if journal.keys() - known.keys():
            raise ValueError("Unexpected cache journal entries")
        if known != journal:
            write_json(journal_path, known)
        if len(known) != len(inputs.frames):
            seed()
            dataset = dataset_for(inputs, hypes, weather)
            # Reproduce the official CPU initialization before the loader seeds workers.
            from models import Model
            Model(hypes["model"]["args"], "A1")
            observed = ObservedDataset(dataset, weather, inputs.frames)
            loader = torch.utils.data.DataLoader(observed, batch_size=None, num_workers=16,
                collate_fn=unchanged, shuffle=False, pin_memory=False, prefetch_factor=1)
            # Resume iterates original loader order to preserve RNG, with no new forwards for committed frames.
            for item in loader:
                index = item[0]
                key = str(index)
                if key in known:
                    continue
                if index % 25 == 0 and shutil.disk_usage(run_dir).free < 2 * 2**30:
                    raise RuntimeError("Less than 2 GiB remain for the common cache. Committed shards were preserved.")
                payload = extract_item(inputs, hypes, weather, item, dataset, model, contract_id)
                shard = folder / f"{index:06d}.npz"
                save_shard(shard, payload)
                known[key] = digest(shard)
                write_json(journal_path, known)
                if index % 25 == 0 or index == len(inputs.frames)-1:
                    print(f"Cache {weather}: {index+1}/{len(inputs.frames)}", flush=True)
        files_by_weather[weather] = known
    accept_cache(root, inputs, contract_id, files_by_weather)


def unchanged(value):
    return value


def accept_cache(root, inputs, contract_id, files_by_weather):
    from evaluate import statistics
    from opencood.utils.eval_utils_opv2v import calculate_ap
    labels = {w: {"raw_count": 0, "raw_nonzero": 0, "levels": set()} for w in WEATHERS}
    all_stats = {w: statistics() for w in WEATHERS}
    inference = {w: {"none": 0, "fallback_cars": 0} for w in WEATHERS}
    entries, targets = [], 0
    for index, frame in enumerate(inputs.frames):
        key = frame["frame_key"]
        rows = {w: compact_read(root / w / f"{index:06d}.npz", contract_id, key, w) for w in WEATHERS}
        paired_check(rows)
        n = len(rows["clean"]["gt_ids"])
        targets += n
        for w, row in rows.items():
            labels[w]["raw_count"] += int(row["raw_input_count"].sum())
            labels[w]["raw_nonzero"] += int(row["raw_input_nonzero"].sum())
            labels[w]["levels"].update(row["label_levels"].tolist())
            inference[w]["none"] += int(row["prediction_none"])
            inference[w]["fallback_cars"] += int(row["fallback"].sum())
            for i, stat in enumerate(all_stats[w].values()):
                stat["gt"] += n
                stat["tp"].extend(row["tp"][i].tolist())
                stat["fp"].extend((1-row["tp"][i]).tolist())
                stat["score"].extend(row["sorted_scores"].tolist())
        entries.append(dict(index=index, key=key, files={w: files_by_weather[w][str(index)] for w in WEATHERS}))
    if targets != CFG["fixed_targets"]:
        raise ValueError("Paired cache fixed target count changed")
    for w, row in labels.items():
        row["levels"] = sorted(row["levels"])
        row["verified"] = (labels["clean"]["levels"] == [0.]
                           and (w == "clean" or (len(row["levels"]) == 2 and row["levels"][0] == 0
                                                and 0 < row["raw_nonzero"] < row["raw_count"])))
    for w in WEATHERS:
        inference[w]["fixed_ap"] = {str(t): float(calculate_ap(deepcopy(all_stats[w]), t, False)[0])
                                    for t in all_stats[w]}
        inference[w]["ap70_delta_from_archive"] = inference[w]["fixed_ap"]["0.7"] - CFG["official_archive_ap70"][w]
    manifest = dict(contract_id=contract_id, frames=len(entries), fixed_targets=targets, source_labels=labels,
                    inference=inference, entries=entries)
    write_json(root / "manifest.json", manifest)
    sealed(root / "COMPLETE.json", ("manifest.json", "contract.json", "SMOKE.json", "smoke_frames.json",
                                  "smoke_equivalence.json", "smoke_neighbors.npz", "train_bins.json"), identity(manifest))
    print("Accepted common cache: " + identity(manifest), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    run(args.run.resolve(), args.smoke_only)
