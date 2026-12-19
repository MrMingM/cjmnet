"""One frozen forward per captured frame, with a separate labeled sidecar."""
import itertools
from hashlib import sha256
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from v2xr_formal20_evidential_phase2.evaluation import deployment_inputs
from v2xr_formal20_evidential_phase2.models import build as build_phase2, config, forward, state_sha
from v2xr_formal20_evidential_phase2.preflight import data_info
from v2xr_formal20_evidential_pipeline.models import build as build_phase1
from v2xr_formal20_geometry_cooperation.data import Dataset, loader
from v2xr_formal20_geometry_cooperation.devices import worker_device
from v2xr_formal20_geometry_cooperation.evaluation import native_frame

from .candidates import STAGES, add_evidence, capture_native, geometry_sidecar
from .contract import (PROTOCOL, SEEDS, WEATHER, digest, frame_dir, frame_receipt, historical_frame,
                       identity, read, require, safe, save_arrays, write)


def stream(hypes, info, seed, weather, indices):
    ds = Dataset(hypes, info, "validate", weather, indices, seed=PROTOCOL["seeds"][seed], epoch=20)
    require([list(x) for x in ds.keys] == info["validation_keys"], "Current validation roster differs")
    for index, sample in zip(indices, loader(ds, workers=4), strict=True):
        yield index, sample, ds.native.post_processor


def cohort(hypes, info, size):
    roster = {}
    for weather in WEATHER:
        pilot = info["pilot"][:max(36, size)]
        chosen = {}
        frames = stream(hypes, info, "a", weather, pilot)
        for index, row, _ in frames:
            ego = row[0]["ego"]
            count = ego["processed_lidar"]["voxel_num_points"]
            chosen[index] = dict(cars=int(ego["record_len"].sum()), density=int(count.sum()),
                                 sparse=bool(((count >= 1) & (count <= 2)).any()), dense=bool((count >= 24).any()))
        single = [i for i, v in chosen.items() if v["cars"] == 1]
        if not single:
            alternate = [i for i in range(PROTOCOL["frames"]) if i not in chosen]
            for index, row, _ in stream(hypes, info, "a", weather, alternate):
                ego = row[0]["ego"]
                if int(ego["record_len"].sum()) == 1:
                    count = ego["processed_lidar"]["voxel_num_points"]
                    chosen[index] = dict(cars=1, density=int(count.sum()), sparse=bool(
                        ((count >= 1) & (count <= 2)).any()), dense=bool((count >= 24).any()))
                    single.append(index)
                    break
        multi = [i for i, v in chosen.items() if v["cars"] > 1]
        sparse = [i for i, v in chosen.items() if v["sparse"]]
        dense = [i for i, v in chosen.items() if v["dense"]]
        require(single and multi and sparse and dense, f"Pilot lacks genuine single/multi-CAV or sparse/dense coverage: {weather}")
        by_density = sorted(chosen, key=lambda i: (chosen[i]["density"], i))
        priority = dict.fromkeys((single[0], multi[0], sparse[0], dense[-1], by_density[0], by_density[-1]))
        for i in sorted(chosen):
            priority.setdefault(i, None)
        indices = sorted(itertools.islice(priority, size))
        roster[weather] = dict(indices=indices, inputs={str(i): chosen[i] for i in indices})
    return roster


def matched_ids(result, level):
    return {str(r["object_id"]) for r in result["fixed"][level]["rows"] if r["tp"]}


@torch.inference_mode()
def capture_one(folder, key, model, sample, processor, record, pilot):
    from opencood.tools import train_utils
    from predict import live_gt_observer
    from support import compare_gt

    batch, _, audit, xyz, _, _, _ = sample
    require(record["input"] == audit["common_input_sha"], "Live input differs from sealed formal e20")
    live = train_utils.to_device(batch, torch.device("cuda:0"))
    view, decoder = deployment_inputs(live["ego"])
    xyz = xyz.to("cuda:0")
    anchors = torch.as_tensor(processor.generate_anchor_box(), device="cuda:0", dtype=torch.float32)
    torch.cuda.synchronize()
    started = time.monotonic()
    output = forward(model, view, xyz, anchors, 20)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-started
    started = time.monotonic()
    arrays, corners, links, none, post_seconds = capture_native(processor, decoder, output["prediction"])
    traced = time.monotonic()-started
    actual = (arrays["r_boxes"], arrays["r_scores"], arrays["r_ids"])
    old = record["arms"]["Full"]
    require(none == old["none"] and all(np.array_equal(a, np.asarray(old[k], dtype=a.dtype).reshape(a.shape))
            for a, k in zip(actual, ("boxes", "score", "anchor_id"), strict=True)),
            f"R0 differs from archived output: {record['frame']}")
    edge = {}
    if pilot:
        forbidden = {"label_dict", "point_labels", "object_bbx_center", "object_bbx_mask",
                     "object_ids", "geometry_targets"}
        poisoned = live["ego"] | {name: object() for name in forbidden}
        alternate_model, alternate_decoder = deployment_inputs(poisoned)
        require(not forbidden.intersection(set(view) | set(decoder["ego"]))
                and all(alternate_model[k] is v for k, v in view.items() if not isinstance(v, dict))
                and all(alternate_model[k][n] is item for k, v in view.items() if isinstance(v, dict)
                        for n, item in v.items())
                and all(alternate_decoder["ego"][k] is v for k, v in decoder["ego"].items()),
                "GT perturbation reached frozen model or decoder inputs")
        edge_pred = output["prediction"] | {"psm": torch.full_like(output["prediction"]["psm"], -100.)}
        boxes, scores, ids, _ = native_frame(processor, decoder, edge_pred)
        edge = dict(none=boxes is None and scores is None and not ids, unchanged_after_gt_perturbation=True)
        require(edge["none"], "Forced empty raw candidate edge changed")
    started = time.monotonic()
    evidence = add_evidence(arrays, view, output["point"])
    evidence_seconds = time.monotonic()-started
    # Seal the label-free arrays before consulting any GT or constructing an oracle.
    started = time.monotonic()
    packed = safe(folder, "candidates.npz")
    save_arrays(packed, arrays)
    disk_seconds = time.monotonic()-started
    started = time.monotonic()
    _, official = live_gt_observer(processor, live, processor.generate_gt_bbx)
    compare_gt(official, record["official_gt"], f"live native GT/{record['frame']}")
    only50, only70 = (matched_ids(old, l) for l in ("0.5", "0.7"))
    difference = only50-only70
    geometry = geometry_sidecar(corners, arrays, record["fixed_gt"], difference, links, pilot)
    geometry |= dict(gt_sha=identity([record["fixed_gt"], record["official_gt"]]), only50=sorted(difference),
                     only70=sorted(only70-only50))
    iou_seconds = time.monotonic()-started
    started = time.monotonic()
    sidecar = safe(folder, "geometry.json")
    write(sidecar, geometry)
    parts = {f.name: digest(f) for f in (packed, sidecar)}
    disk_seconds += time.monotonic()-started
    raw = arrays["probabilities"]
    stage_counts = {name: int((arrays["flags"] >= i).sum()) for i, name in enumerate(STAGES)}
    def ties(values):
        return len(values)-len(np.unique(values))
    stage_ties = {name: ties(raw[arrays["flags"] >= i]) for i, name in enumerate(STAGES)}
    stage_order = dict(D=np.arange(len(raw)), S=np.flatnonzero(arrays["flags"] >= 1),
                       V=arrays["v_ids"], K=arrays["k_ids"], N=arrays["n_ids"], R=arrays["r_ids"])
    stage_hashes = {name: sha256(ids.astype("<i8").tobytes()+raw[ids].astype("<f4").tobytes()).hexdigest()
                    for name, ids in stage_order.items()}
    write(safe(folder, "FRAME.json"), dict(key=key, frame=record["frame"], none=none, parts=parts, edge=edge,
          evidence=evidence, nms_links=links, counts=stage_counts, repeated_scores=stage_ties, stage_hashes=stage_hashes,
          timings=dict(forward_seconds=elapsed, native_trace_postprocess_seconds=post_seconds,
                       trace_seconds=traced, evidence_seconds=evidence_seconds, exact_iou_gt_seconds=iou_seconds,
                       disk_seconds=disk_seconds),
          bytes=sum(f.stat().st_size for f in (packed, sidecar))))


def run(root, receipt, history, gpu, full, pilot_count, seeds=SEEDS, resume=False):
    from v2xr_formal20_geometry_cooperation.evaluation import rng, restore_rng

    device = worker_device(gpu)
    info = data_info(history)
    hypes, _ = config(info, "attfuse")
    plan = safe(root, "PILOT_PLAN.json")
    if not plan.is_file():
        require(not full, "A prelocked pilot is required before full capture")
        roster = cohort(hypes, info, pilot_count)
        write(plan, dict(input=identity(receipt), count=pilot_count, weather=roster))
    frozen_plan = read(plan)
    require(frozen_plan["input"] == identity(receipt) and frozen_plan["count"] == pilot_count, "Pilot roster changed")
    require(not full or read(safe(root, "PARITY_PILOT.json"))["status"] == "PASS", "Pilot parity must pass first")
    session = safe(root, "CAPTURE_STATUS.json")
    write(session, dict(status="RUNNING", full=full, device=device, input=identity(receipt)))
    root_key = identity(receipt)
    captured = {}
    for seed in seeds:
        value = receipt["seeds"][seed]
        folder = Path(value["eval"])
        metrics = read(safe(folder, "METRICS.json"))
        if seed == "a":
            model, _ = build_phase1(hypes, info, value["task"])
        else:
            model, _ = build_phase2(hypes, info, value["task"])
        require(digest(Path(value["weights"])) == value["weight_sha"], f"Weights changed before capture: {seed}")
        model.load_state_dict(torch.load(value["weights"], map_location="cpu", weights_only=True), strict=True)
        model.to("cuda:0").eval().requires_grad_(False)
        validation_seed = info["config"]["validation_seed"]
        random.seed(validation_seed)
        np.random.seed(validation_seed)
        torch.manual_seed(validation_seed)
        before = state_sha(model)
        require(before == value["model_sha"], "Frozen GPU tensor identity differs")
        for weather in WEATHER:
            pilot_indices = frozen_plan["weather"][weather]["indices"]
            indices = list(range(PROTOCOL["frames"])) if full else pilot_indices
            pending = []
            for index in indices:
                frame = frame_dir(root, seed, weather, index)
                key = identity([root_key, seed, weather, index, metrics["weather"][weather]["frames"][str(index)]])
                if safe(frame, "FRAME.json").is_file():
                    require(resume, "Existing frame artifacts require --resume")
                    frame_receipt(frame, key)
                else:
                    pending.append(index)
            torch.cuda.reset_peak_memory_stats()
            timer = time.monotonic()
            with torch.inference_mode():
                for index, sample, processor in stream(hypes, info, seed, weather, pending) if pending else ():
                    loaded = time.monotonic()-timer
                    row = historical_frame(value, metrics, weather, index)
                    require(row["fixed_gt"] == info["fixed_gt"][index] and row["frame"] == info["validation_keys"][index],
                            "Fixed live GT or frame roster differs")
                    key = identity([root_key, seed, weather, index, metrics["weather"][weather]["frames"][str(index)]])
                    frame = frame_dir(root, seed, weather, index)
                    old_rng = rng()
                    capture_one(frame, key, model, sample, processor, row, index in pilot_indices)
                    restore_rng(old_rng)
                    proof = read(safe(frame, "FRAME.json"))
                    proof["timings"]["data_wait_seconds"] = loaded
                    proof["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                    write(safe(frame, "FRAME.json"), proof)
                    if index % 25 == 0 or not full:
                        print(f"CAPTURE {seed}/{weather} frame={index} stage={proof['counts']}", flush=True)
                    timer = time.monotonic()
            captured[f"{seed}/{weather}"] = len(indices)
        require(state_sha(model) == before and all(p.grad is None for p in model.parameters()), "Capture changed frozen model")
        del model
        torch.cuda.empty_cache()
    write(session, dict(status="CAPTURED", full=full, input=root_key, device=device, coverage=captured,
                        free_disk_bytes=shutil.disk_usage(root).free, pid=os.getpid()))
