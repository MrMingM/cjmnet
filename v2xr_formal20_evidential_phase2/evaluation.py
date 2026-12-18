"""Sealed native BEV evaluation with a label-free model and decoder input."""
import random
import time

import numpy as np
import torch

from v2xr_formal20_geometry_cooperation.data import Dataset, loader
from v2xr_formal20_geometry_cooperation.evaluation import match_frame, native_frame, restore_rng, rng
from v2xr_formal20_geometry_cooperation.metrics import LEVELS, summary

from .contract import POLICIES, PROTOCOL, WEATHER, digest, identity, read, require, write
from .models import forward, state_sha

INPUT_KEYS = ("record_len", "ego_flag", "pairwise_t_matrix")
VOXEL_KEYS = ("voxel_features", "voxel_coords", "voxel_num_points")
DECODE_KEYS = ("anchor_box", "transformation_matrix")


def deployment_inputs(ego):
    model = {key: ego[key] for key in INPUT_KEYS}
    for modality in ("lidar", "radar"):
        key = f"processed_{modality}"
        model[key] = {field: ego[key][field] for field in VOXEL_KEYS}
    return model, {"ego": {key: ego[key] for key in DECODE_KEYS}}


def prediction(model, ego, xyz, anchor, processor, epoch):
    view, decoder = deployment_inputs(ego)
    heads = forward(model, view, xyz, anchor, epoch)["prediction"]
    require(all(torch.isfinite(tensor).all() for tensor in heads.values()), "Nonfinite detector prediction")
    decoded = native_frame(processor, decoder, heads)
    return heads, decoded


@torch.inference_mode()
def run_evaluation(folder, model, hypes, info, seed, epoch, contract):
    from opencood.tools import train_utils
    from opencood.utils.eval_utils_opv2v import calculate_ap
    from predict import live_gt_observer
    from support import compare_gt

    previous, was_training = rng(), model.training
    model.eval()
    before = state_sha(model)
    seed_val = PROTOCOL["validation_seed"]
    require(info["config"]["validation_seed"] == seed_val, "Different validation seed")
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    full = epoch == PROTOCOL["epochs"]
    indices = list(range(PROTOCOL["validation_frames"])) if full else info["pilot"]
    report = {}
    start = time.monotonic()
    cached_frames = 0
    try:
        for weather in WEATHER:
            ds = Dataset(hypes, info, "validate", weather, indices, seed=seed, epoch=epoch)
            require([list(x) for x in ds.keys] == info["validation_keys"], "Validation roster differs")
            processor = ds.native.post_processor
            anchor = torch.as_tensor(processor.generate_anchor_box(), device="cuda:0", dtype=torch.float32)
            values, artifacts, timings = [], {}, []
            torch.cuda.reset_peak_memory_stats()
            for index, sample in zip(indices, loader(ds, workers=4), strict=True):
                batch, _, inputs, xyz, _, _, _ = sample
                key = identity([contract, before, epoch, weather, index, inputs["common_input_sha"]])
                path = folder / weather / "frames" / f"{index:04d}.json"
                if path.is_file():
                    cached_frames += 1
                    saved = read(path)
                    item = saved["record"]
                    require(saved["key"] == key and saved["sha"] == identity(item), f"Frame receipt differs: {path}")
                else:
                    live = train_utils.to_device(batch, torch.device("cuda:0"))
                    xyz = xyz.to("cuda:0")
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    _, decoded = prediction(model, live["ego"], xyz, anchor, processor, epoch)
                    torch.cuda.synchronize()
                    timing = time.monotonic() - started
                    memory = torch.cuda.max_memory_allocated()
                    boxes, scores, ids, stages = decoded
                    _, official = live_gt_observer(processor, live, processor.generate_gt_bbx)
                    fixed = info["fixed_gt"][index]
                    if weather == "clean":
                        compare_gt(official, fixed, f"Clean frame {index}")
                    arm = dict(none=boxes is None, anchor_id=ids, stages=stages,
                               boxes=[] if boxes is None else boxes.cpu().tolist(),
                               score=[] if scores is None else scores.cpu().tolist(),
                               fixed=match_frame(boxes, scores, ids, fixed, index),
                               official=match_frame(boxes, scores, ids, official, index))
                    item = dict(index=index, frame=info["validation_keys"][index], fixed_gt=fixed,
                                official_gt=official, input=inputs["common_input_sha"], arms={"Full": arm},
                                inference_seconds=timing, peak_allocated_bytes=memory,
                                density=int(live["ego"]["processed_lidar"]["voxel_num_points"].sum()))
                    write(path, dict(key=key, record=item, sha=identity(item)))
                timings.append((item["inference_seconds"], item["peak_allocated_bytes"], item["density"]))
                artifacts[str(index)] = digest(path)
                values.append({k: item["arms"]["Full"][k] for k in ("fixed", "official", "none")})
                count = len(values)
                if count in (1, len(indices)) or count % 50 == 0:
                    print(f"EVAL epoch={epoch} {weather}: {count}/{len(indices)}", flush=True)
            scores = {policy: {str(level): summary(values, level, policy, calculate_ap)
                               for level in LEVELS} for policy in POLICIES}
            if full:
                require(scores["F"]["0.7"]["gt"] == PROTOCOL["validation_targets"], "Wrong fixed GT denominator")
            latency = [row[0] for row in timings]
            report[weather] = dict(scores={"Full": scores}, frames=artifacts,
                                   resources=dict(p50_seconds=float(np.quantile(latency, .5)),
                                                  p95_seconds=float(np.quantile(latency, .95)),
                                                  peak_allocated_bytes=max(row[1] for row in timings)))
        after = state_sha(model)
        require(after == before, "Evaluation mutated model state")
        write(folder / "METRICS.json", dict(epoch=epoch, contract=contract, model_sha=before, full=full,
              state_before=before, state_after=after, weather=report, native_calculate_ap_false_parity=True,
              deployment_input_has_no_gt=True, elapsed_seconds=time.monotonic()-start,
              cached_frames=cached_frames))
    finally:
        model.train(was_training)
        restore_rng(previous)
