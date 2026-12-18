"""Fixed-cohort same-device A1 feasibility measurement."""
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from v2xr_formal20_geometry_cooperation.evaluation import match_frame
from v2xr_formal20_geometry_cooperation.training import checkpoint, optimizer_pair, save

from .contract import JOBS, PROTOCOL, digest, domain_for, read, require, safe, write
from .evaluation import prediction
from .models import build, config, state_sha
from .preflight import cuda_frame, frames
from .training import batches, step


def baseline(info, hypes, task):
    from functools import partial
    from .models import attfuse_build, bypass_recenter, transformed_method

    seed = PROTOCOL["seeds"][JOBS[task]["seed"]]
    model, criterion = attfuse_build(hypes, info, "G0", seed)
    model.forward = partial(transformed_method(model.forward, bypass_recenter), sensor_corrected=True)
    return model, criterion


def load_weights(model, path, weight_sha, tensor_sha):
    require(digest(path) == weight_sha, f"Profile weight file differs: {path}")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    require(state_sha(model) == tensor_sha, f"Profile model tensor hash differs: {path}")


def headroom(memory):
    free, total = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved()
    memory.append(dict(free_bytes=free, total_bytes=total, available_to_process=available))


@torch.inference_mode()
def timed_frames(model, hypes, info, directory, memory):
    cfg = PROTOCOL["a1"]
    model.eval()
    before = state_sha(model)
    metrics = []
    started = time.monotonic()
    for number, (weather, index, sample, processor) in enumerate(
            frames(hypes, info, cfg["mixed_frames_per_weather"] + cfg["warmup_per_weather"])):
        ego, xyz, anchor, _ = cuda_frame(sample, processor)
        torch.cuda.synchronize()
        timer = time.monotonic()
        _, decoded = prediction(model, ego, xyz, anchor, processor, 20)
        torch.cuda.synchronize()
        latency = time.monotonic() - timer
        headroom(memory)
        if number % (cfg["mixed_frames_per_weather"] + cfg["warmup_per_weather"]) < cfg["warmup_per_weather"]:
            continue
        boxes, scores, ids, stages = decoded
        density = int(ego["processed_lidar"]["voxel_num_points"].sum())
        detected = match_frame(boxes, scores, ids, info["fixed_gt"][index], index)
        write(directory / f"{weather}-{index:04d}.json", dict(fixed=detected, stages=stages,
                                                               boxes=[] if boxes is None else boxes.cpu().tolist()))
        metrics.append(dict(weather=weather, index=index, input=sample[2]["common_input_sha"],
                            density=density, seconds=latency))
    require(len(metrics) == 3*cfg["mixed_frames_per_weather"] and state_sha(model) == before,
            "Profile cohort is incomplete or model state changed")
    return metrics, (time.monotonic() - started) / len(metrics)


def profile(root, info, history, task, trained=False):
    hypes, _ = config(info, "attfuse")
    base, _ = baseline(info, hypes, task)
    candidate, criterion = build(hypes, info, task)
    phase = PROTOCOL["a1"]
    domain = domain_for(root, task)
    folder = safe(domain, task)
    seed = PROTOCOL["seeds"][JOBS[task]["seed"]]
    if trained:
        seed_label = JOBS[task]["seed"]
        if seed_label == "a":
            old = history["tasks"]["G0_norecenter_a"]
            load_weights(base, Path(old["weights"]), old["weight_sha"], old["model_sha"])
        else:
            target = "G0_norecenter_b"
            old = domain_for(root, target)
            row = read(safe(old, "epochs", "20.json"))["tasks"][target]
            load_weights(base, safe(old, target, "weights_20.pth"), row["weight_file_sha"], row["model_sha"])
        row = read(safe(domain, "epochs", "20.json"))["tasks"][task]
        load_weights(candidate, safe(folder, "weights_20.pth"), row["weight_file_sha"], row["model_sha"])
    memory, times, eval_cost = [], {}, {}
    temporary_root = safe(root, "profile")
    temporary_root.mkdir(parents=True, exist_ok=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with TemporaryDirectory(dir=temporary_root, prefix="a1-") as temp:
        directory = Path(temp)
        for name, module in (("baseline", base), ("a1", candidate)):
            module.to("cuda:0")
            times[name], eval_cost[name] = timed_frames(module, hypes, info, directory, memory)
            if name == "baseline":
                module.cpu()
                torch.cuda.empty_cache()
        if trained:
            ledger = [read(safe(domain, "epochs", f"{epoch:02d}.json"))["tasks"][task]
                      for epoch in range(1, 21)]
            seconds = sum(row["elapsed_seconds"] + row["checkpoint_seconds"] for row in ledger)
            evaluation = [read(safe(folder, "evaluation", f"{epoch:02d}", "METRICS.json"))
                          for epoch in (*PROTOCOL["health"], 20)]
            evaluation_seconds = sum(row["elapsed_seconds"] for row in evaluation)
            complete_eval_wall = all(row["cached_frames"] == 0 for row in evaluation)
            total_seconds = seconds + evaluation_seconds
            formal_reserved = max(row["peak_reserved_bytes"] for row in ledger)
            formal_margin = min(row["remaining_fraction"] for row in ledger)
            checkpoint_seconds = sum(row["checkpoint_seconds"] for row in ledger)
        else:
            complete_eval_wall = True
            candidate.train()
            criterion.to("cuda:0")
            optimizer, scheduler = optimizer_pair(candidate)
            ds, data = batches(hypes, info, seed, 1)
            anchor = torch.as_tensor(ds.native.post_processor.generate_anchor_box(), device="cuda:0", dtype=torch.float32)
            started = time.monotonic()
            steps = 0
            for sample in islice(data, phase["train_steps"]):
                step(candidate, criterion, optimizer, sample, anchor, info, 1)
                torch.cuda.synchronize()
                headroom(memory)
                steps += 1
            require(steps == phase["train_steps"], "Insufficient A1 measured training steps")
            seconds = (time.monotonic() - started) / steps * 20200
            started = time.monotonic()
            checkpoint_path = directory / "timing-checkpoint.pth"
            weights_path = directory / "timing-weights.pth"
            save(checkpoint_path, checkpoint(candidate, criterion, optimizer, scheduler, 1, "profile"))
            save(weights_path, candidate.state_dict())
            digest(checkpoint_path)
            digest(weights_path)
            checkpoint_seconds = time.monotonic() - started
            evaluation_seconds = eval_cost["a1"] * 3 * (829 + 2*180)
            total_seconds = seconds + evaluation_seconds + checkpoint_seconds*20
            formal_reserved, formal_margin = 0, 1.
    first, second = (times[k] for k in ("baseline", "a1"))
    for a, b in zip(first, second, strict=True):
        require(all(a[k] == b[k] for k in ("weather", "index", "input", "density")), "Same-frame profile differs")
    dense = sorted(range(len(first)), key=lambda i: (-first[i]["density"], first[i]["weather"], first[i]["index"])
                   )[:phase["dense_frames"]]
    p50, dense_p95 = {}, {}
    for name, values in times.items():
        p50[name] = float(np.quantile([v["seconds"] for v in values], .5))
        dense_p95[name] = float(np.quantile([values[i]["seconds"] for i in dense], .95))
    p50_ratio = p50["a1"] / p50["baseline"]
    dense_ratio = dense_p95["a1"] / dense_p95["baseline"]
    peak_reserved = torch.cuda.max_memory_reserved()
    free_fraction = min((row["available_to_process"] - peak_reserved) / row["total_bytes"] for row in memory)
    free_fraction = min(free_fraction, formal_margin)
    checks = dict(p50=p50_ratio <= phase["p50_ratio"], dense_p95=dense_ratio <= phase["dense_p95_ratio"],
                  complete_eval_wall=complete_eval_wall,
                  duration=total_seconds <= 3600*phase["max_hours"], memory=free_fraction >= phase["free_fraction"])
    return dict(passed=all(checks.values()), predicates=checks, trained_models=trained,
                profile_device=torch.cuda.get_device_name(), p50_seconds=p50, dense_p95_seconds=dense_p95,
                p50_ratio=p50_ratio, dense_p95_ratio=dense_ratio, records=times, density_selection=dense,
                memory=memory, free_fraction=free_fraction, peak_reserved_bytes=max(peak_reserved, formal_reserved),
                training_seconds=seconds, eval_seconds=evaluation_seconds,
                checkpoint_measurement_seconds=checkpoint_seconds, total_hours=total_seconds/3600)
