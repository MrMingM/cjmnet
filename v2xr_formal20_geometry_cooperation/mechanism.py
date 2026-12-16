"""Server-side replay of the frozen G3 paths after epoch 20."""
from collections import Counter

import numpy as np
import sys
import torch

from gspr_context_propagation_a7.common import patched
from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_geometry_ambiguity_resolution.preflight import anchor_grid
from .audit import threshold_audit
from .bc import OverlapProbe, donors, write_array
from .contract import WEATHER, digest, identity, read, write
from .data import Dataset, loader
from .evaluation import match_frame, native_frame
from .interventions import frame_audit
from .metrics import summary
from .models import build, forward, state_sha


def positive_anchor_coverage(processor, anchor, fixed):
    if not fixed:
        return dict(regular=0, fallback_only=0, fixed_targets_with_no_positive_overlap=0)
    module = sys.modules[processor.generate_label.__module__]
    native = module.bbox_overlaps
    captured = []

    def capture(*args):
        result = native(*args)
        captured.append(result)
        return result

    boxes = np.asarray([r["box"] for r in fixed], dtype=np.float64)
    with patched(module, "bbox_overlaps", capture):
        labels = processor.generate_label(gt_box_center=boxes, anchors=anchor, mask=np.ones(len(boxes)))
    if len(captured) != 1:
        raise ValueError("Native positive-anchor overlap call changed")
    iou = captured[0]
    strict = np.flatnonzero((iou > processor.params["target_args"]["pos_threshold"]).any(1))
    best = iou.argmax(0)
    have = iou[best, np.arange(iou.shape[1])] > 0
    fallback = np.unique(best[have])
    if not np.array_equal(np.union1d(strict, fallback), np.flatnonzero(labels["pos_equal_one"])):
        raise ValueError("Strict threshold and positive-overlap fallback differ from official anchors")
    return dict(regular=len(strict), fallback_only=len(np.setdiff1d(fallback, strict)),
                fixed_targets_with_no_positive_overlap=int((~have).sum()))


@torch.inference_mode()
def run(root, info, task):
    from opencood.tools import train_utils
    from opencood.utils.eval_utils_opv2v import calculate_ap
    from .contract import PROTOCOL

    if task not in ("G3_a", "G3_b"):
        raise ValueError("Dual-path audit supports G3_a or G3_b")
    number = 1 if task.endswith("_a") else 2
    folder = root / f"batch{number}" / task
    if not (folder / "COMPLETE.json").is_file():
        raise ValueError("Mechanism audit requires a completed 20-epoch G3 run")
    metrics = read(folder / "evaluation" / "20" / "METRICS.json")
    weights = folder / "weights_20.pth"
    row = read(folder / "proposals" / "20.json")
    if digest(weights) != row["weight_file_sha"] or row["model_sha"] != metrics["model_sha"]:
        raise ValueError("Mechanism audit checkpoint differs from the formal main table")
    seed = PROTOCOL["seeds"][task[-1]]
    h = official_hypes(info)
    model, _ = build(h, info, "G3", seed)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to("cuda:0").eval()
    before = state_sha(model)
    if before != row["model_sha"]:
        raise ValueError("Mechanism audit model state differs")
    run_key = identity([row["contract"], before, "mechanism/v1"])
    indices = list(range(829))
    result = {}
    for weather in WEATHER:
        destination = folder / "mechanism" / weather
        ds = Dataset(h, info, "validate", weather, indices, seed=seed, epoch=20)
        if [list(x) for x in ds.keys] != info["validation_keys"]:
            raise ValueError("Mechanism validation roster differs")
        processor = ds.native.post_processor
        anchor_cpu = anchor_grid(processor)
        anchor = torch.as_tensor(anchor_cpu, device="cuda:0", dtype=torch.float32)
        q_records = {(family, cell): [] for family in ("total", "embed")
                     for cell in ("Q00", "Q10", "Q01", "Q11")}
        q_buckets = {f"{family}/{cell}": Counter() for family, cell in q_records}
        q_changes = {family: Counter() for family in ("total", "embed")}
        max_delta = {"psm": 0., "rm": 0.}
        coverage = Counter()
        for i, sample in zip(indices, loader(ds, workers=4), strict=True):
            batch, _, ledger, xyz, _, _, _ = sample
            live = train_utils.to_device(batch, torch.device("cuda:0"))
            xyz = xyz.to("cuda:0")
            fixed = info["fixed_gt"][i]
            base_frame = read(folder / "evaluation" / "20" / weather / "frames" / f"{i:04d}.json")["record"]
            if base_frame["input"] != ledger["common_input_sha"]:
                raise ValueError(f"Mechanism input differs from formal evaluation {weather}/{i}")
            def execute(arm):
                return forward(model, live["ego"], xyz, anchor, 20, arm)["prediction"]
            path = destination / "q" / f"{i:04d}.json"
            source = destination / "bc" / "sources" / f"{i:04d}.npz"
            fingerprint = source.with_suffix(".sha")
            if path.is_file() and source.is_file() and fingerprint.is_file():
                cached = read(path)
                q = cached["record"]
                if cached["key"] != run_key or cached["sha"] != identity(q) or digest(source) != fingerprint.read_text():
                    raise ValueError(f"Mechanism frame cache differs: {path}")
            else:
                q = frame_audit(model, processor, live, execute, fixed, i)
                q["positive_anchor_coverage"] = positive_anchor_coverage(processor, anchor_cpu, fixed)
                for family, baseline in (("total", "GeoOff"), ("embed", "EmbedOff")):
                    for cell, reference in (("Q00", baseline), ("Q11", "Full")):
                        q_arm = q[family]["arms"][cell]
                        p_arm = base_frame["arms"][reference]
                        if q_arm["anchors"] != p_arm["anchor_id"] or q_arm["fixed"] != p_arm["fixed"]:
                            raise ValueError(f"{family}/{cell} endpoint differs from real {reference} frame {i}")
                capture = OverlapProbe(anchor)
                capture.run(lambda: execute("Full"))
                write_array(source, key=run_key, **capture.result)
                fingerprint.write_text(digest(source), encoding="ascii")
                write(path, dict(key=run_key, record=q, sha=identity(q)))
            for name, value in q["linear_delta"].items():
                max_delta[name] = max(max_delta[name], value)
            coverage.update(q["positive_anchor_coverage"])
            for family in ("total", "embed"):
                for cell, arm in q[family]["arms"].items():
                    q_records[family, cell].append(arm)
                    q_buckets[f"{family}/{cell}"].update(arm["false_positive_buckets"].values())
                for kind, events in q[family]["changes"].items():
                    q_changes[family].update(f"{kind}/{r['mechanism']}" for r in events)
            if (i+1) % 50 == 0:
                print(f"AUDIT Q {task} {weather} {i+1}/829", flush=True)
        donor_report = donors(destination / "bc", indices, info["validation_keys"], weather, run_key)
        bc_frames = {seed: [] for seed in (101, 102, 103)}
        for i, sample in zip(indices, loader(ds, workers=4), strict=True):
            batch, _, _, xyz, _, _, _ = sample
            live = train_utils.to_device(batch, torch.device("cuda:0"))
            xyz = xyz.to("cuda:0")
            fixed = info["fixed_gt"][i]
            for perm_seed, frames in bc_frames.items():
                with np.load(destination / "bc" / f"donors-{perm_seed}" / f"{i:04d}.npz") as source:
                    probe = OverlapProbe(anchor, source)
                    pred = probe.run(lambda: forward(model, live["ego"], xyz, anchor, 20)["prediction"])
                boxes, scores, ids, stages = native_frame(processor, live, pred)
                record = dict(index=i, fixed=match_frame(boxes, scores, ids, fixed, i), none=boxes is None,
                              boxes=[] if boxes is None else boxes.cpu().tolist(), anchor_id=ids,
                              score=[] if scores is None else scores.cpu().tolist(), stages=stages,
                              permutation=probe.result)
                write(destination / "bc" / f"replay-{perm_seed}" / f"{i:04d}.json", record)
                frames.append(dict(fixed=record["fixed"], none=record["none"]))
            if (i+1) % 50 == 0:
                print(f"AUDIT BC {task} {weather} {i+1}/829", flush=True)
        scores = {str(seed): {policy: summary(frames, .7, policy, calculate_ap)
                              for policy in ("F", "F_global")} for seed, frames in bc_frames.items()}
        original_full = metrics["weather"][weather]["scores"]["Full"]
        frozen = metrics["weather"][weather]["scores"]
        result[weather] = dict(q={f"{family}/{cell}": dict(false_positive=q_buckets[f"{family}/{cell}"],
                   fp_per_frame=threshold_audit(frames),
                   F=summary(frames, .7, "F", calculate_ap),
                   F_global=summary(frames, .7, "F_global")) for (family, cell), frames in q_records.items()},
                   target_changes=q_changes, linear_delta_max=max_delta, positive_anchor_coverage=coverage,
                   bc_strata=donor_report, bc_scores=scores,
                   independent_attention_pp=100*(original_full["F"]["0.7"]["ap"]-frozen["AttentionOff"]["F"]["0.7"]["ap"]),
                   independent_embedding_pp=100*(original_full["F"]["0.7"]["ap"]-frozen["EmbedOff"]["F"]["0.7"]["ap"]),
                   bc_effect={seed: {policy: 100*(original_full[policy]["0.7"]["ap"] - value["ap"])
                                     for policy, value in row.items()} for seed, row in scores.items()})
        if state_sha(model) != before:
            raise ValueError("Mechanism audit changed model parameters or normalization buffers")
        write(destination / "SUMMARY.json", result[weather])
    write(folder / "mechanism" / "AUDIT.json", dict(epoch=20, task=task, model_digest=before, weather=result))
