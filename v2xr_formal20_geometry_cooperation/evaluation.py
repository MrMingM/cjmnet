"""Replay the native detector evaluator without changing its frame matching."""
from contextlib import ExitStack
import random

import numpy as np
import torch

from gspr_context_propagation_a7.evaluate import anchor_stages, observe_postprocessor
from v2xr_geometry_ambiguity_resolution.preflight import anchor_grid
from .contract import PROTOCOL, WEATHER, digest, identity, read, write
from .data import Dataset, loader
from .metrics import LEVELS, summary
from .models import forward, state_sha


def native_frame(processor, live, prediction):
    from opencood.utils import box_utils

    trace = {}
    with ExitStack() as stack:
        observe_postprocessor(stack, torch, box_utils, trace)
        boxes, scores = processor.post_process(live, {"ego": prediction})
    _, mask, selected = trace["scores"]
    if not len(selected):
        if boxes is not None or scores is not None:
            raise ValueError("Native empty prediction convention changed")
        return None, None, [], dict(selected=0, valid=0, top1000=0, kept=0, final=0)
    valid = trace["size"] & trace["height"]
    pre_boxes, pre_scores, keep = trace["nms"]
    keep = np.asarray(keep, dtype=np.int64)
    range_mask = trace["range"].cpu().numpy()
    flags, shortlist, kept = anchor_stages(mask.cpu().numpy(), valid.cpu().numpy(),
                                           pre_scores.cpu().numpy(), keep, range_mask)
    if not torch.equal(trace["projected"][valid], pre_boxes) or not torch.equal(selected[valid], pre_scores):
        raise ValueError("Pre-NMS box/score identity changed")
    ids = kept[range_mask].tolist()
    keep_tensor = torch.as_tensor(keep, device=pre_boxes.device)
    if (boxes is None or scores is None or not torch.equal(pre_boxes[keep_tensor][trace["range"]], boxes)
            or not torch.equal(pre_scores[keep_tensor][trace["range"]], scores)
            or not torch.isfinite(boxes).all() or not torch.isfinite(scores).all()):
        raise ValueError("Native final prediction differs from traced stable anchor IDs")
    return boxes, scores, ids, dict(selected=len(selected), valid=len(pre_scores),
                                     top1000=len(shortlist), kept=len(kept), final=len(ids),
                                     stage_counts=np.bincount(flags, minlength=6).tolist())


def match_frame(boxes, scores, ids, gt_rows, index):
    from evaluate import official_match_trace, statistics
    from support import corner_array

    stat = statistics()
    gt = torch.from_numpy(corner_array(gt_rows))
    score_values = None if scores is None else scores.detach().cpu().numpy()
    order = [] if score_values is None else np.argsort(-score_values).tolist()
    matches = {}
    for level in LEVELS:
        accepted, ties = official_match_trace(boxes, scores, gt, [str(row["object_id"]) for row in gt_rows], stat, level)
        data = stat[level]
        by_prediction = {row["prediction_index"]: row for row in accepted}
        rows = []
        for i, tp, fp, score in zip(order, data["tp"], data["fp"], data["score"], strict=True):
            target = by_prediction.get(i)
            if bool(target) != bool(tp) or tp + fp != 1 or float(score_values[i]) != score:
                raise ValueError(f"Native matching order differs at frame {index}/{level}")
            rows.append(dict(frame_index=index, anchor_id=ids[i], score=score, tp=tp,
                             object_id=None if target is None else target["object_id"]))
        matches[str(level)] = dict(rows=rows, gt=len(gt_rows), native_iou_ties=ties)
    return matches


def rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(values):
    random.setstate(values[0])
    np.random.set_state(values[1])
    torch.set_rng_state(values[2])
    if values[3]:
        torch.cuda.set_rng_state_all(values[3])


@torch.inference_mode()
def run_evaluation(folder, model, hypes, info, seed, epoch, contract, *, limit=None):
    from opencood.tools import train_utils
    from opencood.utils.eval_utils_opv2v import calculate_ap
    from predict import live_gt_observer
    from support import compare_gt

    previous, was_training = rng(), model.training
    model.eval()
    before = state_sha(model)
    validation_seed = info["config"]["validation_seed"]
    random.seed(validation_seed)
    np.random.seed(validation_seed)
    torch.manual_seed(validation_seed)
    indices = list(range(PROTOCOL["validation_frames"])) if epoch == 20 and limit is None else info["pilot"]
    if limit is not None:
        indices = indices[:limit]
    full = epoch == 20 and limit is None
    arms = ("Full", "GeoOff", "EmbedOff", "AttentionOff") if full and getattr(model, "job", None) == "G3" else ("Full",)
    report = {}
    try:
        for weather in WEATHER:
            ds = Dataset(hypes, info, "validate", weather, indices, seed=seed, epoch=epoch)
            if [list(x) for x in ds.keys] != info["validation_keys"]:
                raise ValueError("Frozen validation order differs")
            processor = ds.native.post_processor
            anchor = anchor_grid(processor)
            tensor = torch.as_tensor(anchor, device="cuda:0", dtype=torch.float32)
            values = {arm: [] for arm in arms}
            artifacts = {}
            for i, sample in zip(indices, loader(ds, workers=min(4, PROTOCOL["workers"])), strict=True):
                batch, _, inputs, xyz, _, _, _ = sample
                key = identity([contract, before, epoch, weather, i, inputs["common_input_sha"], arms])
                path = folder / weather / "frames" / f"{i:04d}.json"
                if path.is_file():
                    saved = read(path)
                    item = saved["record"]
                    if saved["key"] != key or saved["sha"] != identity(item):
                        raise ValueError(f"Evaluation receipt changed: {path}")
                else:
                    live = train_utils.to_device(batch, torch.device("cuda:0"))
                    _, official = live_gt_observer(processor, live, processor.generate_gt_bbx)
                    fixed = info["fixed_gt"][i]
                    if weather == "clean":
                        compare_gt(official, fixed, f"Clean frame {i}")
                    item = dict(index=i, frame=info["validation_keys"][i], fixed_gt=fixed, official_gt=official,
                                input=inputs["common_input_sha"], arms={})
                    for arm in arms:
                        out = forward(model, live["ego"], xyz.to("cuda:0"), tensor, epoch, arm)
                        boxes, scores, ids, stages = native_frame(processor, live, out["prediction"])
                        item["arms"][arm] = dict(none=boxes is None, anchor_id=ids, stages=stages,
                            boxes=[] if boxes is None else boxes.cpu().tolist(),
                            score=[] if scores is None else scores.cpu().tolist(),
                            fixed=match_frame(boxes, scores, ids, fixed, i),
                            official=match_frame(boxes, scores, ids, official, i))
                    write(path, dict(key=key, record=item, sha=identity(item)))
                artifacts[str(i)] = digest(path)
                for arm in arms:
                    record = item["arms"][arm]
                    values[arm].append({k: record[k] for k in ("fixed", "official", "none")})
                if len(artifacts) in (1, len(indices)) or len(artifacts) % 50 == 0:
                    print(f"EVAL epoch={epoch} {weather}: {len(artifacts)}/{len(indices)}", flush=True)
            scores = {arm: {policy: {str(level): summary(values[arm], level, policy, calculate_ap)
                                     for level in LEVELS}
                            for policy in ("F", "F_global", "O", "O*")} for arm in arms}
            if full and any(scores[a]["F"]["0.7"]["gt"] != PROTOCOL["validation_targets"] for a in arms):
                raise ValueError("Expected 6235 fixed Clean targets per weather")
            report[weather] = dict(scores=scores, frames=artifacts)
        after = state_sha(model)
        if before != after:
            raise ValueError("Evaluation changed model parameters or buffers")
        write(folder / "METRICS.json", dict(epoch=epoch, contract=contract, model_sha=before, full=full,
                                            state_before=before, state_after=after, weather=report,
                                            native_calculate_ap_false_parity=True))
        return report
    finally:
        model.train(was_training)
        restore_rng(previous)
