"""Official F/O/O* evaluation, independently resumable per weather and frame."""
from collections import Counter

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gspr_context_propagation_a7.common import patched
from gspr_context_propagation_a7.evaluate import match
from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_conditional_task_utility.evaluate import observations, payload, summarize_records
from v2xr_conditional_task_utility.training import hashes
from v2xr_raygen_e0e3.stable_crop import configure

from .common import WEATHER, bound, checked, identity, read, require, restore_common, seal, write
from v2xr_geometry_ambiguity_resolution.data import Dataset
from v2xr_geometry_ambiguity_resolution.geometry_diagnostics import capture
from v2xr_geometry_ambiguity_resolution.geometry_targets import make
from .interventions import arms
from .model import build
from .preflight import anchor_grid
from .target_iou_analysis import maximum_ious


def eval_target(processor, anchors, fixed, cars, frame):
    boxes = np.asarray([g["box"] for g in fixed], dtype=np.float64).reshape(-1, 7)
    labels = processor.generate_label(gt_box_center=boxes, anchors=anchors, mask=np.ones(len(boxes)))
    return make(labels, anchors, boxes, [g["object_id"] for g in fixed], cars, frame)


def find_before_nms(processor, live, prediction, rejected):
    from opencood.utils import box_utils
    from v2xr_lidar_radar_baseline.metrics import valid_nms_candidates

    nms = box_utils.nms_rotated
    captured = []

    def watch(box, score, iou):
        # Native nms_rotated sorts scores and keeps at most 1000 candidates before suppression.
        order = score.detach().cpu().numpy().argsort()[::-1][:1000].copy()
        captured.append(box[torch.as_tensor(order, device=box.device)].detach().cpu().tolist())
        return nms(box, score, iou)

    with patched(box_utils, "nms_rotated", watch), valid_nms_candidates(rejected):
        box, score = processor.post_process(live, {"ego": prediction})
    if len(captured) > 1:
        raise ValueError("Expected at most one validated native pre-NMS candidate call per frame")
    return box, score, captured[0] if captured else []


@torch.inference_mode()
def evaluate(root, info, contract, job, epoch, weight, weight_sha, scope, resume, model=None):
    from checkpoint import restore_rng, rng, seed
    from opencood.tools import train_utils
    from observe import module_inventory
    from predict import live_gt_observer
    from support import compare_gt, corner_array

    cfg = contract["config"]
    h = official_hypes(info)
    options = arms(job, scope)
    device = torch.device("cuda:0")
    previous = rng()
    configure(torch)
    seed(info["config"]["validation_seed"])
    try:
        if model is None:
            model, _ = build(h, info, cfg, job)
            if scope == "initial":
                restore_common(model, contract["checkpoint"])
            else:
                require(weight, weight_sha)
                model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        else:
            require(weight, weight_sha)
        model.to(device).eval()
        before = hashes(model)
        indices = list(range(len(info["validation_keys"]))) if scope == "full" else info["pilot"]
        output = root / "evaluation" / job / f"{epoch:02d}" / scope
        for w in WEATHER:
            folder = output / w
            request = dict(source=contract["source"], weight=weight_sha, state_hash=before, epoch=epoch,
                           scope=scope, job=job, weather=w, indices=indices, arms=list(options),
                           fixed_gt=info["payload"]["fixed_gt"], data=info["payload"])
            cid = bound(folder, request, resume)
            if checked(folder):
                print(f"REUSE EVAL {job} {epoch} {scope}/{w}", flush=True)
                continue
            ds = Dataset(h, info, "validate", w, indices)
            if [list(k) for k in ds.keys] != info["validation_keys"]:
                raise ValueError("Official validation roster changed")
            dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=min(4, cfg["workers"]), collate_fn=ds.collate)
            processor = ds.native.post_processor
            anchor = anchor_grid(processor)
            if identity(anchor.tolist()) != contract["anchor_identity"]:
                raise ValueError("Validation anchor locations differ")
            anchors = torch.as_tensor(anchor, device=device, dtype=torch.float32)
            orig = processor.generate_gt_bbx
            items, names = [], []
            for n, (batch, _, trace, xyz, sensor, _, rows) in enumerate(dl, 1):
                i = indices[n - 1]
                frame = info["validation_keys"][i]
                fixed = info["fixed_gt"][i]
                name = f"frames/{i:04d}.json.gz"
                f = folder / name
                key = dict(index=i, frame=frame, input=trace["batch"], contract=cid)
                if f.exists():
                    saved = payload(f)
                    if saved["key"] != key or identity(saved["data"]) != saved["sha"]:
                        raise ValueError(f"Resumed validation frame differs: {f}")
                    item = saved["data"]
                else:
                    live = train_utils.to_device(batch, device)
                    _, official = live_gt_observer(processor, live, orig)
                    ids = {str(v["object_id"]) for v in official}
                    expected = fixed if w == "clean" else [v for v in fixed if str(v["object_id"]) in ids]
                    compare_gt(official, expected, f"{w} {frame}")
                    coords, actual = corner_array(fixed), corner_array(official)
                    target = eval_target(processor, anchor, fixed, rows[0], frame) if scope == "full" else None
                    item = dict(index=i, frame=frame, input=trace["batch"], roster=trace["samples"][0]["roster"],
                                sensor=sensor, arms={}, targets=observations(rows[0], fixed))
                    if target is not None:
                        item["association"] = target["audit"]
                    xyz_device = xyz.to(device)
                    native_prediction = None
                    arm_states = {}
                    for arm in options:
                        probe = scope == "full" and (job != "H0" or arm == "GeometryDiagnostics")
                        result = model(live["ego"], xyz_device, anchors, epoch, arm, diagnostics=probe,
                                       geometry_targets=[target] if target is not None else None)
                        if job == "H0" and scope == "full":
                            if arm == "Full":
                                native_prediction = result["prediction"]
                            elif not all(torch.equal(v, native_prediction[k]) for k,v in result["prediction"].items()):
                                raise ValueError(f"H0 diagnostics changed native detection: {frame}")
                        rejected = Counter()
                        box, score, candidates = find_before_nms(processor, live, result["prediction"], rejected)
                        if any(t is not None and not torch.isfinite(t).all() for t in (box, score)):
                            raise ValueError(f"Nonfinite native detection on {frame} {w}/{arm}")
                        boxes = [] if box is None else box.cpu().tolist()
                        keys = [str(g["object_id"]) for g in fixed]
                        final = maximum_ious(boxes, coords)
                        pre = maximum_ious(candidates, coords)
                        item["arms"][arm] = dict(none=box is None, boxes=boxes,
                            scores=[] if score is None else score.cpu().tolist(),
                            fixed=match(box, score, fixed, coords), official=match(box, score, official, actual),
                            max_iou=dict(zip(keys, final, strict=True)),
                            pre_nms_max_iou=dict(zip(keys, pre, strict=True)), pre_nms_candidates=len(candidates),
                            invalid_nms=dict(rejected),
                            attention=result["attention_change"], response=result.get("embed_response"),
                            contributions=result.get("contributions"))
                        if probe and arm in ("Full", "GeometryDiagnostics", "CollapseBeforeFusion", "NoCrossResolve"):
                            geometry = capture(result, target)
                            source_ids = [str(row["cav"]) for row in rows[0]]
                            gamma = result["geometry"][0]["gamma"]
                            if geometry:
                                cells = torch.tensor([g["grid"] for g in geometry], device=gamma.device)
                                weights = gamma[:, cells[:, 0], cells[:, 1]].T.cpu().tolist()
                                for g, physical in zip(geometry, weights, strict=True):
                                    g.update(gamma=physical[:len(g["alpha"])], source_ids=source_ids[:len(g["alpha"])])
                            item["arms"][arm]["geometry"] = geometry
                        if n == 1:
                            arm_states[arm] = hashes(model)
                            if arm_states[arm] != before:
                                raise ValueError(f"Frozen arm changed parameters or buffers: {arm}")
                        del result
                    if n == 1:
                        item["arm_states"] = arm_states
                    payload(f, dict(key=key, data=item, sha=identity(item)))
                if n == 1:
                    arm_states = item["arm_states"]
                    if arm_states != dict.fromkeys(options, before):
                        raise ValueError("Frozen arm state check differs from this checkpoint")
                    first_frame_states = arm_states
                # Raw distributions stay in the sealed frame payload and are streamed during reporting.
                items.append(dict(arms={name:{k:v for k,v in arm.items() if k in ("fixed","official","none")}
                                        for name,arm in item["arms"].items()}))
                names.append(name)
                if n == 1 or n % 50 == 0 or n == len(indices):
                    print(f"EVAL {job} epoch={epoch} {scope}/{w} {n}/{len(indices)}", flush=True)
            if hashes(model) != before:
                raise ValueError("Frozen evaluation changed parameters or BatchNorm buffers")
            scores = summarize_records(folder, scope, w, items)
            if any(r["GT"] != sum(len(info["fixed_gt"][i]) for i in indices)
                   for r in scores if r["protocol"] == "F"):
                raise ValueError("Fixed GT count during evaluation differs")
            write(folder / "METRICS.json", dict(scores=scores, weight=weight_sha, state_before=before,
                                                state_after=hashes(model), arm_states=first_frame_states,
                                                runtime=module_inventory(Path(info["paths"]["runtime"]))))
            seal(folder, cid, ["METRICS.json", *names])
            print(f"PASS EVAL {job} epoch={epoch} {scope}/{w}", flush=True)
    finally:
        restore_rng(previous)


def run(root, info, contract, job, resume):
    stage = root / "train" / job
    if not checked(stage):
        raise ValueError(f"Evaluation needs completed training: {stage}")
    histories = read(stage / "TRAINING_HISTORY.json")
    expected = 6
    if len(histories) != expected:
        raise ValueError(f"Expected a fixed {expected}-epoch training receipt")
    row = histories[2]
    evaluate(root, info, contract, job, 3, stage / "epochs/03/weights.pth", row["hashes"]["weights.pth"], "pilot", True)
    evaluate(root, info, contract, job, expected, stage / "epochs" / f"{expected:02d}" / "weights.pth",
             histories[-1]["hashes"]["weights.pth"], "full", resume)
