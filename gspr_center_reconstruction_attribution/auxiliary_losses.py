"""Original target-balanced geometry loss, plus the selected teacher region."""
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from gspr_observation_guided_center_reconstruction.targets import desired_offsets
from .supervision_targets import supervision
from .measure import coverage


def geometry(scenes, sides, cfg):
    zero = scenes[0]["out"].sum() * 0
    foreground, offset = [], []
    totals = Counter()
    for view, side in zip(scenes, sides, strict=True):
        vote = view["vote"]
        logits, offsets = vote["logits"], vote["offsets"]
        inputs = side["student"][: len(logits)]
        offsets_by_id = defaultdict(list)
        for i, data in enumerate(inputs):
            ids = data["owner"]
            y, x = np.divmod(data["cell"], cfg["width"])
            valid = (ids != -2) & ~np.full(len(ids), data["fallback"])
            totals["anchors_ignored"] += int((~valid).sum())
            totals["added_only"] += int(data["added_only"].sum())
            if valid.any():
                pred = logits[i, 0, y[valid], x[valid]]
                label = torch.as_tensor(ids[valid] >= 0, device=pred.device, dtype=pred.dtype)
                ce = F.binary_cross_entropy_with_logits(pred, label, reduction="none")
                pt = (-ce).exp()
                foreground.append((0.25 * label + 0.75 * (1 - label)) * (1 - pt).square() * ce)
                decision = pred.detach() >= 0
                totals.update(
                    fg_tp=int((decision & label.bool()).sum()),
                    fg_predictions=int(decision.sum()),
                    fg_positive=int(label.sum()),
                    fg_negative=int((1 - label).sum()),
                )
            for t in np.unique(ids[ids >= 0]):
                mask = ids == t
                truth = desired_offsets(data["cell"][mask], ids[mask], side["boxes"], cfg)
                reach = np.linalg.norm(truth, axis=1) <= cfg["offset_m"]
                totals["out_of_range"] += int((~reach).sum())
                if not reach.any():
                    continue
                pred = offsets[i, :, y[mask][reach], x[mask][reach]].T.contiguous()
                goal = pred.new_tensor(truth[reach])
                errors = (pred.detach() - goal).norm(dim=1)
                totals.update(
                    center_errors=len(errors),
                    center_error_sum_m=float(errors.sum()),
                    zero_offset_error_sum_m=float(goal.norm(dim=1).sum()),
                )
                offsets_by_id[int(t)].append(
                    F.smooth_l1_loss(pred / cfg["offset_m"], goal / cfg["offset_m"], reduction="none").mean(1)
                )
        offset.extend(torch.cat(values).mean() for values in offsets_by_id.values())
    return (
        dict(
            foreground=torch.cat(foreground).mean() if foreground else zero,
            offset=torch.stack(offset).mean() if offset else zero,
        ),
        totals,
    )


def auxiliary(scenes, sides, teacher, cfg, variant):
    values, totals = geometry(scenes, sides, cfg)
    if variant == "R4":
        return values, totals
    reconstruction = []
    for scene, side in zip(scenes, sides, strict=True):
        target = teacher(side["clean_ego"])
        totals.update(pairs=1, empty_teacher=int(target is None))
        out = scene["out"]
        if target is not None and target.shape != out.shape:
            raise ValueError("Paired clean teacher geometry or channels differ")
        boxes = np.asarray(side["boxes"]).reshape(-1, 7)
        sensor, clear = side["student"][0], side["clear"][0]
        vote = scene["vote"]
        regions = supervision(
            boxes, side.get("excluded_boxes", []), clear, sensor, vote["quality"], target, cfg, variant == "R6"
        )
        scale = out.new_tensor(cfg["channel_scale"])[:, None]
        for g in regions:
            if not len(g.final):
                continue
            y, x = np.divmod(g.final, cfg["width"])
            reconstruction.append(g.weight * F.smooth_l1_loss(out[:, y, x] / scale, target[:, y, x] / scale))
        _, counts = coverage(scene, boxes, sensor, regions, target, cfg, detail=False)
        totals.update(counts)
        totals["supervised_" + side["conditions"][0]] += counts["supervised_targets"]
    teacher.verify()
    values["reconstruction"] = (
        torch.stack(reconstruction).mean() if reconstruction else scenes[0]["out"].sum() * 0
    )
    return values, totals
