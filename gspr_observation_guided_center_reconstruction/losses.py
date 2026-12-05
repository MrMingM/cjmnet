"""Target-balanced auxiliary objectives, computed only after student inference."""
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from .targets import desired_offsets, reference_sites


def auxiliary(scenes, sides, teacher, cfg):
    # First average over all sources for one target, then over targets in the batch.
    zero = scenes[0]["out"].sum() * 0
    foreground, offset, reconstruction = [], [], []
    totals = Counter()
    for view, side in zip(scenes, sides, strict=True):
        vote, out = view["vote"], view["out"]
        logits, offsets = vote["logits"], vote["offsets"]
        inputs = side["student"][: len(logits)]
        clear = side["clear"][0]
        target = teacher(side["clean_ego"])
        if target is not None and target.shape != out.shape:
            raise ValueError("Clean and weather first-scale features do not align")
        totals["pairs"] += 1
        totals["empty_teacher"] += int(target is None)
        totals["multi_clean_extra_sites"] += sum(
            len(set().union(*(set(c["sites"][i]) for c in side["clear"])) - set(clear["sites"][i]))
            for i in range(len(side["ids"]))
        )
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
        for t in range(len(side["ids"])):
            missing, weight = reference_sites(clear, inputs, t)
            if not len(clear["sites"][t]):
                totals["no_clean_target"] += 1
            if not any(v["points"][t] for v in inputs):
                if weight != 0:
                    raise ValueError("Zero-observation target received teacher supervision")
                totals["zero_support_targets"] += 1
            totals["clean_missing_cells"] += len(missing)
            if not weight or not len(missing) or target is None:
                continue
            y, x = np.divmod(missing, cfg["width"])
            keep = vote["quality"][0, y, x] < cfg["strong_quality"]
            totals["protected_conflicts"] += int((~keep).sum())
            if not keep.any():
                continue
            a, b = out[:, y, x][:, keep], target[:, y, x][:, keep]
            scale = out.new_tensor(cfg["channel_scale"])[:, None]
            reconstruction.append(weight * F.smooth_l1_loss(a / scale, b / scale))
            condition = side["conditions"][0]
            totals.update(
                {
                    f"supervised_{condition}": 1,
                    "supervised_targets": 1,
                    "support_weight_sum": weight,
                    f"support_decile_{min(9,int(weight*10))}": 1,
                    "aligned_cells": a.size(1),
                    "clean_abs_error_sum": float((a.detach() - b).abs().mean(0).sum()),
                }
            )
    teacher.verify()
    return (
        dict(
            foreground=torch.cat(foreground).mean() if foreground else zero,
            offset=torch.stack(offset).mean() if offset else zero,
            reconstruction=torch.stack(reconstruction).mean() if reconstruction else zero,
        ),
        totals,
    )


@torch.no_grad()
def activations(scenes):
    stats = Counter()
    for row in scenes:
        obs, src = row["grid"], row["source"]
        peers = len(src) - 1
        stats.update(scenes=1, shared_feature_bytes=peers * src[0].numel() * src.element_size())
        if "feedback" in row:
            delta = row["feedback"][0].norm(dim=0)
            contribution = row["contribution"][:, 0] > 0
            stats.update(
                feedback_cells=int((delta > 0).sum()),
                feedback_norm_sum=float(delta.sum()),
                ego_empty_feedback_norm=float(delta[obs[0, 0] == 0].sum()),
                peer_new_cells=int(((obs[1:, 0].sum(0) > 0) & (obs[0, 0] == 0)).sum()),
                contributing_sources=int(contribution.flatten(1).any(1).sum()),
                feedback_q_bytes=peers * obs[0, 1].numel() * 4,
            )
        if "vote" in row:
            vote = row["vote"]
            delta = vote["delta"].norm(dim=0)
            xy = vote["xy"]
            h, w = delta.shape
            outside = (xy[:, 0] < -0.5) | (xy[:, 1] < -0.5) | (xy[:, 0] >= w - 0.5) | (xy[:, 1] >= h - 0.5)
            stats.update(
                vote_cells=int((vote["mass"] > 0).sum()),
                anchors=len(xy),
                outside=int(outside.sum()),
                supported_cells=int((vote["support"] > 0).sum()),
                reconstructed_cells=int((delta > 0).sum()),
                reconstruction_norm_sum=float(delta.sum()),
                base_norm_sum=float(src[0].norm(dim=0).sum()),
                zero_vote_scenes=int(not (vote["mass"] > 0).any()),
                grid_cells=h * w,
                voting_oq_u_bytes=(len(vote["logits"]) - 1) * 3 * h * w * 4,
            )
    return stats
