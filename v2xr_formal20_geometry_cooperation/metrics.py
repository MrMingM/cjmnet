"""Frame-ordered and global AP computed from identical native match records."""
from itertools import groupby
from math import fsum

LEVELS = (.3, .5, .7)


def all_point_ap(rows, ground_truth):
    if ground_truth < 0 or sum(row["tp"] for row in rows) > ground_truth:
        raise ValueError("Inconsistent ground-truth denominator")
    if not ground_truth:
        return 0.0
    tp = 0
    precisions = []
    for n, row in enumerate(rows, 1):
        tp += row["tp"]
        precisions.append(tp / n)
    envelope, increments = 0.0, []
    for row, precision in zip(reversed(rows), reversed(precisions), strict=True):
        envelope = max(envelope, precision)
        if row["tp"]:
            increments.append(envelope / ground_truth)
    return fsum(increments)


def global_order(rows, reverse_ties=False):
    sign = -1 if reverse_ties else 1
    return sorted(rows, key=lambda row: (-row["score"], sign * row["frame_index"],
                                         sign * row["anchor_id"]))


def summary(frames, threshold, protocol, native_ap=None):
    rows = []
    gt = 0
    for frame in frames:
        if protocol == "O" and frame["none"]:
            continue
        match = frame["fixed" if protocol.startswith("F") else "official"][str(threshold)]
        rows.extend(match["rows"])
        gt += match["gt"]
    fixed_order = all_point_ap(rows, gt)
    if native_ap is not None and protocol != "F_global":
        stats = {threshold: dict(tp=[r["tp"] for r in rows], fp=[1-r["tp"] for r in rows],
                                 score=[r["score"] for r in rows], gt=gt)}
        reference = native_ap(stats, threshold, False)[0]
        if abs(fixed_order - reference) > 1e-12:
            raise ValueError(f"Native AP parity failed at {protocol}/{threshold}: {fixed_order} vs {reference}")
    result = dict(ap=fixed_order, gt=gt, tp=sum(r["tp"] for r in rows), predictions=len(rows))
    if protocol == "F_global":
        result.update(ap=all_point_ap(global_order(rows), gt),
                      reverse_ties_ap=all_point_ap(global_order(rows, True), gt))
    return result


def fp_at_recall(rows, ground_truth, nframes, target):
    tp = fp = 0
    for threshold, same_score in groupby(global_order(rows), key=lambda row: row["score"]):
        for row in same_score:
            tp += row["tp"]
            fp += 1 - row["tp"]
        if ground_truth and tp / ground_truth >= target:
            return dict(threshold=threshold, recall=tp / ground_truth, fp_per_frame=fp / nframes)
    return None
