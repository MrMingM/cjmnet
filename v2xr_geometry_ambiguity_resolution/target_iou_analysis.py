"""Paired GT analysis using native polygon geometry and assignment receipts."""
from collections import defaultdict

import numpy as np

from gspr_context_propagation_a7.evaluate import box_error, paired_false_positives
from v2xr_conditional_task_utility.analyze import at_budget


def maximum_ious(predictions, targets):
    from opencood.utils import common_utils
    if not len(predictions) or not len(targets):
        return [0.] * len(targets)
    pred = common_utils.convert_format(np.asarray(predictions, dtype=np.float32))
    gt = common_utils.convert_format(np.asarray(targets, dtype=np.float32))
    values = [float(common_utils.compute_iou(box, pred).max(initial=0.)) for box in gt]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite target maximum IoU")
    return values


def band(value):
    if value <= 0:
        return 0
    return int(np.searchsorted([.3, .5, .7], value, side="right")) + 1


def strata(obs):
    l, r = (np.asarray(obs[k]) for k in ("lidar", "radar"))
    yield "modality", ("both" if l.any() and r.any() else
                        "lidar_only" if l.any() else "radar_only" if r.any() else "neither")
    yield "radar_vehicle_count", ("none" if not r.any() else "single" if (r > 0).sum() == 1 else "multiple")
    if r.any() and not l.any():
        yield "radar_only_vehicle_count", "single" if (r > 0).sum() == 1 else "multiple"
    yield "ego_radar_only_peer_lidar", bool(r[0] and not l[0] and l[1:].any())
    yield "ego_and_peer_heterogeneous", bool(r[0] and l[0] and ((r[1:] > 0) & (l[1:] > 0)).any())
    yield "cross_vehicle_complementary_modalities", bool((l[0] and r[1:].any()) or (r[0] and l[1:].any()))


def compare(frames, ground_truth, base, other):
    matrix = np.zeros((5, 5), dtype=np.int64)
    groups = defaultdict(lambda: defaultdict(int))
    pairs = defaultdict(int)
    location = [[], []]
    paired_location = [[], []]
    for frame in frames:
        a, b = (frame["arms"][arm] for arm in (base, other))
        pred = (a, b)
        maps = [{p["object_id"]: p["prediction_index"] for p in r["fixed"]["0.7"]["pairs"]} for r in pred]
        start, finish = (set(m) for m in maps)
        offsets = paired_false_positives(*(row | {"matches":row["fixed"]} for row in pred))
        pairs["added_fp"] += offsets["new"]
        pairs["removed_fp"] += offsets["removed"]
        pairs["new_tp"] += len(finish - start)
        pairs["lost_tp"] += len(start - finish)
        gt = {str(p["object_id"]):p for p in ground_truth[frame["index"]]}
        for key, obs in zip(gt, frame["targets"], strict=True):
            if key != obs["id"]:
                raise ValueError("Unpaired target observations")
            x, y = band(a["max_iou"][key]), band(b["max_iou"][key])
            matrix[x, y] += 1
            for stratum in strata(obs):
                item = groups[stratum]
                item["targets"] += 1
                item["base_tp"] += int(key in start)
                item["other_tp"] += int(key in finish)
                item["new_tp"] += int(key in finish - start)
                item["lost_tp"] += int(key in start - finish)
                item["max_iou_reaches_70"] += int(x < 4 and y == 4)
            for i, index in enumerate(m.get(key) for m in maps):
                if index is not None:
                    err = box_error(np.asarray(pred[i]["boxes"][index]), np.asarray(gt[key]["corners"]))
                    size = err["size_error_m"]
                    value = [err["center_error_m"], size[0], size[1], err["yaw_error_deg"]]
                    location[i].append(value)
                    if key in start & finish:
                        paired_location[i].append(value)
    budget = min(sum(sum(f["arms"][arm]["fixed"]["0.7"]["fp"]) for f in frames) for arm in (base, other))
    pairs["shared_fp_budget"] = budget
    pairs["base_recall_at_budget"] = at_budget(frames, base, budget)
    pairs["other_recall_at_budget"] = at_budget(frames, other, budget)
    for name, vectors in (("matched", location), ("paired", paired_location)):
        for side, data in zip(("base", "other"), vectors, strict=True):
            for i, attribute in enumerate(("center_m", "length_m", "width_m", "axis_deg")):
                pairs[f"{name}_{side}_{attribute}"] = float(np.asarray(data)[:, i].mean()) if data else None
            pairs[f"{name}_{side}_n"] = len(data)
    transitions = [{"source_band": i,"destination_band":j,"targets":int(matrix[i,j])}
                   for i in range(5) for j in range(5)]
    strata_rows = [dict(stratum=k, value=v, **w) for (k,v),w in groups.items()]
    return transitions, strata_rows, dict(pairs)
