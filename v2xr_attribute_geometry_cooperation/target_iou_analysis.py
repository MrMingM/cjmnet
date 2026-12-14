"""Paired GT analysis using native polygon geometry and assignment receipts."""
from collections import defaultdict

import numpy as np

from gspr_context_propagation_a7.evaluate import box_error, paired_false_positives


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
    count = int(l.sum() + r.sum())
    yield "points_all_cars", ("0", "1-4", "5-20", "21+")[np.searchsorted([1, 5, 21], count, side="right")]
    ego_count = int(l[0] + r[0])
    yield "points_ego", ("0", "1-4", "5-20", "21+")[np.searchsorted([1, 5, 21], ego_count, side="right")]
    yield "radar_vehicle_count", ("none" if not r.any() else "single" if (r > 0).sum() == 1 else "multiple")
    if r.any() and not l.any():
        yield "radar_only_vehicle_count", "single" if (r > 0).sum() == 1 else "multiple"
    yield "ego_unobserved_peer_observed", bool(not (r[0] or l[0]) and ((r[1:]+l[1:]) > 0).any())
    yield "distance_m", ("0-20","20-40","40-60","60+")[np.searchsorted([20,40,60], obs["distance"], side="right")]
    yield "ego_radar_only_peer_lidar", bool(r[0] and not l[0] and l[1:].any())
    yield "ego_and_peer_heterogeneous", bool(r[0] and l[0] and ((r[1:] > 0) & (l[1:] > 0)).any())
    yield "cross_vehicle_complementary_modalities", bool((l[0] and r[1:].any()) or (r[0] and l[1:].any()))


def background_false_positives(row, ground_truth):
    """Count unmatched predictions with centers outside every fixed GT footprint."""
    keep = np.flatnonzero(row["fixed"]["0.7"]["fp"])
    # The official score array is ordered separately from the original boxes.
    assigned = {p["prediction_index"] for p in row["fixed"]["0.7"]["pairs"]}
    unmatched = [i for i in range(len(row["boxes"])) if i not in assigned]
    if len(keep) != len(unmatched):
        raise ValueError("Inconsistent unmatched detection count")
    if not unmatched or not ground_truth:
        return set(unmatched)
    centers = np.asarray(row["boxes"])[unmatched, :, :2].mean(1)
    polygons = np.asarray([obj["corners"] for obj in ground_truth])[:, :4, :2]
    edges = np.roll(polygons, -1, axis=1) - polygons
    offsets = centers[:, None, None] - polygons
    cross = edges[..., 0] * offsets[..., 1] - edges[..., 1] * offsets[..., 0]
    inside = ((cross >= -1e-6).all(-1) | (cross <= 1e-6).all(-1)).any(-1)
    return {i for i, hit in zip(unmatched, inside, strict=True) if not hit}


def compare(frames, ground_truth, base, other):
    from v2xr_conditional_task_utility.analyze import at_budget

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
        scene = frame["frame"][0]
        frame_counts = dict(added_fp=offsets["new"], removed_fp=offsets["removed"],
                            new_tp=len(finish - start), lost_tp=len(start - finish))
        for side, arm in zip(("base", "variant"), pred, strict=True):
            background = background_false_positives(arm, gt.values())
            name = f"{side}_outside_gt_fp"
            pairs[name] += len(background)
            frame_counts[name] = len(background)
            if side == "variant":
                pairs["new_outside_gt_fp"] += sum(i in background for i in offsets["new_indices"])
        for k, v in frame_counts.items():
            groups[("scene", scene)][k] += v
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
    strata_rows = [dict(stratum=k, value=v, **w,
                        **({"recall_delta_pp":100*(w["other_tp"]-w["base_tp"])/w["targets"]}
                           if w.get("targets") else {}))
                   for (k,v),w in groups.items()]
    return transitions, strata_rows, dict(pairs)
