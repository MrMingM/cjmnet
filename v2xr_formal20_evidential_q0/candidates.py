"""Native trace, true NMS suppression witnesses, and BEV geometry sidecar."""
from contextlib import ExitStack
import time

import numpy as np

from gspr_context_propagation_a7.common import patched
from gspr_context_propagation_a7.evaluate import anchor_stages, observe_postprocessor

from .contract import PROTOCOL, require

STAGES = ("D", "S", "V", "K", "N", "R")
CAUSES = ("DENSE_NO_EDGE", "RAW_SCORE_GATE", "SHAPE_HEIGHT", "TOP_K", "NMS_SUPPRESSED", "POST_NMS_RANGE")


def native_shortlist(scores):
    return scores.argsort()[::-1][:PROTOCOL["topk"]]


def aabb_candidates(lower, upper, gt):
    return np.flatnonzero(((lower < gt.max(0)) & (upper > gt.min(0))).all(1))


def greedy_witness(top, events, threshold):
    """Events are the original NMS polygons and IoUs, in original execution order."""
    remaining = np.asarray(top)
    picked, links = [], {}
    for winner, rest, ious in events:
        require(len(remaining) and int(remaining[0]) == winner and np.array_equal(remaining[1:], rest),
                "NMS instrumentation disagreed with actual greedy order")
        removed = ious > threshold
        for loser, value in zip(rest[removed], ious[removed], strict=True):
            links[int(loser)] = (winner, len(picked), float(value))
        picked.append(winner)
        remaining = rest[~removed]
    require(len(remaining) == 0, "Native NMS trace is incomplete")
    return np.asarray(picked), links


def instrumented_nms(native, boxes, scores, threshold):
    from opencood.utils import common_utils

    ids, events = {}, []
    native_format, native_iou = common_utils.convert_format, common_utils.compute_iou

    def convert(rows):
        polygons = native_format(rows)
        ids.update({id(poly): i for i, poly in enumerate(polygons)})
        # Retain the exact objects until the native call completes.
        return polygons

    def observe(first, rest):
        values = native_iou(first, rest)
        events.append((ids[id(first)], np.asarray([ids[id(x)] for x in rest], dtype=int), values.copy()))
        return values

    with patched(common_utils, "convert_format", convert), patched(common_utils, "compute_iou", observe):
        keep = native(boxes, scores, threshold)
    expected, links = greedy_witness(native_shortlist(scores.detach().cpu().numpy()), events, threshold)
    require(np.array_equal(keep, expected), "Instrumented greedy keep differs from native keep")
    return keep, links


def capture_native(processor, decoder, outputs):
    import torch
    from opencood.utils import box_utils

    native = box_utils.nms_rotated
    trace, witness = {}, {}

    def tapped(boxes, scores, threshold):
        require(threshold == PROTOCOL["nms_iou"], "Unexpected official NMS threshold")
        keep, observed = instrumented_nms(native, boxes, scores, threshold)
        witness.update(observed)
        return keep

    post = decoder["ego"]
    require(processor.params["target_args"]["score_threshold"] == PROTOCOL["score_gate"]
            and "dm" not in outputs, "Unexpected score gate or direction decoder")
    started = time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(patched(box_utils, "nms_rotated", tapped))
        observe_postprocessor(stack, torch, box_utils, trace)
        boxes, scores = processor.post_process(decoder, {"ego": outputs})
    torch.cuda.synchronize()
    post_seconds = time.monotonic() - started
    probability, mask, selected_scores = trace["scores"]
    require(torch.equal(mask, probability > PROTOCOL["score_gate"]), "Native raw score gate differs")
    logits = outputs["psm"].permute(0, 2, 3, 1).reshape(-1)
    require(logits.shape == probability.shape and logits.isfinite().all(), "Unexpected dense logits")
    decoded = processor.delta_to_boxes3d(outputs["rm"], post["anchor_box"])[0]
    require(len(decoded) == len(logits) and decoded.isfinite().all(), "Unexpected dense decoded geometry")
    corners = decoded.new_empty((len(decoded), 8, 3))
    corners[~mask] = box_utils.project_box3d(
        box_utils.boxes_to_corners_3d(decoded[~mask], order=processor.params["order"]), post["transformation_matrix"])
    count = len(decoded)
    flags = np.zeros(count, dtype=np.uint8)
    empty = np.empty(0, dtype=np.int64)
    v_ids = k_ids = n_ids = r_ids = empty
    v_boxes = np.empty((0, 8, 3), dtype=np.float32)
    v_scores = np.empty(0, dtype=np.float32)
    if len(selected_scores):
        corners[mask] = trace["projected"]
        valid = trace["size"] & trace["height"]
        v, s, keep = trace["nms"]
        region = trace["range"]
        flags, k_ids, n_ids = anchor_stages(mask.cpu().numpy(), valid.cpu().numpy(), s.cpu().numpy(),
                                           np.asarray(keep), region.cpu().numpy())
        v_ids = np.flatnonzero(flags >= 2)
        r_ids = n_ids[region.cpu().numpy()]
        v_boxes, v_scores = v.cpu().numpy(), s.cpu().numpy()
        require(torch.equal(corners[mask][valid], v) and torch.equal(selected_scores[valid], s)
                and boxes is not None and scores is not None and torch.equal(v[keep][region], boxes)
                and torch.equal(s[keep][region], scores), "Official postprocessor trace does not reproduce its outputs")
    else:
        require(boxes is None and scores is None and set(trace) == {"scores"}, "Native empty path differs")
    roi = box_utils.get_mask_for_boxes_within_range_torch(corners, processor.params["anchor_args"]["cav_lidar_range"])
    if len(n_ids):
        require(np.array_equal(roi.cpu().numpy()[n_ids], trace["range"].cpu().numpy()),
                "Observational ROI disagrees with actual native range filter")
    links = {str(v_ids[k]): dict(winner=int(v_ids[winner]), step=step, iou=iou)
             for k, (winner, step, iou) in witness.items()}
    arrays = dict(logits=logits.cpu().numpy(), probabilities=probability.cpu().numpy(), flags=flags,
                  roi_d=roi.cpu().numpy(), v_ids=v_ids, v_boxes=v_boxes, v_scores=v_scores,
                  k_ids=k_ids, n_ids=n_ids, r_ids=r_ids,
                  roi_bounds=np.asarray(processor.params["anchor_args"]["cav_lidar_range"], dtype=np.float32),
                  r_boxes=np.empty((0, 8, 3), np.float32) if boxes is None else boxes.cpu().numpy(),
                  r_scores=np.empty(0, np.float32) if scores is None else scores.cpu().numpy())
    return arrays, corners.cpu().numpy(), links, boxes is None, post_seconds


def add_evidence(arrays, ego, point):
    """Aggregate native 2×2 pillar cells by actual CAV slot, preserving empty slots."""
    lid, radar = (ego[f"processed_{s}"] for s in ("lidar", "radar"))
    slots = int(ego["record_len"].sum())
    lcoords, rcoords = (s["voxel_coords"].cpu().numpy()[:, [0, 2, 3]].copy() for s in (lid, radar))
    lcoords[:, 1:] //= 2
    rcoords[:, 1:] //= 2
    valid = point["point_valid_mask"]
    require(len(valid) == len(lcoords), "LiDAR evidence slots differ")
    if len(lcoords):
        count = valid.sum(-1).cpu().numpy()
        require(np.array_equal(count, lid["voxel_num_points"].cpu().numpy()), "Unaligned point masks")
        e = point["point_evidence"]
        belief = e[..., 0] / (e.sum(-1) + 2)
        lvals = np.stack((count, (belief*valid).sum(-1).cpu().numpy(),
                          (point["point_uncertainty"]*valid).sum(-1).cpu().numpy(), np.zeros(len(lcoords))), 1)
    else:
        lvals = np.empty((0, 4))
    rvals = np.zeros((len(rcoords), 4))
    rvals[:, 3] = radar["voxel_num_points"].cpu().numpy()
    coordinates, membership = np.unique(np.concatenate((lcoords, rcoords)), axis=0, return_inverse=True)
    totals = np.zeros((len(coordinates), 4), dtype=np.float64)
    np.add.at(totals, membership, np.concatenate((lvals, rvals)))
    require(np.isfinite(totals).all(), "Evidence contains nonfinite values")
    arrays.update(evidence_cells=coordinates, evidence_totals=totals, evidence_slots=np.arange(slots))
    return dict(slots=slots, nonempty_cells=len(coordinates),
                missing_lidar=sorted(set(range(slots))-set(lcoords[:, 0].tolist())),
                missing_radar=sorted(set(range(slots))-set(rcoords[:, 0].tolist())))


def counts_and_max(iou, flags):
    ordered = [iou[flags >= j] for j in range(len(STAGES))]
    return [{"name": name, "max_iou": float(rows.max(initial=0)),
             "eligible": int((rows >= PROTOCOL["geometry_iou"]).sum())} for name, rows in zip(STAGES, ordered)]


def first_loss(stages, available):
    for j, row in enumerate(stages):
        if not row["eligible"]:
            if j == 0 and not available:
                return "UNKNOWN_BELOW_RAW_GATE"
            return CAUSES[j]
    return "MATCHING_COMPETITION"


def geometry_sidecar(corners, arrays, fixed, related, links, pilot_check):
    """AABB disjointness is a safe coarse filter. IoU uses the same GEOS operands and float32 as native."""
    import shapely
    from opencood.utils import common_utils

    xy, flags = corners[:, :4, :2], arrays["flags"]
    require(np.isfinite(xy).all(), "Nonfinite dense BEV corners")
    vlo, vhi = xy.min(1), xy.max(1)
    maxima = np.zeros(len(corners), dtype=np.float32)
    targets, understood = {}, 0
    for row in fixed:
        oid = str(row["object_id"])
        target = np.asarray(row["corners"], dtype=np.float32)[:4, :2]
        nearby = aabb_candidates(vlo, vhi, target)
        polygon = shapely.Polygon(target)
        require(polygon.is_valid and polygon.area > 0, f"Invalid GT polygon {oid}")
        iou = np.zeros(len(corners), dtype=np.float32)
        known = True
        for start in range(0, len(nearby), 4096):
            indices = nearby[start:start+4096]
            polygons = shapely.polygons(xy[indices])
            valid = shapely.is_valid(polygons) & (shapely.area(polygons) > 0)
            known &= bool(valid.all())
            accepted = polygons[valid]
            values = (shapely.area(shapely.intersection(polygon, accepted)) /
                      shapely.area(shapely.union(polygon, accepted))).astype(np.float32)
            require(np.isfinite(values).all(), "Nonfinite exact BEV IoU")
            if pilot_check:
                native = common_utils.compute_iou(polygon, accepted)
                require(np.array_equal(values, native), "Chunked BEV IoU differs from native")
                understood += len(native)
            iou[indices[valid]] = values
        np.maximum(maxima, iou, out=maxima)
        if oid not in related:
            continue
        stages = counts_and_max(iou, flags)
        best = []
        for level in range(len(STAGES)):
            members = nearby[(flags[nearby] >= level) & (iou[nearby] > 0)]
            if len(members):
                anchor = int(members[np.argmax(iou[members])])
                best.append(dict(anchor=anchor, iou=float(iou[anchor]), raw=float(arrays["probabilities"][anchor]),
                                 center=corners[anchor].mean(0).tolist(), roi=bool(arrays["roi_d"][anchor])))
            else:
                best.append(None)
        eligible = nearby[iou[nearby] >= PROTOCOL["geometry_iou"]]
        targets[oid] = dict(stages=stages, best=best, first_loss=first_loss(stages, known),
                            dense_trace_complete=known,
                            eligible_roi=int(arrays["roi_d"][eligible].sum()),
                            confirmed_nms={str(i): links[str(i)] for i in eligible if str(i) in links})
    return dict(quality_v=maxima[arrays["v_ids"]].tolist(), targets=targets, native_iou_checks=understood)
