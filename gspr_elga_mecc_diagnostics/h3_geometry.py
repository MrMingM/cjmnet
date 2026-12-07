"""Frozen R4 geometry on every actual source and disjoint candidate vs GT analyses."""
from collections import defaultdict

import numpy as np
import torch

from gspr_context_propagation_a7.evaluate import overlap_xy
from gspr_observation_guided_center_reconstruction.targets import point_membership
from .common import distance_bin, hits, point_bin
from .h3_center_statistics import Source, at, banks, local_peaks
from .spatial import cell_centers

ANCHOR_COLUMNS = (
    "foreground",
    "label",
    "center_error",
    "zero_error",
    "distance",
    "points",
    "quality",
    "within_reach",
)
VARIANTS = ("real", "Z0", "Z1", "dedup")


def outline(prediction, boxes, ids):
    from opencood.utils.box_utils import corner_to_center

    corners = np.asarray(prediction["boxes"], dtype=np.float32).reshape(-1, 8, 3)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 8, 3)
    pred = corner_to_center(corners, order="hwl") if len(corners) else np.empty((0, 7))
    ious = [overlap_xy(boxes[:, :4, :2], c[:4, :2]) for c in corners]
    labels = []
    for i, o in enumerate(ious):
        best = float(o.max()) if len(o) else 0.0
        view = {}
        for th, m in prediction["matches"].items():
            positives = {p["prediction_index"] for p in m["pairs"]}
            limit = float(th)
            fixed_indices = {oid: j for j, oid in enumerate(ids)}
            close = {fixed_indices[str(p["object_id"])] for p in m["pairs"]}
            if i in positives:
                kind = "tp"
            elif best >= limit and any(o[j] >= limit for j in close):
                kind = "duplicate"
            elif 0 < best < limit:
                kind = "localization"
            elif best == 0 and (
                not len(boxes) or float(np.linalg.norm(boxes.mean(1)[:, :2] - pred[i, :2], axis=1).min()) >= 3.0
            ):
                kind = "background"
            else:
                kind = "unmatched"
            view[th] = kind
        labels.append(dict(labels=view, max_iou=best))
    return pred, labels


def sources_from(model, captured, traced, cfg):
    if hasattr(model, "og_feedback"):
        raise ValueError("H3 may not use M1/M3 feedback")
    fields = captured["source"]
    base = fields[0]
    keep, view = model.og_vote(fields, captured["grid"], base, cfg["step_xy"], cfg, 1.0, ())
    for k in ("logits", "offsets"):
        torch.testing.assert_close(
            captured["vote"][k][0], view[k][0], atol=cfg["equivalence_atol"], rtol=cfg["equivalence_rtol"]
        )
    if (
        not torch.equal(keep, base)
        or not torch.equal(captured["out"], base)
        or set(view) != {"logits", "offsets", "quality"}
    ):
        raise ValueError("All-source R4 geometry unexpectedly changed the detection features")
    flat = lambda tensor: tensor.flatten(2).transpose(1, 2).cpu().numpy()
    logits = flat(view["logits"].sigmoid())
    disp = flat(view["offsets"])
    q = flat(captured["grid"][:, 1:2])
    return [
        Source(
            row["cav"],
            cells,
            q[i, cells, 0],
            logits[i, cells, 0],
            row["count"][cells],
            disp[i, cells].astype(float),
            row["cloud"],
            row["sensor_xy"],
        )
        for i, row in enumerate(traced)
        for cells in (np.flatnonzero(row["count"]),)
    ]


def geometry(sources, traced, boxes, ids, cfg, experiment):
    grouped = {"ego": [], "peer": []}
    matches = defaultdict(list)
    for i, (s, t) in enumerate(zip(sources, traced, strict=True)):
        xy = cell_centers(s.cells, cfg)
        owner = t["owner"][s.cells]
        valid = owner != -2
        pos = owner >= 0
        reference = boxes[owner.clip(min=0), :2] if len(boxes) else np.zeros_like(xy)
        raw = np.linalg.norm(reference - xy, axis=1)
        error = np.linalg.norm(reference - xy - s.displacement, axis=1)
        distance = np.linalg.norm(xy - s.sensor_xy, axis=1)
        values = np.column_stack(
            (
                s.fg,
                pos,
                np.where(pos, error, -1),
                np.where(pos, raw, -1),
                distance,
                s.count,
                s.quality,
                pos & (raw <= cfg["offset_m"]),
            )
        )
        grouped["ego" if i == 0 else "peer"].append(
            dict(cav=s.cav, anchors=values[valid].tolist(), excluded=int((~valid).sum()))
        )
        for j in np.unique(owner[pos]):
            mask = owner == j
            matches[int(j)].append(
                dict(
                    cav=s.cav,
                    ego=i == 0,
                    n=int(mask.sum()),
                    distance=float(np.linalg.norm(boxes[j, :2] - s.sensor_xy)),
                    points=int(t["points"][j]),
                    error=float(error[mask].mean()),
                    zero=float(raw[mask].mean()),
                )
            )
    paired = []
    for k, rows in matches.items():
        own = next((x for x in rows if x["ego"]), None)
        if own:
            for peer in (x for x in rows if not x["ego"]):
                distance_gap = abs(own["distance"] - peer["distance"])
                points_ratio = max(own["points"], peer["points"]) / max(1, min(own["points"], peer["points"]))
                paired.append(
                    dict(
                        object_id=ids[k],
                        ego=own,
                        peer=peer,
                        distance_gap=distance_gap,
                        points_ratio=points_ratio,
                        matched=distance_gap <= experiment["h3_match_distance_m"]
                        and points_ratio <= experiment["h3_match_point_ratio"],
                        same_distance_bin=distance_bin(own["distance"]) == distance_bin(peer["distance"]),
                        same_point_bin=point_bin(own["points"]) == point_bin(peer["points"]),
                    )
                )
    return grouped, paired


def inspect(sources, traced, truth_boxes, ids, prediction, gt_corners, key, cfg, experiment):
    if not sources:
        raise ValueError("At least one actual CAV is required")
    geo, paired = geometry(sources, traced, truth_boxes, ids, cfg, experiment)
    lookup = {m: banks(sources, cfg, key, m, experiment["negative_seed"], dedup=m == "dedup") for m in VARIANTS}
    pred, labels = outline(prediction, gt_corners, ids)
    # Points inside each prediction use only the actual input, not simulation classes or labels.
    observations = [[len(ii) for ii in point_membership(s.points, pred)] for s in sources]
    total = [sum(x) for x in zip(*observations, strict=True)]
    candidates = []
    for i, (p, label, score) in enumerate(zip(pred, labels, prediction["scores"], strict=True)):
        xy = p[:2]
        candidates.append(
            dict(
                candidate=i,
                score=score,
                center=xy.tolist(),
                distance=float(np.linalg.norm(xy)),
                height=float(p[3]),
                width=float(p[4]),
                length=float(p[5]),
                ego_points=observations[0][i],
                peer_points=total[i] - observations[0][i],
                vehicles=len(sources),
                **label,
                statistics=at(lookup, xy, cfg, experiment),
            )
        )
    correct = hits(prediction)
    missed = []
    for t, (oid, b) in enumerate(zip(ids, truth_boxes, strict=True)):
        if oid in correct:
            continue
        stats = at(lookup, b[:2], cfg, experiment)
        primary = stats["real/1"]["features"][str(experiment["h3_mass_main"])]
        peaks = local_peaks(lookup["real"], b[:2], cfg, experiment["h3_mass_main"])
        records = [dict(cav=x["cav"], points=int(x["points"][t])) for x in traced]
        src_points = sum(x["points"] for x in records)
        missed.append(
            dict(
                object_id=oid,
                xy=b[:2].tolist(),
                points=src_points,
                point_bin=point_bin(src_points),
                ego_points=records[0]["points"],
                peer_points=src_points - records[0]["points"],
                source_points=records,
                distance=float(np.linalg.norm(b[:2])),
                statistics=stats,
                multi_support=primary["cross_source_valid"],
                with_peak=bool(peaks),
                peaks=peaks,
            )
        )
    return dict(
        geometry=geo,
        matched_geometry=paired,
        candidates=candidates,
        missed=missed,
        negative={k: [dict(cav=b.source.cav, **b.audit) for b in v] for k, v in lookup.items()},
    )
