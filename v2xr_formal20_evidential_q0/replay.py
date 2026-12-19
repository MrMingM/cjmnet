"""CPU-only, separate candidate interventions and canonical AP replay."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import time

import numpy as np

from v2xr_formal20_geometry_cooperation.audit import threshold_audit
from v2xr_formal20_geometry_cooperation.metrics import summary

from .contract import (LEVELS, POLICIES, PROTOCOL, SEEDS, WEATHER, digest, frame_dir,
                       frame_receipt, historical_frame, identity, read, require, safe, write)


def oracle_order(ids, raw, quality):
    return np.lexsort((ids, -raw, -quality))


def frame_rank(ids, raw, quality):
    return oracle_order(ids, raw, quality), np.sort(raw)[::-1].copy()


def baseline_fp_budget(frames):
    # Budget per seed/weather and replay cohort, at fixed F IoU .70.
    ranked = sorted((quality, raw, index, anchor) for index, candidates in frames.items()
                    for anchor, (quality, raw) in candidates.items())
    return {percent: {(i, anchor) for _, _, i, anchor in ranked[:len(ranked)*percent//100]}
            for percent in PROTOCOL["deletion_budgets"]}


def frozen_labels(arm):
    fixed = {}
    for level, stats in arm["fixed"].items():
        rows = stats["rows"]
        ranked = sorted(rows, key=lambda row: -row["tp"])
        fixed[level] = stats | {"rows": [row | {"score": before["score"]}
                                       for row, before in zip(ranked, rows, strict=True)]}
    return dict(fixed=fixed, none=arm["none"])


def match(record, ids, boxes, scores, none, official=False):
    import torch
    from v2xr_formal20_geometry_cooperation.evaluation import match_frame

    points = None if none else torch.from_numpy(np.ascontiguousarray(boxes))
    confidence = None if none else torch.from_numpy(np.ascontiguousarray(scores))
    fixed = match_frame(points, confidence, ids, record["fixed_gt"], record["index"])
    result = dict(fixed=fixed, none=none)
    if official:
        result["official"] = match_frame(points, confidence, ids, record["official_gt"], record["index"])
    return result


def r3_candidates(arrays, quality, fixed_k, none):
    import torch
    from opencood.utils import box_utils

    ids, boxes, raw = (arrays[k] for k in ("v_ids", "v_boxes", "v_scores"))
    if fixed_k:
        inside = np.isin(ids, arrays["k_ids"])
        ids, boxes, raw, quality = ids[inside], boxes[inside], raw[inside], quality[inside]
        require(len(ids) == len(arrays["k_ids"]), "R3-fixedK changed native shortlist membership")
    rank = oracle_order(ids, raw, quality)
    priority = np.empty_like(raw)
    priority[rank] = np.arange(len(priority), 0, -1, dtype=raw.dtype)
    keep = box_utils.nms_rotated(torch.from_numpy(boxes), torch.from_numpy(priority), PROTOCOL["nms_iou"])
    selected_ids = ids[keep]
    if len(keep):
        roi = box_utils.get_mask_for_boxes_within_range_torch(torch.from_numpy(boxes[keep]), arrays["roi_bounds"].tolist())
        require(np.array_equal(roi.numpy(), arrays["roi_d"][selected_ids]), "R3 range alignment changed")
        keep = keep[roi.numpy()]
    return ids[keep].tolist(), boxes[keep], raw[keep], none


def frame_data(root, value, metric, root_key, seed, weather, index):
    folder = frame_dir(root, seed, weather, index)
    expected = identity([root_key, seed, weather, index, metric["weather"][weather]["frames"][str(index)]])
    proof = frame_receipt(folder, expected)
    record = historical_frame(value, metric, weather, index)
    side = read(safe(folder, "geometry.json"))
    require(side["gt_sha"] == identity([record["fixed_gt"], record["official_gt"]]), "Geometry sidecar GT changed")
    return folder, proof, record, side


def target_sets(arm):
    rows = arm["fixed"]["0.7"]["rows"]
    return ({str(r["object_id"]): r["anchor_id"] for r in rows if r["tp"]},
            {r["anchor_id"] for r in rows if not r["tp"]})


def check_r0(computed, stored, labels):
    for policy in POLICIES:
        for level in LEVELS:
            left, right = (value[policy][str(level)] for value in (computed, stored))
            require(left.keys() == right.keys()
                    and all(abs(left[k]-v) <= PROTOCOL["ap_tolerance"] for k, v in right.items()),
                    f"R0 unrounded AP or totals differ: {labels}/{policy}/{level}")


def score(frames, native_ap, policies):
    return {policy: {str(level): summary(frames, level, policy, native_ap) for level in LEVELS}
            for policy in policies}


def csv_writer(path, header, rows):
    file = path.with_suffix(".partial")
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, header)
        writer.writeheader()
        writer.writerows(rows)
    file.replace(path)


def run(root, receipt, full):
    from opencood.utils.eval_utils_opv2v import calculate_ap

    phase = "FULL" if full else "PILOT"
    started = time.monotonic()
    plan = read(safe(root, "PILOT_PLAN.json"))
    require(plan["input"] == identity(receipt), "Pilot plan is bound to another input")
    destination = safe(root, "replay", phase.lower())
    destination.mkdir(parents=True, exist_ok=True)
    readouts, matrix, stages, index_rows = {}, [], [], []
    root_key = identity(receipt)
    for seed in SEEDS:
        value = receipt["seeds"][seed]
        metric = read(safe(Path(value["eval"]), "METRICS.json"))
        for weather in WEATHER:
            cursor = time.monotonic()
            selection = list(range(PROTOCOL["frames"])) if full else plan["weather"][weather]["indices"]
            accumulated, scene_arms = defaultdict(list), defaultdict(lambda: defaultdict(list))
            net, paired, scene_counts = defaultdict(Counter), [], Counter()
            cohort_fp = {}
            # Prepare a deterministic global FP deletion budget from the unmodified output.
            for index in selection:
                folder, proof, original, side = frame_data(root, value, metric, root_key, seed, weather, index)
                with np.load(safe(folder, "candidates.npz")) as data:
                    quality = dict(zip(data["v_ids"].tolist(), side["quality_v"], strict=True))
                rows = original["arms"]["Full"]["fixed"]["0.7"]["rows"]
                cohort_fp[index] = {row["anchor_id"]: (quality[row["anchor_id"]], row["score"])
                                    for row in rows if not row["tp"]}
            budget = baseline_fp_budget(cohort_fp)
            label_counts = Counter()
            frozen_reference = []
            for index in selection:
                folder, proof, record, side = frame_data(root, value, metric, root_key, seed, weather, index)
                scene = record["frame"][0]
                scene_counts[scene] += 1
                old = record["arms"]["Full"]
                with np.load(safe(folder, "candidates.npz"), allow_pickle=False) as data:
                    arrays = {k: data[k] for k in ("v_boxes", "v_ids", "v_scores", "k_ids", "roi_d", "roi_bounds",
                                                  "r_boxes", "r_ids", "r_scores")}
                ids, boxes, raw = (arrays[k] for k in ("r_ids", "r_boxes", "r_scores"))
                none = proof["none"]
                r0 = match(record, ids.tolist(), boxes, raw, none, official=True)
                require(all(r0[k] == old[k] for k in ("fixed", "official", "none")),
                        f"R0 native rematch differs: {seed}/{weather}/{index}")
                frozen_reference.append(old)
                quality_v = np.asarray(side["quality_v"], dtype=np.float32)
                q_by_id = dict(zip(arrays["v_ids"].tolist(), quality_v, strict=True))
                quality = np.asarray([q_by_id[i] for i in ids], dtype=np.float32)
                order, same_scores = frame_rank(ids, raw, quality)
                arms = {"R0": r0, "R1_frozen_F": frozen_labels(r0),
                        "R1_same_scores": match(record, ids[order].tolist(), boxes[order], same_scores, none),
                        "R1_global_oracle": match(record, ids.tolist(), boxes, quality, none)}
                selected_ids = {}
                for percent, removed in budget.items():
                    keep = np.asarray([(index, int(i)) not in removed for i in ids], dtype=bool)
                    name = f"R2_delete_FP_{percent}"
                    arms[name] = match(record, ids[keep].tolist(), boxes[keep], raw[keep], none)
                    selected_ids[name] = ids[keep].tolist()
                for mode in ("fixedK", "nativeK"):
                    name = f"R3_{mode}"
                    selected_ids[name], new_boxes, new_raw, new_none = r3_candidates(arrays, quality_v,
                                                                                 mode == "fixedK", none)
                    arms[name] = match(record, selected_ids[name], new_boxes, new_raw, new_none)
                base_tp, base_fp = target_sets(r0)
                row = dict(index=index, scene=scene, **{"only50": side["only50"], "only70": side["only70"]},
                           geometry=side["targets"], arms={})
                for name, arm in arms.items():
                    accumulated[name].append(arm)
                    scene_arms[scene][name].append(arm)
                    if name in ("R0", "R1_frozen_F"):
                        continue
                    new_tp, new_fp = target_sets(arm)
                    found, lost = sorted(new_tp.keys()-base_tp.keys()), sorted(base_tp.keys()-new_tp.keys())
                    net[name].update(found=len(found), lost=len(lost), fp_before=len(base_fp), fp_after=len(new_fp),
                                     count_before=len(ids), count_after=len(arm["fixed"]["0.7"]["rows"]))
                    changes = dict(found={i: new_tp[i] for i in found}, lost={i: base_tp[i] for i in lost},
                                   fp_before=sorted(base_fp), fp_after=sorted(new_fp))
                    if name.startswith("R3_"):
                        changes["original_suppressors"] = {i: proof["nms_links"][str(new_tp[i])] for i in found
                                                           if str(new_tp[i]) in proof["nms_links"]}
                        changes["selected_anchors"] = selected_ids[name]
                    row["arms"][name] = changes
                label_counts.update(item["first_loss"] for item in side["targets"].values())
                paired.append(row)
                stages.append(dict(seed=seed, weather=weather, scene=scene, frame=index, none=none,
                                   **proof["counts"], **{f"ties_{k}": v for k,v in proof["repeated_scores"].items()},
                                   **{f"sha_{k}": v for k,v in proof["stage_hashes"].items()}))
                index_rows.append(dict(seed=seed, weather=weather, index=index, scene=scene,
                                       frame_sha=digest(safe(folder, "FRAME.json")), parts=proof["parts"],
                                       evidence=proof["evidence"], timings=proof["timings"], bytes=proof["bytes"],
                                       peak_reserved_bytes=proof.get("peak_reserved_bytes")))
            if full:
                expected = metric["weather"][weather]["scores"]["Full"]
            else:
                expected = score(frozen_reference, calculate_ap, POLICIES)
            check_r0(score(accumulated["R0"], calculate_ap, POLICIES), expected, f"{seed}/{weather}")
            results, scenewise = {}, {}
            for name, rows in accumulated.items():
                policies = POLICIES if name == "R0" else ("F",) if name == "R1_frozen_F" else ("F", "F_global")
                result = score(rows, calculate_ap, policies)
                fps = None if name == "R1_frozen_F" else threshold_audit(rows)
                transition = dict(net[name])
                if transition and transition["count_before"]:
                    transition["retained_fraction"] = transition["count_after"]/transition["count_before"]
                results[name] = dict(policies=result, fp_at_recall=fps, transition=transition)
                scenewise[name] = {s: score(arms[name], None, policies) for s, arms in scene_arms.items()}
                for policy, numbers in result.items():
                    for level, value_ap in numbers.items():
                        matrix.append(dict(seed=seed, weather=weather, arm=name, policy=policy, iou=level,
                                           ap_pct=100*value_ap["ap"], tp=value_ap["tp"], gt=value_ap["gt"],
                                           predictions=value_ap["predictions"],
                                           reverse_ties_ap_pct=100*value_ap["reverse_ties_ap"]
                                           if "reverse_ties_ap" in value_ap else ""))
            write(safe(destination, f"{seed}-{weather}-transitions.json"), paired)
            readouts[f"{seed}/{weather}"] = dict(frames=len(selection), scores=results, scenes=scenewise,
                    r4=dict(label_counts), r2_budget={p: len(items) for p, items in budget.items()},
                    only50=sum(len(row["only50"]) for row in paired), only70=sum(len(row["only70"]) for row in paired),
                    replay_seconds=time.monotonic()-cursor)
            print(f"REPLAY {phase} {seed}/{weather} R0 PASS ({len(selection)} frames)", flush=True)
    expected_count = len(SEEDS)*len(WEATHER)*PROTOCOL["frames"]
    require(not full or len(index_rows) == expected_count, "Full frame product is incomplete")
    csv_writer(safe(destination, "STAGE_COUNTS.csv"), list(stages[0]), stages)
    csv_writer(safe(destination, "AP_MATRIX.csv"), list(matrix[0]), matrix)
    target_rows = []
    for seed in SEEDS:
        for weather in WEATHER:
            for frame in read(safe(destination, f"{seed}-{weather}-transitions.json")):
                for name, details in frame["geometry"].items():
                    target_rows.append(dict(seed=seed, weather=weather, scene=frame["scene"], frame=frame["index"],
                        object_id=name, kind="T50_MINUS_T70", first_loss=details["first_loss"],
                        geometry=details["stages"]))
                target_rows.extend(dict(seed=seed, weather=weather, scene=frame["scene"], frame=frame["index"],
                    object_id=name, kind="T70_MINUS_T50", first_loss="", geometry="")
                    for name in frame["only70"])
                for arm, changes in frame["arms"].items():
                    for direction in ("found", "lost"):
                        target_rows.extend(dict(seed=seed, weather=weather, scene=frame["scene"], frame=frame["index"],
                            object_id=name, kind=f"{arm}/{direction}", first_loss="", geometry=anchor)
                            for name, anchor in changes[direction].items())
    csv_writer(safe(destination, "TARGET_TRANSITIONS.csv"),
               ("seed", "weather", "scene", "frame", "object_id", "kind", "first_loss", "geometry"), target_rows)
    write(safe(destination, "PREDICTION_EVIDENCE_INDEX.json"), index_rows)
    write(safe(destination, "RESULTS.json"), readouts)
    timers = {key: sum(r["timings"][key] for r in index_rows) for key in index_rows[0]["timings"]}
    capture_total = sum(timers.values()) - timers["native_trace_postprocess_seconds"]
    timings = dict(frames=len(index_rows), capture_components_seconds=timers,
                   replay_seconds=time.monotonic()-started, capture_bytes=sum(x["bytes"] for x in index_rows),
                   peak_reserved_bytes=max((x["peak_reserved_bytes"] or 0) for x in index_rows),
                   extrapolated_capture_seconds=capture_total*expected_count/len(index_rows),
                   extrapolated_disk_bytes=sum(x["bytes"] for x in index_rows)*expected_count/len(index_rows))
    write(safe(destination, "TIMINGS.json"), timings)
    artifact = {p.name: digest(p) for p in sorted(destination.iterdir()) if p.is_file()}
    parity = dict(status="PASS", mode=phase.lower(), input=root_key, frames=len(index_rows),
                  groups=list(readouts), artifacts=artifact, all_native_AP_compared=full)
    write(safe(root, f"PARITY_{phase}.json"), parity)
    write(safe(root, "PARITY.json"), parity)
    if full:
        write(safe(root, "COMPLETE.json"), dict(status="COMPLETE", input=root_key, frames=expected_count,
                                              parity_sha=digest(safe(root, "PARITY_FULL.json"))))
    else:
        print(f"Pilot estimate (seconds): {timings['extrapolated_capture_seconds']:.0f}; "
              f"projected capture bytes: {timings['extrapolated_disk_bytes']:.0f}", flush=True)
    return parity
