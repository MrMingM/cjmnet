"""Matched fixed-epoch evaluation, native postprocessor, complete per-frame receipts."""
from copy import deepcopy

import numpy as np
import torch

from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.evaluate import match
from gspr_evidential_geometry_cooperation.diagnostics.d1_observability import inside, target_stratum
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_joint_degradation_diagnostics.common import frame_scope
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from .adapter import Adapter, register
from .common import WEATHER, checked, identity, read, require, source_id, write
from .losses import activations
from .targets import anchor_targets, point_membership, traceable_slots

SWITCHES = dict(
    M0=(),
    M1=("no_feedback", "no_need", "plain"),
    M2=("no_reconstruction", "no_offset", "no_refine", "no_support"),
    M3=("no_feedback", "no_reconstruction", "ego_votes", "no_normalize", "no_offset"),
)


def target_data(sample, cfg):
    boxes = np.asarray([v["box"] for v in sample["fixed"]], dtype=float).reshape(-1, 7)
    result = []
    for slot, src, scan in zip(sample["slots"], sample["source"], sample["scans"], strict=True):
        valid = slot.ids >= 0
        labels = np.full(valid.shape, -1, np.int8)
        tags = src["slots"]
        labels[valid] = np.where(tags >= 0, 1 - tags, -1)
        # Protect unmatched raw annotations in negative metrics. The fixed targets keep their identities.
        physical = traceable_slots(slot.features, scan.points)
        data = anchor_targets(slot.features, np.where(physical, labels, -1), boxes, [], cfg)
        data["physical"] = physical
        outside = np.ones(valid.sum(), bool)
        for idx in inside(slot.features["voxel_features"][valid], sample["protected"]):
            outside[idx] = False
        y, x = np.repeat(slot.features["voxel_coords"][:, 1:], slot.features["voxel_num_points"], axis=0).T
        protected = np.unique((y[~outside] // cfg["stride"]) * cfg["width"] + (x[~outside] // cfg["stride"]))
        data["owner"][(data["owner"] == -1) & np.isin(data["cell"], protected)] = -2
        result.append(data)
    return boxes, result


def footprints(xy, boxes):
    # BEV footprint tests. Center voting predicts x,y only.
    points = np.column_stack((xy, np.zeros(len(xy))))
    flat = boxes.copy()
    flat[:, 2] = 0
    return list(point_membership(points, flat))


def mechanism(row, labels, boxes, pred, cfg, roster):
    stats = activations([row])
    source_counts = {}
    h, w = row["out"].shape[-2:]
    step, origin = np.asarray(cfg["step_xy"]), np.asarray(cfg["origin_xy"])

    def xy(cell):
        return (cell + 0.5) * step + origin

    y, x = np.indices((h, w))
    region = np.zeros(h * w, bool)
    for inside_box in footprints(xy(np.column_stack((x.ravel(), y.ravel()))), boxes):
        region[inside_box] = True
    if "feedback" in row:
        d = row["feedback"][0].norm(dim=0).flatten().cpu().numpy()
        stats.update(
            feedback_background_norm=float(d[~region].sum()),
            feedback_foreground_norm=float(d[region].sum()),
            feedback_strong_norm=float(
                d[row["grid"][0, 1].flatten().cpu().numpy() >= cfg["strong_quality"]].sum()
            ),
        )
        source_counts["feedback_by_cav"] = {
            c: int((v > 0).sum()) for c, v in zip(roster[1:], row["contribution"], strict=True)
        }
    if "vote" not in row:
        return dict(counts=dict(stats), **source_counts)
    vote = row["vote"]
    cav, y, x = [v.cpu().numpy() for v in vote["indices"]]
    cell = y * w + x
    xy_vote = xy(vote["xy"].cpu().numpy())
    owner = np.full(len(x), -2)
    for i, data in enumerate(labels[: len(vote["logits"])]):
        selected = cav == i
        pos = np.searchsorted(data["cell"], cell[selected])
        if not np.array_equal(data["cell"][pos], cell[selected]):
            raise ValueError("Predicted and offline observed anchors differ")
        owner[selected] = data["owner"][pos]
    prob = vote["logits"][tuple([vote["indices"][0], 0, *vote["indices"][1:]])].sigmoid().cpu().numpy()
    known, positive = owner != -2, owner >= 0
    fg = prob >= 0.5
    stats.update(
        fg_tp=int((fg & positive).sum()),
        fg_predicted=int((fg & known).sum()),
        fg_actual=int(positive.sum()),
        known_anchors=int(known.sum()),
    )
    owned = np.zeros(len(x), bool)
    footprint_any = np.zeros(len(x), bool)
    for i, inside_box in enumerate(footprints(xy_vote, boxes)):
        footprint_any[inside_box] = True
        owned[inside_box] |= owner[inside_box] == i
    stats.update(
        outside_fixed_box_votes=int((~footprint_any).sum()),
        wrong_target_votes=int((positive & ~owned & footprint_any).sum()),
        positive_votes_in_own_box=int((positive & owned).sum()),
    )
    weight = vote["weight"][vote["indices"][0], 0, vote["indices"][1], vote["indices"][2]].cpu().numpy()
    stats.update(
        total_vote_weight=float(weight.sum()), outside_box_weight=float(weight[~footprint_any].sum())
    )
    source_counts["votes_by_cav"] = {
        c: int((cav == i).sum()) for i, c in enumerate(roster[: len(vote["logits"])])
    }
    target_records = {}
    for i in np.unique(owner[positive]):
        ok = owner == i
        endpoints = xy_vote[ok]
        centers = boxes[i, :2]
        average = (
            np.average(endpoints, axis=0, weights=weight[ok]) if weight[ok].sum() > 0 else endpoints.mean(0)
        )
        errors = np.linalg.norm(endpoints - centers, axis=1)
        n_sources = len(set(cav[ok]))
        stats.update(
            center_errors=len(errors),
            center_error_sum_m=float(errors.sum()),
            zero_offset_error_sum_m=float(
                np.linalg.norm(xy(np.column_stack((x[ok], y[ok]))) - centers, axis=1).sum()
            ),
            target_centers=1,
            centroid_error_m=float(np.linalg.norm(average - centers)),
            dispersion_sum_m=float(np.linalg.norm(endpoints - average, axis=1).sum()),
        )
        target_records[str(i)] = dict(
            sources=n_sources, anchors=len(errors), center_error_m=float(np.linalg.norm(average - centers))
        )
    delta = vote["delta"].norm(dim=0).flatten().cpu().numpy()
    protected = vote["quality"].flatten().cpu().numpy() >= cfg["strong_quality"]
    supported = vote["support"].flatten().cpu().numpy() > 0
    hit = {v["prediction_index"] for v in pred["matches"]["0.7"]["pairs"]}
    fp_in_residual = []
    for j, b in enumerate(pred["boxes"]):
        if j in hit:
            continue
        cx, cy = np.floor((np.asarray(b).mean(0)[:2] - origin) / step).astype(int)
        if 0 <= cx < w and 0 <= cy < h and delta[cy * w + cx] > 0:
            fp_in_residual.append(j)
    stats.update(
        reconstruction_target_norm=float(delta[region].sum()),
        reconstruction_background_norm=float(delta[~region].sum()),
        target_grid_cells=int(region.sum()),
        background_grid_cells=int((~region).sum()),
        strong_cells=int(protected.sum()),
        strong_modified=int((protected & (delta > 0)).sum()),
        unsupported_modified=int((~supported & (delta > 0)).sum()),
        fp_on_residual=len(fp_in_residual),
    )
    if stats["strong_modified"]:
        raise ValueError("Reconstruction modified a strongly observed site")
    return dict(
        counts=dict(stats),
        target_centers=target_records,
        fp_on_residual_indices=fp_in_residual,
        **source_counts,
    )


def original_quality(frozen, sample, ds, device):
    features = ds.pre.collate_batch([s.features for s in sample["slots"]])
    if not len(features["voxel_coords"]):
        return [np.zeros_like(s.ids, dtype=float) for s in sample["slots"]]
    with torch.no_grad():
        point = frozen(
            *(features[k].to(device) for k in ("voxel_features", "voxel_num_points", "voxel_coords"))
        )
        e = point["point_evidence"]
        br = (e[:, :, 0] / (e.sum(-1) + 2)).cpu().numpy()
    return np.split(br, np.cumsum([len(s.ids) for s in sample["slots"]])[:-1])


def truth(sample, clear, labels, cfg, baseline_q):
    out = []
    ego = sample["slots"][0]
    live = ego.ids >= 0
    is_reliable = (
        (baseline_q[0][live] >= cfg["strong_quality"])
        & (sample["source"][0]["slots"] == 0)
        & labels[0]["physical"][live]
    )
    within = inside(ego.features["voxel_features"][live], sample["corners"])
    for i, target in enumerate(sample["fixed"]):
        sites = [set(d["sites"][i]) for d in labels]
        clean = set().union(*(set(d["sites"][i]) for d in clear))
        union = set().union(*sites)
        points = sum(int(d["points"][i]) for d in labels)
        out.append(
            dict(
                id=str(target["object_id"]),
                center_xy=list(map(float, target["box"][:2])),
                points=points,
                point_group=target_stratum(points),
                ego_reliable=bool(is_reliable[within[i]].any()),
                peer_only=not sites[0] and bool(union),
                peer_new=bool(union - sites[0]),
                locally_missing=bool(clean - union) and bool(points),
            )
        )
    return out


def run(root, variant, resume):
    from gspr_context_propagation_a7.evaluate import paired_false_positives

    parent = read(root / "historical/PREFLIGHT.json")
    setup = read(root / "preflight/RUN_CONTRACT.json")
    cfg = setup["config"]
    train = root / "train" / variant
    if not checked(train):
        raise ValueError("Evaluation requires a complete six-epoch training contract")
    rt, native = runtime(parent)
    from support import corner_array

    set_weights(rt, parent["s1"], parent["s1_sha256"])
    frozen = deepcopy(rt.model.gspr).eval()
    register(rt.model, variant, cfg)
    rt.model.to(rt.device).requires_grad_(False).eval()
    ds = Dataset(rt.paths, native, rt.hypes)
    subset, _, _ = ds.choose()
    if (
        [list(ds.keys[i]) for i in subset] != parent["frames"]
        or ds.pins != parent["fixed"]
        or len(ds.keys) != 829
        or sum(len(ds.frames[i]["conditions"]["clean"]["final_gt"]) for i in subset) != 1200
    ):
        raise ValueError("Evaluation frame or fixed target protocol differs from P4c")
    for epoch, scope in ((3, "pilot"), (6, "pilot"), (6, "full")):
        folder = root / "evaluation" / variant / f"{scope}{epoch}"
        indices = subset if scope == "pilot" else list(range(len(ds.keys)))
        keys = [ds.keys[i] for i in indices]
        lookup = dict(zip(keys, indices, strict=True))
        folder_weight = train / "epochs" / f"{epoch:02d}"
        weight = read(folder_weight / "EPOCH.json")["hashes"]["weights.pth"]
        set_weights(rt, folder_weight / "weights.pth", weight)
        audit = ds.audit_source(indices, ("fog", "snow"))
        if not all(a["verified"] for a in audit.values()):
            raise ValueError("Incomplete validation source audit")
        switches = SWITCHES[variant] if (scope, epoch) == ("pilot", 6) else ()
        request = dict(
            code=source_id(),
            variant=variant,
            scope=scope,
            epoch=epoch,
            weight=weight,
            setup=identity(setup),
            source_labels=audit,
            fixed=ds.pins,
            frames=[list(k) for k in keys],
            switches=list(switches),
        )

        def compute(key, assets):
            index = lookup[key]
            clean = ds.read_labelled(index, "clean", True)
            _, clean_labels = target_data(clean, cfg)
            results = {}
            for weather in WEATHER:
                sample = clean if weather == "clean" else ds.read_labelled(index, weather, True)
                verify_pair(clean, sample)
                roster = [s.cav for s in sample["scans"]]
                boxes, labels = target_data(sample, cfg)
                base_q = original_quality(frozen, sample, ds, rt.device)
                truths = truth(sample, clean_labels, labels, cfg, base_q)
                arms = {}
                has = any(len(s.ids) for s in sample["slots"])
                original_gt = ds.frames[index]["conditions"][weather]["final_gt"]
                for switch in ("base", *switches):
                    physical = torch.as_tensor(
                        np.concatenate([d["physical"] for d in labels]), device=rt.device
                    )
                    adapter = Adapter(rt.model, cfg, physical, switches=() if switch == "base" else (switch,))
                    rt.torch.cuda.reset_peak_memory_stats(rt.device)
                    pred, _ = rt.infer(
                        ds, sample, sample["slots"], hooks=(adapter,) if has else (), candidate_trace=False
                    )
                    trace = (
                        mechanism(adapter.scenes[0], labels, boxes, pred, cfg, roster)
                        if has
                        else dict(counts={"empty_physical_frame": 1})
                    )
                    if switch != "no_support" and trace["counts"].get("unsupported_modified", 0):
                        raise ValueError("Reconstruction modified an unsupported site")
                    if switch == "base" and any(s.fallback for s in sample["scans"]):
                        raw = sample["ego"]["processed_lidar"]["voxel_coords"][:, 0].long()
                        raw_mask = []
                        for i, s in enumerate(sample["scans"]):
                            n = int((raw == i).sum())
                            raw_mask.append(
                                np.zeros((n, physical.shape[1]), bool)
                                if s.fallback
                                else labels[i]["physical"]
                            )
                        physical = torch.as_tensor(np.concatenate(raw_mask), device=rt.device)
                        other, _ = rt.infer(
                            ds,
                            sample,
                            sample["slots"],
                            native=True,
                            hooks=(Adapter(rt.model, cfg, physical),),
                            candidate_trace=False,
                        )
                    else:
                        other = pred
                    if switch == "base":
                        values = (
                            [
                                torch.tensor(other["boxes"], dtype=torch.float32).reshape(-1, 8, 3),
                                torch.tensor(other["scores"], dtype=torch.float32),
                            ]
                            if not other["none"]
                            else [None, None]
                        )
                        original = dict(
                            boxes=other["boxes"],
                            scores=other["scores"],
                            none=other["none"],
                            matches=match(*values, original_gt, corner_array(original_gt)),
                        )
                    arms[switch] = dict(
                        prediction=pred,
                        mechanism=trace,
                        peak_bytes=torch.cuda.max_memory_allocated(rt.device),
                    )
                    if switch != "base":
                        arms[switch]["extra_fp_vs_base"] = paired_false_positives(
                            arms["base"]["prediction"], pred
                        )
                results[weather] = dict(
                    arms=arms,
                    truth=truths,
                    roster=roster,
                    original_protocol=original,
                    fixed_ids=[v["id"] for v in truths],
                    slot_sha=sample["slot_input_sha256"],
                )
            return dict(frame=list(key), weather=results)

        def publish(rows):
            summary = dict(
                frames=len(rows), gt={w: sum(len(r["weather"][w]["truth"]) for r in rows) for w in WEATHER}
            )
            write(folder / "COHORT.json", summary)
            return ["COHORT.json"]

        def verify():
            rt.check_state()
            require(folder_weight / "weights.pth", weight)

        frame_scope(
            folder, request, keys, lambda key: ds.frame_input(lookup[key]), compute, publish, verify, resume
        )
