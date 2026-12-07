"""Stream the historical fixed-clean-GT protocol and the frozen D-R2/R6 arms."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from gspr_center_reconstruction_mechanism_c.evaluate import baseline_diff
from gspr_center_reconstruction_mechanism_c.frozen_adapter import Capture
from gspr_center_reconstruction_r0r3.acceptance import historical_frames
from gspr_center_reconstruction_r0r3.receipts import frame_scope, scope_frames
from gspr_context_propagation_a7.common import patched, select_even
from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_joint_degradation_diagnostics.scoring import count_scores
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_observation_guided_center_reconstruction.evaluate import (
    mechanism,
    original_quality,
    target_data,
    truth,
)
from gspr_observation_guided_center_reconstruction.teacher import Teacher
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from .adapter import register
from .auxiliary_losses import geometry
from .common import WEATHER, bound, checked, cohort, identity, read, require, seal, setup_at, write
from .frozen_diagnostic import downstream, intervention
from .measure import anchor_counts, content_measure, coverage
from .supervision_targets import supervision


def clean_with_exclusions(ds, index):
    """Observe native clean annotation identities without changing the returned sample."""
    from opencood.utils import box_utils
    from opencood.utils.transformation_utils import x1_to_x2

    native = ds.models["clean"]
    retrieve = native.retrieve_base_data
    annotations = []

    def record(*args, **kwargs):
        result = retrieve(*args, **kwargs)
        fleet = result[0]
        ego = next(iter(fleet.values()))["params"]["lidar_pose"]
        for entry in fleet.values():
            for oid, obj in entry["params"]["vehicles"].items():
                xyz = [a + b for a, b in zip(obj["location"], obj["center"], strict=True)]
                pose = xyz + list(obj["angle"])
                tr = x1_to_x2(pose, ego)
                corners = box_utils.create_bbx(obj["extent"]) @ tr[:3, :3].T + tr[:3, 3]
                annotations.append((str(oid), corners))
        return result

    with patched(native, "retrieve_base_data", record):
        current = ds.read_labelled(index, "clean", True)
    ids = {str(o["object_id"]) for o in current["fixed"]}
    more = [x for name, x in annotations if name not in ids]
    if not annotations and ids:
        raise ValueError("Missing native unscored annotation identities")
    if not more:
        return current, np.empty((0, 7), float)
    return current, box_utils.corner_to_center(np.asarray(more), order="hwl")


@torch.inference_mode()
def report_frame(
    rt, ds, sample, clear, clear_labels, ref, excluded, frozen, cfg, options, history, smoke, variant
):
    verify_pair(clear, sample)
    boxes, labels = target_data(sample, cfg)
    q = original_quality(frozen, sample, ds, rt.device)
    record = truth(sample, clear_labels, labels, cfg, q)
    roster = [s.cav for s in sample["scans"]]
    physical = torch.as_tensor(np.concatenate([d["physical"] for d in labels]), device=rt.device)
    has = any(len(s.ids) for s in sample["slots"])
    cap = Capture(rt.model, cfg, physical)
    start = perf_counter()
    base, _ = rt.infer(ds, sample, sample["slots"], hooks=(cap,) if has else (), candidate_trace=False)
    if history:
        if (
            sample["slot_input_sha256"] != history["slot_sha"]
            or roster != history["roster"]
            or [t["id"] for t in record] != history["fixed_ids"]
        ):
            raise ValueError("Frozen R2 is not receiving its historical evaluation inputs")
        diff = baseline_diff(
            base,
            history["arms"]["base"]["prediction"],
            dict(baseline_atol=cfg["equivalence_atol"], baseline_rtol=cfg["equivalence_rtol"]),
        )
    else:
        diff = None
    arms = {"base": dict(prediction=base, changed=0)}
    result = dict(
        arms=arms,
        truth=record,
        fixed_ids=[t["id"] for t in record],
        roster=roster,
        slot_sha=sample["slot_input_sha256"],
        baseline_parity=diff,
        empty=not has,
    )
    if not has:
        for k in options:
            arms[k] = dict(prediction=base, changed=0, empty=True)
        for t in record:
            t["ego_anchor_count"] = 0
        return result
    row = cap.scenes[0]
    vote = row["vote"]
    _, geometry_counts = geometry([row], [dict(student=labels, boxes=boxes)], cfg)
    result["geometry"] = dict(geometry_counts)
    for t, n in zip(record, anchor_counts(labels[0], len(boxes), row["grid"]), strict=True):
        t["ego_anchor_count"] = int(n)
    if "delta" in vote:
        result["model_mechanism"] = mechanism(row, labels, boxes, base, cfg, roster)
        st = vote["stages"]
        if options:
            cap.cfg = cfg | dict(baseline_atol=cfg["equivalence_atol"], baseline_rtol=cfg["equivalence_rtol"])
            if smoke:
                downstream(rt.model, cap, ds, sample, row["out"], verify=True)
            raw_options = [k for k in options if k != "D1"]
            changed = intervention(rt.model.og_vote, vote, raw_options) if raw_options else {}
            if changed:
                result["refine"] = content_measure(row, boxes, labels[0], cfg, changed)
            origin = row["source"][0]
            for k in options:
                ego = origin if k == "D1" else (origin + changed[k]["delta"])
                prediction, head = downstream(rt.model, cap, ds, sample, ego)
                if smoke and k == "D1":
                    with_off = Capture(rt.model, cfg, physical, switches=("no_reconstruction",))
                    actual, _ = rt.infer(ds, sample, sample["slots"], hooks=(with_off,), candidate_trace=False)
                    if not with_off.scenes[0]["out"].equal(origin):
                        raise ValueError("D1 did not restore the original ego feature")
                    baseline_diff(prediction, actual, cap.cfg)
                arms[k] = dict(
                    prediction=prediction, head_change=head, changed=int((ego != row["out"]).any(dim=0).sum())
                )
            result["fixed_reference_gate"] = True
        result["residual"] = dict(
            raw_norm=float(st["raw"].norm(dim=0).sum()),
            bounded_norm=float(st["bounded"].norm(dim=0).sum()),
            final_norm=float(vote["delta"].norm(dim=0).sum()),
            grid=cfg["height"] * cfg["width"],
            gain=float(rt.model.og_vote.gain.sigmoid()),
            support=int((vote["support"] > 0).sum()),
            clip_candidates=int((st["gate"] > 0).sum()),
            clipped=int(
                ((st["raw"].norm(dim=0) > st["reference"][0].clamp_min(1e-8)) & (st["gate"][0] > 0)).sum()
            ),
        )
    if ref is not None:
        regions = supervision(
            boxes, excluded, clear_labels[0], labels[0], vote["quality"], ref, cfg, variant == "R6"
        )
        result["teacher"], totals = coverage(row, boxes, labels[0], regions, ref, cfg)
        result["teacher_counts"] = dict(totals)
        if variant == "D-R2":
            expanded = supervision(boxes, excluded, clear_labels[0], labels[0], vote["quality"], ref, cfg, True)
            # Use only for paired evaluation on identically eligible grids. R2 trained with its old mask.
            result["teacher_expanded_audit"], _ = coverage(row, boxes, labels[0], expanded, ref, cfg)
    result["seconds"] = perf_counter() - start
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(rt.device)
    return result


def expansion(folder, setup):
    manifest = read(folder / "CONTRACT.json")["request"]
    rows = scope_frames(folder, "D-R2", setup["source"], setup["refs"]["R2"]["weight"])
    predictions = {w: {} for w in WEATHER}
    allowed = {w: [] for w in WEATHER}
    for frame in rows:
        for w, row in frame["payload"]["weather"].items():
            for k, arm in row["arms"].items():
                predictions[w].setdefault(k, []).append(arm["prediction"])
            r = row.get("refine", {}).get("regions", {}).get("allowed", {}).get("relative_content", {})
            if r.get("n", 0):
                allowed[w].append(r["mean"])
    cfg = setup["config"]
    stats = {}
    for w, a in predictions.items():
        ap = {k: count_scores(v, True)["0.7"]["ap"] for k, v in a.items()}
        vals = allowed[w]
        stats[w] = dict(
            ap_delta_pp={k: 100 * (ap[k] - ap["base"]) for k in ("D2", "D3", "D4")},
            allowed_frames=len(vals),
            median_allowed_frame_mean=float(np.median(vals)) if vals else None,
        )
    passed = any(
        any(abs(x) >= cfg["expand_ap_pp"] for x in r["ap_delta_pp"].values())
        or (
            r["allowed_frames"] >= cfg["expand_min_active_frames"]
            and r["median_allowed_frame_mean"] >= cfg["expand_content_ratio"]
        )
        for r in stats.values()
    )
    result = dict(
        expanded=passed,
        thresholds={k: cfg[k] for k in cfg if k.startswith("expand_")},
        scope_identity=identity(manifest),
        weather=stats,
    )
    dest = folder.parent / "BIAS_EXPANSION_DECISION.json"
    if dest.is_file() and read(dest) != result:
        raise ValueError("Frozen expansion decision changed")
    write(dest, result)
    return passed


def run(root, variant, resume, smoke=False):
    setup = setup_at(root)
    history, cfg = setup["history"], setup["config"]
    diagnostic = variant == "D-R2"
    train = root / "train" / variant
    if not diagnostic and not checked(train):
        raise ValueError("A sealed six-epoch matched checkpoint is required")
    rt, native = runtime(history)
    if rt.env != setup["runtime"]:
        raise ValueError("Different official runtime from archived calibration")
    set_weights(rt, history["s1"], history["s1_sha256"])
    frozen = deepcopy(rt.model.gspr).eval().requires_grad_(False)
    teacher = Teacher(rt.model) if variant in ("R5", "R6", "D-R2") else None
    register(rt.model, variant, cfg)
    rt.model.to(rt.device).eval().requires_grad_(False)
    if variant in ("R6", "D-R2"):
        rt.model.og_vote.trace = True
    ds = Dataset(rt.paths, native, rt.hypes)
    subset = cohort(ds, history, cfg)
    probes = sorted(
        p
        for s in dict.fromkeys(k[0] for k in history["frames"])
        for p in select_even([i for i in subset if ds.keys[i][0] == s], 1)
    )
    phases = ("smoke",) if smoke else ("pilot6", "full6") if diagnostic else ("pilot3", "pilot6", "full6")
    extra = False
    for phase in phases:
        epoch = 3 if phase == "pilot3" else 6
        full = phase == "full6"
        indices = list(range(len(ds.keys))) if full else probes if smoke else subset
        ref_scope = "full6" if full else "pilot6"
        old = setup["refs"]["R2"]
        history_reader = historical_frames(old["scopes"][ref_scope]) if diagnostic else None
        old_pos = {i: n for n, i in enumerate(range(len(ds.keys)) if full else subset)}
        options = ()
        if diagnostic:
            options = ("D1", "D2", "D3", "D4") if not full or extra else ("D1",)
            ck, sha = Path(old["checkpoint"]), old["weight"]
        else:
            if variant == "R6" and epoch == 6:
                options = ("D1",) if full else ("D1", "D2", "D4")
            weight_dir = train / "epochs" / f"{epoch:02}"
            ck, sha = weight_dir / "weights.pth", read(weight_dir / "EPOCH.json")["hashes"]["weights.pth"]
        set_weights(rt, ck, sha)
        result = root / "evaluation" / variant / phase
        keys = [ds.keys[i] for i in indices]
        lookup = dict(zip(keys, indices, strict=True))
        audit = ds.audit_source(indices, ("fog", "snow"))
        if not all(a["verified"] for a in audit.values()):
            raise ValueError("Historical weather label audit failed")
        request = dict(
            code=setup["source"],
            setup=identity(setup),
            variant=variant,
            epoch=epoch,
            protocol="historical_F",
            weight=sha,
            scope=phase,
            fixed=ds.pins,
            frames=[list(k) for k in keys],
            switches=list(options),
            source_labels=audit,
        )

        def compute(key, assets):
            idx = lookup[key]
            clear, excluded = (
                clean_with_exclusions(ds, idx)
                if variant in ("R6", "D-R2")
                else (ds.read_labelled(idx, "clean", True), np.empty((0, 7)))
            )
            _, cl = target_data(clear, cfg)
            ref = teacher(clear["slots"][0].features) if teacher else None
            past = history_reader(old_pos[idx], key, assets) if history_reader else {}
            out = {}
            for w in WEATHER:
                sample = clear if w == "clean" else ds.read_labelled(idx, w, True)
                torch.cuda.reset_peak_memory_stats(rt.device)
                out[w] = report_frame(
                    rt, ds, sample, clear, cl, ref, excluded, frozen, cfg, options, past.get(w), smoke, variant
                )
            return dict(frame=list(key), weather=out)

        def publish(rows):
            counts = dict.fromkeys(WEATHER, 0)
            n = 0
            smoke_arms = {w: dict.fromkeys(options, 0) for w in WEATHER}
            parity = {w: dict(scores=0.0, boxes=0.0) for w in WEATHER}
            for row in rows:
                n += 1
                for w, v in row["payload"]["weather"].items():
                    counts[w] += len(v["truth"])
                    for k, d in (v["baseline_parity"] or {}).items():
                        parity[w][k] = max(parity[w][k], d)
                    if smoke and not v["empty"]:
                        for k in options:
                            if "head_change" not in v["arms"][k] or not v["fixed_reference_gate"]:
                                raise ValueError(f"Frozen smoke {w}/{k} did not execute the native suffix")
                            smoke_arms[w][k] += 1
            expect = cfg["validation_targets"] if full else cfg["pilot_targets"]
            if not smoke and any(k != expect for k in counts.values()):
                raise ValueError("Fixed sunny truth denominator differs")
            if smoke and any(not frames for arms in smoke_arms.values() for frames in arms.values()):
                raise ValueError(f"Some frozen smoke arms did not receive physical inputs: {smoke_arms}")
            write(
                result / "COHORT.json",
                dict(
                    frames=n,
                    targets=counts,
                    weight=sha,
                    source=setup["source"],
                    frozen_parity_max=parity if diagnostic else None,
                    actual_smoke_executions=smoke_arms if smoke else None,
                ),
            )
            return ["COHORT.json"]

        def verify():
            rt.check_state()
            if teacher:
                teacher.verify()
            require(ck, sha)

        frame_scope(
            result, request, keys, lambda k: ds.frame_input(lookup[k]), compute, publish, verify, resume
        )
        if diagnostic and phase == "pilot6":
            extra = expansion(result, setup)
    if smoke:
        folder = root / "accept" / variant
        lock_id = bound(folder, dict(source=setup["source"], setup=identity(setup), variant=variant), resume)
        smoke_folder = root / "evaluation" / variant / "smoke"
        smoke_evidence = dict(
            frozen_smoke=read(smoke_folder / "COHORT.json"),
            receipt_contract=read(smoke_folder / "CONTRACT.json")["id"],
        )
        write(folder / "BASELINE_EQUIVALENCE_REPORT.json", smoke_evidence)
        write(folder / "SMOKE_TEST_REPORT.json", dict(status="passed", **smoke_evidence))
        seal(folder, lock_id, ["BASELINE_EQUIVALENCE_REPORT.json", "SMOKE_TEST_REPORT.json"])
