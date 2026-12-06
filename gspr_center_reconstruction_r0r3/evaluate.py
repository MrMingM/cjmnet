"""Evaluate matched checkpoints under historical F, O and O* scoring."""
from copy import deepcopy

import numpy as np
import torch

from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.evaluate import match
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_observation_guided_center_reconstruction.evaluate import (
    mechanism,
    original_quality,
    target_data,
    truth,
)
from gspr_observation_guided_center_reconstruction.teacher import Teacher
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from .adapter import Adapter, register
from .common import WEATHER, checked, cohort, identity, read, require, setup_at, source_id, write
from .measure import measures
from .receipts import frame_scope

SWITCHES = {v: ("no_reconstruction",) for v in ("R0", "R1", "R2", "R3")}
SWITCHES["R3"] += ("no_geometry", "zero_geometry")


def run(root, variant, resume):
    from gspr_context_propagation_a7.evaluate import paired_false_positives

    setup = setup_at(root)
    parent = setup["history"]
    cfg = setup["config"]
    train = root / "train" / variant
    if not checked(train):
        raise ValueError("Evaluation requires a complete six-epoch training contract")
    rt, native = runtime(parent)
    from support import corner_array

    set_weights(rt, parent["s1"], parent["s1_sha256"])
    frozen = deepcopy(rt.model.gspr).eval().requires_grad_(False)
    teacher = Teacher(rt.model)
    register(rt.model, variant, cfg)
    rt.model.to(rt.device).requires_grad_(False).eval()
    ds = Dataset(rt.paths, native, rt.hypes)
    subset = cohort(ds, parent, cfg)
    if rt.env != setup["runtime"]:
        raise ValueError("Evaluation runtime differs from the authenticated calibration")
    if variant != "R0":
        rt.model.og_vote.trace = True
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
            protocol="historical_F_O_Ostar",
            source_labels=audit,
            fixed=ds.pins,
            frames=[list(k) for k in keys],
            switches=list(switches),
        )

        def compute(key, assets):
            index = lookup[key]
            clean = ds.read_labelled(index, "clean", True)
            _, clean_labels = target_data(clean, cfg)
            reference = teacher(clean["slots"][0].features)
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
                    if variant != "R0":
                        rt.model.og_vote.trace = switch == "base"
                    physical = torch.as_tensor(
                        np.concatenate([d["physical"] for d in labels]), device=rt.device
                    )
                    adapter = Adapter(rt.model, cfg, physical, switches=() if switch == "base" else (switch,))
                    rt.torch.cuda.reset_peak_memory_stats(rt.device)
                    pred, _ = rt.infer(
                        ds, sample, sample["slots"], hooks=(adapter,) if has else (), candidate_trace=False
                    )
                    if has and switch == "base":
                        with torch.inference_mode():
                            trace = measures(
                                rt.model.og_vote,
                                adapter.scenes[0],
                                labels,
                                boxes,
                                pred,
                                cfg,
                                roster,
                                clean_labels[0],
                                reference,
                            )
                    elif has:
                        trace = mechanism(adapter.scenes[0], labels, boxes, pred, cfg, roster)
                    else:
                        trace = dict(counts={"empty_physical_frame": 1})
                    if switch == "base":
                        records = trace.get("diagnostic", {}).get("target", [])
                        for i, target in enumerate(truths):
                            target["ego_anchor_count"] = records[i]["anchors"] if records else 0
                    if trace["counts"].get("unsupported_modified", 0):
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
            summary = dict(frames=0, gt=dict.fromkeys(WEATHER, 0))
            for receipt in rows:
                summary["frames"] += 1
                for w, row in receipt["payload"]["weather"].items():
                    summary["gt"][w] += len(row["truth"])
            expectation = cfg["pilot_targets"] if scope == "pilot" else cfg["validation_targets"]
            if any(n != expectation for n in summary["gt"].values()):
                raise ValueError(f"Scored target roster differs: {summary}")
            write(folder / "COHORT.json", summary)
            return ["COHORT.json"]

        def verify():
            rt.check_state()
            teacher.verify()
            require(folder_weight / "weights.pth", weight)

        frame_scope(
            folder, request, keys, lambda key: ds.frame_input(lookup[key]), compute, publish, verify, resume
        )
