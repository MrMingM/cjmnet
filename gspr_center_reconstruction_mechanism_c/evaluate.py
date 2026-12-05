"""Frozen checkpoint evaluation, per-frame replay and paired diagnostic receipts."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from gspr_context_propagation_a7.common import select_even
from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.evaluate import paired_false_positives
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_joint_degradation_diagnostics.common import frame_scope
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_observation_guided_center_reconstruction.adapter import register
from gspr_observation_guided_center_reconstruction.common import student_input
from gspr_observation_guided_center_reconstruction.evaluate import target_data
from gspr_observation_guided_center_reconstruction.paired_training_dataset import dataset as train_dataset
from gspr_observation_guided_center_reconstruction.teacher import Teacher
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from . import c1_foreground, c2_amplitude, c3_teacher_alignment, c4_protection
from .common import WEATHER, arms, identity, read, require, write
from .frozen_adapter import Capture, cached_predict, prefix
from .frozen_operators import aggregate, anchor_cache, reconstruct
from .spatial import array, flat_norm, footprint, owners


def baseline_diff(actual, historical, cfg):
    error = {}
    for name in ("scores", "boxes"):
        x, y = np.asarray(actual[name]), np.asarray(historical[name])
        if x.shape != y.shape or not np.allclose(x, y, atol=cfg["baseline_atol"], rtol=cfg["baseline_rtol"]):
            raise ValueError(f"Frozen frame parity failed for {name}: {x.shape} vs {y.shape}")
        error[name] = float(np.abs(x - y).max()) if x.size else 0.0
    if actual["none"] != historical["none"]:
        raise ValueError("Native empty detection state changed")
    for q in actual["matches"]:
        x, y = actual["matches"][q], historical["matches"][q]
        for name in ("tp", "fp", "pairs", "gt"):
            # Use index and object identity for pairs; floating IoU is allowed the same bound as boxes.
            if name == "pairs":
                same = [(r["prediction_index"], r["object_id"]) for r in x[name]] == [
                    (r["prediction_index"], r["object_id"]) for r in y[name]
                ]
            else:
                same = x[name] == y[name]
            if not same:
                raise ValueError(f"Frozen match parity failed at IoU {q}: {name}")
    return error


def historical_reader(contract, variant):
    meta = contract["baseline"][variant]
    folder = Path(meta["folder"])
    require(folder / "RESULT_INDEX.json", meta["index"])
    index = read(folder / "RESULT_INDEX.json")

    def frame(position, key, assets):
        name = f"{position+1:04}.json"
        path = folder / "frames" / name
        require(path, index[name])
        row = read(path)
        if (
            row["key"] != dict(contract=meta["contract"], frame=list(key), assets=assets)
            or row["payload"]["frame"] != list(key)
            or identity(row["payload"]) != row["sha"]
        ):
            raise ValueError(f"Historical assets or frame receipt differs: {variant}/{name}")
        return row["payload"]["weather"]

    return frame


def guard_model(rt, contract):
    history = contract["history"]
    audit = rt.module_audit()
    for name in (
        "point_pillar_intermediate",
        "common_modules.pillar_vfe",
        "common_modules.point_pillar_scatter",
        "common_modules.att_bev_backbone",
        "common_modules.self_attn",
    ):
        key = "opencood.models." + name
        if audit[key] != history["official_modules"][key]:
            raise ValueError(f"Historical runtime source differs: {key}")


class Frozen:
    def __init__(self, task, variant, contract):
        self.task, self.variant, self.contract = task, variant, contract
        self.cfg = contract["model_config"] | contract["config"]
        self.rt, native = runtime(contract["history"])
        rt = self.rt
        guard_model(rt, contract)
        s1 = contract["teacher"]
        set_weights(rt, s1["path"], s1["sha"])
        self.teacher = Teacher(rt.model) if task == "C3" else None
        register(rt.model, variant, self.cfg)
        rt.model.to(rt.device).requires_grad_(False).eval()
        ck = contract["checkpoint"][variant]
        set_weights(rt, ck["path"], ck["sha"])
        self.dataset = Dataset(rt.paths, native, rt.hypes)
        subset, _, _ = self.dataset.choose()
        if (
            [list(self.dataset.keys[i]) for i in subset] != contract["history"]["frames"]
            or self.dataset.pins != contract["history"]["fixed"]
            or sum(len(self.dataset.frames[i]["conditions"]["clean"]["final_gt"]) for i in subset)
            != self.cfg["targets_per_weather"]
        ):
            raise ValueError("Pilot frames or fixed target protocol changed")
        self.subset = subset
        self.history = historical_reader(contract, variant)

    def verify(self):
        self.rt.check_state()
        ck = self.contract["checkpoint"][self.variant]
        require(Path(ck["path"]), ck["sha"])
        if self.teacher:
            self.teacher.verify()
            ck = self.contract["teacher"]
            require(Path(ck["path"]), ck["sha"])

    def prepare(self, row, labels, boxes):
        cfg = self.cfg
        n = 1 if self.variant == "M2" else len(row["source"])
        grid = row["grid"][:n]
        mod = self.rt.model.og_vote
        cache = anchor_cache(mod, row["source"][:n], grid, cfg)
        combined = aggregate(cache, grid, cfg)
        state = reconstruct(mod, cache, grid, cfg, combined, {})
        original = row["vote"]
        for name in ("mass", "delta", "support", "indices", "xy"):
            if name == "indices":
                same = all(x.equal(y) for x, y in zip(cache[name], original[name], strict=True))
            elif name == "xy":
                same = cache[name].equal(original[name])
            else:
                same = state[name].equal(original[name])
            if not same:
                raise ValueError(f"Instrumented original vote is not exact: {name}")
        base = row["source"][0] + row["feedback"][0] if "feedback" in row else row["source"][0]
        if not (base + state["delta"]).equal(row["out"]):
            raise ValueError("Original shallow replacement differs")
        return base, grid, mod, cache, combined, state, owners(cache, labels[:n], cfg["width"])

    @torch.inference_mode()
    def evaluate(self, position, key, assets):
        rt, ds, cfg = self.rt, self.dataset, self.cfg
        past = self.history(position, key, assets)
        idx = self.subset[position]
        clean = ds.read_labelled(idx, "clean", True)
        _, clean_labels = target_data(clean, cfg)
        ref = self.teacher(clean["slots"][0].features) if self.teacher else None
        results = {}
        for weather in WEATHER:
            sample = clean if weather == "clean" else ds.read_labelled(idx, weather, True)
            verify_pair(clean, sample)
            boxes, labels = target_data(sample, cfg)
            past_row = past[weather]
            ids = [str(t["object_id"]) for t in sample["fixed"]]
            roster = [s.cav for s in sample["scans"]]
            if (
                sample["slot_input_sha256"] != past_row["slot_sha"]
                or ids != past_row["fixed_ids"]
                or roster != past_row["roster"]
            ):
                raise ValueError(f"Historical physical input differs at {key}/{weather}")
            old = past_row["arms"]["base"]["prediction"]
            physical = torch.as_tensor(np.concatenate([d["physical"] for d in labels]), device=rt.device)
            cap = Capture(rt.model, cfg, physical)
            have = any(len(s.ids) for s in sample["slots"])
            torch.cuda.reset_peak_memory_stats(rt.device)
            pred, _ = rt.infer(
                ds, sample, sample["slots"], hooks=(cap,) if have else (), candidate_trace=False
            )
            parity = baseline_diff(pred, old, cfg)
            if not have:
                # A truly empty frame has no intervention support. All arms share the actual native empty forward.
                unchanged = {
                    name: dict(prediction=pred, changed=0, offered=0, mechanism={}, empty=True)
                    for name in arms(self.task, self.variant, weather)
                }
                results[weather] = dict(
                    parity=parity,
                    cache_parity=None,
                    arms=unchanged,
                    truth=past_row["truth"],
                    roster=roster,
                    slot_sha=past_row["slot_sha"],
                    historical=old,
                    peak_bytes=torch.cuda.max_memory_allocated(rt.device),
                )
                continue
            row = cap.scenes[0]
            base, grid, mod, cache, combined, orig, meta = self.prepare(row, labels, boxes)
            cached = (
                cached_predict(rt.model, cap, ds, sample, row["out"], verify=True)
                if self.task != "C3"
                else pred
            )
            cache_parity = baseline_diff(cached, pred, cfg)
            if "head_max_difference" in cached:
                cache_parity.update(cached["head_max_difference"])
            report = {}
            gains = None
            if self.task == "C4":
                gains, masks = c4_protection.baseline(rt.model.og_feedback, row, cap.fused, orig, cfg)
            safety = None
            truth_rows = deepcopy(past_row["truth"])
            occ_owner, _, sources, cells = meta
            original_positive = (occ_owner >= 0) & (array(orig["weight"]) > 0)
            for i, item in enumerate(truth_rows):
                original_votes = original_positive & (occ_owner == i)
                item.update(
                    anchors=int(original_votes.sum()),
                    anchor_sources=int(np.unique(sources[original_votes]).size),
                    anchor_unique_cells=int(np.unique(cells[original_votes]).size),
                )
            footprints = [footprint(b, cfg) for b in boxes]
            for name, option in arms(self.task, self.variant, weather).items():
                current = combined
                oracle = option.get("oracle", False)
                if option.get("threshold") is not None or oracle:
                    mask = torch.from_numpy(occ_owner >= 0).to(rt.device) if oracle else None
                    current = aggregate(cache, grid, cfg, option.get("threshold"), mask)
                elif option.get("safety"):
                    if safety is None:
                        safety = aggregate(cache, grid, cfg, cfg["safety_foreground_threshold"])
                    current = safety
                state = orig if name.endswith("-0") else reconstruct(mod, cache, grid, cfg, current, option)
                after = base + state["delta"]
                changed = int((after != row["out"]).any(dim=0).sum())
                weight_changes = int((state["weight"] != orig["weight"]).sum())
                vote_changed = int((state["voted"] != orig["voted"]).any(dim=0).sum())
                support_changed = int((state["support"] != orig["support"]).sum())
                gate_changed = int((state["gate"] != orig["gate"]).sum())
                change = dict(
                    written_grid_changed=changed,
                    weights_changed=weight_changes,
                    voted_grid_changed=vote_changed,
                    support_changed=support_changed,
                    gate_changed=gate_changed,
                    residual_max=float((state["delta"] - orig["delta"]).abs().max()),
                )
                new = (
                    pred
                    if self.task == "C3" or name.endswith("-0")
                    else cached_predict(rt.model, cap, ds, sample, after)
                )
                if self.task == "C1":
                    stats = c1_foreground.measure(cache, state, meta, boxes, footprints, cfg)
                elif self.task == "C2":
                    stats = c2_amplitude.measure(mod, cache, state, meta, boxes, footprints, base, cfg)
                elif self.task == "C3":
                    stats = dict(
                        targets=c3_teacher_alignment.measure(
                            cache, state, meta, boxes, labels, clean_labels[0], ref, base, after, cfg
                        )
                    )
                else:
                    stats = c4_protection.measure(state, orig, masks, footprints)
                fp = dict(new=0, removed=0, new_indices=[]) if new is pred else paired_false_positives(pred, new)
                d = flat_norm(state["delta"])
                overlap = []
                for j in fp["new_indices"]:
                    xy = np.asarray(new["boxes"][j]).mean(0)[:2]
                    x, y = np.floor((xy - np.asarray(cfg["origin_xy"])) / cfg["step_xy"]).astype(int)
                    if 0 <= x < cfg["width"] and 0 <= y < cfg["height"] and d[y * cfg["width"] + x] > 0:
                        overlap.append(j)
                report[name] = dict(
                    prediction=new,
                    mechanism=stats,
                    changes=change,
                    extra_fp=fp,
                    fp_overlap_indices=overlap,
                    oracle_foreground=oracle,
                    deployable=not oracle,
                    arrays_finite=True,
                )
            results[weather] = dict(
                parity=parity,
                cache_parity=cache_parity,
                arms=report,
                truth=truth_rows,
                roster=roster,
                slot_sha=past_row["slot_sha"],
                feedback=gains,
                historical=old,
                peak_bytes=torch.cuda.max_memory_allocated(rt.device),
            )
        return dict(frame=list(key), variant=self.variant, weather=results)

    @torch.inference_mode()
    def teacher_train(self, folder, binding):
        from checkpoint import seed, rng, restore_rng

        cfg = self.cfg
        previous = Path(self.contract["historical_root"]) / "preflight/PAIRED_CLEAN_DATA_AUDIT.json"
        require(previous, self.contract["calibration_audit"])
        saved = read(previous)["pairs"]
        indices = read(previous.parent / "PREFLIGHT_REPORT.json")["train_indices"]
        paired, _ = train_dataset(self.rt, self.contract["history"], cfg, True)
        seed(cfg["calibration_seed"])
        evidence = []
        for ix, expected in zip(indices, saved, strict=True):
            sampled = paired[ix]
            native, _labels, audit, sides, physical = paired.collate([sampled])
            side = sides[0]
            replay = (
                identity(audit) == identity(expected["student"])
                and side["pair_hash"] == expected["pair_hash"]
                and list(side["frame"]) == expected["frame"]
                and identity(side["files"]) == identity(expected["files"])
            )
            after = rng()
            data = student_input(native, self.rt.device)
            row = prefix(self.rt.model, data, cfg, physical.to(self.rt.device))
            items = []
            if row is not None:
                boxes, labels = np.asarray(side["boxes"]), side["student"]
                base, _, _, cache, _, state, meta = self.prepare(row, labels, boxes)
                ref = self.teacher(side["clean_ego"])
                items = c3_teacher_alignment.measure(
                    cache, state, meta, boxes, labels, side["clear"][0], ref, base, row["out"], cfg
                )
            evidence.append(
                dict(
                    index=ix,
                    frame=side["frame"],
                    requested=side["requested"],
                    roster=side["rosters"],
                    weather=side["conditions"],
                    targets=items,
                    ids=side["ids"],
                    student=audit,
                    exact_preflight_pair=replay,
                    pair_hash=side["pair_hash"],
                )
            )
            restore_rng(after)
        write(
            folder / "TRAIN_TEACHER_RECEIPTS.json",
            dict(
                contract=binding, scope="fixed_train_calibration_not_training_batch_replay", frames=evidence
            ),
        )

    def run(self, folder, smoke, resume):
        from .analyze import publish_scope

        ds = self.dataset
        positions = dict(enumerate(ds.keys[i] for i in self.subset))
        if smoke:
            grouped = defaultdict(list)
            for p, k in positions.items():
                grouped[k[0]].append(p)
            selected = sorted(
                p for group in grouped.values() for p in select_even(group, self.cfg["smoke_per_scene"])
            )
            positions = {i: positions[i] for i in selected}
        lookup = {k: p for p, k in positions.items()}
        indices = [self.subset[p] for p in positions]
        audit = ds.audit_source(indices, ("fog", "snow"))
        if not all(x["verified"] for x in audit.values()):
            raise ValueError("Validation source audit failed")
        request = dict(
            contract=identity(self.contract),
            weight=self.contract["checkpoint"][self.variant],
            code=self.contract["diagnostic_source"],
            historical=self.contract["historical_source"],
            variant=self.variant,
            task=self.task,
            frames=[list(k) for k in lookup],
            protocol="historical_pilot6_F",
            source_labels=audit,
            smoke=smoke,
        )

        def publish(rows):
            files = publish_scope(folder, rows, self.task, self.variant, smoke, self.cfg, request)
            if self.task == "C3" and not smoke:
                self.teacher_train(folder, identity(request))
                files.append("TRAIN_TEACHER_RECEIPTS.json")
            return files

        frame_scope(
            folder,
            request,
            list(lookup),
            lambda k: ds.frame_input(self.subset[lookup[k]]),
            lambda k, assets: self.evaluate(lookup[k], k, assets),
            publish,
            self.verify,
            resume,
        )
