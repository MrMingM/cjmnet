"""Official prefix/suffix runner for each frozen task and its real-frame smoke test."""
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from gspr_center_reconstruction_attribution.adapter import register as register_r4
from gspr_center_reconstruction_attribution.evaluate import clean_with_exclusions
from gspr_center_reconstruction_attribution.frozen_diagnostic import downstream
from gspr_center_reconstruction_mechanism_c.evaluate import baseline_diff
from gspr_center_reconstruction_mechanism_c.frozen_adapter import Capture as NativeCapture
from gspr_center_reconstruction_r0r3.acceptance import historical_frames
from gspr_center_reconstruction_r0r3.common import cohort
from gspr_center_reconstruction_r0r3.receipts import frame_scope
from gspr_context_propagation_a7.common import array_sha, select_even
from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_joint_degradation_diagnostics.common import checked_complete
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_observation_guided_center_reconstruction.adapter import register as register_m1
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from .common import WEATHER, identity, read, require, setup_at, write
from .evidence import Capture, maps
from .h1_coverage import inspect as inspect_h1
from .h2_operators import ARMS, conduct
from .h3_center_statistics import Source
from .h3_geometry import inspect as inspect_h3, sources_from
from .spatial import queries


def sample_smoke(ds, pilot, positions, experiment):
    allowed = set(positions)
    scenes = {ds.keys[i][0] for i in pilot}
    chosen = set()
    for s in sorted(scenes):
        available = [i for i in pilot if ds.keys[i][0] == s and i in allowed]
        if not available:
            raise ValueError(f"A shard omitted all historic Pilot frames of scene {s}")
        chosen.update(select_even(available, min(len(available), experiment["smoke_per_scene"])))
    single = [
        i
        for i in pilot
        if i in allowed and len(ds.frames[i]["conditions"]["clean"]["context"]["participating_cavs"]) == 1
    ]
    if single:
        chosen.add(single[0])
    # Add two most spatially crowded native clean truth frames, selected by input geometry only.
    crowd = []
    for i in pilot:
        if i not in allowed:
            continue
        xy = np.array([t["box"][:2] for t in ds.frames[i]["conditions"]["clean"]["final_gt"]], float)
        if len(xy) > 1:
            distance = np.linalg.norm(xy[:, None] - xy, axis=-1)
            crowd.append((int(((distance > 0) & (distance < 5.0)).sum()), i))
    chosen.update(i for _, i in sorted(crowd, key=lambda z: (-z[0], z[1]))[:2])
    return sorted(chosen)


def assert_historic(sample, roster, ids, record):
    if (
        sample["slot_input_sha256"] != record["slot_sha"]
        or roster != record["roster"]
        or ids != record["fixed_ids"]
    ):
        raise ValueError("Current slot IDs, CAV roster or fixed target IDs differ from historical F receipt")


def parity_cfg(cfg):
    return cfg | dict(baseline_atol=cfg["equivalence_atol"], baseline_rtol=cfg["equivalence_rtol"])


def captured_infer(rt, ds, sample, traced, cfg):
    a, b = (
        torch.as_tensor(np.concatenate([x[k] for x in traced]), device=rt.device)
        for k in ("historical", "physical")
    )
    has = any(len(x.ids) for x in sample["slots"])
    cap = Capture(rt.model, parity_cfg(cfg), a, b)
    got, _ = rt.infer(ds, sample, sample["slots"], hooks=(cap,) if has else (), candidate_trace=False)
    if not has:
        return got, None
    scene = cap.scenes[0]
    if scene["source"].shape[1:] != (64, cfg["height"], cfg["width"]):
        raise ValueError("Unsealed first-scale feature shape")
    torch.testing.assert_close(
        cap.counts.cpu(), torch.as_tensor(np.stack([r["count"] for r in traced])).float(), atol=0, rtol=0
    )
    return got, cap


def smoke_single(rt, ds, sample, traced, cfg):
    if not len(sample["slots"][0].ids):
        return False
    a = torch.as_tensor(traced[0]["historical"], device=rt.device)
    b = torch.as_tensor(traced[0]["physical"], device=rt.device)
    with_one = Capture(rt.model, parity_cfg(cfg), a, b)
    rt.infer(ds, sample, sample["slots"][:1], hooks=(with_one,), candidate_trace=False)
    view = with_one.scenes[0]
    if len(view["source"]) != 1 or not torch.equal(view["out"], view["source"][0]):
        raise ValueError("Real ego isolated from the paired frame unexpectedly received writeback")
    return True


def trace_audit(traced, cap):
    out = {}
    for i, r in enumerate(traced):
        counts = {k: int(r[k].sum()) for k in ("retained", "added", "unknown", "background", "count", "mixed")}
        counts["ambiguous_grid"] = int((r["owner"] == -2).sum())
        if cap is not None:
            cells = cap.counts[i] > 0
            counts["valid_grids"] = int(cells.sum())
            counts["mean_masses_sum"] = cap.diagnostic[i, cells].sum(0).tolist()
            counts["mass_sha"] = array_sha(cap.diagnostic[i].cpu().numpy(), cap.counts[i].cpu().numpy())
        out[r["cav"]] = counts
    return out


@torch.inference_mode()
def frame_weather(rt, ds, sample, clean, traced_clean, boxes, excluded, frame, hist, task, cfg, exp, smoke):
    verify_pair(clean, sample)
    roster = [str(s.cav) for s in sample["scans"]]
    ids = [str(o["object_id"]) for o in sample["fixed"]]
    for record in hist.values():
        assert_historic(sample, roster, ids, record)
    start = perf_counter()
    traced = maps(sample, boxes, excluded, cfg) if sample is not clean else traced_clean
    baseline, cap = captured_infer(rt, ds, sample, traced, cfg)
    variant = "R4" if task == "H3" else "M1"
    parity = baseline_diff(baseline, hist[variant]["arms"]["base"]["prediction"], parity_cfg(cfg))
    past = {k: hist[k]["arms"]["base"]["prediction"] for k in ("M0", "M1")}
    target, query, qcounts = queries(boxes, ids, traced_clean, traced, past["M0"], past["M1"])
    output = dict(
        prediction=baseline,
        fixed_ids=ids,
        roster=roster,
        slot_sha=sample["slot_input_sha256"],
        targets=target,
        query_counts=qcounts,
        parity=parity,
        physical=trace_audit(traced, cap),
        native_prefix_seconds=baseline["forward_seconds"],
        empty=cap is None,
    )
    if smoke:
        output["isolated_real_ego_passed"] = smoke_single(rt, ds, sample, traced, cfg)
    if task == "H1":
        quality = (
            cap.grid[1:, 1].flatten(1).cpu().numpy()
            if cap
            else np.zeros((len(roster) - 1, cfg["width"] * cfg["height"]))
        )
        evidence = cap.diagnostic[1:].cpu().numpy() if cap else np.zeros((*quality.shape, 3))
        output["queries"] = inspect_h1(target, query, traced[1:], quality, evidence, cfg)
    elif task == "H3":
        if cap:
            geo = sources_from(rt.model, cap.scenes[0], traced, cfg)
            if smoke:
                checked, heads = downstream(rt.model, cap, ds, sample, cap.scenes[0]["source"][0], verify=True)
                baseline_diff(checked, baseline, parity_cfg(cfg))
                output["geometry_only_suffix"] = heads
        else:
            empty_i = np.empty(0, int)
            empty_f = np.empty(0)
            empty_xy = np.empty((0, 2))
            geo = [
                Source(x["cav"], empty_i, empty_f, empty_f, empty_i, empty_xy, x["cloud"], x["sensor_xy"])
                for x in traced
            ]
        output["center"] = inspect_h3(geo, traced, boxes, ids, baseline, sample["corners"], frame, cfg, exp)
    else:
        output["oracle_queries"] = [
            dict(cell=x["cell"], object_id=ids[x["target"]], category=x["category"], usable=x["usable"])
            for x in query
        ]
        if cap is None:
            output["arms"] = {
                k: dict(
                    prediction=baseline,
                    audit=dict(empty_physical_frame=True, applied_queries=0),
                    changed=0,
                    head={},
                    seconds=0.0,
                )
                for k in ARMS
            }
        else:
            row = cap.scenes[0]
            first_ptr = cap.first.data_ptr()
            variants, audits = conduct(rt.model.og_feedback, row, traced, query, cfg, exp, smoke)
            if smoke:
                native, change = downstream(rt.model, cap, ds, sample, row["out"], verify=True)
                baseline_diff(native, baseline, parity_cfg(cfg))
                neutral = NativeCapture(rt.model, cfg, cap.physical, switches=("no_feedback",))
                native_off, _ = rt.infer(ds, sample, sample["slots"], hooks=(neutral,), candidate_trace=False)
                output["suffix_parity"] = dict(native_heads=change, branch_identity=True)
            arms = {}
            for name, ego in variants.items():
                begin = perf_counter()
                if name == "H2-1":
                    prediction, head = baseline, {}
                else:
                    prediction, head = downstream(rt.model, cap, ds, sample, ego)
                if smoke and name == "H2-0":
                    baseline_diff(prediction, native_off, parity_cfg(cfg))
                if cap.first.data_ptr() != first_ptr:
                    raise ValueError("An H2 condition replaced the original first-scale bypass")
                difference = (ego - row["out"]).norm(dim=0)
                arms[name] = dict(
                    prediction=prediction,
                    audit=audits[name],
                    head=head,
                    changed=int(difference.count_nonzero()),
                    norm=float(difference.sum()),
                    seconds=perf_counter() - begin,
                )
                if (
                    name.startswith(("A", "B", "match"))
                    and not audits[name]["applied_queries"]
                    and arms[name]["changed"]
                ):
                    raise ValueError("H2 changed an input despite having no eligible donors")
            output["arms"] = arms
    output.update(total_seconds=perf_counter() - start, peak_bytes=torch.cuda.max_memory_allocated(rt.device))
    output["statistics_seconds"] = max(
        0.0,
        output["total_seconds"]
        - output["native_prefix_seconds"]
        - sum(x["seconds"] for x in output.get("arms", {}).values()),
    )
    return output


def run(root, task, resume, smoke):
    setup = setup_at(root)
    variant = "R4" if task == "H3" else "M1"
    cfg = setup["r4_config"] if variant == "R4" else setup["config"]
    exp = setup["experiment"]
    history = setup["history"]
    rt, native = runtime(history)
    if rt.env != setup["runtime"]:
        raise ValueError("ROCm/Python runtime differs from the matched archives")
    (register_r4 if task == "H3" else register_m1)(rt.model, variant, cfg)
    rt.model.to(rt.device).requires_grad_(False).eval()
    ref = setup["refs"][variant]
    ck = Path(ref["path"])
    set_weights(rt, ck, ref["weight"])
    ds = Dataset(rt.paths, native, rt.hypes)
    pilot = cohort(ds, history, cfg | dict(validation_frames=829, validation_targets=6224, pilot_targets=1200))
    if [list(k) for k in ds.keys] != setup["frames"]:
        raise ValueError("Live validation order differs from the fixed archive")
    plan = setup["shards"].get(task, list(range(829)))
    chosen = sample_smoke(ds, pilot, plan, exp) if smoke else plan
    if not smoke:
        prior = root / "smoke" / task
        checked_complete(prior)
        smoke_request = read(prior / "CONTRACT.json")["request"]
        if (
            smoke_request["setup"] != identity(setup)
            or smoke_request["variant"] != task
            or smoke_request["weight"] != ref["weight"]
        ):
            raise ValueError("Smoke test used different source, task or weights")
    audit = ds.audit_source(chosen, ("fog", "snow"))
    if not all(s["verified"] for s in audit.values()):
        raise ValueError("Actual weather provenance was not verified")
    scope = "smoke" if smoke else "full"
    folder = root / scope / task
    keys = [ds.keys[i] for i in chosen]
    positions = dict(zip(keys, chosen, strict=True))
    req = dict(
        scope=scope,
        setup=identity(setup),
        variant=task,
        weight=ref["weight"],
        code=setup["source"],
        frames=[list(k) for k in keys],
        fixed=ds.pins,
        shard=identity(plan),
        shard_positions=chosen,
        protocol="historical_F",
        arms=list(ARMS) if task.startswith("H2") else [variant],
        source_labels=audit,
    )
    archives = {
        v: historical_frames(re["scopes"]["full6"])
        for v, re in setup["refs"].items()
        if v in ("M0", "M1", variant)
    }

    def compute(key, assets):
        i = positions[key]
        clean, excluded = clean_with_exclusions(ds, i)
        boxes = np.asarray([o["box"] for o in clean["fixed"]], dtype=float).reshape(-1, 7)
        c = maps(clean, boxes, excluded, cfg)
        archived = {v: reader(i, key, assets) for v, reader in archives.items()}
        weather = {}
        for w in WEATHER:
            torch.cuda.reset_peak_memory_stats(rt.device)
            current = clean if w == "clean" else ds.read_labelled(i, w, True)
            weather[w] = frame_weather(
                rt,
                ds,
                current,
                clean,
                c,
                boxes,
                excluded,
                key,
                {v: value[w] for v, value in archived.items()},
                task,
                cfg,
                exp,
                smoke,
            )
        return dict(frame=list(key), weather=weather)

    def publish(rows):
        diagnostics = {w: Counter() for w in WEATHER}
        maxima = {w: dict(scores=0.0, boxes=0.0) for w in WEATHER}
        for item in rows:
            for w, row in item["payload"]["weather"].items():
                c = diagnostics[w]
                c.update(
                    frames=1,
                    target_count=len(row["fixed_ids"]),
                    single_source=int(len(row["roster"]) == 1),
                    multiple_sources=int(len(row["roster"]) > 1),
                    empty=int(row["empty"]),
                    sparse_targets=sum(0 < t["points"] <= 5 for t in row["targets"]),
                    isolated_real_ego=int(row.get("isolated_real_ego_passed", False)),
                    nonzero_weather_observations=sum(r["retained"] for r in row["physical"].values()),
                    prefix_seconds=row["native_prefix_seconds"],
                    total_seconds=row["total_seconds"],
                    statistics_seconds=row["statistics_seconds"],
                )
                c["peak_bytes"] = max(c["peak_bytes"], row["peak_bytes"])
                for k, x in row["parity"].items():
                    maxima[w][k] = max(maxima[w][k], x)
                if task == "H1":
                    for q in row["queries"]:
                        if q["usable"]:
                            c["has_correct"] += int(
                                any(t["physical_same"] and t["r"] <= 1 for t in q["candidates"])
                            )
                            c["has_wrong"] += int(
                                any(
                                    t["class_name"] in ("other", "background", "noise") and t["r"] <= 1
                                    for t in q["candidates"]
                                )
                            )
                            c["no_donor"] += int(not any(t["r"] <= 1 for t in q["candidates"]))
                if task.startswith("H2") and not row["empty"]:
                    b = row["arms"]["B-4"]["audit"]
                    a = row["arms"]["B-2b"]["audit"]
                    c.update(
                        has_correct=b["queries_with_donors"],
                        has_wrong=a["other"] + a["background"] + a["noise"],
                        no_donor=b["queries"] - b["queries_with_donors"],
                        pair_wrong=row["arms"]["match-wrong-left"]["audit"]["matched"],
                        actual_changes=row["arms"]["B-4"]["changed"],
                    )
        if len({x["target_count"] for x in diagnostics.values()}) != 1 or any(
            not x["frames"] for x in diagnostics.values()
        ):
            raise ValueError("Fixed truth differs across weather or phase is empty")
        if not smoke and task in ("H1", "H3") and any(r["target_count"] != 6224 for r in diagnostics.values()):
            raise ValueError("Full fixed GT other than 6224")
        if smoke:
            combined = sum(diagnostics.values(), Counter())
            required = ("sparse_targets", "multiple_sources", "isolated_real_ego")
            if task in ("H1", "H2-A", "H2-B"):
                required += ("has_correct", "has_wrong", "no_donor")
            if any(not combined[k] for k in required):
                raise ValueError(f"Smoke missed required real-trace evidence: {dict(combined)}")
        write(
            folder / "COHORT.json",
            dict(task=task, scope=scope, parity=maxima, weather=diagnostics, source_labels=audit),
        )
        return ["COHORT.json"]

    def verify():
        rt.check_state()
        require(ck, ref["weight"])

    frame_scope(folder, req, keys, lambda k: ds.frame_input(positions[k]), compute, publish, verify, resume)
