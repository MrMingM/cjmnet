"""Real frozen parity before starting training on each card."""
from pathlib import Path

import numpy as np
import torch

from gspr_center_reconstruction_mechanism_c.evaluate import baseline_diff
from gspr_center_reconstruction_mechanism_c.frozen_adapter import Capture
from gspr_center_reconstruction_mechanism_c.frozen_operators import anchor_cache, aggregate, reconstruct
from gspr_context_propagation_a7.common import select_even
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_observation_guided_center_reconstruction.evaluate import target_data
from gspr_observation_guided_center_reconstruction.preflight import voting_test
from gspr_stage2_supervision_validation.checkpoint_audit import check_config, set_weights

from .adapter import register
from .common import WEATHER, bound, checked, cohort, identity, read, require, seal, setup_at, write
from .operators import accumulate, confidence


def compare(a, b, cfg):
    torch.testing.assert_close(a, b, atol=cfg["equivalence_atol"], rtol=cfg["equivalence_rtol"])
    return float((a - b).abs().max()) if a.numel() else 0.0


def confidence_probe(device, method):
    def probe():
        z = torch.tensor([[2.0, 3.0], [5.0, 1.0], [1.0, 5.0]], device=device, requires_grad=True)
        xy = torch.tensor([[1.2, 1.5], [1.2, 1.5], [0.6, 2.2]], device=device, requires_grad=True)
        weight = torch.tensor([0.02, 0.72, 0.31], device=device, requires_grad=True)
        n, a, c = accumulate(z, xy, weight, (4, 4), method)
        v, h = confidence(n, a, c, 1e-4)
        gradients = torch.autograd.grad((v.square() * h).sum(), (z, xy, weight))
        return tuple(t.detach().cpu() for t in (n, a, c, v, h, *gradients))

    result = probe()
    for got, again in zip(result, probe(), strict=True):
        torch.testing.assert_close(got, again, atol=0, rtol=0)
        if not got.isfinite().all():
            raise ValueError("Nonfinite confidence-aware scatter")
    if not all(x.abs().any() for x in result[-3:]) or not ((result[4] >= 0) & (result[4] <= 1)).all():
        raise ValueError("Invalid source confidence or scatter gradient")
    return result


def historical_frames(path):
    folder = Path(path["path"])
    require(folder / "RESULT_INDEX.json", path["index"])
    index = read(folder / "RESULT_INDEX.json")

    def read_frame(position, key, assets):
        name = f"{position+1:04}.json"
        file = folder / "frames" / name
        require(file, index[name])
        row = read(file)
        if (
            row["key"] != dict(contract=path["contract"], frame=list(key), assets=assets)
            or identity(row["payload"]) != row["sha"]
        ):
            raise ValueError(f"Historical frozen receipt differs: {file}")
        return row["payload"]["weather"]

    return read_frame


def run(root, variant, resume):
    setup = setup_at(root)
    cfg, history = setup["config"], setup["history"]
    folder = root / "accept" / variant
    seal_id = bound(
        folder, dict(setup=identity(setup), variant=variant, device_class=setup["runtime"]["gpu"]), resume
    )
    if checked(folder):
        return
    rt, native = runtime(history)
    if rt.env != setup["runtime"]:
        raise ValueError("ROCm/Python environment differs from historical calibration")
    check_config(rt, history["m1"])
    m2 = setup["parents"]["M2"]
    register(rt.model, "R0", cfg)
    rt.model.to(rt.device).eval().requires_grad_(False)
    set_weights(rt, m2["path"], m2["sha"])
    registered = {"R0": rt.model.og_vote}
    for group in ("R1", "R2", "R3"):
        register(rt.model, group, cfg)
        current = rt.model.og_vote
        result = current.load_state_dict(registered["R0"].state_dict(), strict=False)
        expected = {k for k in current.state_dict() if k.startswith("offset_mlp.")}
        if result.unexpected_keys or set(result.missing_keys) != expected:
            raise ValueError("Frozen original checkpoint can only leave R3 geometry weights unset")
        registered[group] = current.to(rt.device).eval().requires_grad_(False)
    rt.model.og_vote = registered["R0"]
    ds = Dataset(rt.paths, native, rt.hypes)
    subset = cohort(ds, history, cfg)
    fixed = {
        s: [i for i, k in enumerate(history["frames"]) if k[0] == s]
        for s in dict.fromkeys(k[0] for k in history["frames"])
    }
    probes = sorted(i for group in fixed.values() for i in select_even(group, cfg["parity_frames_per_scene"]))
    old = historical_frames(setup["historic"]["M2"]["scopes"]["pilot6"])
    c2 = historical_frames(setup["c2"])
    results = []
    with torch.inference_mode():
        for pos in probes:
            index = subset[pos]
            key = ds.keys[index]
            assets = ds.frame_input(index)
            historic, c2ref = old(pos, key, assets), c2(pos, key, assets)
            for weather in WEATHER:
                sample = ds.read_labelled(index, weather, True)
                _, labels = target_data(sample, cfg)
                if (
                    sample["slot_input_sha256"] != historic[weather]["slot_sha"]
                    or sample["slot_input_sha256"] != c2ref[weather]["slot_sha"]
                ):
                    raise ValueError("Smoke input changed from the original and C2 frozen receipts")
                if not any(len(s.ids) for s in sample["slots"]):
                    continue
                physical = torch.as_tensor(np.concatenate([d["physical"] for d in labels]), device=rt.device)
                heads, first, off, model_reports = {}, {}, {}, {}
                for name, module in registered.items():
                    rt.model.og_vote = module
                    cap = Capture(rt.model, cfg, physical)
                    pred, _ = rt.infer(ds, sample, sample["slots"], hooks=(cap,), candidate_trace=False)
                    heads[name], first[name] = cap.heads, cap.first
                    state = cap.scenes[0]
                    if name == "R0":
                        model_reports["historical_m2"] = baseline_diff(
                            pred,
                            historic[weather]["arms"]["base"]["prediction"],
                            dict(
                                baseline_atol=cfg["equivalence_atol"], baseline_rtol=cfg["equivalence_rtol"]
                            ),
                        )
                        src, grid = state["source"][:1], state["grid"][:1]
                        ac = anchor_cache(module, src, grid, cfg)
                        binary = reconstruct(
                            module, ac, grid, cfg, aggregate(ac, grid, cfg), {"spatial": True}
                        )
                        c2_delta = binary["delta"]
                    elif name == "R1":
                        model_reports["c2_2"] = baseline_diff(
                            pred,
                            c2ref[weather]["arms"]["C2-2"]["prediction"],
                            dict(
                                baseline_atol=cfg["equivalence_atol"], baseline_rtol=cfg["equivalence_rtol"]
                            ),
                        )
                        model_reports["c2_delta_error"] = compare(state["vote"]["delta"], c2_delta, cfg)
                    support = state["vote"]["support"]
                    delta = state["vote"]["delta"]
                    if delta[
                        :, (support[0] == 0) | (state["vote"]["quality"][0] >= cfg["strong_quality"])
                    ].any():
                        raise ValueError("Unsupported or strong observation bins changed")
                    disabled = Capture(rt.model, cfg, physical, switches=("no_reconstruction",))
                    rt.infer(ds, sample, sample["slots"], hooks=(disabled,), candidate_trace=False)
                    off[name] = disabled.heads
                    # Capture the tensor received by the first deep block: other vehicle rows must be unchanged.
                    expected_src = state["source"].index_copy(0, cap.starts, state["out"][None])
                    actual_src = cap.inject(None, (state["source"],))[0]
                    torch.testing.assert_close(actual_src, expected_src, atol=0, rtol=0)
                    del cap, disabled, state
                model_reports["r2_r3_init"] = {
                    k: compare(heads["R2"][k], heads["R3"][k], cfg) for k in heads["R2"]
                }
                model_reports["first_fusion"] = {n: compare(first["R0"], x, cfg) for n, x in first.items()}
                model_reports["disabled"] = {
                    n: {k: compare(off["R0"][k], x[k], cfg) for k in x} for n, x in off.items()
                }
                results.append(
                    dict(frame=key, weather=weather, inputs=sample["slot_input_sha256"], **model_reports)
                )
        rt.model.og_vote = registered["R0"]
        rt.check_state()
    if {r["weather"] for r in results} != set(WEATHER):
        raise ValueError("Real frozen parity had insufficient weather coverage")
    history_op = voting_test(rt.device, cfg["voting"])
    op = confidence_probe(rt.device, cfg["voting"])
    for actual, cpu in zip(op, confidence_probe("cpu", "sorted"), strict=True):
        torch.testing.assert_close(actual, cpu, atol=5e-5, rtol=5e-5)
    outputs = {
        "BASELINE_EQUIVALENCE_REPORT.json": results,
        "C2_OPERATOR_PARITY_REPORT.json": [
            {k: r[k] for k in ("frame", "weather", "inputs", "c2_2", "c2_delta_error")} for r in results
        ],
        "R3_INITIAL_EQUIVALENCE_REPORT.json": [
            {k: r[k] for k in ("frame", "weather", "r2_r3_init")} for r in results
        ],
        "VOTING_OPERATOR_TEST.json": dict(
            method=cfg["voting"],
            history_gradient_norms=[float(v.norm()) for v in history_op[2:]],
            confidence_gradient_norms=[float(v.norm()) for v in op[-3:]],
        ),
    }
    for name, value in outputs.items():
        write(folder / name, dict(setup=identity(setup), weight=m2["sha"], results=value))
    seal(folder, seal_id, outputs)
    print("PASS real R0/M2, R1/C2-2, R2/R3 initial equivalence and operator gradients", flush=True)
