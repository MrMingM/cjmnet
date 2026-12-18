"""Real-data checks and isolated preflight receipts."""
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import torch

from v2xr_formal20_evidential_pipeline.preflight import live_data
from v2xr_formal20_evidential_pipeline.models import build as historical_build
from v2xr_formal20_geometry_cooperation.data import Dataset, loader, serialize
from v2xr_formal20_geometry_cooperation.evaluation import native_frame, rng, restore_rng
from v2xr_formal20_geometry_cooperation.training import checkpoint, optimizer_pair, restore, save

from .contract import A1_A, A1_B, FIELDS, JOBS, MAIN, PROTOCOL, WEATHER, digest, identity, require, safe, write
from .evaluation import deployment_inputs, prediction
from .models import L4DR, build, config, forward, roles, state_sha
from .training import add_plan, batches, plans, placed, step


def data_info(history):
    info = live_data(history | {"path": history["batch1"]})
    require(info["paths"] == history["paths"] and identity(info["train_keys"]) == history["train_roster_sha"],
            "Actual paths or eligible training list differ")
    return info


def replay_epoch_one(info, scopes, history, request_plans):
    results = {}
    hypes, _ = config(info, "attfuse")
    hosts = [("attfuse", seed, hypes) for seed in ("a", "b")]
    if scopes == "l4dr":
        variant, _ = config(info, "l4dr")
        hosts.append(("l4dr", "a", variant))
    for scope, label, cfg in hosts:
        _, data = batches(cfg, info, PROTOCOL["seeds"][label], 1)
        streams, request_plan = {k: sha256() for k in FIELDS}, sha256()
        first, seen = [], set()
        for n, sample in enumerate(data, 1):
            audit = sample[2]
            sequence = [row["requested"] for row in audit["samples"]]
            seen.update(sequence)
            add_plan(request_plan, sequence)
            for key in FIELDS:
                streams[key].update(bytes.fromhex(audit[key]))
            if n <= 2:
                first.append(dict(requests=sequence, hashes={k: audit[k] for k in FIELDS}))
            if n in (1, 1010) or n % 100 == 0:
                print(f"REPLAY host={scope} seed={label} epoch=1 {n}/1010", flush=True)
        final = {k: v.hexdigest() for k, v in streams.items()}
        require(n == 1010 and len(seen) == 8080 and request_plan.hexdigest() == request_plans[label]["1"],
                f"Outer request stream or last three dropped samples differ: {scope}/{label}")
        if scope == "attfuse":
            require(final == history["epochs"][label]["1"], f"Full historical replay differs: {label}")
        results[f"{scope}/{label}"] = dict(batches=n, dropped=sorted(set(range(8083)) - seen),
                                           final_hashes=final, prefixes=first, plan=request_plan.hexdigest())
    return results


def equal(x, y, label):
    require(identity(serialize(x)) == identity(serialize(y)), f"Exact comparison failed: {label}")


def boundary_empty(ego, modalities):
    return ego | {f"processed_{sensor}": {k: v[:0] for k, v in ego[f"processed_{sensor}"].items()}
                  for sensor in modalities}


def frames(hypes, info, count):
    for weather in WEATHER:
        indices = list(info["pilot"][:count])
        ds = Dataset(hypes, info, "validate", weather, indices, seed=PROTOCOL["seeds"]["a"], epoch=20)
        for index, sample in zip(indices, loader(ds, workers=4), strict=True):
            yield weather, index, sample, ds.native.post_processor


def cuda_frame(sample, processor):
    from opencood.tools import train_utils
    data, _, _, xyz, trace, _, _ = sample
    ego = train_utils.to_device(data["ego"], torch.device("cuda:0"))
    anchor = torch.as_tensor(processor.generate_anchor_box(), device="cuda:0", dtype=torch.float32)
    return ego, xyz.to("cuda:0"), anchor, trace


@torch.inference_mode()
def compare_deploy(model, ego, xyz, anchor, processor, tag):
    state = state_sha(model)
    before = rng()
    reference = forward(model, ego, xyz, anchor, 20)["prediction"]
    original = native_frame(processor, {"ego": ego}, reference)
    heads, decoded = prediction(model, ego, xyz, anchor, processor, 20)
    equal(heads, reference, f"{tag}/anchors")
    equal(decoded, original, f"{tag}/ordered decoding")
    equal(rng(), before, f"{tag}/RNG")
    require(state_sha(model) == state, f"{tag}/parameters or BN mutated")
    return not decoded[2]


def prove_pfn(model, ego, xyz, anchor, native):
    from contextlib import ExitStack
    lidar = native.lidar_pillar_vfe.pfn_layers[0]
    radar = native.radar_pillar_vfe.pfn_layers[0]
    raw, downstream = {}, {}
    with ExitStack() as stack:
        for name, pfn in (("lidar", lidar), ("radar", radar)):
            stack.callback(pfn.register_forward_pre_hook(
                lambda _, args, name=name: raw.update({name: args[0].detach()})).remove)
            stack.callback(pfn.linear.register_forward_pre_hook(
                lambda _, args, name=name: downstream.setdefault(name, []).append(args[0].detach())).remove)
        output = forward(model, ego, xyz, anchor, 20)
    counts = {}
    for name in raw:
        expected = raw[name]
        if name == "lidar" and output["point"] is not None:
            expected = expected * output["point"]["point_reliability"].unsqueeze(-1)
        require(expected.equal(torch.cat(downstream[name])), f"Unexpected {name} PFN weighting")
        counts[name] = len(expected)
    return counts


def geometry_witness(ego, sensor_xyz, trace, compare_lr1):
    vox = ego["processed_lidar"]
    counts, xyz = vox["voxel_num_points"], vox["voxel_features"][..., :3]
    valid = torch.arange(xyz.shape[1], device=xyz.device)[None] < counts[:, None]
    matrices = [row["matrix"] for scene in trace for row in scene]
    transform = torch.as_tensor(matrices, device=xyz.device, dtype=xyz.dtype)
    identity_pose = (transform - torch.eye(4, device=xyz.device)).abs().amax((1, 2)) <= 1e-6
    ids = vox["voxel_coords"][:, 0].long()
    def readings(points):
        return torch.stack((points.norm(dim=-1),
                            torch.atan2(points[..., 2], points[..., :2].norm(dim=-1).clamp_min(.001))), -1)
    shared, local = readings(xyz), readings(sensor_xyz)
    same = valid & identity_pose[ids, None]
    different = valid & ~identity_pose[ids, None]
    if same.any():
        torch.testing.assert_close(shared[same], local[same], atol=1e-5, rtol=1e-6)
    changed = ((shared-local).abs() > shared.new_tensor([1e-4, 1e-5])).any(-1) & different
    if compare_lr1:
        from .a1 import historical_origins
        sensor_distance = (sensor_xyz.square().sum(-1) + 1e-6).sqrt()
        origins = historical_origins()(ego, xyz.dtype, xyz.device)
        old_distance = ((xyz - origins[ids, None]).square().sum(-1) + 1e-6).sqrt()
        torch.testing.assert_close(sensor_distance[valid], old_distance[valid], atol=3e-4, rtol=2e-6)
    return dict(identity_points=int(same.sum()), changed_neighbor_points=int(changed.sum()))


@torch.inference_mode()
def deploy(info, history, task):
    hypes, model, _, _ = placed(info, task)
    model.eval()
    spec = JOBS[task]
    proof = Counter()
    cases = []
    historically_equal = False
    for weather, index, sample, processor in frames(hypes, info, 24):
        ego, xyz, anchor, trace = cuda_frame(sample, processor)
        n = int(ego["record_len"].sum())
        counts = ego["processed_lidar"]["voxel_num_points"]
        radar = ego["processed_radar"]["voxel_num_points"]
        missing = [key for key, condition in (
            ("single", n == 1), ("multi", n > 1), ("sparse", (counts <= 2).any()),
            ("dense", (counts >= 24).any())) if condition and not proof[key]]
        if not missing and len(cases) >= 3 and weather in {c["weather"] for c in cases}:
            continue
        proof.update(missing)
        empty = compare_deploy(model, ego, xyz, anchor, processor, f"{task}/{weather}/{index}")
        proof["real_no_prediction"] += int(empty)
        cases.append(dict(weather=weather, index=index, cars=n, lidar_pillars=len(counts), radar_pillars=len(radar)))
        if spec["scope"] != "l4dr" and len(counts):
            proof.update(geometry_witness(ego, xyz, trace, compare_lr1=spec["scope"] == "a1"))
        if len(counts) and len(radar) and not proof["weighted_hook"]:
            native = model.native if isinstance(model, L4DR) else model.shared.native
            require(set(prove_pfn(model, ego, xyz, anchor, native)) == {"lidar", "radar"},
                    "PFN trace did not exercise both sensors")
            proof["weighted_hook"] += 1
            boundary = boundary_empty(ego, ("lidar",))
            compare_deploy(model, boundary, xyz[:0], anchor, processor, f"{task}/real-radar-only")
            compare_deploy(model, boundary_empty(ego, ("lidar", "radar")), xyz[:0], anchor, processor,
                           f"{task}/empty-modalities")
            heads, _ = prediction(model, ego, xyz, anchor, processor, 20)
            forced = heads | {"psm": torch.full_like(heads["psm"], -100)}
            _, decoder = deployment_inputs(ego)
            stripped = native_frame(processor, decoder, forced)
            equal(stripped, native_frame(processor, {"ego": ego}, forced), f"{task}/no-prediction parity")
            require(stripped[0] is None and stripped[1] is None and not stripped[2], "No-prediction contract differs")
            proof.update(("radar_only", "empty_modalities", "no_prediction"))
        if task == "G0_norecenter_b" and not historically_equal and len(counts):
            # History is read only. The replay uses its e20 weights solely in disposable models.
            old = history["tasks"]["G0_norecenter_a"]
            weights = Path(old["weights"])
            require(digest(weights) == old["weight_sha"], "Historical no-recenter weights changed")
            reference, _ = historical_build(hypes, info, "G0_norecenter_a")
            candidate, _ = build(hypes, info, task)
            for module in (reference, candidate):
                module.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
                module.to("cuda:0").eval()
                require(state_sha(module) == old["model_sha"], "Historical no-recenter tensor identity differs")
            expected = reference(ego, xyz, anchor, 20)
            actual = forward(candidate, ego, xyz, anchor, 20)
            equal(actual["prediction"], expected["prediction"], "historical no-recenter forward replay")
            equal(actual["point"], expected["point"], "historical no-recenter GSPR replay")
            historically_equal = True
            del reference, candidate, expected, actual
        if all(proof[k] for k in ("single", "multi", "sparse", "dense", "weighted_hook")) and len(
                {c["weather"] for c in cases}) == 3 and (spec["scope"] == "l4dr" or
                proof["identity_points"] and proof["changed_neighbor_points"]):
            break
    if not proof["single"]:
        # Use a genuine one-vehicle frame if the fixed Pilot prefix contains none.
        indices = [i for i in range(829) if i not in set(info["pilot"][:24])]
        ds = Dataset(hypes, info, "validate", "clean", indices, seed=PROTOCOL["seeds"]["a"], epoch=20)
        processor = ds.native.post_processor
        for index, sample in zip(indices, loader(ds, workers=4), strict=True):
            if int(sample[0]["ego"]["record_len"].sum()) == 1:
                ego, xyz, anchor, _ = cuda_frame(sample, processor)
                compare_deploy(model, ego, xyz, anchor, processor, f"{task}/real-single/{index}")
                cases.append(dict(weather="clean", index=index, cars=1,
                                  lidar_pillars=len(ego["processed_lidar"]["voxel_num_points"]),
                                  radar_pillars=len(ego["processed_radar"]["voxel_num_points"])))
                proof["single"] += 1
                break
    keys = ("single", "multi", "sparse", "dense", "weighted_hook", "radar_only", "empty_modalities", "no_prediction")
    require(all(proof[k] for k in keys) and len({c["weather"] for c in cases}) == 3,
            f"Missing deployment coverage for {task}: {dict(proof)}")
    if spec["scope"] != "l4dr":
        require(proof["identity_points"] and proof["changed_neighbor_points"], f"Missing pose comparison: {task}")
    if task == "G0_norecenter_b":
        require(historically_equal, "Missing no-recenter historical replay")
    return dict(coverage=dict(proof), frames=cases, historical_same_model=historically_equal)


def two_updates(root, info, task, prefix, paired=False):
    hypes, model, criterion, _ = placed(info, task)
    spec = JOBS[task]
    seed = PROTOCOL["seeds"][spec["seed"]]
    ds, data = batches(hypes, info, seed, 1)
    anchor = torch.as_tensor(ds.native.post_processor.generate_anchor_box(), device="cuda:0", dtype=torch.float32)
    optimizer, scheduler = optimizer_pair(model)
    reference = other_criterion = other_opt = None
    if paired:
        if spec["scope"] == "l4dr":
            reference, other_criterion = build(hypes, info, "L4DR_a")
        else:
            reference, other_criterion = historical_build(hypes, info, "G0_norecenter_a")
            if spec["seed"] == "b":
                torch.manual_seed(seed)
                from .models import attfuse_build, bypass_recenter, transformed_method
                from functools import partial
                reference, other_criterion = attfuse_build(hypes, info, "G0", seed)
                reference.forward = partial(transformed_method(reference.forward, bypass_recenter), sensor_corrected=True)
        reference.to("cuda:0")
        other_criterion.to("cuda:0")
        other_opt, _ = optimizer_pair(reference)
    rows = []
    common = set(dict(reference.named_parameters())) if reference is not None else set()
    for n, sample in enumerate(islice(data, 2)):
        equal({k: sample[2][k] for k in FIELDS}, prefix[n]["hashes"], f"{task}/training input {n+1}")
        comparison = {}

        def watch(module, output, terms, key):
            comparison[key] = dict(output=identity(serialize(output["prediction"])), loss=identity(serialize(terms)),
                                   grads={name: identity(serialize(p.grad)) for name, p in module.named_parameters()
                                          if name in common})

        before = rng()
        if paired:
            step(reference, other_criterion, other_opt, sample, anchor, info, 1,
                 observe=lambda out, terms: watch(reference, out, terms, "old"))
            reference_rng = rng()
            restore_rng(before)
        terms = step(model, criterion, optimizer, sample, anchor, info, 1, force_zero=paired,
                     observe=lambda out, terms: watch(model, out, terms, "new"))
        if paired:
            equal(comparison["old"], comparison["new"], f"{task}/two-step heads, loss, gradients")
            equal(reference.state_dict(), {k: model.state_dict()[k] for k in reference.state_dict()},
                  f"{task}/updated common tensors and BN")
            def optimizer_state(net, optim):
                return {k: optim.state.get(p, {}) for k, p in net.named_parameters() if k in common}
            equal(optimizer_state(reference, other_opt), optimizer_state(model, optimizer), f"{task}/optimizer")
            equal([{k: v for k, v in p.items() if k != "params"} for p in other_opt.param_groups],
                  [{k: v for k, v in p.items() if k != "params"} for p in optimizer.param_groups],
                  f"{task}/optimizer settings")
            equal(reference_rng, rng(), f"{task}/updates RNG")
            require(all(p.grad is None and p not in optimizer.state for name, p in model.named_parameters()
                        if name not in common), f"{task}: bypass created a gradient or optimizer state")
        rows.append(terms)
    require(len(rows) == 2, "Two real smoke batches are required")
    if paired:
        del reference, other_criterion, other_opt
    if spec["gspr"]:
        _, data = batches(hypes, info, seed, 1)
        observed, first_projection, initial_update = {}, None, True
        for sample in islice(data, 4 if spec["scope"] == "a1" else 2):
            supported = bool(sample[0]["ego"]["processed_lidar"]["voxel_num_points"].sum())
            terms = step(model, criterion, optimizer, sample, anchor, info, 1)
            for name, parameter in model.named_parameters():
                if ("gspr." in name or "phase2_a1." in name) and parameter.grad is not None:
                    observed[name] = max(observed.get(name, 0.), float(parameter.grad.abs().amax()))
            if spec["scope"] == "a1" and supported and initial_update:
                value = model.phase2_a1.project.weight.grad
                first_projection = float(value.abs().amax()) if value is not None else 0.
                initial_update = False
            require("point_supervision" in terms, "GSPR supervision disconnected")
        require(any(v > 0 for k, v in observed.items() if "gspr." in k), "No supported GSPR gradients")
        if spec["scope"] == "a1":
            require(first_projection is not None and first_projection > 0 and any(v > 0 for k, v in observed.items()
                     if k.startswith(("phase2_a1.query.", "phase2_a1.key.", "phase2_a1.geometry."))),
                    "Missing A1 projection or non-degenerate relation gradient")
    else:
        observed, first_projection = {}, None
    checkpoint_dir = safe(root, "preflight", "temporary")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint_dir, prefix="resume-") as temp:
        file = Path(temp) / "virtual.pth"
        scheduler.step()
        before = dict(model=state_sha(model), optimizer=identity(serialize(optimizer.state_dict())),
                      scheduler=scheduler.state_dict(), rng=identity(serialize(rng())))
        save(file, checkpoint(model, criterion, optimizer, scheduler, 1, "preflight"))
        replacement, replacement_lr = optimizer_pair(model)
        with torch.no_grad():
            next(model.parameters()).add_(1.)
        torch.manual_seed(321)
        restore(file, model, criterion, replacement, replacement_lr, "preflight", 1)
        after = dict(model=state_sha(model), optimizer=identity(serialize(replacement.state_dict())),
                     scheduler=replacement_lr.state_dict(), rng=identity(serialize(rng())))
        require(before == after, f"Virtual completed-epoch restore differs: {task}")
    return dict(two_updates=rows, true_bypass=paired, maximum_gradients=observed,
                first_supported_projection_gradient=first_projection, checkpoint_roundtrip=True)


def run(root, history, source, scope, device, a1_seed="a"):
    from .launcher import preflight_path
    tasks = ((A1_A if a1_seed == "a" else A1_B),) if scope == "a1" else tuple(
        t for t in MAIN if JOBS[t]["scope"] == scope)
    path = preflight_path(root, scope, tasks)
    proof = dict(status="BLOCKED", source=source, history=identity(history), scope=scope, device=device,
                 checks={}, initial={}, yaml_sha={}, task_states={})

    def start(stage):
        proof["stage"] = stage
        write(path, proof)
        print(f"START PRECHECK {scope}/{stage}", flush=True)

    try:
        start("data_and_request_plans")
        info = data_info(history)
        proof["request_plans"] = plans()
        start("full_epoch_one_replay")
        replays = replay_epoch_one(info, scope, history, proof["request_plans"])
        proof["checks"]["replays"] = replays
        for task in tasks:
            try:
                spec = JOBS[task]
                start(f"initial/{task}")
                hypes, resolved = config(info, spec["scope"])
                model, _ = build(hypes, info, task)
                initial = roles(model)
                del model
                if scope != "l4dr":
                    expected = history["initial"][f"G0_{spec['seed']}"]
                    require(all(initial.get(k) == v for k, v in expected.items()),
                            f"Historical initialization differs: {task}")
                elif proof["initial"]:
                    require(initial["native"] == proof["initial"]["L4DR_a"]["native"], "L4DR native initials differ")
                proof["initial"][task] = initial
                proof["yaml_sha"][task] = identity(resolved)
                write(safe(root, "preflight", "yaml", f"{task}.json"), resolved)
                start(f"deploy_no_gt/{task}")
                proof["checks"][f"deploy_no_gt/{task}"] = deploy(info, history, task)
                torch.cuda.empty_cache()
                start(f"two_updates/{task}")
                key = f"{scope if scope == 'l4dr' else 'attfuse'}/{spec['seed']}"
                proof["checks"][f"two_updates/{task}"] = two_updates(root, info, task, replays[key]["prefixes"],
                                                                  paired=scope == "a1" or task.startswith("L4DR+"))
                proof["task_states"][task] = "READY"
            except Exception as error:
                proof["task_states"][task] = {"status": "BLOCKED", "stage": proof["stage"],
                                            "error": f"{type(error).__name__}: {error}"}
                if scope != "attfuse":
                    raise
                print(f"BLOCKED preflight task={task}\n{traceback.format_exc()}", flush=True)
            finally:
                torch.cuda.empty_cache()
        if scope == "a1":
            from .a1 import compare_implementation
            from .profile_a1 import profile
            start("a1_diagnostic_parity")
            proof["checks"]["diagnostics"] = compare_implementation("cuda:0")
            start("a1_engineering")
            proof["checks"]["engineering"] = {task: profile(root, info, history, task) for task in tasks}
            require(all(value["passed"] for value in proof["checks"]["engineering"].values()), "A1 engineering gate failed")
        passed = sum(v == "READY" for v in proof["task_states"].values())
        status = "READY" if passed == len(tasks) else "PARTIAL" if passed else "BLOCKED"
        write(path, proof | dict(status=status, stage="complete"))
        return status
    except BaseException as error:
        write(path, proof | dict(error=f"{type(error).__name__}: {error}"))
        raise
