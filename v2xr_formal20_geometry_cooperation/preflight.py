"""The six blocking real checks. A failed assertion never yields READY."""
import ast
from itertools import islice
import math
from pathlib import Path
import random
import traceback

import numpy as np
import torch

from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_geometry_ambiguity_resolution.geometry_attention import bias, fuse
from v2xr_geometry_ambiguity_resolution.geometry_embedding import inject
from v2xr_geometry_ambiguity_resolution.geometry_encoder import body
from v2xr_geometry_ambiguity_resolution.preflight import anchor_grid
from v2xr_geometry_ambiguity_resolution.training import empty_cases
from .contract import BATCH1, PROTOCOL, REPO, digest, identity, load_data, source_id, write
from .data import Dataset, loader, seed_request
from .evaluation import match_frame, run_evaluation
from .metrics import LEVELS, summary
from .models import build, forward, shared_state, state_sha, tensors_sha
from .training import checkpoint, dataset, expected_lr, optimizer_pair, prepare, restore, save, start_epoch, step


def compare_tensors(label, left, right):
    if set(left) != set(right):
        raise ValueError(f"{label}: tensor keys differ: {sorted(set(left) ^ set(right))[:10]}")
    for name, value in left.items():
        other = right[name]
        if isinstance(value, torch.Tensor):
            if not isinstance(other, torch.Tensor) or not value.equal(other):
                delta = None
                if isinstance(other, torch.Tensor) and value.shape == other.shape and value.numel():
                    delta = (value.to(torch.float64) - other.to(torch.float64)).abs().max().item()
                raise ValueError(f"{label}: first differing tensor {name}; max_abs={delta}")
        elif value != other:
            raise ValueError(f"{label}: first difference {name} {value!r} versus {other!r}")


def actual_samples(h, info, job, seed, epoch, count):
    ds = dataset(h, info, job, seed, epoch)
    anchor = torch.as_tensor(anchor_grid(ds.native.post_processor), device="cuda:0", dtype=torch.float32)
    return anchor, islice(loader(ds), count)


def parity_initial(root, info):
    seed = PROTOCOL["seeds"]["a"]
    h = official_hypes(info)
    hashes = {}
    for task in BATCH1:
        job = task.split("_")[0]
        model, _ = build(h, info, job, seed)
        hashes[job] = {name: state_sha(module) for name, module in shared_state(model).items()}
        if job in ("H0", "G3"):
            hashes[job]["geometry_shared"] = tensors_sha({key: val for key, val in model.state_dict().items()
                 if key.startswith(("encoder.", "foreground.", "attributes."))})
    for job, roles in hashes.items():
        if roles["native"] != hashes["D0"]["native"]:
            raise ValueError(f"{job} native parameters/buffers differ at initialization")
        if "gspr" in roles and roles["gspr"] != hashes["G0"]["gspr"]:
            raise ValueError(f"{job} reliability parameter/buffer initialization differs")
    if hashes["H0"]["geometry_shared"] != hashes["G3"]["geometry_shared"]:
        raise ValueError("Geometry encoder, foreground or heads differ at initialization")

    def run(job):
        h, model, criterion, opt, _ = prepare(info, job, seed)
        anchor, samples = actual_samples(h, info, job, seed, 1, 2)
        start_epoch(model, opt, 1)
        output = []
        frozen = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                  if n == "scales" or n.startswith("embed.")}
        count = 0
        for n, sample in enumerate(samples):
            row = {"input": sample[2]["common_input_sha"]}
            def capture(when, model, opt, out, terms):
                if when == "backward":
                    row["output"] = {k: v.detach().cpu() for k, v in out["prediction"].items() if k in ("psm", "rm")}
                    row["loss"] = {k: float(v.detach()) for k, v in terms.items()}
                    row["gradient"] = {k: p.grad.detach().cpu() for k, p in model.named_parameters()
                                       if p.grad is not None}
                else:
                    row["updated"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k not in frozen}
                for name, tensor in frozen.items():
                    p = model.get_parameter(name)
                    if p.requires_grad or p.grad is not None or p in opt.state or not p.detach().cpu().equal(tensor):
                        raise ValueError(f"Frozen G3 parameter/state changed at step {n + 1}: {name}")
            step(model, criterion, opt, sample, anchor, info, 1, probe=capture)
            output.append(row)
            count += 1
        if count != 2:
            raise ValueError("Expected two real epoch-one batches")
        return output
    def deviations(reference, candidate):
        rows = {}
        for n, (left, right) in enumerate(zip(reference, candidate, strict=True), 1):
            if left["input"] != right["input"]:
                raise ValueError(f"Initial parity step {n} input differs: {left['input']} versus {right['input']}")
            for key in ("output", "loss", "gradient", "updated"):
                a, b = left[key], right[key]
                if a.keys() != b.keys():
                    raise ValueError(f"Step {n}/{key} tensor names differ: {sorted(a.keys() ^ b.keys())}")
                for name, x in a.items():
                    y = b[name]
                    if isinstance(x, torch.Tensor):
                        if x.shape != y.shape or x.dtype != y.dtype:
                            raise ValueError(f"Step {n}/{key}/{name} shape or dtype differs")
                        if x.equal(y):
                            deviation = 0.
                        elif not x.is_floating_point():
                            raise ValueError(f"Step {n}/{key}/{name} nondifferentiable state differs")
                        else:
                            deviation = float((x - y).abs().max())
                    else:
                        deviation = abs(x - y)
                    if not math.isfinite(deviation):
                        raise ValueError(f"Nonfinite parity deviation at {n}/{key}/{name}")
                    rows[f"{n}/{key}/{name}"] = deviation
        return rows

    reference = run("H0")
    observed = deviations(reference, run("G3"))
    residuals = {k: v for k, v in observed.items() if v > 0}
    noise = {}
    if residuals:
        noise = {k: v for k, v in deviations(reference, run("H0")).items() if v > 0}
        for name, value in residuals.items():
            if value > noise.get(name, 0.):
                raise ValueError(f"First H0/G3 mismatch beyond same-card H0 repeat: {name} "
                                 f"cross_model={value} repeat_noise={noise.get(name, 0.)}")
    return dict(initial_hashes=hashes, steps=2, comparison="measured_repeat_noise" if residuals else "exact",
                max_abs=max(observed.values()), measured_repeat_noise=noise, cross_model_nonzero=residuals,
                frozen_optimizer_slots=0)


def fallback_probe(seed):
    source = (REPO / "v2xr_official_repro/upstream/opencood/data_utils/datasets/"
              "opv2v/intermediate_fusion_dataset.py").read_bytes()
    tree = ast.parse(source)
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "self.training and len(object_stack) == 0"]
    if len(branches) != 1:
        raise ValueError("Pinned native recursive fallback branch differs")
    namespace = {"np": np}
    fixture_tree = ast.parse("def fallback(self, object_stack):\n    pass\n")
    fixture_tree.body[0].body = branches[0].body
    exec(compile(ast.fix_missing_locations(fixture_tree), "<pinned native fallback>", "exec"), namespace)
    native_fallback = namespace["fallback"]

    class Fixture:
        training = True

        def __init__(self):
            self.attempts = []

        def __len__(self):
            return 2

        def __getitem__(self, index):
            self.attempts.append((index, random.randint(0, 6), np.random.permutation(7).tolist()))
            if index == 0:
                return native_fallback(self, [])
            return {}, [dict(cav="ego", weather="fog")], [dict(index=x[0]) for x in self.attempts]

        def read_item(self, index):
            return self[index]

    ledger = []
    for _ in BATCH1:
        ds = Dataset.__new__(Dataset)
        ds.tracer = Fixture()
        ds.keys, ds.indices, ds.training = [("scene", "empty"), ("scene", "nonempty")], None, True
        ds.seed, ds.epoch = seed, 1
        _, rows, audit = ds[0]
        ledger.append((ds.tracer.attempts, rows, audit))
    seed_request(seed, 1, 0)
    expected, index = [], 0
    while True:
        expected.append((index, random.randint(0, 6), np.random.permutation(7).tolist()))
        if index:
            break
        index = int(np.random.randint(2))
    if any(value != ledger[0] for value in ledger) or ledger[0][0] != expected:
        raise ValueError("Fallback fixture was reseeded or lost the outer request")
    return dict(attempts=ledger[0][0], requested=0, resolved=1, nonempty=True)


def parity_data(root, info):
    h = official_hypes(info)
    seed_a, seed_b = (PROTOCOL["seeds"][label] for label in ("a", "b"))
    reference = None
    native_fallback = []
    for task in BATCH1:
        job = task.split("_")[0]
        ds = dataset(h, info, job, seed_a, 1)
        current = [sample[2] for sample in islice(loader(ds), 3)]
        if len(current) != 3:
            raise ValueError("Data parity requires three actual multiworker batches")
        ds.parity(current[0]["samples"][0]["requested"])
        if reference is not None:
            for index, (a, b) in enumerate(zip(reference, current, strict=True)):
                compare_tensors(f"Data parity {task} batch {index+1}", a["fields"], b["fields"])
                if a["samples"] != b["samples"] or a["sensor_sha"] != b["sensor_sha"]:
                    raise ValueError(f"Fallback/roster/sensor ledger differs at {task}/{index+1}")
        else:
            reference = current
            native_fallback = [x for batch in current for x in batch["samples"] if len(x["attempts"]) > 1]
    b = [sample[2] for sample in islice(loader(dataset(h, info, "D0", seed_b, 1)), 3)]
    requested = lambda batches: [sample["requested"] for batch in batches for sample in batch["samples"]]
    weather = lambda batches: [sample["weather"] for batch in batches for sample in batch["samples"]]
    if requested(reference) == requested(b) or weather(reference) == weather(b):
        raise ValueError("Seed a and b did not differ in actual request/weather prefixes")
    real = [x for batch in reference for x in batch["samples"]]
    return dict(workers=PROTOCOL["workers"], reference=reference, seed_b=b, native_fallback=native_fallback,
                fixture=None if native_fallback else fallback_probe(seed_a),
                a_prefix=requested(reference), b_prefix=requested(b), real_rows=len(real))


@torch.inference_mode()
def parity_space(root, info):
    from opencood.tools import train_utils

    seed = PROTOCOL["seeds"]["a"]
    h, model, _, _, _ = prepare(info, "G3", seed)
    anchor, samples = actual_samples(h, info, "G3", seed, 1, 1)
    batch, point, _, xyz, audit, targets, _ = next(samples)
    moved = [car for scene in audit for car in scene if not np.allclose(car["matrix"], np.eye(4))]
    if not moved or not any(car["physical_slots"] for car in moved):
        raise ValueError("Spatial check did not cover an observed non-ego sensor pose")
    ego = train_utils.to_device(batch["ego"], torch.device("cuda:0"))
    model.eval()
    xyz = xyz.to("cuda:0")
    original = forward(model, ego, xyz, anchor, 2, geometry_targets=targets)["prediction"]
    modified = dict(ego, label_dict={k: torch.zeros_like(v) for k, v in ego["label_dict"].items()},
                    point_labels=torch.full_like(point, -1))
    shuffled = [dict(value, values=np.zeros_like(value["values"]), support=~value["support"]) for value in targets]
    changed = forward(model, modified, xyz, anchor, 2, geometry_targets=shuffled)["prediction"]
    compare_tensors("Training-only values reached validation", original, changed)
    empty = empty_cases(model, ego, xyz, anchor, 2)
    h0, _ = build(h, info, "H0", seed)
    h0.to("cuda:0").eval()
    def forbidden(*args):
        raise ValueError("Production H0 invoked the auxiliary encoder")
    handle = h0.encoder.register_forward_pre_hook(forbidden)
    try:
        forward(h0, ego, xyz, anchor, 20)
    finally:
        handle.remove()
    return dict(nonidentity_sensor_transforms=len(moved), max_inverse_error_m=max(r["raw_xyz_max_m"] for r in moved),
                native_anchors=list(anchor.shape), label_perturbation_bitwise=True, h0_geometry_calls=0, empty=empty)


def gradient_structure(device):
    scalars = torch.zeros(2, device=device, requires_grad=True)
    mask = torch.tensor([[[False, True, False]], [[False, True, True]]], device=device)
    fg = torch.ones_like(mask, dtype=torch.float32)
    p = torch.zeros((2, 1, 3, 17), device=device)
    p[..., 0] = 1.
    x = torch.tensor([0., 1.], device=device).reshape(2, 1, 1, 1).expand(2, 1, 1, 3)
    adjustment = bias((p,) * 5, mask, fg, scalars)
    features, _ = fuse(x, adjustment, 1.)
    both = torch.autograd.grad(features[..., 1].sum(), scalars, retain_graph=True)[0]
    peer = torch.autograd.grad(features[..., 2].sum(), scalars)[0]
    reported = dict(both=both.tolist(), peer_only=peer.tolist(), source_counts=mask.sum(0).tolist())
    if both[0] == 0 or both[1] != 0 or peer[1] == 0 or peer[0] != 0 or adjustment[:, :, 0].count_nonzero():
        raise ValueError(f"Attention structural gradient differs: {reported}")
    embed = body(16, 128, False).to(device)
    desc = torch.ones((1, 16, 3, 3), device=device)
    support = torch.ones((1, 3, 3), device=device)
    support[:, 0, 0] = 0.
    up = torch.zeros((1, 128, 3, 3), device=device)
    opt = torch.optim.Adam(embed.parameters(), lr=.002, eps=1e-10, weight_decay=1e-4)
    out, residual = inject(up, embed, desc, support, .5)
    out[..., 1:, 1:].sum().backward()
    end = float(embed[-1].weight.grad.norm())
    opt.step()
    opt.zero_grad(set_to_none=True)
    out, residual = inject(up, embed, desc, support, .5)
    out[..., 1:, 1:].sum().backward()
    upstream = float(embed[0].weight.grad.norm())
    if min(end, upstream) <= 0 or not math.isfinite(end + upstream) or residual[..., 0, 0].count_nonzero():
        raise ValueError(f"Embedding gradient/support invalid: {end}, {upstream}")
    return reported | dict(embed_final_grad=end, embed_upstream_grad=upstream,
                            embed_support_cells=int(support.count_nonzero()))


def parity_gradient(root, info):
    from v2xr_geometry_ambiguity_resolution.geometry_attention import bias as original_bias
    seed = PROTOCOL["seeds"]["a"]
    h, model, criterion, opt, _ = prepare(info, "G3", seed)
    proof = gradient_structure("cuda:0")
    anchor, samples = actual_samples(h, info, "G3", seed, 2, 2)
    start_epoch(model, opt, 2)
    actual = []
    def capture(when, model, opt, out, terms):
        if when == "backward":
            actual[-1]["grad_scales"] = model.scales.grad.tolist() if model.scales.grad is not None else None
            for attr in ("embed", "encoder"):
                actual[-1][attr + "_grad"] = float(sum(p.grad.square().sum() for p in getattr(model, attr).parameters()
                                                       if p.grad is not None) ** .5)
            actual[-1]["loss"] = float(terms["official"].detach())
        elif not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Real epoch 2 update produced a nonfinite parameter")
    from gspr_context_propagation_a7.common import patched
    from v2xr_geometry_ambiguity_resolution import model as upstream

    def witness(prob, mask, fg, scales):
        actual[-1]["both"] += int((mask[0:1] & mask[1:]).count_nonzero())
        actual[-1]["peer_only"] += int((~mask[0:1] & mask[1:]).count_nonzero())
        return original_bias(prob, mask, fg, scales)
    original_inject = upstream.inject
    def observe_embed(ups, embed, desc, support, scale):
        if scale != .5:
            raise ValueError("G3 epoch 2 injection coefficient changed")
        actual[-1]["embed_support"] += int(support.count_nonzero())
        return original_inject(ups, embed, desc, support, scale)
    for sample in samples:
        actual.append(dict(both=0, peer_only=0, embed_support=0))
        before = state_sha(model)
        with patched(upstream, "bias", witness), patched(upstream, "inject", observe_embed):
            step(model, criterion, opt, sample, anchor, info, 2, official_only=True, probe=capture)
        if state_sha(model) == before or not actual[-1]["embed_support"]:
            raise ValueError("Real epoch 2 probe lacked an update or embedding support")
    if len(actual) != 2:
        raise ValueError("Expected two real epoch 2 detection steps")
    return dict(structural=proof, official_detection_steps=actual)


def learning_rate_check():
    toy = torch.nn.Linear(1, 1)
    opt, schedule = optimizer_pair(toy)
    rates = []
    for epoch in range(1, 21):
        rate = opt.param_groups[0]["lr"]
        if abs(rate - expected_lr(epoch)) > 1e-17:
            raise ValueError(f"LR schedule diverged at {epoch}: {rate}")
        rates.append(rate)
        print(f"PRECHECK LR epoch={epoch} lr={rate:g}", flush=True)
        opt.step()
        schedule.step()
    return rates


def parity_resume(root, info):
    seed = PROTOCOL["seeds"]["a"]
    h, model, criterion, opt, schedule = prepare(info, "D0", seed)
    anchor, samples = actual_samples(h, info, "D0", seed, 1, 2)
    start_epoch(model, opt, 1)
    count = 0
    for sample in samples:
        step(model, criterion, opt, sample, anchor, info, 1)
        count += 1
    if count != 2:
        raise ValueError("Virtual first epoch requires two real batches")
    schedule.step()
    path = root / "preflight" / "virtual_epoch.pth"
    save(path, checkpoint(model, criterion, opt, schedule, 1, "virtual"))
    def next_step():
        lr = start_epoch(model, opt, 2)
        anchor, samples = actual_samples(h, info, "D0", seed, 2, 1)
        sample = next(samples)
        terms = step(model, criterion, opt, sample, anchor, info, 2)
        return dict(input=sample[2]["common_input_sha"], lr=lr, terms=terms, model=state_sha(model))
    uninterrupted = next_step()
    restore(path, model, criterion, opt, schedule, "virtual", 1)
    resumed = next_step()
    compare_tensors("Virtual full-epoch resume", uninterrupted, resumed)
    sha = digest(path)
    path.unlink()
    return dict(rates=learning_rate_check(), virtual_checkpoint_sha=sha, next_step=resumed)


def parity_evaluation(root, info):
    from opencood.utils.eval_utils_opv2v import calculate_ap
    from support import prediction_tensors
    from .contract import read
    # Same native frame matcher, including a consumed GT and a genuine empty prediction frame.
    xy = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
    corners = [[x, y, z] for z in (0., 1.) for x, y in xy]
    gt = [dict(object_id="same", corners=corners)]
    boxes = torch.tensor([corners, corners])
    scores = torch.tensor([.7, .7])
    conflict = match_frame(boxes, scores, [11, 12], gt, 0)
    empty = match_frame(None, None, [], gt, 1)
    if [r["tp"] for r in conflict["0.7"]["rows"]] != [1, 0]:
        raise ValueError("Native same-score two-box single-target greedy consumption changed")
    if summary([dict(none=False, fixed=conflict), dict(none=True, fixed=empty)],
               .7, "F", calculate_ap)["ap"] != .5:
        raise ValueError("Native fixed denominator on an empty prediction frame changed")

    seed = PROTOCOL["seeds"]["a"]
    h, model, _, _, _ = prepare(info, "D0", seed)
    key = identity([source_id(), "frozen_eval_fixture", info["payload"]])
    readouts = run_evaluation(root / "preflight" / "native_eval", model, h, info, seed, 0, key, limit=4)
    path = Path(info["paths"]["lr0_gt"]).parent / "predictions" / "clean"
    historical = []
    for i in info["pilot"][:4]:
        filename = path / f"{i:06d}.json"
        if filename.is_file():
            cache = read(filename)
            boxes, scores = prediction_tensors(cache)
            ids = [] if boxes is None else list(range(len(boxes)))
            historical.append(dict(none=boxes is None, fixed=match_frame(boxes, scores, ids, info["fixed_gt"][i], i)))
    checked = {str(level): summary(historical, level, "F", calculate_ap) for level in LEVELS} if historical else {}
    return dict(frozen_cache_weather_frames={k: len(v["frames"]) for k, v in readouts.items()},
                historical_prediction_checks=len(historical), historical_ap=checked,
                native_calculate_ap_false_parity=True, native_same_score_single_gt=True, native_empty_ap=.5)


CHECKS = (("a_shared_initialization", parity_initial), ("b_input_stream", parity_data),
          ("c_space_and_eval_isolation", parity_space), ("d_gradients", parity_gradient),
          ("e_lr_and_resume", parity_resume), ("f_native_evaluation", parity_evaluation))


def run(root, device):
    from .test_core import run_tests
    from v2xr_raygen_e0e3.stable_crop import configure

    folder = root / "preflight"
    proof = dict(status="NO-GO", source=source_id(), checks={}, device=device)
    write(folder / "READY.json", proof)
    current = "cpu_contract"
    try:
        if not run_tests():
            raise ValueError("CPU tests failed")
        rates = learning_rate_check()
        if rates[10] != expected_lr(11):
            raise ValueError("Unexpected CPU schedule")
        proof["checks"]["cpu_contract"] = {"status": "PASS"}
        current = "data_and_runtime"
        info, runtime = load_data(root, create=True)
        proof.update(data=info["payload"], runtime=runtime, torch=str(torch.__version__), hip=torch.version.hip)
        configure(torch)
        for current, check in CHECKS:
            print(f"START PRECHECK {current}", flush=True)
            result = check(root, info)
            path = folder / f"{current}.json"
            write(path, result)
            proof["checks"][current] = dict(status="PASS", sha256=digest(path))
            write(folder / "READY.json", proof)
            print(f"PASS PRECHECK {current}", flush=True)
        proof["status"] = "READY"
        write(folder / "READY.json", proof)
    except BaseException as exc:
        proof.update(status="NO-GO", failed=current, first_error=f"{type(exc).__name__}: {exc}",
                     traceback=traceback.format_exc())
        write(folder / "READY.json", proof)
        raise
