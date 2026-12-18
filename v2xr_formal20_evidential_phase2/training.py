"""Common sampler and full-state training for newly authorized domains."""
from hashlib import sha256
import time

import torch
from torch.utils.data import DataLoader

from v2xr_formal20_geometry_cooperation.contract import derive_seed
from v2xr_formal20_geometry_cooperation.data import Dataset, loader
from v2xr_formal20_geometry_cooperation.evaluation import restore_rng, rng
from v2xr_formal20_geometry_cooperation.training import (
    checkpoint, optimizer_pair, promote, restore, save, start_epoch, wait_commit,
)

from .contract import FIELDS, JOBS, PROTOCOL, digest, identity, read, require, safe, write
from .evaluation import run_evaluation
from .models import build, config, forward, loss_terms, roles, state_sha


def placed(info, task):
    hypes, resolved = config(info, JOBS[task]["scope"])
    model, criterion = build(hypes, info, task)
    return hypes, model.to("cuda:0"), criterion.to("cuda:0"), resolved


def batches(hypes, info, seed, epoch):
    ds = Dataset(hypes, info, "train", seed=seed, epoch=epoch, geometry=False)
    require([list(k) for k in ds.keys] == info["train_keys"], "Training roster differs")
    data = loader(ds)
    require(len(data) == PROTOCOL["updates"], "Training batch count differs")
    return ds, data


def add_plan(stream, requested):
    stream.update(bytes.fromhex(identity(list(requested))))


def plans():
    answer = {}
    for label, seed in PROTOCOL["seeds"].items():
        rows = {}
        for epoch in range(1, PROTOCOL["epochs"] + 1):
            data = DataLoader(range(PROTOCOL["train_frames"]), batch_size=PROTOCOL["batch_size"],
                              shuffle=True, drop_last=True, num_workers=0,
                              generator=torch.Generator().manual_seed(derive_seed("perm", seed, epoch)))
            stream, indices = sha256(), set()
            for batch in data:
                indices.update(batch.tolist())
                add_plan(stream, batch.tolist())
            require(len(data) == 1010 and PROTOCOL["train_frames"] - len(indices) == 3,
                    "Sampler did not drop exactly the final three sampled requests")
            rows[str(epoch)] = stream.hexdigest()
        answer[label] = rows
    return answer


def step(model, criterion, optimizer, sample, anchor, info, epoch, force_zero=False, observe=None):
    from opencood.tools import train_utils

    batch, points, audit, xyz, _, _, _ = sample
    ego = train_utils.to_device(batch["ego"], torch.device("cuda:0"))
    optimizer.zero_grad(set_to_none=True)
    prediction = forward(model, ego, xyz.to("cuda:0"), anchor, epoch, force_zero=force_zero)
    terms = loss_terms(model, criterion, prediction, ego, points.to("cuda:0"), info, epoch, force_zero)
    terms["total"].backward()
    finite = [p.grad.isfinite().all() for p in model.parameters() if p.grad is not None]
    require(finite and torch.stack(finite).all(), f"Nonfinite or absent gradients at {audit['samples'][0]['requested']}")
    if observe:
        observe(prediction, terms)
    optimizer.step()
    return {k: float(v.detach()) for k, v in terms.items()}


def train_epoch(hypes, info, model, criterion, optimizer, scheduler, seed, epoch):
    lr = start_epoch(model, optimizer, epoch)
    ds, data = batches(hypes, info, seed, epoch)
    anchor = torch.as_tensor(ds.native.post_processor.generate_anchor_box(), device="cuda:0", dtype=torch.float32)
    streams = {key: sha256() for key in FIELDS}
    plan, weather, totals = sha256(), sha256(), {}
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    available = []
    for index, sample in enumerate(data, 1):
        audit = sample[2]
        for name, stream in streams.items():
            stream.update(bytes.fromhex(audit[name]))
        add_plan(plan, [row["requested"] for row in audit["samples"]])
        weather.update(bytes.fromhex(identity(audit["samples"])))
        terms = step(model, criterion, optimizer, sample, anchor, info, epoch)
        for key, value in terms.items():
            totals[key] = totals.get(key, 0.) + value
        if index == 1 or index % 50 == 0 or index == len(data):
            free, total = torch.cuda.mem_get_info()
            available.append((free + torch.cuda.memory_reserved(), total))
            print(f"EPOCH {epoch}/20 {index}/{len(data)} lr={lr:g} loss={terms['total']:.6f}", flush=True)
    require(index == PROTOCOL["updates"], "Actual training step count differs")
    scheduler.step()
    torch.cuda.synchronize()
    reserved = torch.cuda.max_memory_reserved()
    return dict(epoch=epoch, updates=index, lr=lr, model_sha=state_sha(model),
                **{name: stream.hexdigest() for name, stream in streams.items()},
                request_plan_sha=plan.hexdigest(), request_weather_sha=weather.hexdigest(),
                elapsed_seconds=time.monotonic()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=reserved, remaining_fraction=min((free-reserved)/total for free,total in available),
                loss={key: value/index for key, value in totals.items()})


def evaluate(folder, task, model, hypes, info, seed, epoch, key):
    output = safe(folder, "evaluation", f"{epoch:02d}")
    proposal = read(safe(folder, "proposals", f"{epoch:02d}.json"))
    weights = safe(folder, f"weights_{epoch:02d}.pth")
    require(proposal["contract"] == key and digest(weights) == proposal["weight_file_sha"],
            f"Invalid evaluation weights: {weights}")
    metrics = safe(output, "METRICS.json")
    if metrics.is_file():
        from v2xr_formal20_evidential_pipeline.report import verify_metrics
        verify_metrics(output, key, epoch, proposal["model_sha"])
        return
    evaluation = model
    if state_sha(model) != proposal["model_sha"]:
        previous = rng()
        try:
            evaluation, _ = build(hypes, info, task)
            evaluation.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
            evaluation.to("cuda:0")
        finally:
            restore_rng(previous)
    require(state_sha(evaluation) == proposal["model_sha"], "Evaluation weight tensor identity differs")
    run_evaluation(output, evaluation, hypes, info, seed, epoch, key)


def run_task(domain, task, info, contract, attempt, device, evidence):
    folder = safe(domain, task)
    pending = safe(folder, "pending_state.pth")
    key = identity([contract, task])
    seed = PROTOCOL["seeds"][JOBS[task]["seed"]]
    hypes, model, criterion, resolved = placed(info, task)
    require(roles(model) == evidence["initial"][task] and identity(resolved) == evidence["yaml_sha"][task],
            f"Formal initialization or official configuration differs: {task}")
    optimizer, scheduler = optimizer_pair(model)
    paths = [safe(domain, "epochs", f"{i:02d}.json") for i in range(1, 21)]
    rows = [read(p) for p in paths if p.is_file()]
    require([r["epoch"] for r in rows] == list(range(1, len(rows)+1))
            and all(r["contract"] == contract for r in rows), "Epoch ledger is not contiguous or changed")
    completed = len(rows)
    if rows:
        last = rows[-1]["tasks"][task]
        require(last["contract"] == key, "Checkpoint task identity differs")
        promote(folder, pending, last, last["state_file_sha"])
        restore(safe(folder, "latest_state.pth"), model, criterion, optimizer, scheduler, key, completed)
        for epoch in PROTOCOL["health"]:
            if epoch <= completed:
                evaluate(folder, task, model, hypes, info, seed, epoch, key)
    for epoch in range(completed + 1, 21):
        row = train_epoch(hypes, info, model, criterion, optimizer, scheduler, seed, epoch)
        row.update(contract=key, attempt=attempt, device=device)
        started = time.monotonic()
        save(pending, checkpoint(model, criterion, optimizer, scheduler, epoch, key))
        row["state_file_sha"] = digest(pending)
        if epoch in PROTOCOL["keep"]:
            weights = safe(folder, f"weights_{epoch:02d}.pth")
            save(weights, model.state_dict())
            row["weight_file_sha"] = digest(weights)
        row["checkpoint_seconds"] = time.monotonic() - started
        write(safe(folder, "proposals", f"{epoch:02d}.json"), row)
        require(wait_commit(domain, epoch)["tasks"][task] == row, "Commit did not authorize this worker proposal")
        promote(folder, pending, row, row["state_file_sha"])
        if epoch in PROTOCOL["health"]:
            evaluate(folder, task, model, hypes, info, seed, epoch, key)
    evaluate(folder, task, model, hypes, info, seed, 20, key)
    complete = dict(task=task, epoch=20, updates=20200, contract=key,
                    metrics_sha=digest(safe(folder, "evaluation", "20", "METRICS.json")))
    if JOBS[task]["scope"] != "a1":
        write(safe(folder, "COMPLETE.json"), complete)
    return complete
