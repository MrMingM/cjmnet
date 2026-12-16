"""Twenty-epoch FP32 training with shared, atomic epoch authorization."""
from hashlib import sha256
import os
import time

import torch

from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_geometry_ambiguity_resolution.preflight import anchor_grid
from .contract import PROTOCOL, digest, identity, read, write
from .data import Dataset, loader
from .evaluation import restore_rng, rng, run_evaluation
from .models import build, forward, losses, stage, state_sha


def optimizer_pair(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=.002, eps=1e-10, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 15], gamma=.1)
    return optimizer, scheduler


def expected_lr(epoch):
    return .002 if epoch <= 10 else .0002 if epoch <= 15 else .00002


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint(model, criterion, optimizer, scheduler, epoch, contract):
    return dict(model=model.state_dict(), criterion=criterion.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), rng=rng(), epoch=epoch, contract=contract)


def restore(path, model, criterion, optimizer, scheduler, contract, epoch):
    value = torch.load(path, map_location="cpu", weights_only=False)
    if value["contract"] != contract or value["epoch"] != epoch:
        raise ValueError(f"Checkpoint has an unexpected contract/epoch: {path}")
    model.load_state_dict(value["model"], strict=True)
    criterion.load_state_dict(value["criterion"], strict=True)
    optimizer.load_state_dict(value["optimizer"])
    scheduler.load_state_dict(value["scheduler"])
    restore_rng(value["rng"])


def prepare(info, job, seed):
    h = official_hypes(info)
    model, criterion = build(h, info, job, seed)
    device = torch.device("cuda:0")
    model.to(device)
    criterion.to(device)
    optimizer, scheduler = optimizer_pair(model)
    return h, model, criterion, optimizer, scheduler


def dataset(h, info, job, seed, epoch):
    ds = Dataset(h, info, "train", seed=seed, epoch=epoch, geometry=job in ("H0", "G3", "D5"))
    if [list(key) for key in ds.keys] != info["train_keys"]:
        raise ValueError("Training frame keys differ from the accepted roster")
    return ds


def step(model, criterion, optimizer, sample, anchor, info, epoch, *, official_only=False, probe=None):
    from opencood.tools import train_utils

    batch, point, audit, xyz, _, targets, _ = sample
    ego = train_utils.to_device(batch["ego"], torch.device("cuda:0"))
    optimizer.zero_grad(set_to_none=True)
    out = forward(model, ego, xyz.to("cuda:0"), anchor, epoch)
    if official_only:
        loss = criterion(out["prediction"], ego["label_dict"])
        terms = {"official": loss, "total": loss}
    else:
        terms = losses(model, criterion, out, ego, point.to("cuda:0"), targets, info, epoch)
    terms["total"].backward()
    if probe is not None:
        probe("backward", model, optimizer, out, terms)
    finite = [parameter.grad.detach().isfinite().all() for parameter in model.parameters() if parameter.grad is not None]
    if not finite or not torch.stack(finite).all():
        raise ValueError(f"Nonfinite or absent gradients in epoch {epoch} request {audit['samples'][0]['requested']}")
    optimizer.step()
    if probe is not None:
        probe("updated", model, optimizer, out, terms)
    return {k: float(value.detach()) for k, value in terms.items()}


def start_epoch(model, optimizer, epoch):
    model.train()
    stage(model, epoch)
    lr = optimizer.param_groups[0]["lr"]
    if len(optimizer.param_groups) != 1 or abs(lr - expected_lr(epoch)) > 1e-17:
        raise ValueError(f"Epoch {epoch} learning rate {lr}, expected {expected_lr(epoch)}")
    return lr


def train_epoch(info, h, model, criterion, optimizer, scheduler, job, seed, epoch):
    lr = start_epoch(model, optimizer, epoch)
    ds = dataset(h, info, job, seed, epoch)
    anchor = torch.as_tensor(anchor_grid(ds.native.post_processor), device="cuda:0", dtype=torch.float32)
    data = loader(ds)
    if len(data) != PROTOCOL["updates"]:
        raise ValueError(f"Expected 1010 steps, yielded {len(data)}")
    streams = {name: sha256() for name in ("common_input_sha", "sensor_sha", "geometry_sha")}
    totals = {}
    frozen = {}
    if epoch == 1 and job == "G3":
        frozen = {n: v.detach().clone() for n, v in model.named_parameters()
                  if n == "scales" or n.startswith("embed.")}
    for n, sample in enumerate(data, 1):
        for name, stream in streams.items():
            stream.update(bytes.fromhex(sample[2][name]))
        terms = step(model, criterion, optimizer, sample, anchor, info, epoch)
        for name, value in terms.items():
            totals[name] = totals.get(name, 0.) + value
        if n == 1 or n % 50 == 0 or n == len(data):
            print(f"EPOCH {epoch}/20 {n}/{len(data)} lr={lr:g} loss={terms['total']:.6f}", flush=True)
    for name, before in frozen.items():
        current = model.get_parameter(name)
        if current.requires_grad or current.grad is not None or current in optimizer.state or not current.equal(before):
            raise ValueError(f"Epoch 1 G3 frozen parameter changed: {name}")
    scheduler.step()
    return dict(epoch=epoch, lr=lr, updates=len(data), **{k: v.hexdigest() for k, v in streams.items()},
                model_sha=state_sha(model), loss={k: v / len(data) for k, v in totals.items()})


def wait_commit(batch, epoch):
    marker = batch / "epochs" / f"{epoch:02d}.json"
    stop = batch / "STOP.json"
    while not marker.is_file():
        if stop.is_file():
            raise RuntimeError(f"Batch stopped before the common epoch {epoch}: {read(stop)}")
        time.sleep(2)
    return read(marker)


def promote(folder, pending, receipt, expected):
    latest = folder / "latest_state.pth"
    if pending.is_file() and digest(pending) == expected:
        os.replace(pending, latest)
        sync_directory(folder)
    if not latest.is_file() or digest(latest) != expected:
        raise ValueError(f"Authorized state is unavailable: {latest}")
    write(folder / "latest_epoch.json", receipt)


def run(root, batch, task, info, contract, resume, attempt):
    job, label = task.split("_")
    seed = PROTOCOL["seeds"][label]
    folder = batch / task
    key = identity([contract, task])
    h, model, criterion, optimizer, scheduler = prepare(info, job, seed)
    commits = [read(batch / "epochs" / f"{e:02d}.json") for e in range(1, 21)
               if (batch / "epochs" / f"{e:02d}.json").is_file()]
    if [m["epoch"] for m in commits] != list(range(1, len(commits) + 1)):
        raise ValueError("Common epoch markers are not contiguous")
    if commits and not resume:
        raise ValueError("This batch already has completed epochs. Use RESUME=1")
    pending = folder / "pending_state.pth"
    completed = len(commits)
    if commits:
        row = commits[-1]["tasks"][task]
        if row["contract"] != key:
            raise ValueError("Committed task source identity changed")
        promote(folder, pending, row, row["state_file_sha"])
        restore(folder / "latest_state.pth", model, criterion, optimizer, scheduler, key, completed)
        for epoch in PROTOCOL["health"]:
            if epoch <= completed:
                finish_checkpoint_eval(folder, model, h, info, seed, epoch, key)
    for epoch in range(completed + 1, 21):
        row = train_epoch(info, h, model, criterion, optimizer, scheduler, job, seed, epoch)
        row["contract"] = key
        row["attempt"] = attempt
        save(pending, checkpoint(model, criterion, optimizer, scheduler, epoch, key))
        row["state_file_sha"] = digest(pending)
        if epoch in PROTOCOL["keep"]:
            save(folder / f"weights_{epoch:02d}.pth", model.state_dict())
            row["weight_file_sha"] = digest(folder / f"weights_{epoch:02d}.pth")
        proposal = folder / "proposals" / f"{epoch:02d}.json"
        write(proposal, row)
        agreed = wait_commit(batch, epoch)["tasks"][task]
        if agreed != row:
            raise ValueError(f"Common epoch {epoch} did not authorize this worker's proposal")
        promote(folder, pending, row, row["state_file_sha"])
        if epoch in PROTOCOL["health"]:
            finish_checkpoint_eval(folder, model, h, info, seed, epoch, key)
    finish_checkpoint_eval(folder, model, h, info, seed, 20, key)
    write(folder / "COMPLETE.json", dict(task=task, epoch=20, updates=20200, contract=key))


def finish_checkpoint_eval(folder, model, h, info, seed, epoch, key):
    evaluation = folder / "evaluation" / f"{epoch:02d}"
    weights = folder / f"weights_{epoch:02d}.pth"
    row = read(folder / "proposals" / f"{epoch:02d}.json")
    if row["contract"] != key or digest(weights) != row["weight_file_sha"]:
        raise ValueError(f"Evaluation checkpoint changed: {weights}")
    active = state_sha(model)
    if active == row["model_sha"]:
        eval_model = model
    else:
        # Replaying a health check must preserve the ongoing training RNG.
        previous = rng()
        try:
            job = getattr(model, "job", "D0")
            eval_model, _ = build(h, info, job, seed)
            eval_model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            eval_model.to("cuda:0")
        finally:
            restore_rng(previous)
    if state_sha(eval_model) != row["model_sha"]:
        raise ValueError(f"Evaluation state differs from epoch {epoch}")
    complete = evaluation / "METRICS.json"
    if complete.is_file():
        result = read(complete)
        if result["model_sha"] != row["model_sha"] or result["contract"] != key:
            raise ValueError(f"Evaluation summary changed: {complete}")
        for weather, receipt in result["weather"].items():
            for i, expected in receipt["frames"].items():
                if digest(evaluation / weather / "frames" / f"{int(i):04d}.json") != expected:
                    raise ValueError(f"Evaluation frame changed: {weather}/{i}")
        return
    run_evaluation(evaluation, eval_model, h, info, seed, epoch, key)
