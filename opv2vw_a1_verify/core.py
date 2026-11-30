"""OPV2V data/model adaptation using the reviewed project front end."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from opv2vw_a1_verify.kit import CFG, WEATHERS, atomic, checkpoint_rows, fingerprint, hash_file, save


def seed_all(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def gpu(value):
    if isinstance(value, torch.Tensor):
        return value.to("cuda:0", non_blocking=True)
    if isinstance(value, dict):
        return {key: gpu(item) for key, item in value.items()}
    return value


def inputs(ego, use_a1):
    names = ("processed_lidar", "record_len", "a1_origins") if use_a1 else ("processed_lidar", "record_len")
    return gpu({key: ego[key] for key in names})


def make_model(hypes, state, use_a1):
    from attfuse_gspr.point_pillar_gspr_attfuse import PointPillarGsprAttfuse
    from gspr_ggca.modules import GGCA
    from opv2v_adapter import Model
    from opv2vw_a1_verify.kit import ROOT, read

    class LevelOne(GGCA):
        def forward(self, features, base, xyz, valid, r, u, ranges):
            return super().forward(features, base, xyz, valid, r, u, ranges, level=1)

    seed_all(CFG["seed"])
    args = hypes["model"]["args"]
    if use_a1:
        model = Model(args)
        with torch.random.fork_rng(devices=[]):
            model.a1 = LevelOne(read(ROOT / "gspr_ggca/settings.json"))
    else:
        model = PointPillarGsprAttfuse(args)
    expected = {k: v for k, v in model.state_dict().items() if not k.startswith("a1.")}
    if state.keys() != expected.keys() or any(v.shape != expected[k].shape or v.dtype != expected[k].dtype
                                               for k, v in state.items()):
        raise ValueError("Weight tensors do not match the OPV2V GSPR-AttFuse front end")
    result = model.load_state_dict(state, strict=not use_a1)
    if result.unexpected_keys or set(result.missing_keys) != model.state_dict().keys() - expected.keys():
        raise ValueError("Unexpected checkpoint keys")
    if any(not torch.equal(model.state_dict()[k], v) for k, v in state.items()):
        raise ValueError("Shared initialization differs")
    return model.cuda()


def base_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not state or not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError("Expected a complete OPV2V GSPR model state_dict")
    return state


def dataset(hypes, root, train):
    from opv2v_adapter import Dataset

    current = deepcopy(hypes)
    current["root_dir" if train else "validate_dir"] = str(root)
    data = Dataset(current, visualize=False, train=train)
    if data.max_cav != 5 or not data.proj_first or data.loc_err_flag or data.async_flag or data.weather_augmentor:
        raise ValueError("Expected OPV2V projected LiDAR, five vehicles, and no online weather/pose perturbation")
    return data


def inventory(data, root, permitted_roots):
    """Audit exactly the vehicle/time entries the original loader can read."""
    rows, keys, identity, metadata = [], [], hashlib.sha256(), hashlib.sha256()
    for records in data.scenario_database.values():
        agents = []
        reference = None
        for vehicle, frames in records.items():
            sequence = tuple(t for t in frames if t != "ego")
            if not sequence or (reference is not None and sequence != reference):
                raise ValueError(f"Vehicle frame alignment differs in {root}")
            reference = sequence
            agents.append((str(vehicle), bool(frames["ego"]), sequence))
            for t in sequence:
                entries = []
                for name in ("lidar", "yaml"):
                    path = Path(frames[t][name])
                    resolved = path.resolve(strict=True)
                    allowed = (root,) if name == "lidar" else permitted_roots
                    if not any(resolved.is_relative_to(p) for p in allowed) or not path.is_file():
                        raise ValueError(f"Unexpected source link: {path}")
                    info = path.stat()
                    if info.st_size == 0:
                        raise ValueError(f"Empty loader input: {path}")
                    name_relative = path.relative_to(root).as_posix()
                    entries.append([name_relative, info.st_size, info.st_mtime_ns, str(resolved)])
                    if name == "yaml":
                        metadata.update(json.dumps([name_relative, hash_file(path)]).encode())
                identity.update(json.dumps(entries, separators=(",", ":")).encode())
        first = next(iter(records.values()))
        scene = Path(first[reference[0]]["lidar"]).relative_to(root).parts[0]
        rows.append((scene, agents))
        keys.extend((scene, t) for t in reference)
    if len(keys) != len(data) or len(keys) != len(set(keys)):
        raise ValueError(f"Invalid cooperative frame inventory: {root}")
    return rows, keys, identity.hexdigest(), metadata.hexdigest()


def aligned(hypes, roots, extra_roots, split, count, scenes):
    data, signatures = {}, {}
    reference = metadata_ref = None
    for weather, root in roots.items():
        ds = dataset(hypes, root, split == "train")
        rows, keys, digest, metadata = inventory(ds, root, (root, *extra_roots))
        if len(ds) != count or len(rows) != scenes or (reference is not None and rows != reference):
            raise ValueError(f"Wrong paired data or scale: {split}/{weather} {len(ds)} frames, {len(rows)} scenes")
        reference = rows
        if split != "test" and metadata_ref is not None and metadata != metadata_ref:
            raise ValueError(f"Development weather metadata differs from Clean: {weather}/{split}")
        metadata_ref = metadata
        signatures[weather] = dict(root=str(root), frames=len(ds), scenes=len(rows), inventory_sha256=digest,
                                   yaml_sha256=metadata)
        data[weather] = ds
        print(f"DATA {split}/{weather}: {len(ds)} frames / {len(rows)} scenes", flush=True)
    return data, keys, signatures


def data_loader(ds, collate, size, seed, workers=None):
    return torch.utils.data.DataLoader(ds, batch_size=size, shuffle=False, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
        num_workers=CFG["workers"] if workers is None else workers)


def check_origins(ego):
    poses = ego["a1_origins"]
    lengths = ego["record_len"].tolist()
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    if (poses.shape != (sum(lengths), 3) or not torch.isfinite(poses).all()
            or not torch.allclose(poses[starts], torch.zeros_like(poses[starts]), rtol=0, atol=1e-4)):
        raise ValueError("A1 origins must follow the loader's collated CAV order in ego coordinates")


def loss_fn(hypes):
    from attfuse_gspr.loss import GsprPointPillarLoss
    return GsprPointPillarLoss(hypes["loss"]["args"]).cuda()


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])


def step(model, opt, criterion, batch, use_a1):
    ego = batch["ego"]
    check_origins(ego)
    opt.zero_grad(set_to_none=True)
    out = model(inputs(ego, use_a1))
    loss = criterion(out, gpu(ego["label_dict"]))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    groups = dict(gspr=model.gspr, backbone=model.backbone)
    if use_a1:
        groups["a1"] = model.a1
    observed = {}
    for name, module in groups.items():
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        if not gradients:
            raise ValueError(f"Missing gradient in {name}")
        norm = torch.stack([g.detach().float().square().sum() for g in gradients]).sum().sqrt()
        if not torch.isfinite(norm):
            raise FloatingPointError(f"Nonfinite gradient in {name}")
        observed[name] = float(norm)
    if not torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all():
        raise FloatingPointError("Nonfinite model gradients")
    opt.step()
    return float(loss.detach()), observed


@torch.no_grad()
def parity(a0, a1, ego, data):
    a0.eval()
    a1.eval()
    check_origins(ego)
    left, right = a0(inputs(ego, False)), a1(inputs(ego, True))
    deltas = {}
    for key in ("psm", "rm"):
        torch.testing.assert_close(left[key], right[key], atol=5e-5, rtol=1e-5)
        deltas[key] = float((left[key] - right[key]).abs().max())
    post = gpu({"ego": {k: ego[k] for k in ("anchor_box", "transformation_matrix", "object_bbx_center",
                                           "object_bbx_mask", "object_ids")}})
    left_boxes, left_scores, gt = data.post_process(post, {"ego": left})
    right_boxes, right_scores = data.post_processor.post_process(post, {"ego": right})
    for name, x, y in (("boxes", left_boxes, right_boxes), ("scores", left_scores, right_scores)):
        if (x is None) != (y is None):
            raise ValueError(f"Zero A1 changed native {name} availability")
        if x is not None:
            torch.testing.assert_close(x, y, atol=1e-4 if name == "boxes" else 1e-5, rtol=1e-5)
    if not torch.isfinite(gt).all():
        raise FloatingPointError("Invalid development ground truth")
    from opv2vw_a1_verify.results import gt_key
    return dict(heads=deltas, ground_truth=gt_key(gt, ego), predictions=0 if left_boxes is None else len(left_boxes))


def smoke(hypes, state, training, validation):
    first = {}
    for weather in WEATHERS:
        data = validation[weather]
        seed_all(CFG["seed"])
        first[weather] = data.collate_batch_test([data[0]])
    a0, a1 = [make_model(hypes, state, use_a1) for use_a1 in (False, True)]
    parity_rows = {w: parity(a0, a1, row["ego"], validation[w]) for w, row in first.items()}
    if len({r["ground_truth"] for r in parity_rows.values()}) != 1:
        raise ValueError("Paired development samples changed native ground truth")
    training_updates = {}
    for arm, model in (("A0", a0), ("A1", a1)):
        model.train()
        opt, criterion = optimizer(model), loss_fn(hypes)
        ds = training["clean"]
        seed_all(CFG["seed"])
        changes = []
        a1_initial = model.a1.project.weight.detach().clone() if arm == "A1" else None
        for i in range(2):
            n = CFG["batch_size"]
            batch = ds.collate_batch_train([ds[j] for j in range(i*n, (i+1)*n)])
            changes.append(step(model, opt, criterion, batch, arm == "A1")[1])
        if any(not any(row[name] > 0 for row in changes) for name in changes[0]):
            raise ValueError(f"Smoke training did not exercise the needed gradients in {arm}")
        if arm == "A1" and torch.equal(model.a1.project.weight, a1_initial):
            raise ValueError("Zero A1 projection failed to receive an update")
        training_updates[arm] = changes
    return dict(zero_head_difference=parity_rows, training_gradients=training_updates)


def fit(root, arm, hypes, state, training, contract):
    from opv2v_a1_mixed.data import Mixed, plan

    folder = root / arm
    folder.mkdir(exist_ok=True)
    rows = checkpoint_rows(folder, contract, arm)
    use = arm == "A1"
    model = make_model(hypes, state, use)
    opt, criterion = optimizer(model), loss_fn(hypes)
    if rows:
        previous = torch.load(folder / f"epoch-{len(rows):02d}.pt", map_location="cpu", weights_only=True)
        if previous["epoch"] != len(rows) or previous["contract"] != contract or previous["arm"] != arm:
            raise ValueError("Checkpoint metadata changed")
        model.load_state_dict(previous["model"], strict=True)
        opt.load_state_dict(previous["optimizer"])
    for epoch in range(len(rows) + 1, CFG["epochs"] + 1):
        seed = CFG["seed"] + epoch
        seed_all(seed)
        order, counts = plan(len(training["clean"]), CFG["seed"], epoch)
        mixed = Mixed(training, order, CFG["seed"] + epoch*100003)
        batches = data_loader(mixed, mixed.collate, CFG["batch_size"], seed)
        active, total, grads = Counter(), 0., Counter()
        model.train()
        print(f"TRAIN_BEGIN {arm} {epoch} {len(batches)} updates", flush=True)
        for index, (batch, observed) in enumerate(batches, 1):
            active.update(observed)
            value, probes = step(model, opt, criterion, batch, use)
            total += value
            grads.update(probes)
            if index % 100 == 0 or index == len(batches):
                print(f"TRAIN {arm} epoch {epoch}/{CFG['epochs']} step {index}/{len(batches)} loss={value:.5f}", flush=True)
        if dict(active) != counts:
            raise ValueError("Actual mixed-weather training coverage differs from the plan")
        path = folder / f"epoch-{epoch:02d}.pt"
        payload = dict(epoch=epoch, contract=contract, arm=arm, model=model.state_dict(), optimizer=opt.state_dict())
        atomic(path, lambda out: torch.save(payload, out))
        row = dict(epoch=epoch, contract=contract, arm=arm, sha256=hash_file(path), counts=counts, updates=len(batches),
                   schedule=fingerprint(order), loss=total/len(batches),
                   mean_gradient_norm={k: v/len(batches) for k, v in grads.items()})
        save(folder / f"epoch-{epoch:02d}.json", row)
        rows.append(row)
    return model.eval(), rows
