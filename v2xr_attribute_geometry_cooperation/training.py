"""Matched epoch-level training receipts with a reproducible per-epoch data stream."""
from collections import Counter
from hashlib import sha256
import gzip
import json
import os
from time import monotonic
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from gspr_context_propagation_a7.common import array_sha
from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_conditional_task_utility.training import hashes
from v2xr_lidar_radar_baseline.empty_input import empty_slots
from v2xr_raygen_e0e3.stable_crop import configure

from .common import bound, checked, digest, identity, read, require, restore_common, seal, write
from v2xr_geometry_ambiguity_resolution.data import Dataset
from v2xr_geometry_ambiguity_resolution.losses import compute
from .interventions import ATTRIBUTE, switches
from v2xr_geometry_ambiguity_resolution.model import Model as GModel
from .model import build
from .preflight import anchor_grid, extras as extra_identity


def groups_of(model):
    native = model.shared.native
    groups = dict(GSPR=model.shared.gspr, lidar_vfe=native.lidar_pillar_vfe, radar_vfe=native.radar_pillar_vfe,
                  block0=native.backbone.blocks[0], block1=native.backbone.blocks[1], block2=native.backbone.blocks[2],
                  original_cls=native.cls_head, original_reg=native.reg_head)
    for attr in ("encoder", "foreground", "embed", "center"):
        if hasattr(model, attr):
            groups[attr] = getattr(model, attr)
    out = {name: list(module.parameters()) for name, module in groups.items()}
    if hasattr(model, "scales"):
        out["attention_bias"] = [model.scales]
    out.update({f"attribute_{i}": list(m.parameters()) for i, m in enumerate(model.attributes)})
    if model.job in ATTRIBUTE:
        out["weight_physical"] = list(model.attribute_weights.physical.parameters())
        out.update({f"weight_{i}": list(m.parameters()) for i,m in enumerate(model.attribute_weights.heads)})
    return out


def group_norms(groups, grads=None):
    by_param = {} if grads is None else grads
    result = {}
    for k, params in groups.items():
        values = [p.grad if grads is None else by_param.get(id(p)) for p in params]
        values = [g.detach().float().square().sum() for g in values if g is not None]
        result[k] = float(torch.stack(values).sum().sqrt()) if values else 0.
    return result


def paths(model, terms, out, ego):
    groups = groups_of(model)
    p = [x for xs in groups.values() for x in xs if x.requires_grad]
    raw = out.get("raw_scale0")
    checks = {}
    for name in ("official", "point_supervision", "foreground", "center", "single", "cooperative"):
        if name not in terms:
            continue
        term = terms[name]
        if not term.requires_grad:
            checks[name] = group_norms(groups, {})
            continue
        gradient = torch.autograd.grad(term, p if raw is None else [*p, raw], allow_unused=True, retain_graph=True)
        checks[name] = group_norms(groups, {id(x): g for x, g in zip(p, gradient)})
        if raw is not None:
            peers = torch.ones(raw.shape[0], dtype=torch.bool, device=raw.device)
            record = ego["record_len"]
            peers[record.cumsum(0) - record] = False
            g = gradient[-1]
            peer_norm = 0. if g is None else float(g[peers].float().norm())
            checks[name]["raw_peer_scale0"] = peer_norm
            if name != "official" and name != "point_supervision" and peer_norm != 0.:
                raise ValueError(f"{name}: geometric path reached a detached peer backbone input")
            if name == "official" and peers.any() and peer_norm <= 0:
                raise ValueError("Official detection could not reach peer scale-zero features")
    return checks


def materialize(sample, device):
    from opencood.tools import train_utils
    batch, point, ledger, sensor_xyz, sensor, targets, rows = sample
    ego = train_utils.to_device(batch["ego"], device)
    return ego, point.to(device), ledger, sensor_xyz.to(device), sensor, targets


@torch.inference_mode()
def initial_parity(model, ego, xyz, anchors, targets):
    model.eval()
    original = model(ego, xyz, anchors, 1, sensor_corrected=False)["prediction"]
    baseline = model(ego, xyz, anchors, 1)["prediction"]
    maximum = {k: float((v - original[k]).abs().max()) for k, v in baseline.items()}
    proof = dict(native_outputs={n: array_sha(v.cpu().numpy()) for n, v in baseline.items()},
                 sensor_correction_absolute_max=maximum)
    start = model(ego, xyz, anchors, 2, diagnostics=True, geometry_targets=targets)
    for key, v in baseline.items():
        torch.testing.assert_close(start["prediction"][key], v, atol=2e-5, rtol=2e-5)
    residual = start["embed_response"]
    if residual["residual_l2"] != 0:
        raise ValueError("Zero initialization changed scale-zero features")
    proof.update(first_scale_zero_equivalent=True, initially_zero_response=residual,
                 initial_paths=start["inference_paths"])
    model.train()
    return proof


@torch.inference_mode()
def g3_parity(model, ego, xyz, anchors, epoch):
    previous = model.training
    reference = GModel(model.shared, "G3", model.cfg).to(xyz.device).eval()
    reference.load_state_dict(model.state_dict())
    model.eval()
    try:
        a = reference(ego, xyz, anchors, epoch)["prediction"]
        b = model(ego, xyz, anchors, epoch)["prediction"]
        for key in a:
            torch.testing.assert_close(a[key], b[key], atol=2e-5, rtol=2e-5)
        return {key: float((a[key]-b[key]).abs().max()) for key in a}
    finally:
        model.train(previous)


@torch.no_grad()
def empty_cases(model, ego, xyz, anchors, epoch):
    previous = model.training
    model.eval()
    report = {}
    for modes in (("lidar",), ("radar",), ("lidar", "radar")):
        filtered = dict(ego)
        for name in modes:
            key = "processed_" + name
            filtered[key] = {k: v[:0] for k, v in ego[key].items()}
        out = model(filtered, xyz[:0] if "lidar" in modes else xyz, anchors, epoch, diagnostics=True)
        if not all(torch.isfinite(v).all() for v in out["prediction"].values()):
            raise ValueError(f"Native forward produced nonfinite output with {modes} empty")
        if len(modes) == 2 and out.get("embed_response", {}).get("residual_l2", 0) != 0:
            raise ValueError("All-empty batch produced a geometry residual")
        report["+".join(modes)] = dict(shapes=out["shapes"], empty=empty_slots(filtered),
                                         residual=out.get("embed_response"))
    model.train(previous)
    return report


@torch.inference_mode()
def detection_response(model, processor, ego, xyz, anchors, epoch):
    """Measure score-eligible anchor box changes on the last real batch, before NMS."""
    control = "GeoOff"
    previous = model.training
    model.eval()
    try:
        on, off = (model(ego, xyz, anchors, epoch, arm=arm)["prediction"] for arm in ("Full", control))
        threshold = processor.params["target_args"]["score_threshold"]
        active = [z["psm"].sigmoid().permute(0,2,3,1).reshape(len(ego["record_len"]),-1) > threshold
                  for z in (on,off)]
        b1,b2 = (processor.delta_to_boxes3d(out["rm"], anchors) for out in (on,off))
        displaced = (b1-b2).abs().amax(-1) > 1e-4
        union = active[0] | active[1]
        changed = (active[0] ^ active[1]) | (displaced & union)
        n = int(union.sum())
        return dict(control=control, eligible_anchors=n, changed_anchors=int(changed.sum()),
                    fraction=float(changed.sum())/n if n else None, score_threshold=threshold,
                    pre_nms=True, batch_size=len(ego["record_len"]))
    finally:
        model.train(previous)


def committed(folder, cid, epochs):
    previous = []
    for epoch in range(1, epochs + 1):
        dest = folder / "epochs" / f"{epoch:02d}"
        if not (dest / "EPOCH.json").is_file():
            continue
        row = read(dest / "EPOCH.json")
        if row["contract"] != cid or row["epoch"] != len(previous) + 1 or row["epoch"] != epoch:
            raise ValueError("Training epoch receipts are incompatible or noncontiguous")
        for name, sha in row["hashes"].items():
            require(dest / name, sha)
        previous.append(row)
    return previous


def state_digest(value):
    """Compare checkpoint state without persisting a second optimizer copy."""
    if isinstance(value, torch.Tensor):
        return array_sha(value.detach().cpu().contiguous().numpy())
    if isinstance(value, np.ndarray):
        return array_sha(value)
    if isinstance(value, dict):
        return {str(k): state_digest(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [state_digest(v) for v in value]
    return value


def verify_weight_paths(probes):
    heads = [f"weight_{i}" for i in range(5)]
    losses = ("cooperative", "official")
    maxima = {loss: {key: max(row[loss].get(key, 0.) for row in probes)
                     for key in (*heads, "weight_physical", "embed", *(f"attribute_{i}" for i in range(5)))}
              for loss in losses}
    if (not all(maxima["cooperative"][key] > 0 for key in heads)
            or not any(maxima["official"][key] > 0 for key in heads)
            or not all(maxima[loss]["weight_physical"] > 0 for loss in losses)
            or maxima["official"]["embed"] <= 0
            or not any(maxima["official"][f"attribute_{i}"] > 0 for i in range(5))):
        raise ValueError(f"Effective smoke batches did not verify attribute gradient routes: {maxima}")
    return maxima


def run(root, info, contract, job, smoke, resume):
    from checkpoint import restore, save, seed, state
    from observe import module_inventory
    from .evaluate import evaluate

    configure(torch)
    cfg = contract["config"]
    stage = "smoke" if smoke else "train"
    folder = root / stage / job
    seed(cfg["seed"])
    h = official_hypes(info)
    ds = Dataset(h, info, "train", indices=contract["smoke_indices"] if smoke else None, geometry=True)
    if [list(k) for k in ds.keys] != info["train_keys"]:
        raise ValueError("Official training dataset differs from the D run")
    anchors_cpu = anchor_grid(ds.native.post_processor)
    if identity(anchors_cpu.tolist()) != contract["anchor_identity"]:
        raise ValueError("Train anchor coordinates differ from preflight")
    epochs, batch = (2 if smoke else cfg["epochs"]), cfg["batch_size"]
    request = dict(contract=identity(contract), job=job, stage=stage, epochs=epochs,
                   torch=str(torch.__version__), hip=torch.version.hip, batch_size=batch,
                   device=torch.cuda.get_device_name(0), hash_seed=os.environ.get("PYTHONHASHSEED"))
    cid = bound(folder, request, resume)
    if checked(folder):
        print(f"REUSE checked {stage} {job}", flush=True)
        return
    parity = [ds.parity(i) for i in (0, 1, 2)] if smoke else []
    model, criterion = build(h, info, cfg, job)
    restore_common(model, contract["checkpoint"])
    initial = dict(shared=hashes(model.shared), complete=hashes(model), parity=parity)
    shared = read(root / "preflight/SHARED_INITIALIZATION_AUDIT.json")
    if initial["shared"] != shared[job]["shared"] or extra_identity(model) != shared[job]["all_extras"]:
        raise ValueError("Loaded D1 model differs from shared initialization audit")
    dev = torch.device("cuda:0")
    model.to(dev)
    criterion.to(dev)
    anchors = torch.as_tensor(anchors_cpu, device=dev, dtype=torch.float32)
    extras = [p for n, p in model.named_parameters() if not n.startswith("shared.")]
    params = [dict(params=model.shared.parameters(), lr=cfg["shared_lr"])]
    if extras:
        params.append(dict(params=extras, lr=cfg["extra_lr"]))
    opt = torch.optim.Adam(params, eps=cfg["adam_eps"], weight_decay=cfg["weight_decay"])
    boundaries = [cfg["lr_drop_epoch"] - 1]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=boundaries, gamma=.1)
    rows = committed(folder, cid, epochs)
    if rows:
        last = rows[-1]["epoch"]
        restore(folder / "epochs" / f"{last:02d}/state.pth", model, opt, scheduler, criterion, cid, last)

    def pilot(row):
        path = folder / "epochs" / f'{row["epoch"]:02d}' / "weights.pth"
        print(f"START pilot evaluation {job} epoch {row['epoch']}", flush=True)
        try:
            evaluate(root, info, contract, job, row["epoch"], path, row["hashes"]["weights.pth"],
                     "pilot", True, model=model if row["epoch"] == len(rows) else None)
        except Exception as exc:
            raise RuntimeError(f"{job} pilot evaluation at epoch 3 failed. Remaining updates and full evaluation are blocked.") from exc

    for epoch in range(1, epochs + 1):
        if epoch <= len(rows):
            if epoch == 3 and not smoke:
                pilot(rows[epoch - 1])
            continue
        # D uses the same seeded T2 sampling; explicit epoch seed makes workers restartable.
        epoch_seed = cfg["seed"] + epoch - 1
        seed(epoch_seed)
        data_rng = torch.Generator().manual_seed(epoch_seed)
        loader = DataLoader(ds, batch_size=batch, drop_last=True, shuffle=not smoke, pin_memory=True,
                            num_workers=2 if smoke else cfg["workers"], generator=data_rng, collate_fn=ds.collate)
        count = len(loader)
        if count != (4 if smoke else cfg["updates_per_epoch"]):
            raise ValueError(f"Actual batch=8 update count changed: {count}")
        model.train()
        model.stage(epoch)
        lrs = [float(g["lr"]) for g in opt.param_groups]
        start = monotonic()
        torch.cuda.reset_peak_memory_stats()
        dest = folder / "epochs" / f"{epoch:02d}"
        dest.mkdir(parents=True, exist_ok=True)
        stream, losses, gradients, audits, weather, sensor = sha256(), Counter(), Counter(), Counter(), Counter(), {}
        steps, probe, activations, max_cav = 0, {}, [], 0
        grad_groups = groups_of(model)
        old_embed = [p.detach().clone() for p in grad_groups.get("embed", [])]
        log_path = dest / "batches.json.gz"
        partial = log_path.with_suffix(".partial")
        with gzip.open(partial, "wt", encoding="utf8") as outlog:
            for step, sample in enumerate(loader, 1):
                ego, point, ledger, xyz, sensor_rows, targets = materialize(sample, dev)
                actual = len(ego["record_len"])
                if actual != batch:
                    raise ValueError("Physical batch size differs")
                steps += 1
                max_cav = max(max_cav, sum(len(sc) for sc in sensor_rows))
                if smoke and epoch == step == 1:
                    probe["initial"] = initial_parity(model, ego, xyz, anchors, targets)
                    if job == "I0":
                        probe["initial"]["same_weight_G3"] = g3_parity(model, ego, xyz, anchors, 2)
                opt.zero_grad(set_to_none=True)
                observe = smoke or step == 1 or step % 100 == 0 or step == count
                gradient_probe = smoke and (step == 1 or (epoch == 2 and job in ATTRIBUTE))
                out = model(ego, xyz, anchors, epoch, diagnostics=observe, probes=gradient_probe,
                            geometry_targets=targets)
                try:
                    terms = compute(model, criterion, out, ego, point, targets, info, epoch)
                    regularizer = out.get("weight_regularizer")
                    if regularizer is not None:
                        terms["attribute_weight_regularizer"] = regularizer
                        terms["total"] = terms["total"] + regularizer
                except ValueError as exc:
                    raise ValueError(f"{job} epoch={epoch} batch={step}: loss calculation failed") from exc
                if gradient_probe:
                    selected = terms if step == 1 else {k: terms[k] for k in ("official", "cooperative")}
                    measured = paths(model, selected, out, ego)
                    if step == 1:
                        probe["gradient_paths"] = measured
                        probe["shapes"] = out["shapes"]
                    if epoch == 2 and job in ATTRIBUTE:
                        probe.setdefault("attribute_weight_batches", []).append(measured)
                if out["inference_paths"] != switches(job, epoch, "Full"):
                    raise ValueError(f"{job} does not follow the fixed geometry warmup")
                if observe:
                    activations.append(dict(step=step, n_cav=int(ego["record_len"].sum()),
                        attention=out["attention_change"], embed=out.get("embed_response"),
                        weights=out.get("contributions"), empty=empty_slots(ego)))
                terms["total"].backward()
                computed = [(name,p.grad) for name,p in model.named_parameters() if p.grad is not None]
                grads = [g for _,g in computed]
                if not grads:
                    raise ValueError(f"{job} epoch={epoch} batch={step}: optimizer has no gradients")
                finite = torch.stack([torch.isfinite(g).all() for g in grads])
                if not finite.all():
                    bad = [name for (name,_), valid in zip(computed, finite.tolist(), strict=True) if not valid]
                    raise ValueError(f"{job} epoch={epoch} batch={step}: nonfinite gradients in {bad}")
                norms = group_norms(grad_groups)
                w = None
                if hasattr(model, "scales"):
                    w = dict(value=model.scales.detach().tolist(),
                             gradient=None if model.scales.grad is None else model.scales.grad.detach().tolist())
                    if epoch == 1 and (w["gradient"] is not None or any(p.grad is not None for p in grad_groups.get("embed", []))):
                        raise ValueError("Warmup frozen attention or embed parameters got gradients")
                    if smoke and epoch == 2 and step == 1 and (norms["attention_bias"] <= 0
                            or (hasattr(model, "embed") and norms["embed"] <= 0)):
                        raise ValueError("Active geometric detection paths lack gradients on real smoke batch")
                if epoch == 1 and any(p.grad is not None for key, ps in grad_groups.items()
                                      if key.startswith("weight_") for p in ps):
                    raise ValueError("Warmup attribute weight network received a gradient")
                opt.step()
                values = {k: float(t.detach()) for k, t in terms.items()}
                if job in ATTRIBUTE and epoch == 1:
                    values["attribute_weight_regularizer"] = 0.
                losses.update(values)
                gradients.update(norms)
                if targets is not None:
                    for sc in targets:
                        audits.update(sc["audit"])
                        audits["target_vehicle_pairs_3x3"] += sum(len(set(sc["owner"][valid])) for valid in sc["support"])
                        widths = np.asarray(cfg["range_half_widths"])
                        for i, n_oob in enumerate((np.abs(sc["values"][:, :4]) > widths).sum(0)):
                            audits[f"attribute_{i}_outside"] += int(n_oob)
                for item in ledger["samples"]:
                    weather.update(item["weather"])
                for scene in sensor_rows:
                    for car in scene:
                        for k in ("raw_xyz_max_m", "roundtrip_max_m"):
                            sensor[k] = max(sensor.get(k, 0.), car[k])
                        sensor["physical_slots"] = sensor.get("physical_slots", 0) + car["physical_slots"]
                batch_sha = identity(dict(d=ledger["batch"], xyz=array_sha(sample[3].numpy())))
                stream.update(bytes.fromhex(batch_sha))
                outlog.write(json.dumps(dict(step=step, ledger=ledger, batch_sha=batch_sha,
                    loss=values, gradient=norms, scalars=w, sensor=sensor_rows), allow_nan=False) + "\n")
                if step == 1 or step % 25 == 0 or step == count:
                    print(f"TRAIN {job} epoch={epoch}/{epochs} batch={step}/{count} CAV={int(ego['record_len'].sum())} loss={values['total']:.5f}", flush=True)
                del out, terms, grads, computed
        if steps != count or not all(weather[w] for w in ("clean", "fog", "snow")):
            raise ValueError("Missing training updates or weather sampling")
        os.replace(partial, log_path)
        if smoke and epoch == 2:
            probe["empty"] = empty_cases(model, ego, xyz, anchors, epoch)
            if job == "I0":
                probe["updated_same_weight_G3"] = g3_parity(model, ego, xyz, anchors, epoch)
            if job in ATTRIBUTE:
                probe["attribute_weight_paths"] = verify_weight_paths(probe["attribute_weight_batches"])
        opt.zero_grad(set_to_none=True)
        boxes_response = detection_response(model, ds.native.post_processor, ego, xyz, anchors, epoch)
        del ego, xyz, point, sample
        embed_change = (sum(float((p.detach() - prev).square().sum())
                            for p, prev in zip(grad_groups["embed"], old_embed, strict=True)) ** .5
                        if old_embed else None)
        if epoch == 1 and embed_change not in (None, 0):
            raise ValueError("Adam modified the frozen geometry embed")
        memory = dict(max_allocated=torch.cuda.max_memory_allocated(), max_reserved=torch.cuda.max_memory_reserved(),
                      seconds=monotonic() - start, max_cav=max_cav)
        scheduler.step()
        save(dest / "weights.pth", model.state_dict())
        save(dest / "state.pth", state(model, opt, scheduler, criterion, epoch, cid) |
             dict(phase="warmup" if epoch == 1 else "joint", data_seed=epoch_seed, input_sha=stream.hexdigest()))
        if smoke:
            before = identity(state_digest(state(model, opt, scheduler, criterion, epoch, cid)))
            with torch.no_grad():
                next(model.parameters()).add_(1)
                next(iter(opt.state.values()))["exp_avg"].zero_()
            scheduler.last_epoch += 1
            seed(cfg["seed"] + 999)
            restore(dest / "state.pth", model, opt, scheduler, criterion, cid, epoch)
            after = identity(state_digest(state(model, opt, scheduler, criterion, epoch, cid)))
            if before != after:
                raise ValueError("Smoke did not restore model, Adam, schedule, criterion and RNG exactly")
            probe["saved_and_restored"] = dict(state_before=before, state_after=after)
        row = dict(contract=cid, epoch=epoch, input_sha=stream.hexdigest(), updates=steps, batch_size=batch,
                   lr=lrs, data_seed=epoch_seed, initial=initial, loss={k:v/count for k,v in losses.items()},
                   gradient_norms={k:v/count for k,v in gradients.items()}, weather=dict(weather),
                   sensor=sensor, association=dict(audits), smoke=probe, memory=memory, common_parameters=identity(state_digest({
                       k:v for k,v in model.state_dict().items() if not k.startswith("attribute_weights.")})),
                   activation=activations, embed_update_l2=embed_change, prediction_change=boxes_response,
                   scalars=None if not hasattr(model, "scales") else model.scales.detach().tolist(),
                   hashes={p:digest(dest/p) for p in ("batches.json.gz","state.pth","weights.pth")})
        write(dest / "EPOCH.json", row)
        rows.append(row)
        if epoch == 3 and not smoke:
            pilot(row)
        print(f"PASS {stage} {job} epoch {epoch} committed lr={lrs}", flush=True)
    names = {"TRAINING_HISTORY.json": rows,
             "OFFICIAL_RUNTIME_INVENTORY.json": module_inventory(Path(info["paths"]["runtime"])),
             "MEMORY_RUNTIME_REPORT.json": [r["memory"] for r in rows],
             "SENSOR_COORDINATE_AUDIT.json": [r["sensor"] for r in rows],
             "TARGET_ASSOCIATION_AUDIT.json": [r["association"] for r in rows],
             "GRADIENT_PATH_REPORT.json": [r["smoke"].get("gradient_paths", {}) for r in rows]}
    if smoke:
        names["SMOKE_TEST_REPORT.json"] = [r["smoke"] for r in rows]
    for name, value in names.items():
        write(folder / name, value)
    seal(folder, cid, [*names, *(f"epochs/{r['epoch']:02d}/{k}" for r in rows for k in (*r["hashes"], "EPOCH.json"))])
