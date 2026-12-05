"""Four matched runs. Epoch receipts bind the actual native input and complete optimizer state."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic

import torch

from gspr_context_propagation_a7.common import array_sha
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_stage2_supervision_validation.checkpoint_audit import check_config, set_weights
from gspr_stage2_supervision_validation.supervision_loss import point_loss
from gspr_stage2_supervision_validation.training import (
    cpu_epoch_sampler,
    epochs_on_disk,
    original_regularizer,
)

from .adapter import Adapter, register
from .common import bound, checked, digest, identity, read, require, seal, source_id, student_input, write
from .losses import activations, auxiliary
from .paired_training_dataset import dataset
from .preflight import voting_test
from .teacher import Teacher
from .train_receipts import recorded


def groups(model):
    out = {"backbone": list(model.backbone.blocks[0].parameters()), "gspr": list(model.gspr.parameters())}
    for name, parameter in model.named_parameters():
        if name.startswith("og_"):
            family = ".".join(name.split(".")[:2])
            out.setdefault(family, []).append(parameter)
    return out


def gradient_norms(loss, families):
    sizes = [len(v) for v in families.values()]
    flat = [p for values in families.values() for p in values]
    grads = torch.autograd.grad(loss, flat, allow_unused=True, retain_graph=True)
    pos, result = 0, {}
    for name, n in zip(families, sizes, strict=True):
        result[name] = (
            sum(float(g.detach().float().norm().square()) for g in grads[pos : pos + n] if g is not None)
            ** 0.5
        )
        pos += n
    return result


def heads(model, inputs, cfg, physical, switches):
    with torch.no_grad(), Adapter(model, cfg, physical, switches=switches):
        outputs = model(inputs)
    return {k: outputs[k].detach().cpu() for k in ("psm", "rm")}


def parity(model, original, inputs, cfg, physical, variant):
    model.eval()
    original.eval()
    tests = {}
    with torch.no_grad():
        raw = original(inputs)
        disabled = heads(model, inputs, cfg, physical, ("no_center", "no_feedback", "no_reconstruction"))
        for k in disabled:
            torch.testing.assert_close(
                disabled[k], raw[k].cpu(), atol=cfg["equivalence_atol"], rtol=cfg["equivalence_rtol"]
            )
        tests["original_S1"] = True
        del raw
        checks = [("M0", ("no_feedback", "no_reconstruction"))]
        if variant == "M3":
            checks.extend([("M1", ("no_reconstruction",)), ("M2", ("no_feedback", "ego_votes"))])
        for other, switch in checks:
            # Fresh narrower model; explicitly copy exactly its parameter subset.
            replica = deepcopy(original) if other != "M0" else original
            register(replica, other, cfg)
            replica.to(next(model.parameters()).device).eval()
            replica.load_state_dict({k: model.state_dict()[k] for k in replica.state_dict()}, strict=True)
            a = heads(model, inputs, cfg, physical, switch)
            b = heads(replica, inputs, cfg, physical, ())
            for k in a:
                torch.testing.assert_close(
                    a[k], b[k], atol=cfg["equivalence_atol"], rtol=cfg["equivalence_rtol"]
                )
            tests[other] = True
            # Release GSPR's cached activations before copying the model for another test.
            replica._point_outputs = replica._raw = None
        original._point_outputs = original._raw = None
    model.train()
    return tests


def run(root, variant, smoke, resume):
    accepted = root / "preflight"
    if not checked(accepted):
        raise ValueError("Missing calibrated Train contract")
    history = read(root / "historical/PREFLIGHT.json")
    setup = read(accepted / "RUN_CONTRACT.json")
    cfg = setup["config"]
    stage = "smoke" if smoke else "train"
    folder = root / stage / variant
    epochs = 2 if smoke else cfg["epochs"]
    contract = bound(
        folder, dict(source=source_id(), setup=identity(setup), variant=variant, stage=stage), resume
    )
    if checked(folder):
        return
    rt, _ = runtime(history)
    from checkpoint import restore, save, seed, state
    from models import integration

    if rt.env != setup["runtime"]:
        raise ValueError("Train environment differs from calibrated runtime")
    check_config(rt, history["m1"])
    set_weights(rt, history["s1"], history["s1_sha256"])
    seed(cfg["seed"])
    model = rt.model
    template = deepcopy(model) if smoke else None
    teacher = Teacher(model) if variant in ("M2", "M3") else None
    data, sampler = dataset(rt, history, cfg, teacher is not None)
    if smoke:
        data.indices = cfg["smoke_indices"]
    if sampler != setup["sampling"]:
        raise ValueError("Native weather sampler differs from calibration")
    initial_rng = torch.get_rng_state().clone()
    register(model, variant, cfg)
    if not torch.equal(initial_rng, torch.get_rng_state()):
        raise ValueError("New module initialization advanced student RNG")
    model.to(rt.device).requires_grad_(True).train()
    extra = {k: v for k, v in model.named_parameters() if k.startswith("og_")}
    initial = {
        name: identity(
            {k: array_sha(v.detach().cpu().numpy()) for k, v in getattr(model, name).state_dict().items()}
        )
        for name in ("og_vote", "og_feedback")
        if hasattr(model, name)
    }
    base = [p for n, p in model.named_parameters() if n not in extra]
    opt = rt.hypes["optimizer"]
    if opt["core_method"] != "Adam":
        raise ValueError("Historical optimizer changed")
    params = [dict(params=base, lr=cfg["learning_rate"])]
    if extra:
        params.append(dict(params=list(extra.values()), lr=cfg["module_learning_rate"]))
    optimizer = torch.optim.Adam(params, **opt["args"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    criterion = integration.GsprOfficialLoss(rt.hypes["loss"]["args"]).to(rt.device)
    families = groups(model)
    op_report = voting_test(rt.device, cfg["voting"])
    write(
        folder / "VOTING_OPERATOR_TEST.json",
        dict(method=cfg["voting"], gradient_norms=[float(v.norm()) for v in op_report[2:]]),
    )
    rows = epochs_on_disk(folder, contract, epochs)
    if rows:
        restore(
            folder / "epochs" / f"{len(rows):02d}" / "state.pth",
            model,
            optimizer,
            scheduler,
            criterion,
            contract,
            len(rows),
        )
    checks = folder / "BASELINE_EQUIVALENCE_REPORT.json"
    if smoke and rows:
        require(checks, rows[0]["equivalence_sha"])
        if read(checks)["contract"] != contract:
            raise ValueError("Smoke equivalence belongs to another contract")
    for epoch in range(len(rows) + 1, epochs + 1):
        begin = monotonic()
        ramp = min(1.0, (epoch - 1) * 0.5)
        stream, pairs = sha256(), sha256()
        epoch_dir = folder / "epochs" / f"{epoch:02d}"
        before = {k: p.detach().clone() for k, p in extra.items()}
        maxima, totals, stats, losslog = Counter(), Counter(), Counter(), Counter()
        grades = {}
        loader = cpu_epoch_sampler(torch, data, cfg, epoch, smoke)
        torch.cuda.reset_peak_memory_stats(rt.device)
        for step, (native, labels, audit, sides, physical) in enumerate(recorded(loader, epoch_dir), 1):
            inputs = student_input(native, rt.device)
            physical = physical.to(rt.device)
            if smoke and epoch == 1 and step == 1:
                from .acceptance import real_edges

                tests = parity(model, template, inputs, cfg, physical, variant)
                tests["real_input_edge_cases"] = real_edges(model, inputs, physical, sides, teacher, cfg)
                write(
                    checks,
                    dict(
                        contract=contract,
                        tests=tests,
                        atol=cfg["equivalence_atol"],
                        rtol=cfg["equivalence_rtol"],
                    ),
                )
            template = None
            optimizer.zero_grad(set_to_none=True)
            with Adapter(model, cfg, physical, ramp=ramp) as adapter:
                predictions = model(inputs)
                targets = {k: v.to(rt.device) for k, v in native["ego"]["label_dict"].items()}
                official = criterion(predictions, targets, epoch=epoch - 1)
                point, point_stats = point_loss(predictions, labels.to(rt.device))
                components = dict(official=official, point=cfg["point_weight"] * point)
                if teacher:
                    extra_losses, aux = auxiliary(adapter.scenes, sides, teacher, cfg)
                    for name, value in extra_losses.items():
                        components[name] = (
                            cfg[name + "_weight"] * (ramp if name == "reconstruction" else 1) * value
                        )
                    stats.update(aux)
                    stats["batches_without_teacher_targets"] += int(not aux["supervised_targets"])
                total = sum(components.values())
                if not torch.isfinite(total):
                    raise ValueError("Nonfinite loss")
                if smoke:
                    for name, value in components.items():
                        for group, norm in gradient_norms(value, families).items():
                            grades[name + "." + group] = max(grades.get(name + "." + group, 0), norm)
                total.backward()
                if not all(
                    bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
                ):
                    raise ValueError("Nonfinite gradient")
                for k, p in extra.items():
                    if p.grad is not None:
                        maxima[k] = max(maxima[k], float(p.grad.detach().abs().max()))
                optimizer.step()
                stats.update(activations(adapter.scenes))
                losslog.update({k: float(v.detach()) for k, v in components.items()})
                losslog.update(
                    total=float(total.detach()),
                    original_regularizer=float(original_regularizer(predictions).detach()),
                )
            for side in sides:
                stats["single_or_no_peer_frames"] += int(all(side["fallback"][1:]))
                stats["multi_vehicle_frames"] += int(len(side["rosters"]) > 1)
                pairs.update(bytes.fromhex(side["pair_hash"]))
                stats.update({"weather_" + w: side["conditions"].count(w) for w in set(side["conditions"])})
            stream.update(bytes.fromhex(audit["batch"]))
            totals.update({k: audit[k] for k in ("retained", "added", "unknown", "fallback")})
            totals.update(steps=1, frames=len(sides))
            if step == 1 or step % 25 == 0 or step == len(loader):
                write(
                    folder / "TRAINING_STATUS.json",
                    dict(
                        pid=os.getpid(),
                        card=os.environ["ROCR_VISIBLE_DEVICES"],
                        epoch=epoch,
                        step=step,
                        last_checkpoint=rows[-1]["epoch"] if rows else None,
                    ),
                )
                print(f"{variant} {stage} epoch={epoch}/{epochs} step={step}/{len(loader)}", flush=True)
            del adapter, predictions, components, total, official, point
        expected = cfg["smoke_frames"] // 8 if smoke else len(data) // cfg["batch_size"]
        if (
            totals["steps"] != expected
            or (not smoke and expected != 1010)
            or not totals["added"]
            or not totals["retained"]
        ):
            raise ValueError(f"Unexpected actual optimizer updates or point labels: {totals}")
        updates = {k: float((p.detach() - before[k]).abs().max()) for k, p in extra.items()}
        for family in families:
            if not family.startswith("og_") or (
                ramp == 0 and family in ("og_vote.refine", "og_vote.project", "og_vote.gain")
            ):
                continue
            if not any(
                maxima[k] > 0 and updates[k] > 0 for k in extra if k == family or k.startswith(family + ".")
            ):
                raise ValueError(f"Enabled family has no gradient and parameter change: {family}")
        if not all(stats["weather_" + w] for w in ("clean", "fog", "snow")):
            raise ValueError("Missing T2 weather condition in actual student inputs")
        if teacher and (
            not stats["fg_positive"]
            or not stats["center_errors"]
            or not stats["supervised_targets"]
            or (ramp > 0 and not stats["reconstructed_cells"])
            or (ramp == 0 and stats["reconstructed_cells"])
        ):
            raise ValueError(f"Reconstruction/teacher acceptance failed {dict(stats)}")
        if (
            smoke
            and teacher
            and ramp
            and not any(v > 0 for k, v in grades.items() if k.startswith("reconstruction.og_vote."))
        ):
            raise ValueError(
                "No teacher gradient reached the reconstruction module across the enabled smoke epoch"
            )
        if hasattr(model, "og_feedback") and not stats["feedback_cells"]:
            raise ValueError("No supported cross-vehicle feedback")
        scheduler.step()
        save(epoch_dir / "weights.pth", model.state_dict())
        save(epoch_dir / "state.pth", state(model, optimizer, scheduler, criterion, epoch, contract))
        if smoke:
            model.eval()
            ref = heads(model, inputs, cfg, physical, ())
            restore(epoch_dir / "state.pth", model, optimizer, scheduler, criterion, contract, epoch)
            restored = heads(model, inputs, cfg, physical, ())
            if any(not torch.equal(v, restored[k]) for k, v in ref.items()):
                raise ValueError("Restored smoke model changed predictions")
            model.train()
        row = dict(
            contract=contract,
            epoch=epoch,
            counts=totals,
            stats=stats,
            gradients=grades,
            max_gradient=maxima,
            parameter_update=updates,
            input_sha=stream.hexdigest(),
            pair_sha=pairs.hexdigest(),
            losses={k: v / expected for k, v in losslog.items()},
            ramp=ramp,
            seconds=monotonic() - begin,
            gains={k: float(getattr(model, k).gain.sigmoid().detach()) for k in initial},
            peak_allocated_bytes=torch.cuda.max_memory_allocated(rt.device),
            hashes={n: digest(epoch_dir / n) for n in ("weights.pth", "state.pth", "samples.jsonl.gz")},
        )
        if smoke:
            row["equivalence_sha"] = digest(checks)
        write(epoch_dir / "EPOCH.json", row)
        rows.append(row)
    if source_id() != read(folder / "CONTRACT.json")["request"]["source"]:
        raise ValueError("Source changed during training")
    require(Path(history["s1"]), history["s1_sha256"])
    result = dict(
        variant=variant,
        stage=stage,
        initial=initial,
        epochs=rows,
        new_parameters=sum(p.numel() for p in extra.values()),
        original_parameters=sum(p.numel() for p in base),
        sampler=sampler,
    )
    reports = {
        "TRAINING_LOSS_REPORT.json": result,
        "GRADIENT_CHECK.json": [r["gradients"] if smoke else r["max_gradient"] for r in rows],
        "MODULE_ACTIVATION_REPORT.json": [r["stats"] for r in rows],
        "TRAINING_STATUS.json": dict(
            pid=os.getpid(),
            card=os.environ["ROCR_VISIBLE_DEVICES"],
            epoch=epochs,
            step=rows[-1]["counts"]["steps"],
            last_checkpoint=str(folder / "epochs" / f"{epochs:02d}" / "state.pth"),
        ),
    }
    if smoke:
        reports["SMOKE_TEST_REPORT.json"] = dict(
            status="passed",
            epochs=epochs,
            restored_exact=True,
            initial=initial,
            parity=read(checks),
            observations=[r["stats"] for r in rows],
        )
    for name, value in reports.items():
        write(folder / name, value)
    names = list(reports) + ["VOTING_OPERATOR_TEST.json"] + ([checks.name] if smoke else [])
    names.extend(
        f'epochs/{r["epoch"]:02d}/{n}'
        for r in rows
        for n in ("weights.pth", "state.pth", "samples.jsonl.gz", "EPOCH.json")
    )
    seal(folder, contract, names)
