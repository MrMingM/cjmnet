"""Epoch receipts bind native input and complete optimizer state for R4–R6."""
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
from .common import (
    bound,
    checked,
    digest,
    identity,
    read,
    require,
    seal,
    setup_at,
    source_id,
    student_input,
    write,
)
from gspr_observation_guided_center_reconstruction.losses import activations
from .auxiliary_losses import auxiliary
from .paired_training_dataset import dataset
from gspr_observation_guided_center_reconstruction.preflight import voting_test
from gspr_observation_guided_center_reconstruction.teacher import Teacher
from gspr_observation_guided_center_reconstruction.train_receipts import recorded
from gspr_observation_guided_center_reconstruction.training import groups, gradient_norms, heads
from .acceptance import acceptance


def run(root, variant, smoke, resume):
    setup = setup_at(root)
    history = setup["history"]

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
    teacher = Teacher(model) if variant in ("R5", "R6") else None
    data, sampler = dataset(rt, history, cfg, True)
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
    original_tensors = model.og_vote.state_dict()
    initial = {
        "geometry": identity(
            {
                k: array_sha(v.detach().cpu().numpy())
                for k, v in original_tensors.items()
                if k.startswith(("encoder.", "foreground.", "offset."))
            }
        )
    }
    full_initial = identity({k: array_sha(v.detach().cpu().numpy()) for k, v in original_tensors.items()})
    if variant == "R6":
        prior = Path(setup["refs"]["R2"]["train"]) / "TRAINING_LOSS_REPORT.json"
        require(prior, setup["refs"]["R2"]["summary_sha"])
        if full_initial != read(prior)["initial"]["og_vote"]:
            raise ValueError("R6's entire vote head must match R2's original initialization")
    elif any(name.startswith(("og_vote.project", "og_vote.refine", "og_vote.gain")) for name in extra):
        raise ValueError("Geometry-only training unexpectedly registered vote parameters")
    base = [p for n, p in model.named_parameters() if n not in extra]
    opt = rt.hypes["optimizer"]
    if opt != setup["optimizer"] or opt["core_method"] != "Adam":
        raise ValueError("Historical optimizer changed")
    params = [dict(params=base, lr=cfg["learning_rate"])]
    if extra:
        params.append(dict(params=list(extra.values()), lr=cfg["module_learning_rate"]))
    optimizer = torch.optim.Adam(params, **opt["args"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    criterion = integration.GsprOfficialLoss(rt.hypes["loss"]["args"]).to(rt.device)
    families = groups(model)
    shared_ids = {id(p) for family in ("backbone", "gspr") for p in families[family]}
    shared = {k: p for k, p in model.named_parameters() if id(p) in shared_ids}
    if variant == "R6":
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
        before_shared = {k: p.detach().clone() for k, p in shared.items()}
        maxima, totals, stats, losslog = Counter(), Counter(), Counter(), Counter()
        grades = {}
        loader = cpu_epoch_sampler(torch, data, cfg, epoch, smoke)
        torch.cuda.reset_peak_memory_stats(rt.device)
        for step, (native, labels, audit, sides, physical) in enumerate(recorded(loader, epoch_dir), 1):
            inputs = student_input(native, rt.device)
            physical = physical.to(rt.device)
            if smoke and epoch == 1 and step == 1:
                tests = acceptance(model, template, inputs, physical, sides, teacher, cfg, variant)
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
                point, _ = point_loss(predictions, labels.to(rt.device))
                components = dict(official=official, point=cfg["point_weight"] * point)
                extra_losses, aux = auxiliary(adapter.scenes, sides, teacher, cfg, variant)
                for name, value in extra_losses.items():
                    components[name] = cfg[name + "_weight"] * (ramp if name == "reconstruction" else 1) * value
                stats.update(aux)
                stats["batches_without_teacher_targets"] += int(not aux["supervised_targets"])
                auxiliary_values = extra_losses if smoke else None
                del extra_losses, value
                total = sum(components.values())
                if not torch.isfinite(total):
                    raise ValueError("Nonfinite loss")
                if smoke:
                    for name, value in components.items():
                        raw = {"official": official, "point": point}.get(name)
                        if raw is None:
                            raw = auxiliary_values[name]
                        for kind, term in (("raw", raw), ("weighted", value)):
                            for group, norm in gradient_norms(term, families).items():
                                key = kind + "." + name + "." + group
                                grades[key] = max(grades.get(key, 0), norm)
                total.backward()
                if not all(
                    bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
                ):
                    raise ValueError("Nonfinite gradient")
                for k, p in extra.items():
                    if p.grad is not None:
                        maxima[k] = max(maxima[k], float(p.grad.detach().abs().max()))
                for name in ("backbone", "gspr"):
                    norm = (
                        torch.linalg.vector_norm(
                            torch.stack([p.grad.detach().norm() for p in families[name] if p.grad is not None])
                        )
                        if any(p.grad is not None for p in families[name])
                        else 0.0
                    )
                    maxima[name] = max(maxima[name], float(norm))
                optimizer.step()
                if variant == "R6":
                    stats.update(activations(adapter.scenes))
                    if smoke:
                        for scene in adapter.scenes:
                            vote = scene["vote"]
                            zero = vote["support"][0] == 0
                            stats["unsupported_cells"] += int(zero.sum())
                            if vote["delta"][:, zero].any():
                                raise ValueError("R6 modified unsupported cells")
                else:
                    for scene in adapter.scenes:
                        if "mass" in scene["vote"] or not scene["out"].equal(scene["source"][0]):
                            raise ValueError("Geometry-only path invoked voting or modified detection")
                    stats["no_write_scenes"] += len(adapter.scenes)
                del auxiliary_values
                losslog.update({k: float(v.detach()) for k, v in components.items()})
                losslog.update(
                    total=float(total.detach()),
                    original_regularizer=float(original_regularizer(predictions).detach()),
                )
            for side in sides:
                if smoke:
                    stats["sparse_ego_targets"] += sum(1 <= len(x) <= 3 for x in side["student"][0]["sites"])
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
            or (not smoke and (len(data) != 8083 or expected != 1010 or totals["frames"] != 8080))
            or not totals["added"]
            or not totals["retained"]
        ):
            raise ValueError(f"Unexpected actual optimizer updates or point labels: {totals}")
        updates = {k: float((p.detach() - before[k]).abs().max()) for k, p in extra.items()}
        updates.update({k: float((p.detach() - before_shared[k]).abs().max()) for k, p in shared.items()})
        for family in families:
            if not family.startswith("og_") or (
                ramp == 0
                and family in ("og_vote.refine", "og_vote.project", "og_vote.gain", "og_vote.offset_mlp")
            ):
                continue
            if not any(
                maxima[k] > 0 and updates[k] > 0 for k in extra if k == family or k.startswith(family + ".")
            ):
                raise ValueError(f"Enabled family has no gradient and parameter change: {family}")
        if not all(stats["weather_" + w] for w in ("clean", "fog", "snow")):
            raise ValueError("Missing T2 weather condition in actual student inputs")
        if not stats["fg_positive"] or not stats["center_errors"]:
            raise ValueError("Auxiliary geometry or labels were unused")
        if variant == "R6" and (
            (ramp == 0 and stats["reconstructed_cells"]) or (ramp and not stats["reconstructed_cells"])
        ):
            raise ValueError("R6 writeback ramp did not take effect")
        if teacher and (not stats["supervised_targets"] or (variant == "R6" and not stats["added"])):
            raise ValueError("Teacher supervision or protected region expansion did not execute")
        if smoke:
            for task in ("foreground", "offset"):
                if not grades.get(f"weighted.{task}.backbone", 0) or not grades.get(f"weighted.{task}.gspr", 0):
                    raise ValueError(f"{task} loss did not reach the shared backbone and GSPR")
            if teacher and ramp and not grades.get("weighted.reconstruction.backbone", 0):
                raise ValueError("Teacher loss did not reach the original backbone")
            if variant in ("R4", "R5") and any(
                grades.get(f"weighted.official.{family}", 0)
                for family in families
                if family.startswith("og_vote.")
            ):
                raise ValueError("Geometry-only parameters unexpectedly received detection gradients")
            if ramp == 0 and any(
                norm for key, norm in grades.items() if key.startswith("weighted.reconstruction.")
            ):
                raise ValueError("An inactive teacher contributed to the first epoch's weighted gradients")
            if (
                variant == "R6"
                and ramp
                and not all(
                    grades.get("weighted.reconstruction.og_vote." + k, 0) > 0
                    for k in ("project", "refine", "gain")
                )
            ):
                raise ValueError("R6 teacher loss did not reach project/refine/gain")
            if ramp and not all(stats[k] for k in ("multi_vehicle_frames", "sparse_ego_targets")):
                raise ValueError("Smoke did not cover multi-car and sparse targets")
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
            learning_rates=[float(g["lr"]) for g in optimizer.param_groups],
            seconds=monotonic() - begin,
            gains={"og_vote": float(model.og_vote.gain.sigmoid().detach())} if variant == "R6" else {},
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
        full_initial=full_initial,
        epochs=rows,
        new_parameters=sum(p.numel() for p in extra.values()),
        original_parameters=sum(p.numel() for p in base),
        sampler=sampler,
    )
    reports = {
        "TRAINING_LOSS_REPORT.json": result,
        "GRADIENT_CHECK.json": [r["gradients"] if smoke else r["max_gradient"] for r in rows],
        "MODULE_ACTIVATION_REPORT.json": [r["stats"] for r in rows],
        "PARAMETER_UPDATE_REPORT.json": [r["parameter_update"] for r in rows],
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
    names = list(reports) + (["VOTING_OPERATOR_TEST.json"] if variant == "R6" else [])
    if smoke:
        names.append(checks.name)
    names.extend(
        f'epochs/{r["epoch"]:02d}/{n}'
        for r in rows
        for n in ("weights.pth", "state.pth", "samples.jsonl.gz", "EPOCH.json")
    )
    seal(folder, contract, names)
