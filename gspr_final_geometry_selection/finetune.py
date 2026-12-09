"""Six matched epochs with the historical loader and complete optimizer checkpoints."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from time import monotonic
import gzip
import json
import os

import torch

from gspr_center_reconstruction_attribution.paired_training_dataset import dataset
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_observation_guided_center_reconstruction.adapter import Adapter as Historical, register as register_m
from gspr_observation_guided_center_reconstruction.common import student_input
from gspr_observation_guided_center_reconstruction.training import gradient_norms, groups
from gspr_observation_guided_center_reconstruction.train_receipts import recorded
from gspr_stage2_supervision_validation.checkpoint_audit import check_config, set_weights
from gspr_stage2_supervision_validation.supervision_loss import point_loss
from gspr_stage2_supervision_validation.training import cpu_epoch_sampler, epochs_on_disk, original_regularizer

from .adapter import Adapter, register, tensor_hashes
from .common import bound, checked, digest, identity, read, require, seal, setup_at, write
from .geometry_losses import distribution, partition, supervision


@torch.no_grad()
def initial_parity(model, template, inputs, physical, scope, feedback, cfg, m_cfg):
    model.eval()
    template.eval()
    register_m(template, "M1" if feedback else "M0", m_cfg)
    template.to(inputs["record_len"].device)
    with Historical(template, m_cfg, physical):
        historical = {k: v for k, v in template(inputs).items() if k in ("psm", "rm")}
    records = {}
    for mode in (scope, None, "all" if scope == "ego" else "ego"):
        with Adapter(model, cfg, physical, geometry_scope=mode, feedback_enabled=feedback) as hook:
            actual = model(inputs)
        for k, v in historical.items():
            torch.testing.assert_close(v, actual[k], atol=0, rtol=0)
        records[str(mode)] = [len(s["vote"]["logits"]) if "vote" in s else 0 for s in hook.scenes]
    with Adapter(model, cfg, physical):
        disabled = model(inputs)
    with Historical(template, m_cfg, physical, switches=("no_feedback",)):
        off = template(inputs)
    for k in historical:
        torch.testing.assert_close(off[k], disabled[k], atol=0, rtol=0)
    model.train()
    return dict(historical="M1" if feedback else "M0", heads_exact=True,
                geometry_scopes=records, feedback_off_matches_m0=True)


def audit_initial(model, setup, old, active, shared, rng_sha):
    initial = dict(shared=shared, rng=rng_sha,
                   geometry=identity({k.removeprefix("og_vote."): v for k, v in tensor_hashes(model, "og_vote.").items()}))
    if initial["geometry"] != setup["refs"]["R4"]["initial"]["geometry"]:
        raise ValueError("J Geometry initialization does not match the sealed R4 record")
    if active:
        value = identity({k.removeprefix("og_feedback."): v for k, v in tensor_hashes(model, "og_feedback.").items()})
        if value != setup["refs"]["M1"]["initial"]["og_feedback"]:
            raise ValueError("J Feedback initialization does not match the sealed M1 record")
        initial["feedback"] = value
    if shared != identity(tensor_hashes(old)) or shared != identity(tensor_hashes(model)):
        raise ValueError("Registering J modules modified the S1 shared model")
    return initial


def source_probes(terms, scenes, sides, cfg, scope, families, smoke):
    result = {}
    for part in ("ego", "peer") if scope == "all" else ("ego",):
        values = partition(scenes, sides, cfg, part)
        result[part] = gradient_norms(0.1 * values["foreground"] + 0.5 * values["offset"],
                                      {k: families[k] for k in ("backbone", "gspr")})
    if smoke:
        result["loss_paths"] = {
            k: gradient_norms(v, families) for k, v in terms.items() if k in ("official", "foreground", "offset")
        }
        grade = result["loss_paths"]
        if any(v for k, v in grade["official"].items() if k.startswith("og_vote.")) or any(
            v for n in ("foreground", "offset") for k, v in grade[n].items() if k.startswith("og_feedback.")
        ):
            raise ValueError("Unexpected direct geometry/feedback gradient path")
    return result


def run(root, job, smoke, resume):
    setup = setup_at(root, job)
    history, cfg, m_cfg = (setup[k] for k in ("history", "config", "m_config"))
    stage = "smoke" if smoke else "train"
    folder = root / stage / job
    epochs = 2 if smoke else 6
    cid = bound(folder, dict(source=setup["source"], setup=identity(setup), job=job, stage=stage), resume)
    if checked(folder):
        return
    rt, _ = runtime(history)
    from checkpoint import restore, rng, save, seed, state
    from models import integration
    from .official_baseline_train import rng_id

    if rt.env != setup["runtime"]:
        raise ValueError("Native environment differs from the archived matched run")
    check_config(rt, history["m1"])
    set_weights(rt, history["s1"], history["s1_sha256"])
    seed(cfg["seed"])
    model = rt.model
    data, sampler = dataset(rt, history, cfg, True)
    if sampler != setup["sampling"]:
        raise ValueError("Historical T2 AST identity differs")
    if smoke:
        data.indices = cfg["smoke_indices"]
    shared = identity(tensor_hashes(model))
    rng_sha = rng_id(rng())
    template = deepcopy(model) if smoke else model
    scope, active = register(model, job, cfg, m_cfg)
    if rng_id(rng()) != rng_sha:
        raise ValueError("J module construction altered global random states")
    initial = audit_initial(model, setup, template, active, shared, rng_sha)
    model.to(rt.device).requires_grad_(True).train()
    extra = {k: v for k, v in model.named_parameters() if k.startswith("og_")}
    base = [v for k, v in model.named_parameters() if k not in extra]
    optimizer_cfg = rt.hypes["optimizer"]
    if optimizer_cfg != setup["optimizer"] or optimizer_cfg["core_method"] != "Adam":
        raise ValueError("Historical Adam options differ")
    opt = torch.optim.Adam([dict(params=base, lr=cfg["learning_rate"]),
                            dict(params=list(extra.values()), lr=cfg["module_learning_rate"])],
                           **optimizer_cfg["args"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    criterion = integration.GsprOfficialLoss(rt.hypes["loss"]["args"]).to(rt.device)
    families = groups(model)
    rows = epochs_on_disk(folder, cid, epochs)
    if rows:
        restore(folder / "epochs" / f"{len(rows):02d}" / "state.pth", model, opt, scheduler, criterion, cid, len(rows))
        template = None
    checks = folder / "BASELINE_EQUIVALENCE_REPORT.json"
    if smoke and rows:
        require(checks, rows[0]["equivalence_sha"])
    for epoch in range(len(rows)+1, epochs+1):
        start = monotonic()
        epoch_dir = folder / "epochs" / f"{epoch:02d}"
        loader = cpu_epoch_sampler(torch, data, cfg, epoch, smoke)
        stream, pairs = sha256(), sha256()
        counts, metrics, sums = Counter(), Counter(), Counter()
        source_sums, probes = {}, {}
        before = {k: v.detach().clone() for k, v in extra.items()}
        rng_before = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        epoch_dir.mkdir(parents=True, exist_ok=True)
        temporary = epoch_dir / "supervision.partial"
        torch.cuda.reset_peak_memory_stats(rt.device)
        with gzip.open(temporary, "wt", encoding="utf8") as raw:
            for step, (native, labels, audit, sides, physical) in enumerate(recorded(loader, epoch_dir), 1):
                inputs = student_input(native, rt.device)
                physical = physical.to(rt.device)
                if smoke and epoch == step == 1:
                    check = initial_parity(model, template, inputs, physical, scope, active, cfg, m_cfg)
                    write(checks, check)
                    template = None
                opt.zero_grad(set_to_none=True)
                targets = {k:v.to(rt.device) for k,v in native["ego"]["label_dict"].items()}
                with Adapter(model, cfg, physical, geometry_scope=scope, feedback_enabled=active) as hook:
                    prediction = model(inputs)
                values, stats = supervision(hook.scenes, sides, cfg, scope)
                official = criterion(prediction, targets, epoch=epoch-1)
                point, _ = point_loss(prediction, labels.to(rt.device))
                terms = dict(official=official, point=cfg["point_weight"]*point,
                             foreground=cfg["foreground_weight"]*values["foreground"],
                             offset=cfg["offset_weight"]*values["offset"])
                loss = sum(terms.values())
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite matched training loss")
                for scene, side in zip(hook.scenes, sides, strict=True):
                    detail = distribution(scene, side, cfg)
                    magnitude = sum(r["focal_sum"] for r in detail["sources"])
                    if magnitude > 0:
                        for r in detail["sources"]:
                            r["frame_focal_share"] = r["focal_sum"] / magnitude
                    for r in detail["sources"]:
                        acc = source_sums.setdefault(f"{r['weather']}:{'ego' if r['ego'] else 'peer'}", Counter())
                        acc.update({k: r[k] for k in ("valid", "positive", "negative", "added_negative", "ignored", "focal_sum")})
                    for target in detail["targets"]:
                        metrics.update(supervised_targets=1, ego_visible=int(target["ego_visible"]),
                                       peer_only=int(not target["ego_visible"]), multi_source=int(len(target["sources"]) > 1),
                                       sparse_targets=int(0 < target["points"] <= 20))
                    raw.write(json.dumps(dict(step=step, **detail), ensure_ascii=False, allow_nan=False) + "\n")
                    metrics.update({f"weather_{w}":side["conditions"].count(w) for w in set(side["conditions"])})
                    metrics.update(multi_vehicle_frames=int(len(side["rosters"]) > 1),
                                   single_vehicle_frames=int(len(side["rosters"]) == 1))
                    pairs.update(bytes.fromhex(side["pair_hash"]))
                if smoke or (epoch in (1, 6) and step in setup["settings"]["probe_steps"]):
                    probes[str(step)] = source_probes(terms, hook.scenes, sides, cfg, scope, families, smoke)
                loss.backward()
                if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                    raise ValueError("Nonfinite gradient")
                opt.step()
                stream.update(bytes.fromhex(audit["batch"]))
                counts.update(steps=1, frames=len(sides), **{k:audit[k] for k in ("retained","added","unknown","fallback")})
                metrics.update(stats)
                sums.update({k:float(v.detach()) for k,v in terms.items()})
                sums.update(total=float(loss.detach()), regularizer_already_in_official=float(original_regularizer(prediction).detach()))
                if step == 1 or step % 25 == 0 or step == len(loader):
                    write(folder / "TRAINING_STATUS.json", dict(epoch=epoch, step=step, epochs=epochs, last_committed=len(rows)))
                    print(f"{job} {stage} epoch {epoch}/{epochs} batch {step}/{len(loader)}", flush=True)
                del prediction, terms, hook, loss, values, official, point
        os.replace(temporary, epoch_dir / "supervision.jsonl.gz")
        expected = 4 if smoke else 1010
        if (counts["steps"] != expected or counts["frames"] != expected*8 or not metrics["center_errors"]
                or not metrics["fg_positive"] or not metrics["multi_vehicle_frames"]
                or not all(metrics[f"weather_{w}"] for w in ("clean","fog","snow"))):
            raise ValueError(f"Matched training/label coverage failed: {counts}, {metrics}")
        if smoke and not metrics["sparse_targets"]:
            raise ValueError("Smoke did not cover sparse physical targets")
        if not smoke and (stream.hexdigest() != setup["refs"]["M0"]["inputs"][epoch-1]
                          or pairs.hexdigest() != setup["refs"]["R4"]["pairs"][epoch-1]):
            raise ValueError(f"Student or audit-only clean pairing diverged from history in epoch {epoch}")
        updates = {k: float((p.detach()-before[k]).abs().max()) for k,p in extra.items()}
        if smoke:
            paths = [p["loss_paths"] for p in probes.values()]
            for name in ("foreground","offset"):
                for family in ("backbone","gspr", "og_vote."+name):
                    if not any(d[name].get(family, 0) > 0 for d in paths):
                        raise ValueError(f"Missing smoke gradient {name} -> {family}")
            if active and not any(any(v > 0 for k,v in d["official"].items() if k.startswith("og_feedback.")) for d in paths):
                raise ValueError("Detection gradient did not reach M1 Feedback")
            if scope == "all" and not all(any(p["peer"][family] > 0 for p in probes.values()) for family in ("backbone","gspr")):
                raise ValueError("Neighbor geometry did not reach shared features")
        if not all(any(v > 0 for k,v in updates.items() if k.startswith(prefix))
                   for prefix in ("og_vote.encoder", "og_vote.foreground", "og_vote.offset") + (("og_feedback.",) if active else ())):
            raise ValueError("Enabled module did not update")
        rates = [float(g["lr"]) for g in opt.param_groups]
        scheduler.step()
        save(epoch_dir / "weights.pth", model.state_dict())
        save(epoch_dir / "state.pth", state(model, opt, scheduler, criterion, epoch, cid))
        if smoke:
            model.eval()
            with torch.no_grad():
                with Adapter(model, cfg, physical, feedback_enabled=active):
                    ref = {k:v.clone() for k,v in model(inputs).items() if k in ("psm","rm")}
                restore(epoch_dir / "state.pth", model, opt, scheduler, criterion, cid, epoch)
                with Adapter(model, cfg, physical, feedback_enabled=active):
                    got = model(inputs)
            for k,v in ref.items():
                torch.testing.assert_close(v, got[k], atol=0, rtol=0)
            model.train()
            del ref, got
        names = ("weights.pth","state.pth","samples.jsonl.gz","supervision.jsonl.gz")
        row = dict(contract=cid, epoch=epoch, counts=counts, stats=metrics, input_sha=stream.hexdigest(),
                   pair_sha=pairs.hexdigest(), loader_rng_cpu_before=rng_before, learning_rates=rates,
                   losses={k:v/expected for k,v in sums.items()}, parameter_update=updates, source=source_sums,
                   gradients=probes, seconds=monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated(rt.device),
                   hashes={n:digest(epoch_dir/n) for n in names})
        if smoke:
            row["equivalence_sha"] = digest(checks)
        write(epoch_dir / "EPOCH.json", row)
        rows.append(row)
    require(history["s1"], history["s1_sha256"])
    reports = {
        "TRAINING_LOSS_REPORT.json":dict(job=job, initial=initial, epochs=rows, scope=scope, feedback=active,
                                       base_parameters=sum(p.numel() for p in base), extra_parameters=sum(p.numel() for p in extra.values())),
        "SHARED_INITIALIZATION_AUDIT.json":initial,
        "SUPERVISION_SOURCE_REPORT.json":[r["source"] for r in rows],
        "SUPERVISION_TARGET_BALANCE_REPORT.json":[dict(epoch=r["epoch"], counts=r["stats"],
                                                       detail=f"epochs/{r['epoch']:02d}/supervision.jsonl.gz") for r in rows],
        "PARAMETER_UPDATE_REPORT.json":[r["parameter_update"] for r in rows],
        "SOURCE_GRADIENT_REPORT.json":[r["gradients"] for r in rows],
        "GRADIENT_PATH_REPORT.json":[r["gradients"] for r in rows],
    }
    if smoke:
        reports["SMOKE_TEST_REPORT.json"] = dict(restored_exact=True, epochs=epochs, parity=read(checks))
    for name,value in reports.items():
        write(folder/name, value)
    seal(folder, cid, [*reports, *([checks.name] if smoke else []),
                       *(f"epochs/{r['epoch']:02d}/{n}" for r in rows for n in (*r["hashes"], "EPOCH.json"))])
