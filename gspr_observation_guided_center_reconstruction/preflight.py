"""Train-only calibration, binding of historical weights, and GPU operator validation."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from gspr_evidential_geometry_cooperation.preflight import completed, runtime
from gspr_stage2_supervision_validation.checkpoint_audit import check_config, set_weights

from .adapter import Adapter
from .common import (
    HERE,
    REPO,
    bound,
    checked,
    digest,
    identity,
    protect,
    read,
    require,
    seal,
    source_id,
    student_input,
    write,
)
from .operators import bilinear_vote
from .paired_training_dataset import dataset
from .targets import desired_offsets
from .teacher import Teacher


def voting_test(device, method):
    def probe():
        z = torch.tensor([[1.0, 3.0], [2.0, 4.0], [5.0, 1.0]], device=device, requires_grad=True)
        p = torch.tensor([[1.25, 1.5], [1.2, 1.35], [2.2, 0.3]], device=device, requires_grad=True)
        weights = torch.tensor([0.3, 0.8, 0.55], device=device, requires_grad=True)
        v, a = bilinear_vote(z, p, weights, (4, 4), method)
        v.square().sum().backward()
        return [v.detach(), a.detach(), z.grad, weights.grad, p.grad]

    first, second = probe(), probe()
    if any(not torch.equal(x, y) for x, y in zip(first, second)) or any(
        not x.isfinite().all() or not x.abs().any() for x in first
    ):
        raise ValueError(f"Unstable {method} forward/backward")
    return [x.cpu() for x in first]


def operator_contract(device):
    reference = voting_test("cpu", "sorted")
    failed = {}
    for method in ("native", "sorted"):
        try:
            actual = voting_test(device, method)
            for x, y in zip(actual, reference):
                torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-6)
            return dict(
                method=method,
                exact_repeat=True,
                reference="CPU sorted",
                earlier_failures=failed,
                gradient_norms=[float(t.norm()) for t in actual[2:]],
            )
        except (RuntimeError, AssertionError, ValueError) as error:
            failed[method] = str(error)
    raise RuntimeError(f"Both voting implementations failed {failed}")


def geometry(runtime, cfg):
    args = runtime.hypes["model"]["args"]
    stride = runtime.strides[0]
    nx, ny, nz = map(int, args["point_pillar_scatter"]["grid_size"])
    vx, vy = args["voxel_size"][:2]
    cfg.update(
        stride=stride,
        width=nx // stride,
        height=ny // stride,
        step_xy=[float(vx * stride), float(vy * stride)],
        origin_xy=list(map(float, args["lidar_range"][:2])),
    )
    if nz != 1 or (ny, nx, stride) != (200, 704, 2) or cfg["step_xy"] != [0.8, 0.8]:
        raise ValueError("Unexpected projection geometry; review before fitting")
    return cfg


def authenticated_parent(root, p4, cfg, code, resume):
    from gspr_context_propagation_a7.common import paths as official_paths

    pilot = p4 / "pilot"
    fitting = completed(pilot / "p4b_S1")
    summary = read(pilot / "p4b_S1/TRAINING_LOSS_REPORT.json")
    pair = completed(pilot / "pair")
    paired = read(pilot / "pair/TRAIN_PAIR.json")
    evaluated = completed(pilot / "p4c_S1")
    completed(pilot / "source")
    completed(pilot / "preflight")
    historical = read(pilot / "preflight/PREFLIGHT.json")
    audit_file = pilot / "source/TRAIN_SOURCE_LABEL_AUDIT.json"
    audit = read(audit_file)
    sha = summary["weight_sha256"]
    shared = fitting["shared"]
    m1 = historical["models"]["M1"]
    if (
        fitting["variant"] != "S1"
        or summary["variant"] != "S1"
        or summary["selected_epoch"] != 3
        or summary["mode"] != "pilot"
        or summary["shared"] != shared
        or shared["init_model"] != "M1"
        or m1 != shared["init"]
        or m1["weight"]
        != read(REPO / "gspr_stage2_supervision_validation/config.json")["models"]["M1"]["weight"]
        or summary["lambda_used"] != cfg["point_weight"]
        or shared["point_weight"] != summary["lambda_used"]
        or (shared["seed"], shared["batch"], shared["lr"])
        != (cfg["seed"], cfg["batch_size"], cfg["learning_rate"])
        or pair["mode"] != "pilot"
        or paired["status"] != "verified"
        or paired["weights"]["S1"] != sha
        or evaluated["model"] != "S1"
        or evaluated["weight"] != sha
        or len(evaluated["frames"]) != 180
        or len({k[0] for k in evaluated["frames"]}) != 6
        or audit["status"] != "verified"
        or shared["train_manifest"] != audit["manifest_sha256"]
    ):
        raise ValueError(
            "P4 supervised S1, source label audit, matched training or evaluation binding differs"
        )
    weight = (pilot / "p4b_S1" / summary["weight"]).resolve(strict=True)
    train = Path(historical["train_root"]).resolve(strict=True)
    paths = official_paths()
    protect(root, [train, weight, p4, *paths.values()])
    require(weight, sha)
    require(train / "manifest.json", audit["manifest_sha256"])
    parent = dict(
        code=code,
        s1=str(weight),
        s1_sha256=sha,
        s1_training=digest(pilot / "p4b_S1/COMPLETE.json"),
        m1=m1,
        point_weight=summary["lambda_used"],
        frames=evaluated["frames"],
        fixed=evaluated["fixed"],
        official_modules=evaluated["native"],
        train=str(train),
        train_audit=str(audit_file),
        train_audit_sha256=digest(audit_file),
        paths={k: str(v) for k, v in paths.items()},
    )
    folder = root / "historical"
    contract = bound(folder, parent, resume or checked(folder) is not None)
    if not checked(folder):
        write(folder / "PREFLIGHT.json", parent)
        seal(folder, contract, ["PREFLIGHT.json"])
    return parent


def run(root, p4, resume):
    cfg = read(HERE / "config.json")
    code = source_id()
    history = authenticated_parent(root, p4, cfg, code, resume)
    folder = root / "preflight"
    contract = bound(folder, dict(code=code, settings=cfg, parent=identity(history)), resume)
    if checked(folder):
        return
    settings = read(REPO / "gspr_e01/settings.json")
    if (
        settings["draw_order"]["T2"] != cfg["draw_order"]
        or settings["recipes"]["T2"] != [3, 2, 2]
        or cfg["recipe"] != "T2"
    ):
        raise ValueError("Training recipe changed")
    rt, _ = runtime(history)
    from checkpoint import rng, restore_rng, seed

    check_config(rt, history["m1"])
    set_weights(rt, history["s1"], history["s1_sha256"])
    if history["point_weight"] != 0.1:
        raise ValueError("S1 was not the registered point-supervised parent")
    modules = rt.module_audit()
    for name in (
        "point_pillar_intermediate",
        "common_modules.pillar_vfe",
        "common_modules.point_pillar_scatter",
        "common_modules.att_bev_backbone",
        "common_modules.self_attn",
    ):
        key = "opencood.models." + name
        if modules[key] != history["official_modules"][key]:
            raise ValueError("Native LiDAR source differs: " + key)
    cfg = geometry(rt, cfg)
    if rt.model.force_unit_weights or not rt.model.pillar_vfe.use_absolute_xyz:
        raise ValueError("Unexpected GSPR weighting or PFN decoration layout")
    operator = operator_contract(rt.device)
    cfg["voting"] = operator["method"]
    paired, sampler = dataset(rt, history, cfg, True)
    teacher = Teacher(rt.model)
    indices = np.linspace(0, len(paired) - 1, cfg["calibration_frames"], dtype=int)
    quantiles, distances, channels, qualities = {0: [], 1: []}, [], [], []
    evidence, counts = [], Counter()
    cfg["smoke_indices"] = indices.tolist()
    # Prefer a genuine single-CAV Train scene when available in the authenticated inventory.
    manifest = read(Path(history["train"]) / "manifest.json")
    for scene in manifest["scenes"]:
        if len(scene["agents"]) == 1:
            key = (scene["scene"], scene["timestamps"][0])
            actual = paired.traced.keys.index(key)
            if actual not in cfg["smoke_indices"]:
                cfg["smoke_indices"][-1] = actual
            break
    seed(cfg["calibration_seed"])
    original = rt.state_sha()
    for index in indices:
        state = rng()
        sampled = paired[int(index)]
        native, labels, audit, sides, physical = paired.collate([sampled])
        after = rng()
        restore_rng(state)
        paired.paired = False
        basic = paired.collate([paired[int(index)]])
        paired.paired = True
        if audit != basic[2]:
            raise ValueError("Reference reads changed student tensors or GT")
        # Compare next draws from student-only and paired loading, then restore the stream.
        import random

        def draws():
            return (random.random(), float(np.random.rand()), float(torch.rand(())))

        expected = draws()
        restore_rng(after)
        if draws() != expected:
            raise ValueError("Teacher changed student RNG")
        restore_rng(after)
        side = sides[0]
        with torch.no_grad(), Adapter(rt.model, cfg, physical.to(rt.device)) as adapter:
            heads = rt.model(student_input(native, rt.device))
            ev = heads["point_evidence"].float()
            br = ev[..., 0] / (ev.sum(-1) + 2)
            valid = heads["point_valid_mask"]
            r = rt.model.gspr.reliability_floor
            torch.testing.assert_close(
                heads["point_reliability"][valid],
                (r + (1 - r) * (br + 1 / (ev.sum(-1) + 2)))[valid],
                atol=3e-7,
                rtol=3e-7,
            )
            for tag in (0, 1):
                q = br[(labels.to(rt.device) == tag) & valid].cpu().numpy()
                quantiles[tag].extend(q[:: max(1, len(q) // 2048)].tolist())
            if teacher.model.gspr.reliability_floor != r or not torch.isfinite(br).all():
                raise ValueError("Teacher/student evidence contract differs")
            grid = adapter.grid
            qualities.extend(grid[:, 1][grid[:, 0] > 0].cpu().flatten().tolist()[::4])
            ref = teacher(side["clean_ego"])
            if ref is not None:
                torch.testing.assert_close(ref, teacher(side["clean_ego"]), atol=0, rtol=0)
                if ref.shape != adapter.scenes[0]["out"].shape:
                    raise ValueError("Paired spatial tensor sizes differ")
                channels.append(ref.square().mean((1, 2)).cpu().numpy())
        for item in side["student"]:
            ok = item["owner"] >= 0
            ds = desired_offsets(item["cell"][ok], item["owner"][ok], side["boxes"], cfg)
            distances.extend(np.linalg.norm(ds, axis=1).tolist())
        anchors = (
            np.asarray(native["ego"]["anchor_box"])
            if "anchor_box" in native["ego"]
            else paired.traced.native.post_processor.generate_anchor_box()
        )
        anchors = np.asarray(anchors).reshape(cfg["height"], cfg["width"], -1, 7)
        centers = np.asarray(cfg["origin_xy"]) + np.asarray(cfg["step_xy"]) * 0.5
        xx = centers[0] + np.arange(cfg["width"]) * cfg["step_xy"][0]
        yy = centers[1] + np.arange(cfg["height"]) * cfg["step_xy"][1]
        alignment = float(
            max(abs(anchors[:, :, 0, 0] - xx[None]).max(), abs(anchors[:, :, 0, 1] - yy[:, None]).max())
        )
        if alignment > max(cfg["step_xy"]):
            raise ValueError("Anchor coordinate axes or origin disagree with first-scale cells")
        evidence.append(
            dict(
                frame=side["frame"],
                roster=side["rosters"],
                files=side["files"],
                student=audit,
                pair_hash=side["pair_hash"],
                anchor_center_max_difference_m=alignment,
            )
        )
        counts.update(side["conditions"])
    if (
        not distances
        or not channels
        or not all(quantiles.values())
        or set(counts) != {"clean", "fog", "snow"}
    ):
        raise ValueError("Fixed Train calibration subset lacks required observations")
    q = np.asarray(qualities)
    strong = cfg["strong_quality"]
    if min((q >= strong).mean(), (q < strong).mean()) < 0.01:
        strong = float(np.quantile(q, cfg["quality_quantile_fallback"]))
    if not 0 < (q >= strong).mean() < 1:
        raise ValueError("Train quality distribution cannot separate protected and eligible cells")
    cfg.update(
        strong_quality=strong,
        offset_m=max(
            cfg["offset_m"], float(np.ceil(10 * np.quantile(distances, cfg["distance_quantile"])) / 10)
        ),
        channel_scale=np.sqrt(np.mean(channels, axis=0)).clip(0.25, 4).tolist(),
    )
    teacher.verify()
    if rt.state_sha() != original:
        raise ValueError("Train calibration mutated S1")
    files = {
        "RUN_CONTRACT.json": dict(
            config=cfg,
            source=code,
            history=identity(history),
            sampling=sampler,
            runtime=rt.env,
            optimizer=rt.hypes["optimizer"],
            activation_ramp=[0, 0.5, 1, 1, 1, 1],
            draw_order=settings["draw_order"]["T2"],
            epochs_primary=6,
        ),
        "TRAIN_SOURCE_LABEL_AUDIT.json": read(history["train_audit"]),
        "CHECKPOINT_IDENTITY.json": {
            k: history[k] for k in ("s1", "s1_sha256", "s1_training", "train_audit_sha256")
        },
        "VOTING_OPERATOR_TEST.json": operator,
        "PAIRED_CLEAN_DATA_AUDIT.json": dict(pairs=evidence, student_rng_equal=True),
        "PREFLIGHT_REPORT.json": dict(
            train_indices=indices.tolist(),
            weather_counts=counts,
            source=code,
            point_br_quantiles={
                k: np.quantile(v, [0, 0.1, 0.5, 0.9, 1]).tolist() for k, v in quantiles.items()
            },
            center_distance_quantiles_m=np.quantile(distances, [0, 0.5, 0.95, 0.99, 1]).tolist(),
            strong_occupied_fraction=float((q >= strong).mean()),
            reliability_floor=r,
            locked_config=cfg,
        ),
    }
    for name, value in files.items():
        write(folder / name, value)
    seal(folder, contract, files)
