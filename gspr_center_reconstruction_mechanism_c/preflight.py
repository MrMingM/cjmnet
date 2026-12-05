"""Authenticate the existing six-epoch run without opening an accelerator."""
from pathlib import Path

from gspr_joint_degradation_diagnostics.common import checked_complete
from gspr_observation_guided_center_reconstruction.common import source_id as historical_source

from .common import HERE, bound, checked, digest, identity, protect, read, require, seal, source_id, write


def run(out, old, resume):
    cfg = read(HERE / "config.json")
    code = source_id()
    if historical_source() != cfg["historical_source"]:
        raise ValueError("Find the exact M0–M3 source version before running this diagnostic")
    archived = read(old / "SOURCE_SHA256.json")
    if identity(archived) != cfg["historical_source"]:
        raise ValueError("Historical source manifest differs")
    for name in ("historical", "preflight"):
        if not checked(old / name):
            raise ValueError(f"Unsealed historical {name}: {old}")
    history = read(old / "historical/PREFLIGHT.json")
    setup = read(old / "preflight/RUN_CONTRACT.json")
    pre = read(old / "preflight/PREFLIGHT_REPORT.json")
    paired = read(old / "preflight/PAIRED_CLEAN_DATA_AUDIT.json")
    initial = read(old / "preflight/CHECKPOINT_IDENTITY.json")
    model_cfg = setup["config"]
    protect(out, [history["train"], history["s1"], *history["paths"].values()])
    if (
        history["code"] != cfg["historical_source"]
        or setup["source"] != history["code"]
        or setup["history"] != identity(history)
        or setup["epochs_primary"] != 6
        or model_cfg != pre["locked_config"]
        or model_cfg["strong_quality"] != 0.65
        or len(model_cfg["channel_scale"]) != 64
        or len(history["frames"]) != cfg["frames"]
        or len(set(map(tuple, history["frames"]))) != cfg["frames"]
        or len({k[0] for k in history["frames"]}) != cfg["scenes"]
        or len(paired["pairs"]) != model_cfg["calibration_frames"]
        or not paired["student_rng_equal"]
        or any(initial[k] != history[k] for k in initial)
    ):
        raise ValueError("Historical calibration, teacher, or Pilot cohort contract differs")
    s1 = Path(history["s1"]).resolve(strict=True)
    # The source checkpoint is the selected third epoch of the sealed P4b/S1 pilot.
    p4 = next((p for p in s1.parents if p.name == "p4b_S1"), None)
    if p4 is None:
        raise ValueError("S1 checkpoint is outside its historical p4b_S1 folder")
    require(p4 / "COMPLETE.json", history["s1_training"])
    require(s1, history["s1_sha256"])
    selection = read(p4 / "TRAINING_LOSS_REPORT.json")
    if (
        selection["selected_epoch"] != 3
        or selection["variant"] != "S1"
        or (p4 / selection["weight"]).resolve() != s1
        or selection["weight_sha256"] != history["s1_sha256"]
    ):
        raise ValueError("Teacher is not the historical selected S1 epoch 3")
    require(Path(history["train_audit"]), history["train_audit_sha256"])
    weights, pilot = {}, {}
    for variant in ("M2", "M3"):
        folder = old / "train" / variant
        completion = checked(folder)
        if not completion:
            raise ValueError(f"Missing checkpoint receipt {variant}")
        training = read(folder / "CONTRACT.json")
        summary = read(folder / "TRAINING_LOSS_REPORT.json")
        epoch = read(folder / "epochs/06/EPOCH.json")
        checkpoint = folder / "epochs/06/weights.pth"
        sha = epoch["hashes"]["weights.pth"]
        if (
            training["request"]["source"] != setup["source"]
            or training["request"]["setup"] != identity(setup)
            or training["request"]["variant"] != variant
            or summary["variant"] != variant
            or epoch["epoch"] != 6
            or epoch["contract"] != training["id"]
            or summary["epochs"][-1] != epoch
            or completion["outputs"]["epochs/06/weights.pth"] != sha
        ):
            raise ValueError(f"Checkpoint identity differs for {variant}")
        require(checkpoint, sha)
        weights[variant] = dict(path=str(checkpoint), sha=sha, epoch=6, training=training["id"])
        score_dir = old / "evaluation" / variant / "pilot6"
        score_seal = checked_complete(score_dir)
        receipt = read(score_dir / "CONTRACT.json")
        request = receipt["request"]
        for name, actual, expected in (
            ("variant", request["variant"], variant),
            ("epoch", request["epoch"], 6),
            ("scope", request["scope"], "pilot"),
            ("frames", request["frames"], history["frames"]),
            ("fixed", request["fixed"], history["fixed"]),
            ("source", request["code"], setup["source"]),
            ("weights", request["weight"], sha),
            ("setup", request["setup"], identity(setup)),
        ):
            if actual != expected:
                raise ValueError(f"{variant} historical baseline {name} differs")
        index = read(score_dir / "RESULT_INDEX.json")
        if list(sorted(index)) != [f"{i:04}.json" for i in range(1, cfg["frames"] + 1)]:
            raise ValueError(f"Historical frame index incomplete for {variant}")
        pilot[variant] = dict(
            folder=str(score_dir), contract=receipt["id"], index=score_seal["outputs"]["RESULT_INDEX.json"]
        )
    request = dict(
        diagnostic_source=code,
        historical_source=cfg["historical_source"],
        config=cfg,
        model_config=model_cfg,
        historical_run=identity(setup),
        checkpoint=weights,
        baseline=pilot,
        teacher=dict(path=str(s1), sha=history["s1_sha256"], epoch=3),
        frame_sha256=identity(history["frames"]),
        history=history,
        historical_root=str(old),
        calibration_audit=digest(old / "preflight/PAIRED_CLEAN_DATA_AUDIT.json"),
    )
    target = out / "preflight"
    bind = bound(target, request, resume)
    if not checked(target):
        write(target / "RUN_CONTRACT.json", request)
        write(target / "CHECKPOINT_IDENTITY.json", weights | {"teacher": request["teacher"]})
        write(target / "SOURCE_SHA256.json", read(HERE / "SOURCE_SHA256.json"))
        seal(target, bind, ["RUN_CONTRACT.json", "CHECKPOINT_IDENTITY.json", "SOURCE_SHA256.json"])
    return request
