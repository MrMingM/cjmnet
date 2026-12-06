"""Reuse authenticated calibration and sealed M0/M2/C2 history, with no sampling changes."""
from pathlib import Path

from gspr_center_reconstruction_mechanism_c.common import source_id as c_source
from gspr_joint_degradation_diagnostics.common import checked_complete
from gspr_observation_guided_center_reconstruction.common import source_id as m_source

from .common import HERE, bound, checked, digest, identity, protect, read, require, seal, source_id, write

SCOPES = ("pilot3", "pilot6", "full6")


def evaluated(folder, variant, scope, cfg, weight, source, setup):
    info = checked_complete(folder)
    contract = read(folder / "CONTRACT.json")
    index = read(folder / "RESULT_INDEX.json")
    req = contract["request"]
    expected = 829 if scope == "full6" else 180
    if (
        req["variant"] != variant
        or req["code"] != source
        or req.get("setup") != setup
        or req["weight"] != weight
        or req["scope"] != scope[:-1]
        or req["epoch"] != int(scope[-1])
        or len(req["frames"]) != expected
        or len(index) != expected
        or req["fixed"] != cfg["fixed"]
        or (scope != "full6" and req["frames"] != cfg["frames"])
    ):
        raise ValueError(f"Historical scoring or receipt identity differs: {folder}")
    return dict(
        path=str(folder),
        index=info["outputs"]["RESULT_INDEX.json"],
        contract=contract["id"],
        frames=identity(req["frames"]),
        weight=weight,
    )


def run(root, old, c14, resume):
    settings = read(HERE / "config.json")
    if m_source() != settings["m03_source"] or c_source() != settings["c14_source"]:
        raise ValueError("Install the original M0–M3 and C1–C4 sources before this run")
    for f in ("historical", "preflight"):
        if not checked(old / f):
            raise ValueError(f"Missing previously sealed M0–M3 {f}: {old}")
    history = read(old / "historical/PREFLIGHT.json")
    old_setup = read(old / "preflight/RUN_CONTRACT.json")
    calibrated = old_setup["config"]
    if identity(read(old / "SOURCE_SHA256.json")) != settings["m03_source"]:
        raise ValueError("Historical source differs from the deployed model")
    protect(root, [history["s1"], history["train"], *history["paths"].values()])
    expected = dict(
        seed=20261017,
        epochs=6,
        batch_size=8,
        workers=16,
        learning_rate=0.0002,
        module_learning_rate=0.002,
        recipe="T2",
        point_weight=0.1,
        foreground_weight=0.1,
        offset_weight=0.5,
        reconstruction_weight=0.1,
        strong_quality=0.65,
        offset_m=3.0,
        initial_gain=0.25,
        draw_order=["fog", "fog", "snow", "snow", "clean", "clean", "clean"],
    )
    locked = read(old / "preflight/PREFLIGHT_REPORT.json")["locked_config"]
    if (
        any(calibrated[k] != v for k, v in expected.items())
        or calibrated != locked
        or old_setup["source"] != settings["m03_source"]
        or old_setup["history"] != identity(history)
        or len(calibrated["channel_scale"]) != 64
        or old_setup["activation_ramp"] != [0, 0.5, 1, 1, 1, 1]
        or old_setup["epochs_primary"] != 6
        or old_setup["draw_order"] != expected["draw_order"]
        or len(history["frames"]) != 180
        or len(set(map(tuple, history["frames"]))) != 180
        or len({row[0] for row in history["frames"]}) != 6
    ):
        raise ValueError("Historical optimizer, calibration or cohort contract changed")
    checkpoints = dict(s1=dict(path=history["s1"], sha=history["s1_sha256"], epoch=3))
    require(Path(history["s1"]), history["s1_sha256"])
    require(Path(history["train_audit"]), history["train_audit_sha256"])
    labels = read(Path(history["train_audit"]))
    require(Path(history["train"]) / "manifest.json", labels["manifest_sha256"])
    scales = read(old / "preflight/PAIRED_CLEAN_DATA_AUDIT.json")
    if len(scales["pairs"]) != 32 or not scales["student_rng_equal"]:
        raise ValueError("Expected the verified 32 historical paired calibration samples")
    historic = {}
    for v in ("M0", "M2"):
        train = old / "train" / v
        archive = checked(train)
        if not archive:
            raise ValueError(f"Unsealed historical reference: {train}")
        t_request = read(train / "CONTRACT.json")["request"]
        training = read(train / "TRAINING_LOSS_REPORT.json")
        if t_request != dict(
            source=settings["m03_source"], setup=identity(old_setup), variant=v, stage="train"
        ):
            raise ValueError(f"Historical matched optimizer/data contract differs: {v}")
        if [x["epoch"] for x in training["epochs"]] != list(range(1, 7)) or any(
            x["counts"]["steps"] != 1010 or x["counts"]["frames"] != 8080 for x in training["epochs"]
        ):
            raise ValueError(f"Historical training receipts incomplete: {v}")
        ck = train / "epochs/06/weights.pth"
        sha = archive["outputs"]["epochs/06/weights.pth"]
        if training["epochs"][-1]["hashes"]["weights.pth"] != sha:
            raise ValueError(f"Historical epoch 6 weight differs: {v}")
        checkpoints[v] = dict(path=str(ck), sha=sha, epoch=6)
        historic[v] = dict(
            train=str(train),
            summary_sha=digest(train / "TRAINING_LOSS_REPORT.json"),
            scopes={
                s: evaluated(
                    old / "evaluation" / v / s,
                    v,
                    s,
                    history,
                    training["epochs"][int(s[-1]) - 1]["hashes"]["weights.pth"],
                    settings["m03_source"],
                    identity(old_setup),
                )
                for s in SCOPES
            },
        )
    for s in SCOPES:
        if historic["M0"]["scopes"][s]["frames"] != historic["M2"]["scopes"][s]["frames"]:
            raise ValueError(f"Historical frames differ between M0 and M2: {s}")
    if not checked(c14 / "preflight"):
        raise ValueError("Missing sealed C2 source contract")
    c_setup = read(c14 / "preflight/RUN_CONTRACT.json")
    c_path = c14 / "C2/M2"
    c_complete = checked_complete(c_path)
    c_scope = read(c_path / "CONTRACT.json")
    c_request = c_scope["request"]
    if (
        c_setup["diagnostic_source"] != settings["c14_source"]
        or c_setup["historical_source"] != settings["m03_source"]
        or c_setup["historical_run"] != identity(old_setup)
        or c_setup["model_config"] != calibrated
        or c_request["weight"]["sha"] != checkpoints["M2"]["sha"]
        or c_request["contract"] != identity(c_setup)
        or c_request["code"] != settings["c14_source"]
        or c_request["task"] != "C2"
        or c_request["variant"] != "M2"
        or c_request["smoke"]
        or c_request["frames"] != history["frames"]
    ):
        raise ValueError("Frozen C2-2 receipts differ from the registered M2 and cohort")
    setup = dict(
        source=source_id(),
        m03_source=settings["m03_source"],
        c14_source=settings["c14_source"],
        historical_setup=identity(old_setup),
        sampling=old_setup["sampling"],
        runtime=old_setup["runtime"],
        optimizer=old_setup["optimizer"],
        activation_ramp=old_setup["activation_ramp"],
        config=calibrated | settings,
        history=history,
        parents=checkpoints,
        historic=historic,
        c2=dict(path=str(c_path), index=c_complete["outputs"]["RESULT_INDEX.json"], contract=c_scope["id"]),
        train_manifest_sha=labels["manifest_sha256"],
    )
    folder = root / "preflight"
    contract = bound(folder, setup, resume)
    if not checked(folder):
        writes = {
            "RUN_CONTRACT.json": setup,
            "CHECKPOINT_IDENTITY.json": checkpoints,
            "SOURCE_SHA256.json": read(HERE / "SOURCE_SHA256.json"),
            "PAIRED_CLEAN_DATA_AUDIT.json": scales,
        }
        for name, value in writes.items():
            write(folder / name, value)
        seal(folder, contract, writes)
        for name, value in writes.items():
            write(root / name, value)
    print("PASS shared preflight, historical S1/M0/M2, C2 and fixed data contracts", flush=True)
    return setup
