"""Authenticate the already completed R2 and M0 contracts and their fixed cohorts."""
from pathlib import Path

from gspr_center_reconstruction_mechanism_c.common import source_id as c_source
from gspr_center_reconstruction_r0r3.common import source_id as r_source
from gspr_center_reconstruction_r0r3.preflight import SCOPES, evaluated
from gspr_observation_guided_center_reconstruction.common import source_id as m_source

from .common import HERE, bound, checked, digest, identity, protect, read, require, seal, source_id, write


def run(root, prior, m03, resume):
    cfg = read(HERE / "config.json")
    if (m_source(), c_source(), r_source()) != tuple(
        cfg[k] for k in ("m03_source", "c14_source", "r03_source")
    ):
        raise ValueError("Deploy pinned M0–M3, C1–C4 and R0–R3 sources")
    if not checked(prior / "preflight") or not checked(m03 / "preflight"):
        raise ValueError("Missing sealed historical preflight")
    old = read(prior / "preflight/RUN_CONTRACT.json")
    m = read(m03 / "preflight/RUN_CONTRACT.json")
    history = old["history"]
    historical_index = read(prior / "REPORT_INDEX.json")
    require(prior / "preflight/RUN_CONTRACT.json", digest(prior / "RUN_CONTRACT.json"))
    if (
        old["source"] != cfg["r03_source"]
        or m["source"] != cfg["m03_source"]
        or historical_index["source"] != cfg["r03_source"]
        or historical_index["contract"] != identity(old)
        or old["historical_setup"] != identity(m)
        or m["history"] != identity(history)
        or old["sampling"] != m["sampling"]
        or old["optimizer"] != m["optimizer"]
        or old["runtime"] != m["runtime"]
        or old["activation_ramp"] != [0, 0.5, 1, 1, 1, 1]
        or any(old["config"][k] != v for k, v in m["config"].items())
    ):
        raise ValueError("Historical calibration or fairness contract differs")
    historical = old["config"]
    fixed = dict(
        epsilon=0.0001,
        strong_quality=0.65,
        offset_m=3.0,
        seed=20261017,
        epochs=6,
        batch_size=8,
        learning_rate=0.0002,
        module_learning_rate=0.002,
        point_weight=0.1,
        foreground_weight=0.1,
        offset_weight=0.5,
        reconstruction_weight=0.1,
        draw_order=["fog", "fog", "snow", "snow", "clean", "clean", "clean"],
    )
    if any(historical[k] != v for k, v in fixed.items()) or len(historical["channel_scale"]) != 64:
        raise ValueError("Pinned reconstruction and training options differ")
    if len(history["frames"]) != 180 or len({r[0] for r in history["frames"]}) != 6:
        raise ValueError("Historical Pilot frames differ")
    protect(root, [history["train"], history["s1"], *history["paths"].values()])
    s1 = old["parents"]["s1"]
    if s1 != dict(path=history["s1"], sha=history["s1_sha256"], epoch=3):
        raise ValueError("Expected the original S1 third-epoch teacher")
    require(Path(s1["path"]), s1["sha"])
    require(Path(history["train_audit"]), history["train_audit_sha256"])
    require(Path(history["train"]) / "manifest.json", old["train_manifest_sha"])
    paired = read(prior / "preflight/PAIRED_CLEAN_DATA_AUDIT.json")
    if not paired["student_rng_equal"] or len(paired["pairs"]) != 32:
        raise ValueError("Archived paired training calibration did not pass")
    refs = {}
    for variant, base, source, setup in (
        ("M0", m03, cfg["m03_source"], identity(m)),
        ("R2", prior, cfg["r03_source"], identity(old)),
    ):
        f = base / "train" / variant
        c = checked(f)
        if not c or read(f / "CONTRACT.json")["request"] != dict(
            source=source, setup=setup, variant=variant, stage="train"
        ):
            raise ValueError(f"Historical training contract does not match for {variant}")
        summary = read(f / "TRAINING_LOSS_REPORT.json")
        if [r["epoch"] for r in summary["epochs"]] != list(range(1, 7)) or any(
            r["counts"]["steps"] != 1010 or r["counts"]["frames"] != 8080 for r in summary["epochs"]
        ):
            raise ValueError(f"Incomplete historical training receipts {variant}")
        sha = summary["epochs"][-1]["hashes"]["weights.pth"]
        weight = f / "epochs/06/weights.pth"
        if c["outputs"]["epochs/06/weights.pth"] != sha or (
            variant == "R2" and historical_index["checkpoint"]["R2"] != sha
        ):
            raise ValueError(f"Historical weight differs: {variant}")
        require(weight, sha)
        refs[variant] = dict(
            source=source,
            weight=sha,
            checkpoint=str(weight),
            train=str(f),
            summary_sha=digest(f / "TRAINING_LOSS_REPORT.json"),
            scopes={
                s: evaluated(
                    base / "evaluation" / variant / s,
                    variant,
                    s,
                    history,
                    summary["epochs"][int(s[-1]) - 1]["hashes"]["weights.pth"],
                    source,
                    setup,
                )
                for s in SCOPES
            },
        )
    for s in SCOPES:
        if refs["M0"]["scopes"][s]["frames"] != refs["R2"]["scopes"][s]["frames"]:
            raise ValueError(f"Historical M0 and R2 evaluation frames differ: {s}")
    result = dict(
        source=source_id(),
        history=history,
        config=historical | cfg,
        refs=refs,
        s1=s1,
        runtime=old["runtime"],
        sampling=old["sampling"],
        optimizer=old["optimizer"],
        activation_ramp=old["activation_ramp"],
        train_manifest_sha=old["train_manifest_sha"],
        previous_run=identity(old),
        base_run=identity(m),
        historical_outputs=dict(R03=str(prior), M03=str(m03)),
    )
    folder = root / "preflight"
    contract = bound(folder, result, resume)
    if not checked(folder):
        files = {
            "RUN_CONTRACT.json": result,
            "SOURCE_SHA256.json": read(HERE / "SOURCE_SHA256.json"),
            "CHECKPOINT_IDENTITY.json": dict(
                S1=s1, **{v: {"sha": x["weight"], "path": x["checkpoint"], "epoch": 6} for v, x in refs.items()}
            ),
            "PAIRED_CLEAN_DATA_AUDIT.json": paired,
        }
        for name, data in files.items():
            write(folder / name, data)
            write(root / name, data)
        seal(folder, contract, files)
    print("PASS historical source, S1/R2/M0 weights and fixed cohort", flush=True)
    return result
