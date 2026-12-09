"""Bind historical experiment evidence and independent 20-epoch asset scope."""
import os
from pathlib import Path

from gspr_elga_mecc_diagnostics.preflight import historic
from gspr_stage2_supervision_validation.preflight import train_manifest

from .common import HERE, REPO, bound, checked, digest, identity, protect, read, require, seal, source_id, write


def ready(root, label, result, resume, reports):
    folder = root / "preflight" / label
    cid = bound(folder, result, resume)
    if not checked(folder):
        for name, data in reports.items():
            write(folder / name, data)
        seal(folder, cid, reports)
    print(f"PASS preflight {label} contract={cid}", flush=True)


def matched(root, m03, attr, resume):
    pin = read(REPO / "gspr_elga_mecc_diagnostics/config.json")
    if not all(checked(p) for p in (m03 / "historical", m03 / "preflight", attr / "preflight")):
        raise ValueError("Committed historical M0/M1 and R4 contracts are required")
    history = read(m03 / "historical/PREFLIGHT.json")
    m, a = (read(p / "preflight/RUN_CONTRACT.json") for p in (m03, attr))
    index = read(attr / "REPORT_INDEX.json")
    if (m["source"] != pin["m03_source"] or a["source"] != pin["attribution_source"]
            or m["history"] != identity(history) or a["history"] != history
            or a["base_run"] != identity(m) or a["runtime"] != m["runtime"]
            or index["contract"] != identity(a) or index["source"] != a["source"]
            or a["optimizer"] != m["optimizer"] or a["sampling"] != m["sampling"]):
        raise ValueError("Historical training contracts are not the matched M0/M1/R4 runs")
    cfg = a["config"]
    settings = read(HERE / "config.json")
    expected = dict(seed=settings["seed"], epochs=6, workers=16, batch_size=8, smoke_frames=32, stride=2,
                    height=100, width=352, origin_xy=[-140.8, -40.0], step_xy=[0.8, 0.8], offset_m=3.0,
                    learning_rate=0.0002, module_learning_rate=0.002, recipe="T2", draw_order=settings["draw_order"],
                    point_weight=0.1, foreground_weight=0.1, offset_weight=0.5)
    if any(cfg[k] != v or m["config"][k] != v for k, v in expected.items()):
        raise ValueError("Historical six-epoch hyperparameters or grid changed")
    if any(cfg[k] != m["config"][k] for k in ("initial_gain", "foreground_prior", "smoke_indices")):
        raise ValueError("Historical initialization or smoke samples changed")
    if a["s1"] != dict(path=history["s1"], sha=history["s1_sha256"], epoch=3) or type(cfg.get("geometry_seed_offset")) is not int:
        raise ValueError("Expected the calibrated R4 initialization and S1 epoch 3")
    protect(root, [history["s1"], history["train"], *history["paths"].values()])
    require(Path(history["s1"]), history["s1_sha256"])
    require(Path(history["train_audit"]), history["train_audit_sha256"])
    require(Path(history["train"]) / "manifest.json", a["train_manifest_sha"])
    refs = {}
    for name, old_root, contract, bind in (("M0", m03, m, None), ("M1", m03, m, None), ("R4", attr, a, index)):
        ref = historic(old_root, name, contract, contract["source"], history["frames"], history["fixed"], bind)
        if ref["weight"] != pin["checkpoint_epoch6"][name]:
            raise ValueError(f"Pinned historical epoch-6 checkpoint changed: {name}")
        folder = old_root / "train" / name
        record = read(folder / "TRAINING_LOSS_REPORT.json")
        if [r["epoch"] for r in record["epochs"]] != list(range(1, 7)) or any(
            r["counts"]["steps"] != 1010 or r["counts"]["frames"] != 8080 for r in record["epochs"]
        ):
            raise ValueError(f"Historical epoch schedule differs: {name}")
        ref.update(train=str(folder), summary_sha=digest(folder / "TRAINING_LOSS_REPORT.json"),
                   initial=record["initial"], inputs=[r["input_sha"] for r in record["epochs"]],
                   pairs=[r["pair_sha"] for r in record["epochs"]] if name == "R4" else None)
        refs[name] = ref
    full = refs["R4"]["scopes"]["full6"]["frames"]
    if len({r[0] for r in full}) != 6 or any(r["scopes"]["full6"]["frames"] != full for r in refs.values()):
        raise ValueError("Expected identical six-scene rosters")
    if len({tuple(ref["inputs"]) for ref in refs.values()}) != 1:
        raise ValueError("Historical student streams disagree")
    result = dict(source=source_id(), history=history, refs=refs, config=cfg, m_config=m["config"],
                  settings=settings, runtime=a["runtime"], optimizer=a["optimizer"], sampling=a["sampling"],
                  full=full, pilot=history["frames"], s1=a["s1"])
    ready(root, "matched", result, resume, {
        "RUN_CONTRACT.json": result,
        "CHECKPOINT_IDENTITY.json": {"S1": a["s1"], **{k: r["weight"] for k, r in refs.items()}},
        "SOURCE_SHA256.json": read(HERE / "SOURCE_SHA256.json"),
    })
    write(root / "RUN_CONTRACT.json", result)
    write(root / "CHECKPOINT_IDENTITY.json", read(root / "preflight/matched/CHECKPOINT_IDENTITY.json"))


def training_inventory(root, historical):
    audit = Path(historical["train_audit"])
    require(audit, historical["train_audit_sha256"])
    data = read(audit)
    train = Path(historical["train"])
    require(train / "manifest.json", data["manifest_sha256"])
    manifest = train_manifest(train, False)
    if data["status"] != "verified" or set(data["green_levels"]) != {"clean", "fog", "snow"}:
        raise ValueError("J0 requires a verified three-weather Train label inventory")
    all_files = {r["relative"]: r["sha256"] for r in manifest["files"]}
    from pathlib import PurePosixPath
    lidar = [n for n in all_files if n.endswith(".pcd") and "_" not in PurePosixPath(n).stem]
    if not lidar or any(n[:-4]+suffix+".pcd" not in all_files for n in lidar
                       for suffix in ("_fog_0.060", "_snow_2.5_2.0")):
        raise ValueError("Incomplete T2 weather file pairs in accepted Train manifest")
    files = {n: all_files[n] for n in lidar}
    for n in lidar:
        for suffix in ("_fog_0.060", "_snow_2.5_2.0"):
            rel = n[:-4]+suffix+".pcd"
            files[rel] = all_files[rel]
    for n in files:
        if not (train / "train" / n).is_file():
            raise FileNotFoundError(f"Required T2 input is absent: {n}")
    protect(root, [train, audit])
    return dict(manifest_sha=data["manifest_sha256"], manifest_identity=manifest["identity"],
                lidar_files=len(files), lidar_identity=identity(files), train_audit_sha=digest(audit))


def official(root, m03, resume):
    from gspr_context_propagation_a7.common import paths as native_paths

    optional = Path(os.environ.get("J_J0_INPUTS", m03 / "historical/PREFLIGHT.json"))
    historical = read(optional)
    if "J_J0_INPUTS" not in os.environ and not checked(m03 / "historical"):
        raise ValueError("Missing sealed M03 historical input manifest or explicit J_J0_INPUTS")
    h = {k: historical[k] for k in ("train", "train_audit", "train_audit_sha256")}
    h["paths"] = historical.get("paths") or {k: str(p) for k, p in native_paths().items() if k != "output"}
    protect(root, h["paths"].values())
    a7 = read(REPO / "gspr_context_propagation_a7/config.json")
    require(Path(h["paths"]["yaml"]), a7["yaml_sha256"])
    upstream = read(REPO / "v2xr_official_repro/UPSTREAM.json")
    key = "opencood/hypes_yaml/V2X-R/LiDAR/V2XR_attfuse.yaml"
    official = Path(h["paths"]["runtime"]) / key
    require(official, upstream["files"][key])
    common = read(HERE / "FINAL_20E_COMMON_CONTRACT.json")
    settings = read(REPO / "gspr_e01/settings.json")
    if settings["draw_order"]["T2"] != common["draw_order"] or settings["recipes"]["T2"] != [3, 2, 2]:
        raise ValueError("Official baseline T2 sampler differs")
    audit = Path(h["paths"]["audit"])
    fixed = read(REPO / "v2xr_protocol_audit/EVIDENCE.json")["d1b_artifacts"]
    for k, sha in fixed.items():
        require(audit / k, sha)
    require(audit / "per_frame.jsonl", a7["gt_frame_sha256"])
    result = dict(source=source_id(), history=h, config=common, train=training_inventory(root, h),
                  upstream=upstream, yaml=str(official), fixed=fixed | {"per_frame.jsonl":a7["gt_frame_sha256"]},
                  sampler_sha=digest(REPO / "gspr_e01/adapters.py"))
    ready(root, "J0", result, resume, {"RUN_CONTRACT.json": result})
