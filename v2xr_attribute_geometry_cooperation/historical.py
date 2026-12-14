"""Validate cross-series comparisons against sealed G training and frame records."""
from v2xr_ctu_failure_diagnostics.common import receipt

from .common import JOBS, WEATHER, checked, historical_root, read, require


def training_audit(root, contract, training):
    short = training["train"]
    smoke = training["smoke"]
    streams = {job: [r["input_sha"] for r in rows] for job, rows in short.items()}
    initials = {job: rows[0]["smoke"]["initial"]["native_outputs"] for job, rows in smoke.items()}
    matched = (len({tuple(v) for v in streams.values()}) <= 1
               and all(v == next(iter(initials.values())) for v in initials.values()))
    if not matched:
        print("I matched training or initial prediction check failed", flush=True)
    selected = None if not matched or not streams else next(iter(streams.values()))
    shared = read(root / "SHARED_INITIALIZATION_AUDIT.json")["I0"]["shared"]
    result = {}
    for job in ("G0", "G3"):
        base = historical_root() / "train" / job
        smoke_dir = historical_root() / "smoke" / job
        status = dict(matched=False, detail="missing_sealed_training_or_smoke", weight=None)
        result[job] = status
        if not (base / "COMPLETE.json").is_file() or not (smoke_dir / "COMPLETE.json").is_file():
            continue
        try:
            seal, request = receipt(base)
            smoke_seal, smoke_request = receipt(smoke_dir)
            name = "TRAINING_HISTORY.json"
            require(base / name, seal["outputs"][name])
            require(smoke_dir / "SMOKE_TEST_REPORT.json", smoke_seal["outputs"]["SMOKE_TEST_REPORT.json"])
            rows = read(base / name)
            historic_initial = read(smoke_dir / "SMOKE_TEST_REPORT.json")[0]["initial"]["native_outputs"]
            cfg = contract["config"]
            thresholds = (cfg["lr_drop_epoch"], cfg["shared_lr"], cfg["extra_lr"])
            drop, shared_lr, extra_lr = thresholds
            expected_lrs = [[lr * (.1 if epoch >= drop else 1) for lr in
                             ([shared_lr] if job == "G0" else [shared_lr, extra_lr])]
                            for epoch in range(1, 7)]
            valid = (
                request["contract"] == smoke_request["contract"] == contract["g_contract"]
                and request["job"] == smoke_request["job"] == job
                and not request["formal"] and not smoke_request["formal"]
                and request["epochs"] == 6 and smoke_request["epochs"] == 2
                and request["hip"] == contract["hip"]
                and request["hash_seed"] == str(cfg["seed"])
                and all(row["initial"]["shared"] == shared and row["updates"] == 1010
                        and row["batch_size"] == 8 and row["data_seed"] == cfg["seed"] + i
                        for i, row in enumerate(rows))
                and [row["epoch"] for row in rows] == list(range(1, 7))
                and all(len(row["lr"]) == len(lrs) and all(abs(a-b) < 1e-12 for a,b in zip(row["lr"], lrs))
                        for row,lrs in zip(rows, expected_lrs, strict=True))
                and selected == [r["input_sha"] for r in rows] and initials
                and historic_initial == next(iter(initials.values()))
                and rows[-1]["hashes"]["weights.pth"] == seal["outputs"]["epochs/06/weights.pth"])
            if valid:
                status.update(matched=True, detail="matched", weight=rows[-1]["hashes"]["weights.pth"])
            else:
                status["detail"] = "training_or_initial_contract_mismatch"
        except (KeyError, OSError, TypeError, ValueError) as exc:
            status["detail"] = str(exc)
    return dict(paired_train=matched, groups=len(short), smoke_groups=len(smoke), streams=streams,
                initial_head_checks=initials, historical=result)


def stage(root, job, epoch, scope, weather, info, contract, historical=None):
    old = historical is not None
    parent = historical_root() if old else root
    folder = parent / "evaluation" / job / f"{epoch:02d}" / scope / weather
    if not (folder / "COMPLETE.json").is_file():
        return None
    mark = checked(folder)
    request = read(folder / "CONTRACT.json")["request"]
    indices = list(range(829)) if scope == "full" else info["pilot"]
    source = contract["g_source"] if old else contract["source"]
    if (request["source"] != source or request["data"] != info["payload"] or request["indices"] != indices
            or request["scope"] != scope or request["job"] != job or request["weather"] != weather
            or request["epoch"] != epoch or request["fixed_gt"] != info["payload"]["fixed_gt"]):
        raise ValueError(f"Evaluation receipt differs: {folder}")
    if epoch == 0:
        weight = contract["checkpoint"]["sha256"]
    elif old:
        weight = historical.get("weight")
    else:
        epoch_folder = root / "train" / job / "epochs" / f"{epoch:02d}"
        row = read(epoch_folder / "EPOCH.json")
        weight = row["hashes"]["weights.pth"]
        require(epoch_folder / "weights.pth", weight)
    if weight is not None and request["weight"] != weight:
        raise ValueError(f"Evaluation checkpoint differs: {folder}")
    metrics = read(folder / "METRICS.json")
    arms = request["arms"]
    expected_scores = {(a, p, f"{v:.1f}") for a in arms for p in ("F", "O", "O*") for v in (.3,.5,.7)}
    expected_gt = 6235 if scope == "full" else 1203
    if (metrics["state_before"] != metrics["state_after"] or metrics["weight"] != request["weight"]
            or metrics["state_before"] != request["state_hash"]
            or {(r["arm"], r["protocol"], str(r["iou"])) for r in metrics["scores"]} != expected_scores
            or len(metrics["scores"]) != len(expected_scores)
            or any(r["frames"] != len(indices) or (r["protocol"] == "F" and r["GT"] != expected_gt)
                   for r in metrics["scores"])
            or not {f"frames/{i:04d}.json.gz" for i in indices} <= mark["outputs"].keys()
            or (not old and metrics["arm_states"] != dict.fromkeys(arms, metrics["state_before"]))):
        raise ValueError(f"Incomplete or changed evaluation artifacts: {folder}")
    return folder, mark, metrics


def checked_training(folder, contract, kind, job):
    mark = checked(folder)
    if mark is not None:
        request = read(folder / "CONTRACT.json")["request"]
        if request["contract"] != identity(contract) or request["job"] != job or request["stage"] != kind:
            raise ValueError(f"Training receipt does not belong to this experiment: {folder}")
    return mark
