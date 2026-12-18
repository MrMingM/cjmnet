"""Verify histories using actual ledgers, model files and sealed predictions."""
from pathlib import Path
import math
import os

from v2xr_formal20_geometry_cooperation.metrics import summary

from .contract import (HERE, LEVELS, POLICIES, PROTOCOL, REPO, WEATHER, digest, expect_sha,
                       identity, inputs, now, read, require, safe, write)

PHASE1_TASKS = ("D0_b", "G0_b", "G0_ego_a", "G0_norecenter_a")
OLD_TASKS = ("D0_a", "G0_a")


class MissingEval(ValueError):
    pass


def phase1_run(phase1):
    return safe(phase1, os.environ.get("PHASE1_RUN", "runs/batch2"))


def records(folder, weather, metric):
    try:
        index = metric["weather"][weather]["frames"]
    except KeyError as error:
        raise MissingEval(f"Missing frame inventory: {folder}/{weather}") from error
    required = tuple(str(i) for i in range(PROTOCOL["validation_frames"]))
    require(set(index) == set(required), f"Expected 829 fixed frame indices: {folder}/{weather}")
    for number in required:
        path = safe(folder, weather, "frames", f"{int(number):04d}.json")
        if not path.is_file():
            raise MissingEval(f"Missing evaluation frame: {path}")
        require(digest(path) == index[number], f"Frame SHA differs: {path}")
        payload = read(path)
        row = payload["record"]
        require(identity(row) == payload["sha"] and row["index"] == int(number), f"Frame receipt differs: {path}")
        yield row


def validate_eval(folder, key, model, replay=False):
    path = safe(folder, "METRICS.json")
    if not path.is_file():
        raise MissingEval(f"Missing evaluation: {path}")
    metric = read(path)
    require(metric["epoch"] == PROTOCOL["epochs"] and metric["full"] and metric["contract"] == key
            and metric["state_before"] == metric["state_after"] == metric["model_sha"] == model,
            f"Unsealed evaluation: {path}")
    scores, recovered = {}, []
    for weather in WEATHER:
        rows = list(records(folder, weather, metric)) if replay else None
        try:
            stored = metric["weather"][weather]["scores"]["Full"]
        except KeyError as error:
            raise MissingEval(f"Missing AP receipts: {path}/{weather}") from error
        scores[weather] = {}
        for policy in POLICIES:
            if policy not in stored and policy != "F_global":
                raise MissingEval(f"Missing {policy}: {path}/{weather}")
            if policy not in stored and rows is None:
                raise MissingEval(f"Recompute F_global from actual frames: {path}/{weather}")
            levels = {}
            for level in LEVELS:
                value = stored.get(policy, {}).get(level)
                if replay:
                    calculated = summary([r["arms"]["Full"] for r in rows], float(level), policy)
                    if value is not None:
                        require(value.keys() == calculated.keys()
                                and all(abs(value[k] - v) <= 1e-12 for k, v in calculated.items()),
                                f"AP replay differs: {path}/{weather}/{policy}/{level}")
                    elif policy == "F_global":
                        recovered.append(f"{weather}/{level}")
                    else:
                        raise MissingEval(f"Missing AP value: {path}/{weather}/{policy}/{level}")
                    value = calculated if value is None else value
                if value is None:
                    raise MissingEval(f"Missing AP value: {path}/{weather}/{policy}/{level}")
                require(math.isfinite(value["ap"]) and 0 <= value["ap"] <= 1, f"Invalid AP: {path}")
                if policy.startswith("F"):
                    require(value["gt"] == PROTOCOL["validation_targets"], f"Fixed GT count differs: {path}/{weather}")
                levels[level] = value
            scores[weather][policy] = levels
    return scores, recovered


def verify_history(root, phase1, old, source):
    receipt = safe(root, "PHASE1_VERIFIED.json")
    observed = {}

    def sealed(path, key=None):
        observed[str(path)] = digest(path)
        return read(path) if key is None else read(path)[key]

    try:
        reference = read(safe(HERE, "reference.json"))
        run = phase1_run(phase1)
        old_contract = sealed(safe(old, "RUN_CONTRACT.json"))
        p1_contract = sealed(safe(run, "RUN_CONTRACT.json"))
        p1_key = identity(p1_contract)
        require(old_contract["source"] == PROTOCOL["batch1_source"]
                and p1_contract["source"] == PROTOCOL["phase1_source"]
                and p1_key == reference["phase1_contract"], "Historical run identity differs from returned receipts")
        old_preflight = safe(old.parent, "preflight", "READY.json")
        old_ready = sealed(old_preflight)
        old_init_path = safe(old.parent, "preflight", "a_shared_initialization.json")
        old_init = sealed(old_init_path, "initial_hashes")
        require(old_ready["status"] == "READY" and digest(old_preflight) == old_contract["preflight_sha256"]
                and digest(old_init_path) == old_ready["checks"]["a_shared_initialization"]["sha256"],
                "Batch 1 initialization receipt differs")
        p1_ready_path = safe(phase1, "preflight", "BATCH2_READY.json")
        p1_ready = sealed(p1_ready_path)
        require(p1_ready["status"] == "READY" and p1_ready["initial"] == p1_contract["initial"]
                and digest(p1_ready_path) == p1_contract["preflight_sha"], "Phase 1 preflight differs")
        require(p1_contract["historical"]["data"] == old_contract["data"]
                and p1_contract["historical"]["runtime"] == old_contract["runtime"], "Common data/runtime differs")
        for family in (old_contract, p1_contract):
            for key in ("seeds", "epochs", "updates", "batch_size", "workers", "train_frames",
                        "validation_frames", "validation_targets", "keep", "health"):
                require(family["protocol"][key] == PROTOCOL[key], f"Historical training protocol differs: {key}")
        require(set(sealed(safe(run, "BATCH2_COMPLETE.json"), "tasks")) == set(PHASE1_TASKS)
                and set(OLD_TASKS) <= set(sealed(safe(old, "BATCH_COMPLETE.json"), "tasks")), "Incomplete historical batch")
        actual_p1 = read(safe(REPO, "v2xr_formal20_evidential_pipeline", "SOURCE_SHA256.json"))
        actual_old = read(safe(REPO, "v2xr_formal20_geometry_cooperation", "SOURCE_SHA256.json"))
        require(identity(actual_p1) == p1_contract["source"] and identity(actual_old) == old_contract["source"],
                "Frozen source manifests do not bind the history")
        for name in ("v2xr_formal20_evidential_pipeline", "v2xr_formal20_geometry_cooperation"):
            path = safe(REPO, name, "SOURCE_SHA256.json")
            observed[str(path)] = digest(path)
        data_path = safe(old.parent, "data_contract", "preflight", "RUN_CONTRACT.json")
        data_receipt = sealed(data_path)
        require(data_receipt["payload"] == old_contract["data"], "Sealed input dataset identity differs")
        training_keys = data_receipt["train_keys"]
        require(len(training_keys) == PROTOCOL["train_frames"], "Historical eligible training list differs")
        assets = {str(k): expect_sha(v) for k, v in data_receipt["asset_hashes"].items()}
        for name, expected in assets.items():
            asset = Path(name)
            require(asset.is_absolute() and asset.resolve() == asset and digest(asset) == expected,
                    f"Sealed input or label asset differs: {name}")
        epochs, tasks, initial = {"a": {}, "b": {}}, {}, {}
        for task in (*OLD_TASKS, *PHASE1_TASKS):
            historical = task in OLD_TASKS
            base = old if historical else run
            contract = old_contract["contract"] if historical else p1_key
            folder = safe(base, task)
            ledger = safe(old, "epochs") if historical else safe(
                run, "domains", p1_contract["protocol"]["jobs"][task]["domain"], "epochs")
            init = old_init[task[:-2]] if historical else p1_ready["initial"][task]
            initial[task] = {k: expect_sha(v) for k, v in init.items()}
            key = identity([contract, task])
            for epoch in range(1, 21):
                mark = sealed(safe(ledger, f"{epoch:02d}.json"))
                row = mark["tasks"][task]
                require(mark["epoch"] == row["epoch"] == epoch and row["updates"] == 1010
                        and mark["contract"] == contract and row["contract"] == key,
                        f"Ledger differs: {task}/{epoch}")
                pair = inputs(row)
                seed = task[-1]
                require(epochs[seed].setdefault(str(epoch), pair) == pair,
                        f"Same-seed historical input mismatch: {task}/{epoch}")
            complete = sealed(safe(folder, "COMPLETE.json"))
            require(complete["task"] == task and complete["contract"] == key and complete["epoch"] == 20
                    and complete["updates"] == 20200, f"Incomplete e20: {task}")
            weights, evaluation = safe(folder, "weights_20.pth"), safe(folder, "evaluation", "20")
            require(digest(weights) == row["weight_file_sha"], f"Epoch 20 weight SHA differs: {task}")
            metric_path = safe(evaluation, "METRICS.json")
            scores, recovered = validate_eval(evaluation, key, row["model_sha"], replay=True)
            metric_sha = digest(metric_path)
            require(metric_sha == reference["metrics"][task] and complete.get("metrics_sha", metric_sha) == metric_sha,
                    f"Returned and actual METRICS file differ: {task}")
            for weather in WEATHER:
                require(abs(scores[weather]["F"]["0.7"]["ap"] - reference["F70"][task][weather]) <= 1e-12,
                        f"Reported F disagrees with unrounded replay: {task}/{weather}")
            observed[str(metric_path)] = metric_sha
            tasks[task] = dict(folder=str(folder), eval=str(evaluation), weights=str(weights),
                               weight_sha=row["weight_file_sha"], contract=key, model_sha=row["model_sha"],
                               metrics_sha=metric_sha, scores=scores, recovered_f_global=recovered)
        for seed in ("a", "b"):
            expected = initial[f"G0_{seed}"]["native"]
            require(initial[f"D0_{seed}"]["native"] == expected, "Historical native initial state differs")
        require(initial["G0_norecenter_a"] == initial["G0_ego_a"] == initial["G0_a"],
                "Historical a ablation initialization differs")
        result = dict(status="VERIFIED", source=source, phase1=str(phase1), batch1=str(old),
                      phase1_run=str(run), historical_source=old_contract["source"], phase1_source=p1_contract["source"],
                      contract=p1_key, epochs=epochs, initial=initial, tasks=tasks, evidence=observed,
                      data=old_contract["data"], runtime=old_contract["runtime"], torch=old_contract["torch"],
                      hip=old_contract["hip"], paths=data_receipt["paths"], assets=assets,
                      train_roster_sha=identity(training_keys), reference=reference["attachments"])
        write(receipt, result)
        return result
    except (OSError, ValueError, KeyError) as error:
        write(receipt, dict(status="MISSING_EVAL" if isinstance(error, MissingEval) else "BLOCKED",
                            source=source, phase1=str(phase1), batch1=str(old), at=now(),
                            error=str(error), evidence=observed))
        raise


def verified(root, phase1, old, source):
    proof = read(safe(root, "PHASE1_VERIFIED.json"))
    require(proof["status"] == "VERIFIED" and proof["source"] == source and proof["phase1"] == str(phase1)
            and proof["batch1"] == str(old) and proof["phase1_run"] == str(phase1_run(phase1)),
            "Run verify-phase1 with these roots and source")
    for path, sha in proof["evidence"].items():
        path = Path(path)
        require(path.resolve() == path and digest(path) == sha, f"Changed historical evidence: {path}")
    return proof
