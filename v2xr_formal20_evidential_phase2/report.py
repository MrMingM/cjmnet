"""CPU-only comparisons, stage decisions and lightweight audit package."""
from pathlib import Path
import os
import tarfile
from tempfile import NamedTemporaryFile

from v2xr_formal20_geometry_cooperation.audit import scene_audit, shared_scene_interval, threshold_audit

from .contract import (A1_A, A1_B, HERE, JOBS, POLICIES, WEATHER, digest, domain_for, identity, now,
                       read, require, safe, write)
from .evidence import MissingEval, records, validate_eval


def verify_new_task(root, task, replay=False):
    domain = domain_for(root, task)
    contract = identity(read(safe(domain, "RUN_CONTRACT.json")))
    mark = read(safe(domain, "epochs", "20.json"))
    row = mark["tasks"][task]
    key = identity([contract, task])
    folder = safe(domain, task)
    evaluation = safe(folder, "evaluation", "20")
    complete = read(safe(folder, "COMPLETE.json"))
    metrics_sha = digest(safe(evaluation, "METRICS.json"))
    require(mark["epoch"] == row["epoch"] == 20 and mark["contract"] == contract
            and row["contract"] == key and complete == dict(task=task, epoch=20, updates=20200, contract=key,
                                                           metrics_sha=metrics_sha),
            f"Completion differs: {task}")
    require(digest(safe(folder, "weights_20.pth")) == row["weight_file_sha"], f"Epoch 20 weights changed: {task}")
    scores, _ = validate_eval(evaluation, key, row["model_sha"], replay=replay)
    return dict(eval=str(evaluation), scores=scores, metrics_sha=metrics_sha, contract=contract,
                weights_sha=row["weight_file_sha"], model_sha=row["model_sha"])


def differences(scores, right, left, policy="F"):
    return {w: 100 * (scores[right][w][policy]["0.7"]["ap"] - scores[left][w][policy]["0.7"]["ap"])
            for w in WEATHER}


def adverse(values):
    return (values["fog"]+values["snow"])/2


def main_decision(scores):
    f, g, recenter = {}, {}, {}
    for seed in ("a", "b"):
        task = f"G0_norecenter_{seed}"
        f[seed] = differences(scores, task, f"D0_{seed}")
        g[seed] = differences(scores, task, f"D0_{seed}", "F_global")
        recenter[seed] = {policy: differences(scores, task, f"G0_{seed}", policy) for policy in POLICIES}
    by_seed = {seed: adverse(values) for seed, values in f.items()}
    global_by_seed = {seed: adverse(values) for seed, values in g.items()}
    by_weather = {weather: (f["a"][weather]+f["b"][weather])/2 for weather in ("fog", "snow")}
    checks = dict(both_seed_positive=all(v > 0 for v in by_seed.values()),
                  mean_at_least_one=sum(by_seed.values())/2 >= 1.,
                  each_adverse_weather_nonnegative=all(v >= 0 for v in by_weather.values()),
                  global_nonreversed=all(v >= 0 for v in global_by_seed.values()))
    return dict(status="PASS" if all(checks.values()) else "FAIL", predicates=checks, f=f, f_global=g,
                adverse_by_seed=by_seed, global_adverse_by_seed=global_by_seed,
                adverse_by_weather=by_weather, no_recenter_vs_g0=recenter)


def factorial(scores):
    names = dict(sensor_recenter="G0_a", ego_recenter="G0_ego_a",
                 sensor_no_recenter="G0_norecenter_a", ego_no_recenter="G0_ego_norecenter_a")
    if not set(names.values()) <= scores.keys():
        return dict(status="PENDING", missing=sorted(set(names.values())-scores.keys()))
    answer = {}
    for policy in POLICIES:
        cells = {k: {w: 100*scores[t][w][policy]["0.7"]["ap"] for w in WEATHER} for k, t in names.items()}
        row = {}
        for weather in WEATHER:
            sr, er, sn, en = (cells[k][weather] for k in names)
            row[weather] = dict(sensor_at_recenter=sr-er, sensor_at_no_recenter=sn-en,
                                recenter_at_sensor=sr-sn, recenter_at_ego=er-en,
                                interaction=(sr-er)-(sn-en))
        row["fog_snow_average"] = {k: (row["fog"][k]+row["snow"][k])/2 for k in row["fog"]}
        answer[policy] = dict(cells=cells, effects=row)
    return dict(status="COMPLETE", contrasts=answer)


def comparable(left, right):
    return JOBS.get(left, {}).get("scope") == "l4dr" and JOBS.get(right, {}).get("scope") == "l4dr" or (
        JOBS.get(left, {}).get("scope") != "l4dr" and JOBS.get(right, {}).get("scope") != "l4dr")


def paired(left, right, tasks):
    require(comparable(left, right), "Paired analysis is within each native host")
    folders = [Path(tasks[t]["eval"]) for t in (left, right)]
    metrics = [read(safe(path, "METRICS.json")) for path in folders]
    report = {}
    for weather in WEATHER:
        source, candidate, transitions = [], [], []
        for old, new in zip(*(records(folder, weather, metric) for folder, metric in zip(folders, metrics, strict=True)),
                            strict=True):
            require(old["index"] == new["index"] and old["frame"] == new["frame"] and old["fixed_gt"] == new["fixed_gt"]
                    and old["input"] == new["input"], f"Paired input/GT differs: {weather}/{old['index']}")
            before, after = (x["arms"]["Full"]["fixed"] for x in (old, new))
            source.append(dict(scene=old["frame"][0], fixed=before))
            candidate.append(dict(scene=new["frame"][0], fixed=after))
            p, q = (set(x["object_id"] for x in m["0.7"]["rows"] if x["tp"]) for m in (before, after))
            fp_before, fp_after = ([x["anchor_id"] for x in arm["0.7"]["rows"] if not x["tp"]]
                                   for arm in (before, after))
            transitions.append(dict(index=old["index"], found=sorted(q-p), lost=sorted(p-q),
                                    fp_before=fp_before, fp_after=fp_after))
        row = scene_audit(source, candidate)
        row.pop("score_receipts")
        row.update(fp_at_recall={left: threshold_audit(source), right: threshold_audit(candidate)},
                   found=sum(len(r["found"]) for r in transitions), lost=sum(len(r["lost"]) for r in transitions),
                   fp_before=sum(len(r["fp_before"]) for r in transitions),
                   fp_after=sum(len(r["fp_after"]) for r in transitions), frame_changes=transitions)
        report[weather] = row
    fog, snow = report["fog"], report["snow"]
    scenes = {k: (fog["scene_delta"][k]+snow["scene_delta"][k])/2 for k in fog["scene_delta"]}
    return dict(weather=report, adverse=dict(scene_delta=scenes, equal_interval=shared_scene_interval(list(scenes.values())),
                leave_one_out={k: (v+snow["leave_one_out"][k])/2 for k, v in fog["leave_one_out"].items()}))


def active_gate(root, filename, history, source, status):
    gate = read(safe(root, filename))
    require(gate["status"] == status and gate["source"] == source and gate["history"] == identity(history),
            f"Missing current {status} decision: {filename}")
    for task, sha in gate["metrics_sha"].items():
        path = Path(history["tasks"][task]["eval"]) if task in history["tasks"] else safe(
            domain_for(root, task), task, "evaluation", "20")
        require(digest(safe(path, "METRICS.json")) == sha, f"Gate evaluation changed: {task}")
    return gate


def require_main(root, history, source):
    return active_gate(root, "MAIN_READY.json", history, source, "PASS")


def require_stage2(root, history, source):
    gate = active_gate(root, "A1_STAGE2.json", history, source, "A1_STAGE2_PASS")
    path = safe(domain_for(root, A1_A), A1_A, "FORMAL_PROFILE.json")
    require(digest(path) == gate["profile_sha"] and read(path)["passed"], "Formal A1 resource gate changed")
    return gate


def stage2_decision(f, global_f, loo, runtime):
    checks = dict(adverse_f=adverse(f) >= .50, all_weather=all(x >= -.50 for x in f.values()),
                  global_positive=adverse(global_f) > 0, all_six_leave_one_out=len(loo) == 6 and all(
                      x > 0 for x in loo.values()), resources=runtime is True)
    return dict(status="A1_STAGE2_PASS" if all(checks.values()) else "STOP_AT_A1_A", predicates=checks)


def completed_tasks(root, history):
    tasks = dict(history["tasks"])
    states = {}
    for task in JOBS:
        domain = domain_for(root, task)
        file = safe(domain, task, "COMPLETE.json")
        if not file.is_file():
            states[task] = "PENDING" if domain.exists() else "NOT_RUN"
        else:
            try:
                tasks[task] = verify_new_task(root, task, replay=True)
                states[task] = "COMPLETE"
            except (OSError, ValueError, KeyError) as error:
                states[task] = dict(status="MISSING_EVAL" if isinstance(error, MissingEval) else "BLOCKED", error=str(error))
    return tasks, states


def profile_receipt(root, tasks, task, source):
    path = safe(domain_for(root, task), task, "FORMAL_PROFILE.json")
    if task not in tasks or not path.is_file():
        return None
    profile = read(path)
    require(profile["source"] == source and profile["contract"] == tasks[task]["contract"]
            and profile["metrics_sha"] == tasks[task]["metrics_sha"] and profile["trained_models"],
            f"Invalid same-card formal profile: {task}")
    return profile


def stage2(root, history, source, tasks):
    refs = ("G0_norecenter_a", A1_A)
    base = dict(source=source, history=identity(history), at=now())
    if not all(t in tasks for t in refs):
        return base | {"status": "PENDING"}
    require_main(root, history, source)
    all_scores = {t: tasks[t]["scores"] for t in refs}
    f, global_f = (differences(all_scores, A1_A, refs[0], policy) for policy in ("F", "F_global"))
    paired_audit = paired(*refs, tasks)
    measured = profile_receipt(root, tasks, A1_A, source)
    if measured is None:
        return base | dict(status="PENDING", reason="Formal on-card profile missing")
    loo = paired_audit["adverse"]["leave_one_out"]
    result = stage2_decision(f, global_f, loo, measured["passed"])
    return base | result | dict(f=f, f_global=global_f, leave_one_out=loo,
        profile_sha=digest(safe(domain_for(root, A1_A), A1_A, "FORMAL_PROFILE.json")),
        metrics_sha={t: tasks[t]["metrics_sha"] for t in refs})


def pack(root):
    output = safe(root, "formal20-phase2-audit.tar.gz")
    with NamedTemporaryFile(dir=root, prefix=".phase2-audit-", delete=False) as f:
        temporary = Path(f.name)
    try:
        candidates = [*root.glob("*.json"), *root.glob("preflight/**/*.json"), *root.glob("runs/**/epochs/*.json"),
                      *root.glob("runs/**/proposals/*.json"), *root.glob("runs/**/evaluation/20/METRICS.json"),
                      *root.glob("runs/**/COMPLETE.json"), *root.glob("runs/**/RUN_CONTRACT.json"),
                      *root.glob("runs/**/ATTEMPT-*.json"), *root.glob("runs/**/FORMAL_PROFILE.json"),
                      *root.glob("failures/**/*.json"), *root.glob("logs/**/*.log"), *root.glob("SUMMARY.md")]
        with tarfile.open(temporary, "w:gz") as archive:
            for path in sorted(set(candidates)):
                require(safe(root, path.relative_to(root)) == path and path.is_file(), f"Invalid audit input: {path}")
                archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
            for name in ("SOURCE_SHA256.json", "protocol.json", "reference.json"):
                archive.add(HERE / name, arcname=f"source/{name}", recursive=False)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    write(safe(root, "AUDIT_SHA256.json"), dict(path=output.name, sha256=digest(output)))
    print(f"{output} SHA-256 {digest(output)}", flush=True)


def publish(root, history, source, command):
    tasks, states = completed_tasks(root, history)
    scores = {t: data["scores"] for t, data in tasks.items()}
    main_needed = {"D0_a", "D0_b", "G0_a", "G0_b", "G0_norecenter_a", "G0_norecenter_b"}
    main = main_decision(scores) if main_needed <= scores.keys() else dict(
        status="BLOCKED", missing={t: states.get(t, "MISSING") for t in sorted(main_needed-scores.keys())})
    main.update(source=source, history=identity(history), at=now(),
                metrics_sha={t: tasks[t]["metrics_sha"] for t in sorted(main_needed & tasks.keys())})
    write(safe(root, "MAIN_READY.json"), main)
    if command == "check-main":
        print(main["status"], flush=True)
        return int(main["status"] != "PASS")
    if command == "check-a1-stage2":
        result = stage2(root, history, source, tasks)
        write(safe(root, "A1_STAGE2.json"), result)
        print(result["status"], flush=True)
        return int(result["status"] != "A1_STAGE2_PASS")
    pairs = [(f"D0_{s}", f"G0_norecenter_{s}") for s in ("a", "b")]
    pairs += [(f"G0_{s}", f"G0_norecenter_{s}") for s in ("a", "b")]
    pairs += [("G0_ego_a", "G0_a"), ("G0_ego_norecenter_a", "G0_norecenter_a"),
              ("G0_ego_norecenter_a", "G0_ego_a"), ("L4DR_a", "L4DR+G0_norecenter_a"),
              ("G0_norecenter_a", A1_A), ("G0_norecenter_b", A1_B)]
    comparisons = {f"{r}-{l}": paired(l, r, tasks) for l, r in pairs if l in tasks and r in tasks}
    perf = {t: {w: entry.get("resources") for w, entry in read(
        safe(Path(tasks[t]["eval"]), "METRICS.json"))["weather"].items()} for t in JOBS if t in tasks}
    a1 = {t: dict(status=states[t], formal=profile_receipt(root, tasks, t, source)) for t in (A1_A, A1_B)}
    if A1_B in tasks and a1[A1_B]["formal"] is not None:
        l, r = "G0_norecenter_b", A1_B
        diff = comparisons[f"{r}-{l}"]["adverse"]["leave_one_out"]
        a1[A1_B]["replication"] = stage2_decision(differences(scores, r, l), differences(scores, r, l, "F_global"),
                                                   diff, a1[A1_B]["formal"]["passed"])
    l4dr = ("L4DR_a", "L4DR+G0_norecenter_a")
    l4dr_cost = {}
    if all(t in perf for t in l4dr):
        for w in WEATHER:
            left, right = (perf[t][w] for t in l4dr)
            l4dr_cost[w] = dict(p50_ratio=right["p50_seconds"]/left["p50_seconds"],
                                p95_ratio=right["p95_seconds"]/left["p95_seconds"],
                                peak_delta_bytes=right["peak_allocated_bytes"]-left["peak_allocated_bytes"])
    report = dict(main=main, states=states, scores=scores, factorial=factorial(scores), comparisons=comparisons,
                  resources=perf, l4dr_cost=l4dr_cost, a1=a1, metrics={t: tasks[t]["metrics_sha"] for t in tasks})
    write(safe(root, "SUMMARY.json"), report)
    markdown = ["# Formal20 Phase 2", "", f"主线判定 **{main['status']}**", "",
                "| 组 | 晴 F AP70 | 雾 F AP70 | 雪 F AP70 | 雾雪平均 F AP70 |", "| --- | ---: | ---: | ---: | ---: |"]
    for task, value in scores.items():
        row = {weather: 100*value[weather]["F"]["0.7"]["ap"] for weather in WEATHER}
        markdown.append(f"| {task} | {row['clean']:.3f} | {row['fog']:.3f} | {row['snow']:.3f} | {adverse(row):.3f} |")
    markdown.extend(["", "## 运行状态", "", *(f"- {task} · {status}" for task, status in states.items()),
                     "", "全部口径、六场景对照、2×2、L4DR 开销和 A1 状态见 [SUMMARY.json](SUMMARY.json)。"])
    safe(root, "SUMMARY.md").write_text("\n".join(markdown)+"\n", encoding="utf-8")
    if command == "pack-audit":
        pack(root)
    return 0
