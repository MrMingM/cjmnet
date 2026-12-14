"""Report paired effects, availability and prespecified decisions from sealed records."""
import csv
import math
import os

import numpy as np

from gspr_joint_degradation_diagnostics.scoring import count_scores

from .common import HERE, JOBS, WEATHER, digest, identity, read, write
from .geometry_quality import quality
from .historical import checked_training, stage, training_audit
from .interventions import GATE, arms
from .mechanism import NAMES, Mechanism
from .research import decision, factorial, markdown, warmup_audit
from .target_iou_analysis import compare

CORE = [("G3","I0"), ("I0","I1"), ("I0","I2"), ("I0","I3"), ("I1","I3"), ("I2","I3")]
COMPARISONS = list(dict.fromkeys(CORE + [("G0",job) for job in JOBS] +
                  [(f"{job}-{arm}",job) for job in JOBS for arm in arms(job,"full") if arm != "Full"] +
                  [("I3-SharedGammaAndRawSupportGate","I3-RawSupportGate"),
                   ("I3-SharedGammaAndRawSupportGate","I3-SharedGamma")]))
HISTORY = ("G0","G3")


def is_focus_scene(scene):
    return scene.replace(":", "_").endswith(("19_20_09","19_30_57","18_48_16"))


def write_csv(path, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8", newline="") as stream:
        if cols:
            writer = csv.DictWriter(stream, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        else:
            stream.write("status\nno_completed_observations\n")
    os.replace(tmp, path)


def fixed_scores(rows, arm):
    return count_scores([{"matches": r["arms"][arm]["fixed"]} for r in rows], True)


def summarize_pair(rows, info, left, right, weather, cfg, outputs):
    pair = dict(weather=weather, base=left, variant=right)
    stages, delta = {}, {}
    pooled = [fixed_scores(rows, arm) for arm in (left, right)]
    overall = [scores["0.7"] for scores in pooled]
    for threshold in ("0.3", "0.5", "0.7"):
        a, b = (scores[threshold]["ap"] for scores in pooled)
        label = threshold[-1] + "0"
        delta.update({f"base_ap{label}": a, f"variant_ap{label}": b, f"delta_ap{label}_pp": 100*(b-a)})
    for row in rows:
        stages.setdefault(row["frame"][0], []).append(row)
    if len(stages) != 6:
        raise ValueError("Expected all six scenes in paired evaluation")
    equal = []
    for scene, subset in sorted(stages.items()):
        a, b = (fixed_scores(subset, label)["0.7"] for label in (left, right))
        effect = 100 * (b["ap"] - a["ap"])
        equal.append(effect)
        outputs["scenes"].append(dict(pair, scene=scene, frames=len(subset), targets=a["GT"],
                                      delta_pp=effect, base_fp=a["FP"], variant_fp=b["FP"],
                                      base_tp=a["TP"], variant_tp=b["TP"],
                                      historical_focus=is_focus_scene(scene)))
    draws = np.random.default_rng(cfg["seed"]).choice(equal, size=(cfg["bootstrap_samples"], 6), replace=True)
    low, high = np.quantile(draws.mean(1), [.025, .975])
    outputs["scene_draws"][(left, right, weather)] = (equal, draws.mean(1))
    transitions, observations, detail = compare(rows, info["fixed_gt"], left, right)
    outputs["transitions"].extend(dict(pair, **r) for r in transitions)
    outputs["observations"].extend(dict(pair, **r) for r in observations)
    outputs["detection"].append(dict(pair, **delta, pooled_delta_pp=delta["delta_ap70_pp"],
        scene_equal_delta_pp=float(np.mean(equal)), scene_bootstrap_low_pp=float(low),
        scene_bootstrap_high_pp=float(high), frames=len(rows),
        **{f"{name}_{k}": s[k] for name,s in zip(("base","variant"),overall,strict=True)
           for k in ("GT","TP","FP","FN")}, **detail))


def geometry_summary(geometry, grids):
    result = {}
    for item in geometry:
        metrics = []
        local = np.asarray(item["local"]).sum(1) > 0
        for d, grid in enumerate(grids):
            truth = item["truth"][d]
            ego = quality(item["raw"][d][0], truth, grid, d == 4)["error"] if local[0] else None
            supported = np.count_nonzero(item["alpha"]) > 0
            coop = quality(item["coop"][d], truth, grid, d == 4)["error"] if supported else None
            metrics.append((ego, coop))
        result[str(item["id"])] = metrics
    return result


def summarize_geometry_pair(rows, weather, left, right):
    result = []
    pairs = [(r["geometry"].get(left, {}), r["geometry"].get(right, {})) for r in rows]
    for d, name in enumerate(NAMES):
        for i, mode in enumerate(("observed_ego", "supported_cooperative")):
            a, b = [], []
            for x, y in pairs:
                for key in x.keys() & y.keys():
                    p, q = x[key][d][i], y[key][d][i]
                    if p is not None and q is not None:
                        a.append(p)
                        b.append(q)
            result.append(dict(weather=weather, base=left, variant=right, attribute=name, mode=mode,
                               n=len(a), applicability="measured" if a else "no_pairable_geometry",
                               base_mae=float(np.mean(a)) if a else None,
                               variant_mae=float(np.mean(b)) if b else None,
                               delta_mae=float(np.mean(b)-np.mean(a)) if a else None))
    return result


def summarize_frames(root, info, contract, fairness):
    from v2xr_conditional_task_utility.evaluate import payload

    cfg = contract["config"]
    outputs = {key: [] for key in ("ap", "scenes", "detection", "transitions", "observations", "attention", "embed",
                                  "geometry_pairs", "availability")}
    outputs["scene_draws"] = {}
    linked = {}
    axes = [np.linspace(-w,w,17) for w in cfg["range_half_widths"]] + [np.arange(12)*math.pi/12]
    audit = Mechanism(contract["protocol"])
    interactions = {}
    for weather in WEATHER:
        indexed = {}
        for job in (*JOBS, *HISTORY):
            old = fairness["historical"].get(job)
            for epoch, scope in ((0,"initial"), (3,"pilot"), (6,"full")) if old is None else ((6,"full"),):
                try:
                    item = stage(root, job, epoch, scope, weather, info, contract, old)
                except (OSError, KeyError, ValueError) as exc:
                    if old is None:
                        raise
                    old.setdefault("evaluation_errors", {})[weather] = str(exc)
                    continue
                if item is None:
                    continue
                folder, mark, metrics = item
                paired = old is None or old["matched"]
                if old is None:
                    if {r["arm"] for r in metrics["scores"]} != set(arms(job, scope)):
                        raise ValueError(f"Missing required H evaluation arms: {folder}")
                    linked[folder.relative_to(root).as_posix()] = digest(folder / "COMPLETE.json")
                elif not paired:
                    continue
                if paired:
                    outputs["ap"].extend(r | dict(job=job, epoch=epoch) for r in metrics["scores"]
                                         if old is None or r["arm"] == "Full")
                if scope != "full":
                    continue
                print(f"REPORT {job}/{weather}: reading sealed frames", flush=True)
                for i in range(829):
                    frame = payload(folder / "frames" / f"{i:04d}.json.gz")["data"]
                    common = {k:frame[k] for k in ("index","frame","targets","input","roster")}
                    target = indexed.setdefault(i, common | {"arms": {}, "geometry": {}})
                    if common != {k:target[k] for k in common}:
                        raise ValueError(f"Paired evaluation input/target mismatch {weather} {i}")
                    shared_geo = geometry_summary(frame["arms"]["Full"].get("geometry", []), axes)
                    for name, v in frame["arms"].items():
                        if old is not None and name != "Full":
                            continue
                        label = job if name == "Full" else f"{job}-{name}"
                        keys = dict(job=job, arm=name, weather=weather)
                        if old is None:
                            if name in ("Full","SharedGamma","SharedGammaAndRawSupportGate"):
                                for g in v["geometry"]:
                                    audit.attributes(keys, g, axes, frame["frame"][0])
                            if name not in ("GeoOff","EmbedOff"):
                                audit.gate(keys, i, v["gate"], frame["arms"]["Full"]["gate"])
                        if v["attention"]:
                            outputs["attention"].append(dict(keys, index=i, scene=frame["frame"][0],
                                                             delta_mean_l1=v["attention"][0]))
                        if v["response"] is not None:
                            outputs["embed"].append(dict(keys, index=i, scene=frame["frame"][0], **v["response"]))
                        target["arms"][label] = {k:v[k] for k in ("boxes", "scores", "fixed", "max_iou", "pre_nms_max_iou")}
                        # Geometry heads run before all downstream writes. Only these two
                        # interventions change the upstream aggregation input or roster.
                        target["geometry"][label] = (
                            geometry_summary(v.get("geometry", []), axes)
                            if name in ("SharedGamma", "SharedGammaAndRawSupportGate") else shared_geo)
        if fairness["paired_train"] and len(indexed) == 829 and all(
                all(job in row["arms"] for job in JOBS) for row in indexed.values()):
            interactions[weather] = [dict(frame=row["frame"], arms={job: {"fixed":row["arms"][job]["fixed"]} for job in JOBS})
                                     for _,row in sorted(indexed.items())]
        for left, right in COMPARISONS:
            values = [r for _,r in sorted(indexed.items()) if left in r["arms"] and right in r["arms"]]
            if len(values) == 829 and fairness["paired_train"]:
                summarize_pair(values, info, left, right, weather, cfg | contract["protocol"], outputs)
                outputs["geometry_pairs"].extend(summarize_geometry_pair(values, weather, left, right))
                status = "paired"
            else:
                historical = fairness["historical"].get(left)
                status = historical["detail"] if historical and not historical["matched"] else "missing_or_unmatched_evidence"
                if historical and weather in historical.get("evaluation_errors", {}):
                    status = historical["evaluation_errors"][weather]
            outputs["availability"].append(dict(base=left, variant=right, weather=weather, status=status))
    for left, right in COMPARISONS:
        fog, snow = (outputs["scene_draws"].get((left, right, w)) for w in WEATHER[1:])
        if fog is not None and snow is not None:
            # Both draws reuse the same paired, sorted six-scene roster and random indices.
            draws = (fog[1] + snow[1]) * .5
            low, high = np.quantile(draws, [.025, .975])
            a,b = [r["pooled_delta_pp"] for r in outputs["detection"]
                   if (r["base"],r["variant"]) == (left,right) and r["weather"] in WEATHER[1:]]
            outputs["detection"].append(dict(base=left, variant=right, weather="fog_snow_mean",
                pooled_delta_pp=(a+b)*.5, scene_equal_delta_pp=float(np.mean([fog[0],snow[0]])),
                scene_bootstrap_low_pp=float(low), scene_bootstrap_high_pp=float(high)))
    for job in JOBS:
        for name in arms(job, "full"):
            if name in ("GeoOff", "EmbedOff"):
                outputs["embed"].append(dict(job=job, arm=name, status="not_applicable"))
            if name in ("GeoOff", "AttentionOff"):
                outputs["attention"].append(dict(job=job, arm=name, status="not_applicable"))
    tables = {
        "FULL_VAL_AP_COMPARISON.csv": [r for r in outputs["ap"] if r["scope"] == "full"],
        "STAGE_VAL_AP_COMPARISON.csv": [r for r in outputs["ap"] if r["scope"] != "full"],
        "SCENE_COMPARISON.csv": outputs["scenes"], "TARGET_IOU_TRANSITION.csv": outputs["transitions"],
        "TARGET_OBSERVATION_STRATIFIED.csv": outputs["observations"],
        "RADAR_ONLY_TARGET_REPORT.csv": [r for r in outputs["observations"]
            if (r["stratum"],r["value"]) == ("modality","radar_only") or r["stratum"] == "radar_only_vehicle_count"],
        "DETECTION_COMPARISON.csv": outputs["detection"],
        "FROZEN_INTERVENTION_REPORT.csv": [r for r in outputs["detection"] if "-" in r["base"]],
        "ATTENTION_CHANGE_REPORT.csv": outputs["attention"], "GEO_EMBED_RESPONSE.csv": outputs["embed"],
        "PAIRED_GEOMETRY_ACCURACY.csv": outputs["geometry_pairs"],
        "COMPARISON_AVAILABILITY.csv": outputs["availability"],
    }
    tables.update(audit.results())
    tables["FACTORIAL_INTERACTION_REPORT.csv"] = factorial(interactions, fixed_scores, cfg | contract["protocol"])
    tables["GEOMETRY_GATE_SPARSE_TARGET_REPORT.csv"] = [r for r in outputs["observations"]
        if r["stratum"] in ("radar_only_vehicle_count","ego_radar_only_peer_lidar","ego_unobserved_peer_observed",
                            "points_all_cars","distance_m")]
    mechanism_complete = (
        all(audit.seen[j, a, w] > 0 for j in JOBS for w in WEATHER
            for a in arms(j,"full") if a in ("Full","SharedGamma","SharedGammaAndRawSupportGate"))
        and all(audit.gate_seen[j,a,w] == 829 for j in JOBS for w in WEATHER
                for a in arms(j,"full") if a not in ("GeoOff","EmbedOff"))
        and all(audit.energy_seen[j,w] == 829 for j in GATE for w in WEATHER))
    return tables, linked, mechanism_complete


def report(root, info, contract):
    training = {kind: {} for kind in ("smoke", "train")}
    for kind, jobs in training.items():
        for job in JOBS:
            folder = root / kind / job
            if checked_training(folder, contract, kind, job):
                rows = read(folder / "TRAINING_HISTORY.json")
                expected = 2 if kind == "smoke" else 6
                if [r["epoch"] for r in rows] != list(range(1,expected+1)) or any(
                        r["updates"] != (4 if kind == "smoke" else 1010) or r["batch_size"] != 8 for r in rows):
                    raise ValueError(f"Incomplete training history: {folder}")
                jobs[job] = rows
    fairness = training_audit(root, contract, training)
    fairness["first_epoch"] = warmup_audit(root, training["train"], contract["protocol"])
    tables, index, mechanism_complete = summarize_frames(root, info, contract, fairness)
    expected = {f"evaluation/{job}/{epoch:02d}/{scope}/{weather}" for job in JOBS
                for epoch,scope in ((0,"initial"),(3,"pilot"),(6,"full")) for weather in WEATHER}
    complete = (set(index) == expected and fairness["groups"] == fairness["smoke_groups"] == len(JOBS)
                and fairness["paired_train"] and mechanism_complete)
    outcome = decision(tables, contract["protocol"], complete, fairness)
    for name, rows in tables.items():
        write_csv(root / name, rows)
    objects = dict(TRAINING_HISTORY=training["train"], MATCHED_TRAINING_AUDIT=fairness, RESEARCH_DECISION=outcome,
                   GROUP_IDENTITIES={j:dict(source=contract["source"], final_weight=rows[-1]["hashes"]["weights.pth"])
                                     for j,rows in training["train"].items()},
                   SMOKE_TEST_REPORT={j:[r["smoke"] for r in rows] for j,rows in training["smoke"].items()},
                   GRADIENT_PATH_REPORT={j:[{k:r["smoke"][k] for k in ("gradient_paths","attribute_weight_paths",
                                         "attribute_weight_batches") if k in r["smoke"]} for r in rows]
                                         for j,rows in training["smoke"].items()})
    names = list(tables) + list(markdown(root, tables, outcome))
    for key, value in objects.items():
        name = key + ".json"
        write(root / name, value)
        names.append(name)
    names.extend(read(root / "preflight" / "COMPLETE.json")["outputs"])
    write(root / "REPORT_INDEX.json", dict(files={name:digest(root/name) for name in names}, evaluation=index,
          source=contract["source"], evidence_complete=complete, mechanism_complete=mechanism_complete,
          missing_evaluation=sorted(expected-index.keys()), missing_training=sorted(set(JOBS)-training["train"].keys()),
          missing_smoke=sorted(set(JOBS)-training["smoke"].keys())))
    print(f"I reports written. All four groups and mechanism audits complete: {complete}", flush=True)
