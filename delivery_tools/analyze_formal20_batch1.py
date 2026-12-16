"""Verify and summarize a Formal20 Batch 1 results archive without model replay."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import groupby
import json
from pathlib import Path
import re
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2xr_formal20_geometry_cooperation.audit import scene_audit, shared_scene_interval, threshold_audit
from v2xr_formal20_geometry_cooperation.contract import BATCH1, WEATHER, digest, identity
from v2xr_formal20_geometry_cooperation.metrics import LEVELS, summary


POLICIES = ("F", "F_global", "O", "O*")
FROZEN = ("Full", "GeoOff", "EmbedOff", "AttentionOff")
FRAME = re.compile(r"batch1/(\w+)/evaluation/(\d\d)/(\w+)/frames/(\d{4})\.json")
METRICS = re.compile(r"batch1/(\w+)/evaluation/(\d\d)/METRICS\.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_source(path, source_id):
    with tarfile.open(path, "r|gz") as archive:
        files = {m.name.removeprefix("formal20_source/"): archive.extractfile(m).read()
                 for m in archive if m.isfile()}
    manifest = json.loads(files.pop("v2xr_formal20_geometry_cooperation/SOURCE_SHA256.json"))
    require(identity(manifest) == source_id, "Deployment source differs from the training receipt")
    actual = {name: sha256(content).hexdigest() for name, content in files.items()}
    require(actual == manifest["files"] | manifest["dependencies"], "Deployment source file hashes differ")
    return dict(identity=source_id, archive_sha256=digest(path), files_verified=len(actual))


def is_receipt(path):
    if METRICS.fullmatch(path) or path in {"BATCH1_AP.csv", "RUN_STATUS.json"}:
        return True
    if path.startswith(("batch1/epochs/", "preflight/")):
        return path.endswith(".json") and "/frames/" not in path
    return path.startswith("batch1/") and path.endswith(("RUN_CONTRACT.json", "BATCH_COMPLETE.json", "/COMPLETE.json"))


def read_frames(archive, metadata, receipts):
    for member in archive:
        if not member.isfile():
            continue
        path = member.name
        match = FRAME.fullmatch(path)
        if match:
            task, epoch, weather, index = match.groups()
            yield (task, epoch, weather), int(index), archive.extractfile(member).read()
        elif is_receipt(path):
            raw = archive.extractfile(member).read()
            metadata[path] = raw.decode("utf-8-sig") if path.endswith(".csv") else json.loads(raw)
            receipts[path] = sha256(raw).hexdigest()


def replay(path):
    metadata, receipts, groups, pairs, rosters, frame_rosters, eval_inputs = {}, {}, {}, {}, {}, {}, {}
    with tarfile.open(path, "r|gz") as archive:
        for key, group in groupby(read_frames(archive, metadata, receipts), key=lambda row: row[0]):
            task, epoch, weather = key
            require(key not in groups, f"Archive frame group is split: {key}")
            arms = FROZEN if (task, epoch) == ("G3_a", "20") else ("Full",)
            frame_hashes, order = {}, {}
            values = {arm: {} for arm in arms}
            for _, index, raw in group:
                require(index not in frame_hashes, f"Duplicate frame: {key}/{index}")
                frame_hashes[index] = sha256(raw).hexdigest()
                record = json.loads(raw)["record"]
                require(record["index"] == index and set(record["arms"]) == set(arms), f"Bad record: {key}/{index}")
                frame_key = epoch, index
                roster = identity([record["frame"], record["fixed_gt"]])
                require(rosters.setdefault(frame_key, roster) == roster, f"Fixed ground truth differs: {key}/{index}")
                weather_key = epoch, weather, index
                input_id = record["input"]
                require(eval_inputs.setdefault(weather_key, input_id) == input_id,
                        f"Evaluation input differs: {key}/{index}")
                order[index] = record["frame"][0]
                for arm, data in record["arms"].items():
                    values[arm][index] = {k: data[k] for k in ("fixed", "official", "none")}
            frames = sorted(frame_hashes)
            require(len(frames) == (829 if epoch == "20" else 180), f"Wrong frame count: {key}")
            if epoch == "20":
                require(frames == list(range(829)), f"Unexpected full frame roster: {key}")
            require(frame_rosters.setdefault(epoch, frames) == frames, f"Frame roster differs: {key}")
            scores = {}
            for arm in arms:
                records = [values[arm][index] for index in frames]
                scores[arm] = {policy: {str(k): summary(records, k, policy) for k in LEVELS}
                               for policy in POLICIES}
                require(scores[arm]["F"]["0.7"]["gt"] == (6235 if epoch == "20" else 1203),
                        f"Wrong fixed ground truth count: {key}/{arm}")
                if epoch == "20":
                    pairs[(task, arm, weather)] = [
                        dict(scene=order[index], fixed={"0.7": row["fixed"]["0.7"]})
                        for index, row in zip(frames, records, strict=True)]
            groups[key] = (scores, {str(i): frame_hashes[i] for i in frames})
            del values, records
    return metadata, receipts, groups, pairs


def verify(metadata, receipts, groups):
    contract = metadata["batch1/RUN_CONTRACT.json"]
    status = metadata["RUN_STATUS.json"]["tasks"]
    done = metadata["batch1/BATCH_COMPLETE.json"]
    ready = metadata["preflight/READY.json"]
    require(done["tasks"] == contract["tasks"] == list(BATCH1) and done["contract"] == contract["contract"],
            "Batch completion record differs from run contract")
    require(ready["status"] == "READY" and ready["source"] == contract["source"]
            and receipts["preflight/READY.json"] == contract["preflight_sha256"], "Bad preflight receipt")
    for name, check in ready["checks"].items():
        require(check["status"] == "PASS" and ("sha256" not in check or
                receipts[f"preflight/{name}.json"] == check["sha256"]), f"Invalid preflight check: {name}")
    count = 0
    epochs = {}
    for epoch in range(1, 21):
        mark = metadata[f"batch1/epochs/{epoch:02d}.json"]
        require(mark["epoch"] == epoch and mark["contract"] == contract["contract"],
                f"Invalid shared epoch {epoch}")
        rows = mark["tasks"]
        require(set(rows) == set(BATCH1) and all(row["epoch"] == epoch and row["updates"] == 1010
                and row["common_input_sha"] == mark["common_input_sha"]["a"] for row in rows.values()),
                f"Training input mismatch at epoch {epoch}")
        epochs[epoch] = {task: row["loss"] for task, row in rows.items()}
    for task in BATCH1:
        task_id = identity([contract["contract"], task])
        complete = metadata[f"batch1/{task}/COMPLETE.json"]
        require(complete == dict(task=task, epoch=20, updates=20200, contract=task_id)
                and status[f"train-{task}"]["status"] == "complete"
                and status[f"train-{task}"]["exit"] == 0, f"Incomplete run: {task}")
        for epoch in ("02", "10", "20"):
            metric = metadata[f"batch1/{task}/evaluation/{epoch}/METRICS.json"]
            model_sha = metadata[f"batch1/epochs/{epoch}.json"]["tasks"][task]["model_sha"]
            require(metric["epoch"] == int(epoch) and metric["contract"] == task_id
                    and metric["full"] == (epoch == "20") and metric["native_calculate_ap_false_parity"]
                    and metric["state_before"] == metric["state_after"] == metric["model_sha"] == model_sha,
                    f"Invalid evaluation receipt: {task}/{epoch}")
            for weather in WEATHER:
                scores, frames = groups[(task, epoch, weather)]
                require(metric["weather"][weather] == dict(scores=scores, frames=frames),
                        f"Evaluation replay differs: {task}/{epoch}/{weather}")
                count += len(scores) * len(POLICIES) * len(LEVELS)
    return contract, done, epochs, count


def verify_csv(text, groups):
    rows = {}
    for row in csv.DictReader(StringIO(text)):
        key = row["task"], row["arm"], row["protocol"]
        require(key not in rows, f"Duplicate summary CSV row: {key}")
        rows[key] = row
    for task in BATCH1:
        for arm in FROZEN if task == "G3_a" else ("Full",):
            for policy in POLICIES:
                row = rows.pop((task, arm, policy))
                ap = {w: [100 * groups[(task, "20", w)][0][arm][policy][str(k)]["ap"] for k in LEVELS]
                      for w in WEATHER}
                for weather, values in ap.items():
                    for suffix, value in zip((30, 50, 70), values, strict=True):
                        require(row[f"{weather}_AP{suffix}_pct"] == f"{value:.6f}", "CSV AP differs")
                require(row["fog_snow_mean_AP70_pct"] == f"{(ap['fog'][2] + ap['snow'][2]) / 2:.6f}",
                        "CSV adverse weather AP differs")
    require(not rows, "Unexpected summary CSV rows")


def comparison(pairs, left, right):
    weather = {}
    for condition in WEATHER:
        before, after = (pairs[(*arm, condition)] for arm in (left, right))
        audit = scene_audit(before, after)
        audit.pop("score_receipts")
        sizes = dict(new_tp=0, lost_tp=0, net_fp=0)
        for l, r in zip(before, after, strict=True):
            a, b = (x["fixed"]["0.7"]["rows"] for x in (l, r))
            old, new = ({row["object_id"] for row in rows if row["tp"]} for rows in (a, b))
            sizes["new_tp"] += len(new - old)
            sizes["lost_tp"] += len(old - new)
            sizes["net_fp"] += (len(b) - len(new)) - (len(a) - len(old))
        weather[condition] = audit | sizes
    fog, snow = (weather[w] for w in ("fog", "snow"))
    scenes = {s: (fog["scene_delta"][s] + snow["scene_delta"][s]) / 2 for s in fog["scene_delta"]}
    loo = {s: (fog["leave_one_out"][s] + snow["leave_one_out"][s]) / 2 for s in fog["leave_one_out"]}
    adverse = {k: (fog[k] + snow[k]) / 2 for k in ("f", "f_global", "equal_mean")}
    return dict(weather=weather, adverse=adverse | dict(scene_delta=scenes, leave_one_out=loo,
                equal_interval=shared_scene_interval(list(scenes.values()))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_archive", type=Path)
    parser.add_argument("source_archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata, receipts, groups, pairs = replay(args.results_archive)
    contract, done, losses, count = verify(metadata, receipts, groups)
    source = check_source(args.source_archive, contract["source"])
    verify_csv(metadata["BATCH1_AP.csv"], groups)
    print(f"Verified {sum(len(frames) for _, frames in groups.values())} frames and {count} AP values.", flush=True)
    full = {job: (f"{job}_a", "Full") for job in ("D0", "G0", "H0", "G3")}
    comparisons = {f"{b}-{a}": (full[a], full[b]) for a, b in (
        ("D0", "G0"), ("D0", "H0"), ("D0", "G3"), ("G0", "H0"), ("G0", "G3"), ("H0", "G3"))}
    comparisons.update({f"Full-{arm}": (("G3_a", arm), full["G3"]) for arm in FROZEN[1:]})
    comparisons["OnlyAttention-GeoOff"] = (("G3_a", "GeoOff"), ("G3_a", "EmbedOff"))
    audits = {}
    for key, (left, right) in comparisons.items():
        audits[key] = comparison(pairs, left, right)
        print(f"Finished paired audit: {key}", flush=True)
    totals = dict(source=source, results_archive_sha256=digest(args.results_archive),
                  contract=contract["contract"], seed=contract["protocol"]["seeds"]["a"],
                  batch_completed_utc=done["completed_utc"], paired_training_epochs=len(losses),
                  evaluation_frames_verified=sum(len(frames) for _, frames in groups.values()),
                  evaluation_ap_verified=count, comparisons=audits, training_losses=losses,
                  fixed_recall={f"{task}/{arm}/{weather}": threshold_audit(rows)
                                for (task, arm, weather), rows in pairs.items()},
                  epoch20={f"{task}/{weather}": scores for (task, epoch, weather), (scores, _) in groups.items()
                           if epoch == "20"})
    args.output.mkdir(parents=True, exist_ok=True)
    ap_csv = metadata["BATCH1_AP.csv"].replace("\r\r\n", "\n").replace("\r\n", "\n")
    (args.output / "BATCH1_AP.csv").write_text(ap_csv, encoding="utf-8-sig", newline="\n")
    (args.output / "BATCH1_AUDIT.json").write_text(
        json.dumps(totals, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
