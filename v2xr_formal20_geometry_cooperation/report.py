"""Assemble epoch-20 paired results from the sealed formal evaluation receipts."""
from pathlib import Path

from .audit import scene_audit, shared_scene_interval, threshold_audit
from .contract import WEATHER, digest, read, write


def frames(root, task, weather, arm="Full"):
    batch = 2 if task.endswith("_b") or task == "D5_a" else 1
    folder = root / f"batch{batch}" / task / "evaluation" / "20"
    receipt = read(folder / "METRICS.json")
    if receipt["epoch"] != 20 or not receipt["full"] or receipt["state_before"] != receipt["state_after"]:
        raise ValueError(f"Invalid epoch-20 evaluation receipt for {task}")
    result = []
    for index, sha in sorted(receipt["weather"][weather]["frames"].items(), key=lambda item: int(item[0])):
        path = folder / weather / "frames" / f"{int(index):04d}.json"
        if digest(path) != sha:
            raise ValueError(f"Evaluation changed: {path}")
        frame = read(path)["record"]
        result.append(frame["arms"][arm] | dict(scene=frame["frame"][0]))
    if len(result) != 829 or sum(x["fixed"]["0.7"]["gt"] for x in result) != 6235:
        raise ValueError(f"Invalid fixed cohort for {task}/{weather}")
    return result


def run(root):
    comparisons = (("D0", "G3", "ab"), ("D0", "H0", "ab"), ("H0", "G3", "ab"),
                   ("D0", "G0", "a"), ("G0", "H0", "a"), ("D5", "H0", "a"))
    report = {}
    for a, b, seeds in comparisons:
        label = f"{b}-{a}"
        report[label] = {}
        for seed in seeds:
            left, right = f"{a}_{seed}", f"{b}_{seed}"
            if left == "D5_a" and not (root / "batch2" / left / "COMPLETE.json").is_file():
                report[label][seed] = dict(status="unavailable", reason="D5_a was not completed")
                continue
            result = {}
            for weather in WEATHER:
                l, r = frames(root, left, weather), frames(root, right, weather)
                result[weather] = scene_audit(l, r)
                result[weather]["fp_budget"] = {left: threshold_audit(l), right: threshold_audit(r)}
            adverse = {k: (result["fog"][k] + result["snow"][k]) / 2 for k in ("f", "f_global", "equal_mean")}
            fog, snow = (result[w] for w in ("fog", "snow"))
            scenes = sorted(fog["scene_delta"])
            if scenes != sorted(snow["scene_delta"]):
                raise ValueError("Shared resampling requires the same fog and snow scene roster")
            adverse["equal_interval"] = shared_scene_interval([
                (fog["scene_delta"][s] + snow["scene_delta"][s]) / 2 for s in scenes])
            adverse["leave_one_out"] = {s: (fog["leave_one_out"][s] + snow["leave_one_out"][s]) / 2
                                        for s in scenes}
            report[label][seed] = dict(status="complete", weather=result, adverse=adverse)
    effects = {}
    for key, limits in (("G3-D0", 1.), ("G3-H0", .30)):
        values = report[key]
        adverse = [values[x]["adverse"] for x in ("a", "b")]
        mean = sum(x["f"] for x in adverse) / 2
        if key == "G3-D0":
            conditions = dict(both_seed_positive=all(v["f"] > 0 for v in adverse), mean=mean,
                              per_weather_nonnegative=all(v["weather"][w]["f"] >= 0
                                  for v in values.values() for w in ("fog", "snow")),
                              global_nonreversed=all(v["weather"][w]["f_global"] >= 0
                                  for v in values.values() for w in ("fog", "snow")))
        else:
            conditions = dict(both_seed_positive=all(v["f"] > 0 for v in adverse), mean=mean,
                              scene_equal_positive=all(v["equal_mean"] > 0 for v in adverse))
        effects[key] = conditions | dict(passed=mean >= limits and all(v for k, v in conditions.items() if k != "mean"))
    write(Path(root) / "FORMAL20_REPORT.json", dict(epoch=20, comparisons=report, claims=effects))
