"""Native OPV2V metrics and paired scene-block intervals."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import random

from opv2vw_a1_verify.kit import (ARMS, CFG, THRESHOLDS, WEATHERS, atomic, complete, fingerprint,
                                load_lines, read, receipt, save, save_lines)


def blocks(keys, width):
    scenes = defaultdict(list)
    for index, (scene, timestamp) in enumerate(keys):
        scenes[scene].append((timestamp, index))
    result = []
    for frames in scenes.values():
        times = [t for t, _ in frames]
        if times != sorted(set(times)):
            raise ValueError("Scene frames must be chronological and unique")
        result.append([[idx for _, idx in frames[i:i+width]] for i in range(0, len(frames), width)])
    if [i for scene in result for block in scene for i in block] != list(range(len(keys))):
        raise ValueError("The OPV2V loader interleaved scenes")
    return result


def vec_ap(tp, gt):
    import numpy as np
    if not gt or not len(tp):
        return 0.0
    precision = np.cumsum(tp, dtype=np.int64) / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(envelope[tp.astype(bool)].sum() / gt)


def intervals(rows, metrics):
    import numpy as np
    keys = [tuple(row["frame"]) for row in rows]
    scene_blocks = blocks(keys, CFG["block_frames"])
    flat = [block for scene in scene_blocks for block in scene]
    scene_ids, start = [], 0
    for scene in scene_blocks:
        scene_ids.append(list(range(start, start + len(scene))))
        start += len(scene)
    rng = random.Random(CFG["seed"])
    draws = [[i for scene in scene_ids for i in sorted(rng.choices(scene, k=len(scene)))]
             for _ in range(CFG["bootstrap_repeats"])]
    counts = np.asarray([sum(rows[i]["gt"] for i in b) for b in flat])
    output, primary_draws = {}, None
    for threshold in THRESHOLDS:
        t = str(threshold)
        distributions = {}
        for arm in ARMS:
            flags = [np.frombuffer("".join(rows[i]["tp"][arm][t] for i in b).encode(),
                                   dtype=np.uint8) - 48 for b in flat]
            point = vec_ap(np.concatenate(flags), int(counts.sum()))
            if abs(point - metrics[arm][t]["ap"]) > 1e-10:
                raise ValueError("Resampling formula did not reproduce native AP")
            distributions[arm] = np.asarray([vec_ap(np.concatenate([flags[i] for i in draw]),
                                                int(counts[draw].sum())) for draw in draws])
        for left, right in (("A1", "A0"), ("A1", "A1_off")):
            diffs = distributions[left] - distributions[right]
            if t == "0.7" and right == "A0":
                primary_draws = diffs.tolist()
            low, high = np.quantile(diffs, [.025, .975])
            output.setdefault(f"{left}-{right}", {})[t] = dict(
                delta=metrics[left][t]["ap"] - metrics[right][t]["ap"],
                low=float(low), high=float(high), blocks=len(flat), scenes=len(scene_blocks))
    return output, primary_draws


def blank():
    return {t: dict(tp=[], fp=[], score=[], gt=0) for t in THRESHOLDS}


def gt_key(gt, ego):
    # Quantities originate from metadata and use exactly the native GT extraction.
    # Ordering of geometrically identical targets must not introduce a difference.
    rows = sorted(b.tobytes() for b in gt.detach().cpu().contiguous().numpy())
    ids = sorted(map(str, ego["object_ids"]))
    return fingerprint(dict(ids=ids, corners=hashlib.sha256(b"".join(rows)).hexdigest(),
                            cavs=list(map(str, ego["cav_ids"])),
                            origins=ego["a1_origins"].tolist()))


def evaluate_group(dest, data, keys, models, weights, contract, reference=None):
    import torch
    import numpy as np
    from opencood.utils import common_utils, eval_utils
    from opv2vw_a1_verify.core import check_origins, data_loader, gpu, inputs, seed_all

    identity = fingerprint([contract, weights, reference])
    names = ("frames.jsonl", "metrics.json")
    if receipt(dest, identity, names):
        return load_lines(dest / "frames.jsonl"), read(dest / "metrics.json")
    seed_all(CFG["seed"])
    loader = data_loader(data, data.collate_batch_test, 1, CFG["seed"])
    stats, empty = {a: blank() for a in ARMS}, {a: 0 for a in ARMS}
    rows = []
    native_iou = common_utils.compute_iou

    def checked_overlap(*args, **kwargs):
        result = native_iou(*args, **kwargs)
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite native BEV overlap")
        return result

    common_utils.compute_iou = checked_overlap
    try:
        with torch.inference_mode():
            for i, batch in enumerate(loader):
                ego = batch["ego"]
                check_origins(ego)
                box_inputs = gpu({"ego": {k: ego[k] for k in (
                    "anchor_box", "transformation_matrix", "object_bbx_center", "object_bbx_mask", "object_ids")}})
                gt = data.post_processor.generate_gt_bbx(box_inputs)
                if gt.ndim != 3 or gt.shape[1:] != (8, 3) or not torch.isfinite(gt).all():
                    raise ValueError("Malformed native ground truth")
                seal = gt_key(gt, ego)
                if reference is not None and seal != reference[i]:
                    raise ValueError(f"Weather and Clean target or vehicle alignment differs at {keys[i]}")
                row = dict(frame=keys[i], gt=len(gt), gt_key=seal, tp={})
                for arm in ARMS:
                    model = models["A0" if arm == "A0" else "A1"]
                    if arm != "A0":
                        model.enabled = arm == "A1"
                    out = model(inputs(ego, arm == "A1"))
                    if not all(torch.isfinite(out[k]).all() for k in ("psm", "rm")):
                        raise FloatingPointError(f"Nonfinite detection head: {arm}")
                    boxes, scores = data.post_processor.post_process(box_inputs, {"ego": out})
                    if ((boxes is None) != (scores is None) or boxes is not None and (
                            boxes.shape != (len(scores), 8, 3) or not torch.isfinite(boxes).all()
                            or not torch.isfinite(scores).all())):
                        raise ValueError("Malformed native detections")
                    empty[arm] += int(boxes is None)
                    row["tp"][arm] = {}
                    for t in THRESHOLDS:
                        start = len(stats[arm][t]["tp"])
                        eval_utils.caluclate_tp_fp(boxes, scores, gt, stats[arm], t)
                        row["tp"][arm][str(t)] = "".join(map(str, stats[arm][t]["tp"][start:]))
                rows.append(row)
                if i % 100 == 0 or i + 1 == len(data):
                    print(f"EVAL {dest.name} {i+1}/{len(data)}", flush=True)
    finally:
        common_utils.compute_iou = native_iou
        models["A1"].enabled = True
    if len(rows) != len(keys) or not sum(r["gt"] for r in rows):
        raise ValueError("Incomplete evaluation or empty reference")
    metrics = {}
    for arm in ARMS:
        metrics[arm] = {str(t): dict(ap=float(eval_utils.calculate_ap(deepcopy(stats[arm]), t, False)[0]),
            tp=sum(stats[arm][t]["tp"]), fp=sum(stats[arm][t]["fp"]),
            fn=stats[arm][t]["gt"] - sum(stats[arm][t]["tp"])) for t in THRESHOLDS}
    paired, primary_draws = intervals(rows, metrics)
    result = dict(frames=len(rows), targets=sum(r["gt"] for r in rows), none_frames=empty,
                  metrics=metrics, paired=paired, adverse_delta_draws=primary_draws, checkpoint_sha256=weights)
    save_lines(dest / "frames.jsonl", rows)
    save(dest / "metrics.json", result)
    complete(dest, identity, names)
    return rows, result


def report(root, identity, results, validation, training):
    lines = ["# OPV2V-w 当前 A1 配对验证", "",
             "使用同一个 OPV2V GSPR 检测器起点，按同一混合天气计划微调，预先固定第 5 轮。"
             "主指标是三类恶劣天气等权的 AP70。各天气单独报告。", "",
             "| 条件 | 指标 | A0 % | A1 % | A1 关闭 % | A1 − A0 百分点 [95% 区间] | A1 − 关闭 百分点 [95% 区间] |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for weather in WEATHERS:
        result = results[weather]
        for threshold in THRESHOLDS:
            t = str(threshold)
            point = [f"{100*result['metrics'][a][t]['ap']:.3f}" for a in ARMS]
            for comparison in ("A1-A0", "A1-A1_off"):
                x = result["paired"][comparison][t]
                point.append(f"{100*x['delta']:+.3f} [{100*x['low']:+.3f}, {100*x['high']:+.3f}]")
            lines.append("| " + " | ".join((weather, f"AP{round(threshold*100)}", *point)) + " |")
    weather_mean = {arm: sum(results[w]["metrics"][arm]["0.7"]["ap"] for w in WEATHERS[1:])/3 for arm in ARMS}
    macro = macro_interval(results)
    judgment = ("区间支持 A1 在本次实验中提高主指标。" if macro["low"] > 0 else
                "区间显示 A1 在本次实验中降低主指标。" if macro["high"] < 0 else
                "区间跨过零，本次实验未能确认主指标的提升。")
    lines.extend(["", f"恶劣天气等权 AP70 提升为 {100*macro['delta']:+.3f} 个百分点，"
        f"配对 95% 区间为 [{100*macro['low']:+.3f}, {100*macro['high']:+.3f}]。"
        "区间使用相同的场景内 16 帧抽样块，反映同一训练种子下的测试集波动。",
        "", judgment])
    # Dense bootstrap draws are an internal intermediate. The intervals and raw flags are retained.
    cleaned = {w: {k: v for k, v in result.items() if k != "adverse_delta_draws"} for w, result in results.items()}
    save(root / "FINAL_RESULTS.json", dict(test=cleaned, clean_validation={
        k: v for k, v in validation.items() if k != "adverse_delta_draws"}, training=training,
        adverse_macro_ap70=weather_mean, adverse_macro_paired_ap70=macro))
    atomic(root / "FINAL_REPORT.md", lambda stream: stream.write(("\n".join(lines) + "\n").encode()))
    complete(root, identity, ("FINAL_RESULTS.json", "FINAL_REPORT.md"))


def macro_interval(results):
    import numpy as np
    rows = [results[w] for w in WEATHERS[1:]]
    delta = sum(r["paired"]["A1-A0"]["0.7"]["delta"] for r in rows)/3
    draws = np.mean([r["adverse_delta_draws"] for r in rows], axis=0)
    low, high = np.quantile(draws, [.025, .975])
    return dict(delta=delta, low=float(low), high=float(high))
