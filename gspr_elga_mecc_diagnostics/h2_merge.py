"""Validate the two H2 shards, restore historical order, and score their paired predictions."""
from collections import Counter, defaultdict
from heapq import merge

from scorw_diagnostics.core import text
from gspr_center_reconstruction_r0r3.acceptance import historical_frames
from gspr_center_reconstruction_r0r3.receipts import scope_frames
from gspr_evidential_geometry_cooperation.summaries import pr_curve
from gspr_joint_degradation_diagnostics.common import config as score_config
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial
from gspr_context_propagation_a7.evaluate import paired_false_positives

from .common import WEATHER, csv_report, digest, distance_bin, hits, identity, json_lines, read, setup_at, write
from .h2_operators import ARMS, MATCH_DECL

PAIRS = {
    "native_feedback": ("H2-1", "H2-0"),
    "deploy_radius": ("A-2b", "A-2a"),
    "oracle_radius": ("B-2b", "B-2a"),
    "oracle_same_cell": ("B-3", "B-2a"),
    "oracle_correct_radius": ("B-4", "B-3"),
    "oracle_identity": ("B-4", "B-2b"),
    "oracle_vs_wrong_raw": ("B-4", "B-5"),
    "ordinary_1x1_vs_native": ("A-2a", "H2-1"),
    **{f"budget_{n}": (f"match-{n}-left", f"match-{n}-right") for n, _, _ in MATCH_DECL},
}
POLICY = {k: {a: 1, b: -1} for k, (a, b) in PAIRS.items()} | {
    "interaction": {"B-4": 1, "B-3": -1, "B-2b": -1, "B-2a": 1}
}


def shard_rows(root, setup, task):
    folder = root / "full" / task
    src = setup["refs"]["M1"]
    request = read(folder / "CONTRACT.json")["request"]
    expected = setup["shards"][task]
    if (
        request["setup"] != identity(setup)
        or request["shard"] != identity(expected)
        or request["shard_positions"] != expected
        or request["arms"] != list(ARMS)
        or request["fixed"] != setup["history"]["fixed"]
        or request["scope"] != "full"
        or request["frames"] != [setup["frames"][i] for i in expected]
    ):
        raise ValueError(f"Stale H2 shard contract {task}")
    old = historical_frames(src["scopes"]["full6"])
    for i, row in zip(expected, scope_frames(folder, task, setup["source"], src["weight"]), strict=True):
        payload = row["payload"]
        if payload["frame"] != setup["frames"][i] or set(payload["weather"]) != set(WEATHER):
            raise ValueError(f"Wrong H2 frame or weather {task}/{i}")
        original = old(i, tuple(row["key"]["frame"]), row["key"]["assets"])
        for w, part in payload["weather"].items():
            if any(
                part[k] != original[w][before]
                for k, before in (("fixed_ids", "fixed_ids"), ("roster", "roster"), ("slot_sha", "slot_sha"))
            ):
                raise ValueError(f"H2 fixed truth, roster or slots differ: {task}/{i}/{w}")
            if set(part["arms"]) != set(ARMS) or "physical" not in part or "oracle_queries" not in part:
                raise ValueError(f"Missing H2 arm or query audit {task}/{i}/{w}")
            for k, a in part["arms"].items():
                if not all(f in a for f in ("prediction", "changed", "head", "audit")) or (
                    all(n not in a["audit"] for n in ("queries", "native", "total", "empty_physical_frame"))
                ):
                    raise ValueError(f"Missing candidate audit {task}/{i}/{k}")
        yield i, row


def paired_measure(obj, p, q):
    candidate, ref = hits(p), hits(q)
    counts = defaultdict(Counter)
    for t in obj:
        oid = t["id"]
        categories = ["all", "points/" + t["point_bin"], "distance/" + distance_bin(t["distance_m"])]
        categories += [k for k in ("local", "peer_only", "all_zero", "m0_miss", "m1_miss") if t[k]]
        for label in categories:
            counts[label].update(
                gt=1,
                base_tp=int(oid in ref),
                tp=int(oid in candidate),
                recovered=int(oid in candidate - ref),
                lost=int(oid in ref - candidate),
            )
    return counts


def compact(p):
    return dict(
        matches={th: {key: val[key] for key in ("tp", "fp", "gt", "score")} for th, val in p["matches"].items()}
    )


def run(root):
    setup = setup_at(root)
    frames = {w: [] for w in WEATHER}
    diagnostics = defaultdict(Counter)
    maxima = defaultdict(dict)
    truth = defaultdict(Counter)
    pairs = defaultdict(Counter)
    per_scene = defaultdict(Counter)
    for task in ("H2-A", "H2-B"):
        json_lines(
            root / f"H2_SHARD_{task[-1]}_RECEIPTS.jsonl.gz", (row for _, row in shard_rows(root, setup, task))
        )
    merged = merge(*(shard_rows(root, setup, t) for t in ("H2-A", "H2-B")), key=lambda x: x[0])
    for expected, (i, row) in enumerate(merged):
        if expected != i or i >= 829:
            raise ValueError("H2 merge has a missing or duplicate global frame")
        scene = row["payload"]["frame"][0]
        for w, obj in row["payload"]["weather"].items():
            direct = {k: r["prediction"] for k, r in obj["arms"].items()}
            frames[w].append(
                dict(frame=row["payload"]["frame"], arms={k: compact(v) for k, v in direct.items()})
            )
            gt = len(obj["fixed_ids"])
            truth[w].update(frames=1, targets=gt)
            for k, a in obj["arms"].items():
                if any(m["gt"] != gt for m in a["prediction"]["matches"].values()):
                    raise ValueError("Incomplete per-arm truth in H2")
                c = diagnostics[w, k]
                c.update(
                    frames=1,
                    changed_frames=int(a["changed"] > 0),
                    changed_cells=a["changed"],
                    net_feature_norm=a.get("norm", 0.0),
                    seconds=a["seconds"],
                )
                c["peak_bytes"] = max(c["peak_bytes"], obj["peak_bytes"])
                for n, x in a["audit"].items():
                    if type(x) in (float, int):
                        c[n] += x
                head = a["head"]
                for h in ("psm", "rm"):
                    if h in head:
                        c.update(
                            {
                                h + "_changed": head[h]["changed"],
                                h + "_n": head[h]["n"],
                                h + "_absolute_sum": head[h]["sum"],
                            }
                        )
                        maxima[w, k][h + "_max"] = max(maxima[w, k].get(h + "_max", 0.0), head[h]["max"])
                for n, x in obj["parity"].items():
                    maxima[w, "H2-1"][n] = max(maxima[w, "H2-1"].get(n, 0.0), x)
            for contrast, (a, b) in PAIRS.items():
                for label, n in paired_measure(obj["targets"], direct[a], direct[b]).items():
                    pairs[w, contrast, label].update(n)
                    per_scene[w, contrast, scene, label].update(n)
                fp = paired_false_positives(direct[b], direct[a])
                pairs[w, contrast, "all"].update(new_fp=fp["new"], removed_fp=fp["removed"])
    if any(x != {"frames": 829, "targets": 6224} for x in truth.values()) or set(truth) != set(WEATHER):
        raise ValueError("Merged H2 denominator is not the complete 829/6224 per weather")
    scores = []
    contrasts = {}
    scenes = []
    for w, rows in frames.items():
        card_scores = {arm: count_scores([r["arms"][arm] for r in rows], True) for arm in ARMS}
        for k, s in card_scores.items():
            for th, d in s.items():
                scores.append(dict(weather=w, arm=k, iou=th, frames=len(rows), **d))
        comparisons = factorial(rows, POLICY, score_config(), True)
        for name, (a, b) in PAIRS.items():
            reference = card_scores[b]["0.7"]
            bf, bt = reference["FP"], reference["TP"]
            new = pr_curve([r["arms"][a]["matches"]["0.7"] for r in rows], bf, bt)
            old = pr_curve([r["arms"][b]["matches"]["0.7"] for r in rows], bf, bt)
            comparisons[name].update(
                dict(
                    equal_fp_recall=new["equal_fp_budget_recall"],
                    base_equal_fp_recall=old["equal_fp_budget_recall"],
                    equal_recall_fp=new["equal_recall_fp"],
                    base_equal_recall_fp=old["equal_recall_fp"],
                    fp_budget=bf,
                    tp_reference=bt,
                    new_fp=pairs[w, name, "all"]["new_fp"],
                    removed_fp=pairs[w, name, "all"]["removed_fp"],
                    local=dict(pairs[w, name, "local"]),
                    peer_only=dict(pairs[w, name, "peer_only"]),
                    all_targets=dict(pairs[w, name, "all"]),
                )
            )
        contrasts[w] = comparisons
        for name, c in comparisons.items():
            for s, v in c["scene_pp"].items():
                scenes.append(
                    dict(weather=w, contrast=name, scene=s, ap70_pp=v, **per_scene[w, name, s, "all"])
                )
    all_audit = {w: {k: dict(diagnostics[w, k]) | maxima[w, k] for k in ARMS} for w in WEATHER}
    pair_table = [
        dict(weather=w, contrast=k, **{n: v for n, v in c.items() if n != "scene_pp"})
        for w, rows in contrasts.items()
        for k, c in rows.items()
    ]
    for name, data in (
        (
            "H2_NATIVE_SWITCH_REPORT.csv",
            [x for x in scores if x["arm"] in ("H2-0", "H2-1")]
            + [x for x in pair_table if x["contrast"] == "native_feedback"],
        ),
        ("H2_FACTORIAL_AP_REPORT.csv", scores),
        (
            "H2_ORACLE_QUERY_REPORT.csv",
            [x for x in pair_table if x["contrast"].startswith("oracle") or x["contrast"] == "interaction"],
        ),
        (
            "H2_MATCHED_BUDGET_REPORT.csv",
            [
                x | dict(match_audit=all_audit[x["weather"]][PAIRS[x["contrast"]][0]])
                for x in pair_table
                if x["contrast"].startswith("budget_")
            ],
        ),
        (
            "H2_WRONG_ASSOCIATION_REPORT.csv",
            [
                x | dict(coverage=all_audit[x["weather"]]["match-wrong-left"])
                for x in pair_table
                if x["contrast"] in ("oracle_vs_wrong_raw", "budget_wrong")
            ],
        ),
        (
            "H2_TARGET_RECOVERY_REPORT.csv",
            [
                dict(weather=w, contrast=c, stratum=l, **r, net=r["recovered"] - r["lost"])
                for (w, c, l), r in pairs.items()
                if r.get("gt", 0)
            ],
        ),
        ("H2_SCENE_COMPARISON.csv", scenes),
    ):
        csv_report(root / name, data)
    write(
        root / "H2_INTERVENTION_AUDIT.json",
        dict(
            cohort=truth,
            by_arm=all_audit,
            comparisons=contrasts,
            merged_frame_order=identity(setup["frames"]),
            shards=setup["shards"],
            shard_indexes={t: digest(root / "full" / t / "RESULT_INDEX.json") for t in ("H2-A", "H2-B")},
        ),
    )
    write(root / "H2_FEATURE_CHANGE_REPORT.json", all_audit)
    write(root / "H2_BASELINE_PARITY_REPORT.json", {w: dict(maxima[w, "H2-1"]) for w in WEATHER})
    lines = ["# H2 冻结检测与理想同目标关联", "", "按历史顺序合并两个分片后计算 AP。理想查询只用于机制诊断。", ""]
    for w, rows in contrasts.items():
        for name, c in rows.items():
            local = c.get("local", {})
            peer = c.get("peer_only", {})
            budget = c.get("equal_fp_recall")
            lines.append(
                f"- {w} {name} 的 AP70 变化 {c['pooled_pp']:+.3f} 个百分点，场景区间 {c['scene_paired_interval95_pp']}。"
                + (
                    f"固定 {c['fp_budget']} 个误检时召回率 {c['base_equal_fp_recall']:.4f} → {budget:.4f}。"
                    f"局部缺失净变化 {local.get('recovered',0)-local.get('lost',0):+d}，"
                    f"仅邻车可见净变化 {peer.get('recovered',0)-peer.get('lost',0):+d}。"
                    if budget is not None and c["base_equal_fp_recall"] is not None
                    else ""
                )
            )
    text(root / "H2_FINAL_REPORT.md", "\n".join(lines) + "\n")
    print("PASS H2 merged 829 full ordered frames and all paired arms", flush=True)
    return contrasts
