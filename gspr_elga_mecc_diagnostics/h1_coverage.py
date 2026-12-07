"""H1 target-cell coverage, true source candidates, contamination and rank."""
from collections import Counter, defaultdict

import numpy as np

from scorw_diagnostics.core import text
from .common import csv_report, json_lines, rate, write
from .spatial import classify, neighbor, offsets

KINDS = ("same", "other", "background", "noise", "unclear")


def inspect(targets, queries, peers, quality, evidence, cfg):
    width = cfg["width"]
    deltas = offsets(3)
    windows = neighbor(
        np.asarray([q["cell"] for q in queries], dtype=int)[:, None],
        np.asarray([dx for dx, _ in deltas]),
        np.asarray([dy for _, dy in deltas]),
        cfg,
    )
    real = [{int(i): set(map(int, cs)) for i, cs in enumerate(car["sites"]) if len(cs)} for car in peers]
    rows = []
    for q, window in zip(queries, windows, strict=True):
        t = q["target"]
        records = []
        for i, p in enumerate(peers):
            safe = window.clip(min=0)
            for j in np.flatnonzero((window >= 0) & (p["count"][safe] > 0)):
                cell = int(window[j])
                dx, dy = deltas[j]
                kind = classify(
                    p["owner"][cell],
                    p["count"][cell],
                    p["retained"][cell],
                    p["added"][cell],
                    t,
                    p["background"][cell],
                )
                records.append(
                    dict(
                        cav=p["cav"],
                        cell=cell,
                        dx=dx,
                        dy=dy,
                        r=max(abs(dx), abs(dy)),
                        distance_m=float(np.hypot(dx, dy) * cfg["step_xy"][0]),
                        q=float(quality[i, cell]),
                        evidence=evidence[i, cell].tolist(),
                        class_name=kind,
                        physical_same=cell in real[i].get(t, ()),
                        points=int(p["count"][cell]),
                        target_points=int(p["points"][t]),
                        mixed=bool(p["mixed"][cell]),
                    )
                )
        records.sort(key=lambda x: (-x["q"], x["distance_m"], x["cav"], x["cell"]))
        rows.append(
            dict(
                cell=q["cell"],
                xy=[q["cell"] % width, q["cell"] // width],
                category=q["category"],
                usable=q["usable"],
                target=targets[t]["id"],
                candidates=records,
            )
        )
    return rows


def group_names(t, q):
    yield "all"
    for field in ("m0_miss", "m1_miss", "local", "peer_only", "all_zero", "other_near"):
        if t[field]:
            yield field
    yield "points/" + t["point_bin"]
    yield "distance/" + t["distance_bin"]
    yield "query/" + q["category"]


def levels(candidates, radius, threshold):
    cells = [v for v in candidates if v["r"] <= radius]
    if threshold is None:
        return cells
    return [v for v in cells if v["q"] >= threshold]


def status(q, r, threshold, mode):
    rows = levels(q["candidates"], r, None if mode == "A" else threshold)
    return any(v["class_name"] == "same" if mode == "C" else v["physical_same"] for v in rows)


def coverage_rows(root, frames, cfg):
    counts = defaultdict(Counter)
    collect = defaultdict(Counter)
    risks = defaultdict(Counter)
    top = defaultdict(Counter)
    scene = defaultdict(Counter)
    totals = defaultdict(Counter)

    def raw():
        for f in frames:
            frame = f["payload"]["frame"]
            for weather, b in f["payload"]["weather"].items():
                totals[weather].update(b["query_counts"])
                by_id = {r["id"]: r for r in b["targets"]}
                target_cur = defaultdict(Counter)
                for q in b["queries"]:
                    t = by_id[q["target"]]
                    yield dict(frame=frame, weather=weather, **q, target_info=t)
                    if not q["usable"]:
                        continue
                    names = tuple(group_names(t, q))
                    no_physical_same_cell = not status(q, 0, None, "A")
                    for mode, thresholds in (
                        ("A", (None,)),
                        ("B", cfg["quality_thresholds"]),
                        ("C", cfg["quality_thresholds"]),
                    ):
                        for threshold in thresholds:
                            i0 = status(q, 0, threshold, mode)
                            for r in cfg["radii"]:
                                ir = status(q, r, threshold, mode)
                                for g in names:
                                    key = (weather, mode, threshold, r, g)
                                    counts[key].update(
                                        den=1,
                                        covered=int(ir),
                                        base=int(i0),
                                        newly=int(ir and not i0),
                                        base_uncovered=int(not i0),
                                        strict_on_physical_novel=int(
                                            mode == "C" and no_physical_same_cell and ir
                                        ),
                                    )
                                    target_cur[(q["target"], key)].update(
                                        den=1, covered=int(ir), newly=int(ir and not i0)
                                    )
                                if mode == "A" or threshold == cfg["main_quality"]:
                                    scene[(frame[0], weather, mode, r)].update(
                                        den=1, covered=int(ir), newly=int(ir and not i0)
                                    )
                    for threshold in cfg["quality_thresholds"]:
                        for r in cfg["radii"]:
                            cells = levels(q["candidates"], r, threshold)
                            kinds = Counter(x["class_name"] for x in cells)
                            incorrect = sum(kinds[x] for x in ("other", "background", "noise"))
                            key = (weather, threshold, r)
                            risks[key].update(
                                queries=1,
                                nonempty=int(bool(cells)),
                                n=len(cells),
                                wrong_query=int(incorrect > 0),
                                correct_wrong_query=int(incorrect > 0 and kinds["same"] > 0),
                                unknown_query=int(kinds["unclear"] > 0),
                            )
                            for name in KINDS:
                                a = [x for x in cells if x["class_name"] == name]
                                risks[key].update(
                                    {
                                        name + "_n": len(a),
                                        name + "_points": sum(x["points"] for x in a),
                                        name + "_q": sum(x["q"] for x in a),
                                    }
                                )
                            right = next((j for j, x in enumerate(cells, 1) if x["class_name"] == "same"), 0)
                            top[key].update(
                                queries=1,
                                nonempty=int(bool(cells)),
                                rank_sum=right,
                                right_present=int(right > 0),
                                top1=int(right == 1),
                                top3=int(0 < right <= 3),
                            )
                for (_, key), z in target_cur.items():
                    collect[key].update(
                        targets=1,
                        target_has=int(z["covered"] > 0),
                        target_new=int(z["newly"] > 0),
                        target_coverage_sum=z["covered"] / z["den"],
                    )

    json_lines(root / "H1_QUERY_RECORDS.jsonl.gz", raw())
    coverage = []
    for (w, m, q, r, g), c in counts.items():
        t = collect[(w, m, q, r, g)]
        coverage.append(
            dict(
                weather=w,
                mode=m,
                quality=q,
                radius_cells=r,
                radius_m=0.8 * r,
                group=g,
                **c,
                **t,
                coverage=rate(c["covered"], c["den"]),
                new_coverage=rate(c["newly"], c["den"]),
                conditional_new=rate(c["newly"], c["base_uncovered"]),
                target_coverage=rate(t["target_coverage_sum"], t["targets"]),
                targets_covered=rate(t["target_has"], t["targets"]),
                targets_with_new=rate(t["target_new"], t["targets"]),
            )
        )
    for name, rows in (
        ("H1_COVERAGE_BY_RADIUS.csv", [x for x in coverage if x["group"] == "all"]),
        (
            "H1_ORACLE_VS_PREDICTED.csv",
            [x for x in coverage if x["group"] in ("all", "m0_miss", "m1_miss", "local")],
        ),
        ("H1_TARGET_STRATIFIED_REPORT.csv", coverage),
        (
            "H1_SCENE_COMPARISON.csv",
            [
                dict(scene=s, weather=w, mode=m, radius=r, **c, coverage=rate(c["covered"], c["den"]))
                for (s, w, m, r), c in scene.items()
            ],
        ),
        (
            "H1_CANDIDATE_PURITY.csv",
            [
                dict(
                    weather=w,
                    threshold=t,
                    radius=r,
                    **c,
                    wrong_query_rate=rate(c["wrong_query"], c["queries"]),
                    strict_same_share=rate(c["same_n"], c["n"]),
                    coexist_rate=rate(c["correct_wrong_query"], c["queries"]),
                )
                for (w, t, r), c in risks.items()
            ],
        ),
        (
            "H1_TOPK_ASSOCIATION_REPORT.csv",
            [
                dict(
                    weather=w,
                    threshold=t,
                    radius=r,
                    **c,
                    rank_mean=rate(c["rank_sum"], c["right_present"]),
                    top1_rate=rate(c["top1"], c["queries"]),
                    top3_rate=rate(c["top3"], c["queries"]),
                )
                for (w, t, r), c in top.items()
            ],
        ),
    ):
        csv_report(root / name, rows)
    choice = [
        r
        for r in coverage
        if r["group"] == "m0_miss"
        and r["radius_cells"] in (0, 1, 2, 3)
        and (r["mode"] == "A" or r["quality"] == cfg["main_quality"])
    ]
    main = dict(
        totals=totals,
        missed_m0=choice,
        main_local=[
            r
            for r in coverage
            if r["group"] == "local"
            and r["radius_cells"] == 1
            and (r["mode"] == "A" or r["quality"] == cfg["main_quality"])
        ],
        main_risk=[
            dict(weather=w, **c) for (w, t, r), c in risks.items() if t == cfg["main_quality"] and r == 1
        ],
        inspected_queries=sum(
            v.get("query_" + g, 0)
            for v in totals.values()
            for g in ("empty", "unclear", "background", "noise", "other", "same")
        ),
    )
    write(root / "H1_NEW_COVERAGE_REPORT.json", main)

    def p(n):
        return f"{100*n:.2f}%" if n is not None else "无样本"

    lines = ["# H1 跨车同目标覆盖", "", "覆盖按去重后的目标缺失格计。预测候选只看物理占用和预测质量。", ""]
    for x in coverage:
        if x["group"] == "all" and x["mode"] == "A":
            lines.append(
                f"- {x['weather']} 全部明确缺失格，半径 {x['radius_m']:.1f} 米覆盖 "
                f"{x['covered']}/{x['den']}，相对同格新增 {p(x['new_coverage'])}。"
            )
    for x in main["main_local"]:
        if x["mode"] in ("A", "C"):
            lines.append(f"- {x['weather']} 自车还有观测的局部缺失目标，3×3 口径 {x['mode']} 新增 " f"{x['newly']}/{x['den']} 格。")
    for risk in main["main_risk"]:
        w = risk["weather"]
        no_cut = risks[w, None, 1]
        n = risk["queries"]
        k = top[w, cfg["main_quality"], 1]
        lines.append(
            f"- {w} 3×3 有错误候选的查询由 {no_cut['wrong_query']}/{n} 降至 {risk['wrong_query']}/{n}。"
            f"主阈值下正确与错误候选共存 {risk['correct_wrong_query']}/{n}，"
            f"Top1 和 Top3 同目标命中分别为 {k['top1']}/{n} 与 {k['top3']}/{n}。"
        )
    for x in choice:
        lines.append(
            f"- {x['weather']} {x['mode']} 邻域半径 {x['radius_m']:.1f} 米，M0 漏检队列覆盖 "
            f"{x['covered']}/{x['den']}，新增 {p(x['new_coverage'])}，条件新增 {p(x['conditional_new'])}。"
        )
    lines += ["", "错误候选共存、前几名准确率、质量阈值和逐场景结果保存在配套报告。"]
    text(root / "H1_FINAL_REPORT.md", "\n".join(lines) + "\n")
    return main
