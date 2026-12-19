"""Report predeclared diagnostic decisions and seal compact audit artifacts."""
from collections import Counter
from pathlib import Path
import os
import tarfile
from tempfile import NamedTemporaryFile

from .contract import HERE, PROTOCOL, SEEDS, digest, read, require, safe, write


def decide(results):
    baseline = "R0"
    conditions = ("fog", "snow")
    arms = ("R3_fixedK", "R3_nativeK", "R2_delete_FP_5", "R2_delete_FP_10", "R2_delete_FP_20")
    checks = {}
    for arm in arms:
        spread = {}
        for seed in SEEDS:
            means, improves, scene = [], [], Counter()
            for weather in conditions:
                column = results[f"{seed}/{weather}"]
                old, new = (column["scores"][r] for r in (baseline, arm))
                means.append(100*(new["policies"]["F"]["0.7"]["ap"]-old["policies"]["F"]["0.7"]["ap"]))
                improves.append({level: old_value is not None and new_value is not None and
                                 new_value["fp_per_frame"] < old_value["fp_per_frame"]
                                 for level in ("0.4", "0.5")
                                 for old_value, new_value in [(old["fp_at_recall"][level], new["fp_at_recall"][level])]})
                before, after = (column["scenes"][r] for r in (baseline, arm))
                require(before.keys() == after.keys(), f"Paired scene roster differs: {seed}/{weather}/{arm}")
                for name, scores in after.items():
                    scene[name] += 100*(scores["F"]["0.7"]["ap"]-before[name]["F"]["0.7"]["ap"])/2
            spread[seed] = dict(adverse_pp=sum(means)/2, fp_improved=improves,
                                scene_adverse_pp=dict(scene),
                                passed=sum(means)/2 >= PROTOCOL["room_pp"] and sum(v > 0 for v in scene.values()) >= 2
                                and all(any(r.values()) for r in improves))
        checks[arm] = dict(seeds=spread, supported=all(row["passed"] for row in spread.values()))
    counts = Counter()
    for name, row in results.items():
        if name.endswith(("/fog", "/snow")):
            counts.update(row["r4"])
    verdicts = []
    if any(checks[arm]["supported"] for arm in arms[:2]):
        verdicts.append("RANK_PRE_NMS")
    if any(checks[arm]["supported"] for arm in arms[2:]):
        verdicts.append("PRUNE_ONLY")
    if counts and counts["DENSE_NO_EDGE"] > sum(counts.values())/2:
        verdicts.append("BOX_BOTTLENECK")
    if not verdicts:
        verdicts.append("NO_STABLE_ROOM")
    return verdicts, checks, dict(counts)


def publish(root, receipt):
    path = safe(root, "COMPLETE.json")
    if not path.is_file():
        safe(root, "Q0_VERDICT.md").write_text("# Q0 裁决\n\n**INCOMPLETE**\n\n全量冻结诊断尚未通过。\n",
                                               encoding="utf-8")
        return ["INCOMPLETE"]
    proof = read(path)
    full = safe(root, "PARITY_FULL.json")
    parity = read(full)
    from .contract import identity
    require(proof["status"] == "COMPLETE" and proof["input"] == identity(receipt)
            and proof["parity_sha"] == digest(full) and proof["frames"] == 4974
            and parity["status"] == "PASS" and parity["all_native_AP_compared"]
            and parity["frames"] == 4974, "Incomplete or changed full replay")
    folder = safe(root, "replay", "full")
    for file, sha in parity["artifacts"].items():
        require(digest(safe(folder, file)) == sha, f"Replay artifact changed: {file}")
    results = read(safe(folder, "RESULTS.json"))
    verdicts, checks, r4 = decide(results)
    write(safe(root, "VERDICT.json"), dict(status="COMPLETE", verdicts=verdicts, checks=checks, r4=r4,
                                         input=proof["input"], parity=proof["parity_sha"]))
    lines = ["# Q0 裁决", "", "、".join(f"**{v}**" for v in verdicts), "",
             "两份冻结权重、三种天气各 829 帧共 4,974 帧。R0 已对账未舍入的四种 AP 口径。",
             "R1、R2、R3 使用标签构造诊断参照。R4 记录候选几何和消失阶段。",
             "", "| 参照 | a 雾雪 F AP70 差值（百分点） | b 雾雪 F AP70 差值（百分点） | 继续线 |",
             "| --- | ---: | ---: | --- |"]
    for name, row in checks.items():
        lines.append(f"| {name} | {row['seeds']['a']['adverse_pp']:+.3f} | "
                     f"{row['seeds']['b']['adverse_pp']:+.3f} | {'达到' if row['supported'] else '未达到'} |")
    lines.extend(["", "继续线要求两个种子分别至少 +0.50 个百分点、各有至少两个正向场景，"
                      "并且每个种子的雾、雪各有一档固定目标召回的误检改善。",
                  "", "R4 雾雪归因计数"])
    lines.extend(f"- {name} · {count}" for name, count in sorted(r4.items()))
    lines.extend(["", "质量头阈值、改框上界和 A1 训练均未执行。"])
    safe(root, "Q0_VERDICT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return verdicts


def pack(root):
    output = safe(root, "formal20_q0_audit.tar.gz")
    with NamedTemporaryFile(dir=root, prefix=".q0-audit-", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tarfile.open(tmp, "w:gz", compresslevel=3) as archive:
            files = [*root.glob("*.json"), *root.glob("*.md"), *root.glob("*.log"),
                     *root.glob("replay/*/*.json"), *root.glob("replay/*/*.csv")]
            for path in sorted(set(files)):
                if path.name == "AUDIT_SHA256.json":
                    continue
                relative = path.relative_to(root)
                require(safe(root, relative) == path and path.is_file(), f"Unexpected archive object: {path}")
                archive.add(path, arcname=relative.as_posix(), recursive=False)
            for name in ("SOURCE_SHA256.json", "q0_protocol.json", "README.md"):
                archive.add(HERE / name, arcname=f"source/{name}", recursive=False)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    write(safe(root, "AUDIT_SHA256.json"), dict(file=output.name, sha256=digest(output)))
    print(f"AUDIT {output} SHA-256 {digest(output)}", flush=True)
