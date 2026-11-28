"""Publish the stage-one study after all three independently sealed analyses."""
import argparse
from pathlib import Path

from hgr_diagnostics.common import ADVERSE, CFG, WEATHERS, cache_manifest, checked, read_json, sealed, write_json, write_text
from hgr_diagnostics.statistics import describe

WORDS = {"supported": "得到支持", "unsupported": "未达到预设门槛", "insufficient": "证据不足"}


def combine(per_weather):
    unique = set(per_weather.values())
    return unique.pop() if len(unique) == 1 else "insufficient"


def run(run_dir):
    cache, cache_id, manifest = cache_manifest(run_dir)
    for name in ("D1", "D2", "D3"):
        checked(run_dir / name / "COMPLETE.json", cache_id)
    d1, d2, d3 = (read_json(run_dir / s / f"{s}.json") for s in ("D1", "D2", "D3"))
    d1_verdict = {w: d1[w]["verdict"] for w in ADVERSE}
    d2_verdict = {w: d2["weather"][w]["verdict"] for w in ADVERSE}
    conclusions = dict(D1=combine(d1_verdict), D2=combine(d2_verdict), D3=d3["verdicts"]["all"])
    decision = dict(cache_id=cache_id, conclusions=conclusions, first_candidate=d3["recommended"],
                    d1_per_weather=d1_verdict, d2_per_weather=d2_verdict, d3_per_candidate=d3["verdicts"])
    write_json(run_dir / "FINAL_RESULTS.json", decision)
    lines = ["# HGR 第一阶段研究报告", "",
             f"冻结 LiDAR-only A1 第 20 轮。三种天气各 {manifest['frames']} 帧，"
             f"每种天气使用同一批 {manifest['fixed_targets']} 个晴天目标。"
             "检测匹配使用俯视框重叠比例 0.7。区间使用连续帧块或留出场景的配对重采样。", "",
             "公共缓存使用 PyTorch 严格确定性推理。九个烟测帧记录了原设置的重复差异、"
             "确定性设置下观察器开关的逐值检查，以及两种设置的固定目标匹配对照。", "",
             "| 问题 | 判断 |", "|---|---|",
             f"| 跨车互补是否有足够数据支撑 | {WORDS[conclusions['D1']]} |",
             f"| GSPR 是否能帮助定位天气退化 | {WORDS[conclusions['D2']]} |",
             f"| 第一层几何是否具有独立监督价值 | {WORDS[conclusions['D3']]} |",
             f"| 建议进入下一阶段的描述 | {(d3['recommended'] or '暂无')} |",
             "", "## 分天气结果", "",
             "| 天气 | 有独立点来源证据 | 缓存复测 F AP70 | 历史 A1 F AP70 | D1 漏检可补偿比例 | D2 控制后 M5 增量 |",
             "|---|---|---:|---:|---:|---:|"]
    for w in WEATHERS:
        ap = manifest["inference"][w]["fixed_ap"]["0.7"]
        measure = d2["weather"].get(w, {}).get("controlled", {}).get("M5_minus_M2_pr_auc")
        source = "有" if manifest["source_labels"][w]["verified"] else "未验收"
        lines.append(f"| {w} | {source} | {ap:.6f} | {CFG['official_archive_ap70'][w]:.6f} | "
                     f"{describe(d1[w]['potential_of_misses'])} | {describe(measure) if measure else '晴天对照'} |")
    for w in ADVERSE:
        lines.append(f"\n- {w} 的互补观测判断为{WORDS[d1_verdict[w]]}，GSPR 掩码判断为{WORDS[d2_verdict[w]]}。")
    lines += ["", "## 第一层几何的独立价值", "",
              "| 拟合天气 → 验证天气 | C3 相对 C2 的漏检识别面积差 | 误检识别面积差 |",
              "|---|---:|---:|"]
    for source, target in (("fog", "fog"), ("snow", "snow"), ("fog", "snow"), ("snow", "fog")):
        contrasts = {r["task"]: r["pr_auc"] for r in d3["comparisons"] if r["method"] == "C3"
                     and (r["train_weather"], r["test_weather"]) == (source, target)}
        lines.append(f"| {source} → {target} | {describe(contrasts['target'])} | {describe(contrasts['prediction'])} |")
    lines += ["", "| 候选 | 最低天气覆盖率 | 判定 | 晴天参考下有独立支持的多车差值 |",
              "|---|---:|---|---|"]
    for row in d3["priorities"]:
        stable = "两种天气均有正向区间" if row["positive_verified_multicar_gain"] else "证据不足"
        lines.append(f"| {row['descriptor'].upper()} | {row['minimum_coverage']:.2%} | {WORDS[row['verdict']]} | {stable} |")
    lines += ["", "## 解读范围", "",
              "- 互补观测说明当前漏检仍有可用观测，重建的检测收益需要后续干预实验。",
              "- 配对点数与几何变化按同车同柱统计。摄像头文件仅用于复用官方视野，检测输入为激光雷达。",
              "- 柱体编码差异单独解释。来源标签来自官方读入的回波标记，连续天气点与晴天点没有逐点配对。",
              "- 留出场景只有六个。探针和区间描述本验证集上的关联，单项比较未校正多重检验。",
              "", "## 结果文件", "",
              "- [D1 跨车观测](D1/D1_REPORT.md)",
              "- [D2 天气退化掩码](D2/D2_REPORT.md)",
              "- [D3 第一层几何](D3/D3_REPORT.md)",
              "- [公共缓存身份与模型复测](cache/manifest.json)",
              "- [烟测前向等价记录](cache/smoke_equivalence.json)",
              "- [训练集分箱统计](cache/train_bins.json)"]
    write_text(run_dir / "FINAL_REPORT.md", "\n".join(lines)+"\n")
    write_text(run_dir / "AI_CONTEXT_APPEND.md",
               "\n".join(["## HGR 第一阶段机制诊断", "",
               f"冻结 V2X-R LiDAR-only A1 第 20 轮，权重 SHA-256 `{CFG['weight_sha256']}`。",
               f"三种天气各 {manifest['frames']} 帧，固定目标各 {manifest['fixed_targets']} 个。",
               f"公共缓存身份 `{cache_id}`。真实烟测通过，D1、D2、D3 同源并行完成。",
               f"D1 {WORDS[conclusions['D1']]}，D2 {WORDS[conclusions['D2']]}，D3 {WORDS[conclusions['D3']]}。",
               f"优先进入后续验证的几何描述为 {(d3['recommended'] or '暂无')}。",
               "", "见 [完整研究报告](FINAL_REPORT.md) 和各实验结果目录。"])+"\n")
    sealed(run_dir / "COMPLETE.json", ("FINAL_REPORT.md", "FINAL_RESULTS.json", "AI_CONTEXT_APPEND.md"), cache_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    run(parser.parse_args().run.resolve())
