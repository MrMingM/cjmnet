"""Finalize R1-Fair, preserving the already completed LR0 reference."""
import fcntl
import os

import torch

from common import atomic_json, read_json, sha256
from opencood.hypes_yaml import yaml_utils

from v2xr_mdd_reproduction.acceptance import HERE, LR0, bind
from v2xr_mdd_reproduction.analysis_results import feature_readout, paired, target_analysis
from v2xr_mdd_reproduction.evaluation import EVAL_SEEDS, WEATHERS, evaluate
from v2xr_mdd_reproduction.model import Detector
from v2xr_mdd_reproduction.training import train


def write_report(path, lines):
    text = '\n'.join(lines) + '\n'
    if path.is_file():
        if path.read_text(encoding='utf-8') != text:
            raise ValueError(f'Existing formal report differs: {path}')
        return
    temporary = path.with_suffix('.tmp')
    temporary.write_text(text, encoding='utf-8', newline='\n')
    temporary.replace(path)


def comparisons(root, baseline, report):
    a, b = baseline['results'], report['evaluation']['results']
    lines = ['# R0 与 R1-Fair', '', '| 方法 | Clean F AP70 | Fog F AP70 | Snow F AP70 |',
             '|---|---:|---:|---:|']
    for label, source in (('R0 · 双模态 AttFuse', a), ('R1 · 双模态 AttFuse + MDD', b)):
        lines.append(f'| {label} | ' + ' | '.join(f"{source[w]['AP']['F']['ap70']:.3%}" for w in WEATHERS) + ' |')
    lines.append('| R1−R0（百分点） | ' + ' | '.join(
        f"{report['paired']['results'][w]['delta_pp']:+.3f}" for w in WEATHERS) + ' |')
    lines += ['', '| 天气 | 协议 | 方法 | AP30 | AP50 | AP70 |', '|---|---|---|---:|---:|---:|']
    for weather in WEATHERS:
        for protocol in ('O', 'O*', 'F'):
            for label, src in (('R0', a), ('R1', b)):
                ap = src[weather]['AP'][protocol]
                lines.append(f'| {weather} | {protocol} | {label} | '
                             + ' | '.join(f'{ap[k]:.3%}' for k in ('ap30', 'ap50', 'ap70')) + ' |')
    lines += ['', '| 天气 | F AP70 差值（百分点） | 95% 配对区间 | 场景数 |',
              '|---|---:|---:|---:|']
    for w, row in report['paired']['results'].items():
        lo, hi = row['interval95_pp']
        lines.append(f"| {w} | {row['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {row['scenes']} |")
    lines += ['', '按场景内连续 16 帧成组，同一组抽样同时用于 R0 和 R1。只有少量独立场景、每种方法只有一个训练种子，区间反映本验证集内的不确定性。', '',
              '## 论文参考结果', '',
              '论文表 5 的 MDD AttFuse 参考 AP70 为 Clean 81.96%、Fog 68.64%、Snow 66.86%。'
              '作者原配方每批 2 帧、30 轮，原始输入允许补点，评测入口采用当天气真值。'
              '本表按 LR0 的 20 轮预算和固定 Clean 真值定义比较。'
              ' [论文表 5](https://arxiv.org/html/2411.08402v5#S5.T5)']
    write_report(root / 'R0_R1_COMPARISON.md', lines)


def methods(root, report):
    selected, training = report['selected'], report['training']
    lines = ['# R1-Fair 方法复现报告', '',
             f"选中第 {selected['epoch']} 轮，权重 SHA256 `{selected['sha256']}`。",
             f"训练 20 轮、{training['updates']:,} 次更新，轮内累计 {training['epoch_seconds']/3600:.2f} 小时，"
             f"训练峰值已分配显存 {training['peak_allocated_bytes']/2**30:.2f} GiB。",
             '训练与评测运行在物理卡 1，PCI 地址 0000:0a:00.0。', '',
             '1. 直接执行作者的检测前向、Radar 条件扩散、三步采样、U-Net 和 LiDAR 非零位置掩码。',
             '2. 去噪目标来自当前天气文件绿色标签等于零的点，经作者的坐标投影和点柱化后编码。',
             '3. 训练使用原分类、框回归和去噪损失。损失轮次参数沿用作者训练入口的默认值 1。'
             '逐帧固定评测噪声，种子在下表列出。',
             '4. 适配改动包括保留真实空槽、去掉补点、验证关闭监督及其损失。'
             f"批大小 8 的验收策略为 `{training['strategy']}`，详见源码审查。",
             '5. 同 LR0 的训练清单、天气比例、点云裁剪、批大小、优化更新次数、调度和固定真值。'
             'R1 从随机参数开始，MDD 新增初始化和采样会改变实际随机序列。',
             '6. 对照固定了更新预算，单步计算耗时以及去噪阶段对共享编码器批归一化的影响属于方法差异。'
             '按相同轮数比较，收敛上限待额外实验。',
             '7. Fog/Snow 变化见下面的验证差值和配对区间。',
             '8. Clean 的变化见同一张表。',
             '9. 目标分层见后表和 TARGET_SUMMARY.json。恢复/丢失都是同一固定真值目标在框重叠阈值 0.7 下的状态变化。',
             '10. 结果只支持本数据、预算与训练种子的比较。标签目标几何、独立场景数量、随机种子'
             '和作者原配方差异限制对论文数值及其他数据的外推。平方特征误差只用于描述特征变化。', '',
             '| 天气 | F AP70 差值（百分点） | 95% 区间 | R1 推理帧/秒 | 峰值已分配 GiB |',
             '|---|---:|---:|---:|---:|']
    for weather in WEATHERS:
        result = report['paired']['results'][weather]
        perf = report['evaluation']['performance'][weather]
        lo, hi = result['interval95_pp']
        lines.append(f"| {weather} | {result['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                     f"{perf['inference_fps']:.2f} | {perf['peak_gpu_allocated_bytes']/2**30:.2f} |")
    lines.append('')
    for weather in WEATHERS:
        result = report['paired']['results'][weather]
        delta = result['delta_pp']
        lo, hi = result['interval95_pp']
        direction = '提高' if delta > 0 else '下降' if delta < 0 else '持平'
        evidence = '区间包含零' if lo <= 0 <= hi else '区间未包含零'
        lines.append(f'- {weather} 的 F AP70 {direction}，差值 {delta:+.3f} 个百分点，{evidence}。')
    lines += ['', '| 推理种子 | Clean F AP70 | Fog F AP70 | Snow F AP70 |', '|---:|---:|---:|---:|']
    for value, results in report['seed_sensitivity'].items():
        lines.append(f'| {value} | ' + ' | '.join(f'{results[w]:.3%}' for w in WEATHERS) + ' |')
    lines += ['', '| 天气 | 全部恢复/丢失 | 仅邻车有点恢复/丢失 | 新增/减少误检 | 共同检出平均中心误差变化(m) |',
              '|---|---:|---:|---:|---:|']
    for weather, rows in report['targets']['weather'].items():
        a, n = rows['all'], rows.get('source/neighbor_only', {})
        drift = a.get('mean_center_error_delta_m')
        error_change = f'{drift:+.4f}' if drift is not None else '—'
        lines.append(f"| {weather} | {a.get('recovered', 0)} / {a.get('lost', 0)} | "
                     f"{n.get('recovered', 0)} / {n.get('lost', 0)} | {a['added_fp']} / {a['removed_fp']} | "
                     f"{error_change} |")
    lines += ['', '| 天气 | 分层 | 恢复 | 丢失 | 净变化 |', '|---|---|---:|---:|---:|']
    for weather, rows in report['targets']['weather'].items():
        for label, row in sorted(rows.items()):
            if label == 'all':
                continue
            added, lost = row.get('recovered', 0), row.get('lost', 0)
            lines.append(f'| {weather} | {label} | {added} | {lost} | {added-lost:+d} |')
    lines += ['', '特征诊断使用 12 个带原始绿通道标签的训练帧。在预测完成后独立编码去噪目标，'
              '比较 LiDAR 输入图和去噪图相对该目标的平方误差，详见 FEATURE_REPAIR.json。']
    write_report(root / 'METHOD_REPRODUCTION_REPORT.md', lines)


def append_context(root, report):
    path = HERE.parent / 'AI_CONTEXT.md'
    key = '## V2X-R R1-Fair 官方多模态扩散去噪'
    lines = ['', '', key, '',
             '直接复用 V2X-R 固定提交的 MDD；去噪目标由同一当前天气激光雷达点云的绿色标签筛选。'
             '统一 LR0 配方，从随机初始化训练 20 轮，每批 8 帧，共 20,200 次更新，使用海光物理卡 1。',
             f"第 {report['selected']['epoch']} 轮按 Clean O AP70 选中，SHA256 `{report['selected']['sha256']}`。",
             'Clean、Fog、Snow 各 829 帧，固定双模态 Clean 真值各 6,235 个。', '',
             '| 天气 | R1 F AP70 | 相对 R0（百分点） |', '|---|---:|---:|']
    for weather in WEATHERS:
        ap = report['evaluation']['results'][weather]['AP']['F']['ap70']
        difference = report['paired']['results'][weather]['delta_pp']
        lines.append(f'| {weather} | {ap:.3%} | {difference:+.3f} |')
    lines += ['', '训练保留真实空槽，验证关闭去噪真值，损失使用作者默认轮次，评测保留多个固定扰动种子。',
              f'产物目录 `{root}`。源码差异、逐目标统计和区间见该目录下的正式报告。', '']
    section = '\n'.join(lines)
    with path.open('r+', encoding='utf-8', newline='') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        existing = stream.read()
        if key not in existing:
            stream.write(section)
            stream.flush()
            os.fsync(stream.fileno())
        elif section.strip() not in existing:
            raise ValueError('Existing R1 context heading has different contents')


def formal(root, config, contract, smoke):
    paths = (HERE / 'formal.py', HERE / 'analysis_results.py',
             HERE.parent / 'v2xr_fusion_interaction/compare_paired.py',
             HERE.parent / 'v2xr_fusion_pot/diagnostics.py')
    bind(root / 'FORMAL_SOURCE.json', {str(path): sha256(path) for path in paths})
    rows = train(root, config, contract, smoke['recompute_unet'])
    best = min(rows, key=lambda row: (-row['clean_AP']['O']['ap70'], row['epoch']))
    selected = dict(epoch=best['epoch'], checkpoint=best['checkpoint'], sha256=best['checkpoint_sha256'],
                    clean_selection_o_ap70=best['clean_AP']['O']['ap70'], policy='best Clean O AP70, earliest tie')
    bind(root / 'selected.json', selected)
    if sha256(selected['checkpoint']) != selected['sha256']:
        raise ValueError('Selected model weights changed')
    model = Detector(yaml_utils.load_yaml(str(config)), smoke['recompute_unet']).to('cuda:0')
    model.load_state_dict(torch.load(selected['checkpoint'], map_location='cpu', weights_only=True), strict=True)
    baseline = read_json(LR0 / 'FINAL_RESULTS.json')['evaluation']
    all_evals = {}
    for seed in EVAL_SEEDS:
        destination = root / 'final_evaluation'
        if seed != EVAL_SEEDS[0]:
            destination = root / 'seed_sensitivity' / str(seed)
        all_evals[str(seed)] = evaluate(model, None, config, destination, WEATHERS, 829,
                                       contract, selected['sha256'], seed=seed)
    evaluation = all_evals[str(EVAL_SEEDS[0])]
    features = feature_readout(root, model, config, EVAL_SEEDS[0], selected['sha256'])
    del model
    torch.cuda.empty_cache()
    targets = target_analysis(root, config)
    confidence = paired(root, baseline, evaluation)
    report = dict(status='complete', experiment='R1-Fair', contract=contract, selected=selected,
                  evaluation=evaluation, main_seed=EVAL_SEEDS[0], seed_sensitivity={
                      value: {w: result['results'][w]['AP']['F']['ap70'] for w in WEATHERS}
                      for value, result in all_evals.items()}, targets=targets, paired=confidence,
                  feature_readout=features, physical_gpu=1, parameters=smoke['batch8']['parameters'],
                  mdd_parameters=smoke['batch8']['mdd_parameters'],
                  training=dict(epochs=len(rows), updates=sum(r['train_updates'] for r in rows),
                                epoch_seconds=sum(r['seconds'] for r in rows),
                                peak_allocated_bytes=max(r['peak_train_gpu_allocated_bytes'] for r in rows),
                                strategy=smoke['batch8']['strategy']))
    comparisons(root, baseline, report)
    methods(root, report)
    bind(root / 'FINAL_RESULTS.json', report)
    append_context(root, report)
    artifacts = ('FINAL_RESULTS.json', 'R0_R1_COMPARISON.md', 'METHOD_REPRODUCTION_REPORT.md',
                 'TARGET_COMPARISONS.jsonl', 'TARGET_SUMMARY.json', 'PAIRED_RESULTS.json',
                 'FEATURE_REPAIR.json', 'history.json', 'selected.json', 'final_evaluation/summary.json',
                 *(f'seed_sensitivity/{s}/summary.json' for s in EVAL_SEEDS[1:]))
    bind(root / 'COMPLETE.json', dict(status='complete', artifacts={p: sha256(root / p) for p in artifacts}))
