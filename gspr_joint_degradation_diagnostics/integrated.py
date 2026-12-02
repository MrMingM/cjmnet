"""Publish one bounded synthesis even if only part of Stage 1 has run."""
from .common import checked_complete, read, text
from .scoring import render_effect


def completed(root, relative):
    folder = root / relative
    if (folder / 'COMPLETE.json').is_file():
        try:
            checked_complete(folder)
        except (OSError, ValueError, KeyError, TypeError):
            return None, '报告校验失败'
        return folder, '已完成'
    return None, '缺少已完成报告'


def update(root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / '.integration.lock').open('a+b') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        build(root)


def build(root):
    p0, status0 = completed(root, 'p0')
    p1, status1 = completed(root, 'v2xr/p1/pilot')
    p2, status2 = completed(root, 'v2xr/p2/pilot')
    if p1 and p2:
        link = read(p2 / 'P2_SHARED_BASELINE.json')
        if link != dict(p1_contract=read(p1 / 'CONTRACT.json')['id'], frames=read(p1 / 'RESULT_INDEX.json')):
            p2, status2 = None, '共享基线校验失败'
    elif not ((root / 'v2xr/p1').exists() or (root / 'v2xr/p2').exists()):
        p1, status1 = completed(root, 'v2xr/pilot')
        p2, status2 = p1, status1
    p3, status3 = completed(root, 'scorw/pilot')
    labels = {'P0': status0, 'P1': status1, 'P2': status2, 'P3': status3}
    lines = ['# 第一阶段退化机制综合报告', '', '本报告使用已通过输出校验的阶段。两套数据的 AP 差值各自在本数据集内解释。', '']
    lines.extend(f'- {name} {status}。' for name, status in labels.items())
    lines += ['', '## 1. A7 中变化最早出现在哪里']
    if p0:
        for w, row in read(p0 / 'P0_LAYER_SUMMARY.json').items():
            lines.append(f'- {w} 在原六帧中最早记录到 `{row["D1_earliest"]}`。逐帧和逐场景证据保存在 P0 层报告。')
    else:
        lines.append('等待 P0 核验原始逐层报告。')
    lines += ['', '## 2–4. 点级去噪之后的背景作用、雾雪反差和联合恢复']
    p1_decision = read(p1 / 'RESEARCH_DECISION.json')['weather'] if p1 else {}
    p2_decision = read(p2 / 'RESEARCH_DECISION.json')['weather'] if p2 else {}
    denoise = read(p1 / 'P1_DENOISE_FACTORIAL.json') if p1 else {}
    together = read(p2 / 'P2_TARGET_BACKGROUND_FACTORIAL.json') if p2 else {}
    for weather in sorted(p1_decision.keys() | p2_decision.keys()):
        lines += ['', f'### {weather}', '']
        if weather in denoise:
            effect = render_effect(denoise[weather]['background_after_denoise'])
            lines.append(f'- 去噪后追加背景恢复，{effect}，判定 `{p1_decision[weather]["independent_background_value"]}`。')
        if weather in together:
            effects = together[weather]
            lines += [f'- 原始目标状态的背景恢复，{render_effect(effects["background_raw"])}。',
                      f'- 目标恢复后的背景恢复，{render_effect(effects["background_after_target"])}。',
                      f'- 联合因素交互，{render_effect(effects["interaction"])}。符号反转为 `{p2_decision[weather]["target_state_sign_reversal"]}`。']
    if not p1:
        lines.append('等待 P1 的去噪与背景对照。')
    if not p2:
        lines.append('等待 P2 的目标与背景同帧对照。')
    lines += ['', '## 5–6. 强度、目标几何和背景几何的改善空间']
    p3_decision = None
    if p3:
        p3_decision = read(p3 / 'RESEARCH_DECISION.json')
        geometry = read(p3 / 'GEOMETRY_INTENSITY_FACTORIAL.json')
        for key, title in [('intensity_sparse', '稀疏输入下的强度恢复'), ('target_geometry', '目标几何恢复'),
                           ('full_geometry', '全图几何恢复'), ('added_background_geometry', '额外背景几何')]:
            lines.append(f'- {title}，{render_effect(geometry[key])}。')
    else:
        lines.append('等待 P3 的固定去噪基线对照。')
    lines += ['', '## 7–8. 两个研究方向及联合方案']
    physical = p3_decision.get('retain_direction_one_for_independent_recheck') if p3_decision else None
    physical_text = {None: '待补', False: '目前不足以同时支持几何恢复和逐路径校正', True: '支持进入独立天气模拟器复验'}
    supported = [w for w, d in p1_decision.items() if d['independent_background_value'] == 'supported']
    joint = [w for w, d in p2_decision.items() if d['joint_design_candidate']]
    lines += [f'- 方向一 {physical_text[physical]}。',
              f'- 方向二有去噪后背景证据的天气为 {"、".join(supported) if supported else "无" if p1 else "待补"}。',
              f'- 支持进一步研究目标与背景联合干预的天气为 {"、".join(joint) if joint else "无" if p2 else "待补"}。',
              '', '## 9. 待验证假设', '', '独立天气模拟下逐路径校正能否超过幅度和饱和匹配的简单对照。去噪后剩余的背景作用来自哪一条单车编码或融合路径。目标与背景的特征区分指标能否预测检测变化。',
              '', '## 10. 可解释范围', '', '这些是冻结模型和当前验证集上的理想观测干预。配对晴天、目标标注和完整模拟器来源是离线诊断信息。特征幅值和边界分布用于描述关联。恢复的反事实弱回波可能会在 1/255 量化时消失。']
    text(root / 'STAGE1_INTEGRATED_REPORT.md', '\n'.join(lines)+'\n')
