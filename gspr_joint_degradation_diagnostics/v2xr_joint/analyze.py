"""Keep the two V2X-R factorials and their evidence decisions together."""
from collections import Counter

from ..common import text, write
from ..p0_report_audit import paired_paths
from ..scoring import count_scores, factorial, render_effect, summarize, tables

P1 = dict(background_raw={'V2': 1, 'V0': -1}, background_after_denoise={'V3': 1, 'V1': -1},
          denoise_only={'V1': 1, 'V0': -1}, interaction={'V3': 1, 'V1': -1, 'V2': -1, 'V0': 1},
          peer_background_raw={'V6': 1, 'V0': -1}, peer_background_after_denoise={'V7': 1, 'V1': -1})
P2 = dict(background_raw={'V2': 1, 'V0': -1}, background_after_target={'V5': 1, 'V4': -1},
          target_only={'V4': 1, 'V0': -1}, target_with_restored_background={'V5': 1, 'V2': -1},
          joint_vs_original={'V5': 1, 'V0': -1}, interaction={'V5': 1, 'V4': -1, 'V2': -1, 'V0': 1})
REPORTS = ('FINAL_REPORT.md', 'FINAL_RESULTS.json', 'AP_COMPARISON.csv', 'P1_DENOISE_FACTORIAL.json',
           'P2_TARGET_BACKGROUND_FACTORIAL.json', 'TARGET_PROTECTION_AUDIT.json', 'SOURCE_LABEL_AUDIT.json',
           'CONTRAST_DIAGNOSTICS.json', 'BOUNDARY_FP_REPORT.json', 'LAYER_ATTRIBUTION_REPORT.json',
           'SCENE_COMPARISON.csv', 'RESEARCH_DECISION.json')


def supported(item):
    return (item.get('evidence') in {'recheck', 'priority'} and item.get('stable_positive', False) and
            item.get('net_recovery', 1) > 0 and item.get('fp_budget_pass', True))


def decision(p1, p2, labels, cfg, mode):
    independent = p1['background_after_denoise']
    joint = p2['background_after_target']
    interaction = p2['interaction']
    raw = p2['background_raw'].get('pooled_pp')
    p1_effect = independent.get('pooled_pp')
    p2_effect = joint.get('pooled_pp')
    return dict(source_labels_verified=labels['verified'],
          independent_background_value=('unmeasured_labels' if not labels['verified'] else
              'supported' if supported(independent) else 'limited_overlap_possible' if
              p1_effect is not None and abs(p1_effect) < cfg['ap_limited_pp'] and supported(p1['denoise_only'])
              and supported(p1['background_raw'])
              else 'insufficient'),
          joint_additional_background_value=supported(joint), stable_interaction=supported(interaction),
          target_state_sign_reversal=raw is not None and p2_effect is not None and raw < 0 < p2_effect,
          joint_design_candidate=supported(joint) and supported(interaction),
          peer_extension_eligible=mode == 'pilot' and labels['verified'] and supported(p1['peer_background_after_denoise']),
          feature_contrast_causal_claim=False)


def boundaries(rows, cfg):
    out = {}
    for row in rows:
        for name, value in row['boundaries'].items():
            summary = out.setdefault(name, dict(near_target_added=0, near_target_removed=0, by_boundary={}))
            for key in ('near_target_added', 'near_target_removed'):
                summary[key] += value[key]
            for boundary, counts in value['by_boundary'].items():
                n = len(cfg['boundary_distance_m'])
                stat = summary['by_boundary'].setdefault(boundary, dict(area_m2=[0.]*n, added=[0]*n, removed=[0]*n, missing=Counter()))
                if 'area_m2' in counts:
                    for key in ('area_m2', 'added', 'removed'):
                        stat[key] = [a+b for a, b in zip(stat[key], counts[key], strict=True)]
                stat['missing'].update({k: v for k, v in counts.items() if isinstance(v, int)})
    for arm in out.values():
        for stat in arm['by_boundary'].values():
            stat['net'] = [a-b for a, b in zip(stat['added'], stat['removed'], strict=True)]
            for name in ('added', 'removed', 'net'):
                stat[f'{name}_per_1000_m2_frame'] = [1000*n/a if a else None for n, a in zip(stat[name], stat['area_m2'], strict=True)]
    return out


def publish(out, frames, labels, cfg, mode, contract, task='v2xr'):
    p1, p2, arms, decisions = {}, {}, {}, {}
    feature, protection, boundary, layer = {}, {}, {}, {}
    name = 'P1＋P2' if task == 'v2xr' else task.upper()
    lines = [f'# {name} V2X-R', '', '固定晴天真值，使用官方按帧累计 AP。区间按场景配对重采样，仅反映当前验证集。']
    if task == 'p2':
        lines += ['', '每帧复用 P1 的 Clean、V0、V2 推理以及固定探针的晴天参考特征。']
    for weather in frames[0]['weather']:
        rows = [v['weather'][weather] for v in frames]
        p1[weather], p2[weather] = (factorial(rows, p, cfg, True) for p in (P1, P2))
        arms[weather] = summarize(rows, 'V0', cfg, True)
        decisions[weather] = decision(p1[weather], p2[weather], labels[weather], cfg, mode)
        omitted = {'p1': ('joint_additional_background_value', 'stable_interaction', 'target_state_sign_reversal', 'joint_design_candidate'),
                   'p2': ('independent_background_value', 'peer_extension_eligible')}
        for key in omitted.get(task, ()):
            del decisions[weather][key]
        feature[weather] = [dict(frame=r['frame'], contrasts=r['contrasts']) for r in rows if r['contrasts']]
        protection[weather] = [dict(frame=r['frame'], invariant=r['invariant'], partition=r['partition'],
                                    arms=r['protection']) for r in rows]
        boundary[weather] = dict(summary=boundaries(rows, cfg), frames=[dict(frame=r['frame'], arms=r['boundaries']) for r in rows])
        scenarios = {n: {n: 1, 'V2': -1} for n in arms[weather] if n.startswith(('D2', 'D3', 'D4'))}
        traces = [r['propagation'] for r in rows if 'D1' in r['propagation']]
        layer[weather] = dict(same_frame_vs_D1=factorial(rows, scenarios, cfg, True),
            D1_first_stage_hist=Counter(t['D1']['first'] or 'none' for t in traces),
            same_frame_target_rms=paired_paths([{'arms': p} for p in traces]),
            per_frame=[dict(frame=r['frame'], paths=r['propagation'], stages={n: v['targets'] for n, v in r['arms'].items()
                       if n.startswith('D') and 'targets' in v}) for r in rows if r['propagation']])
        lines += ['', f'## {weather}', '']
        effects = [('原背景恢复', p1[weather]['background_raw'])]
        if task != 'p2':
            lines.append(f'- 理想去噪来源验收 {"通过" if labels[weather]["verified"] else "失败，去噪相关对照缺少证据"}。')
            effects.append(('去噪后背景恢复', p1[weather]['background_after_denoise']))
        if task != 'p1':
            effects.extend([('仅目标恢复', p2[weather]['target_only']), ('目标恢复后追加背景恢复', p2[weather]['background_after_target']),
                            ('P2 交互', p2[weather]['interaction'])])
        for label, item in effects:
            lines.append(f'- {label}，{render_effect(item)}。')
        lines.append('- 目标和背景特征来自同一固定探针与匹配网格。特征幅值、候选框竞争及边界误检用于定位变化。')
    clean = dict(frames=len(frames), ap=count_scores([r['clean'] for r in frames], True), scene_ap70={
        s: count_scores([r['clean'] for r in frames if r['frame'][0] == s], True)['0.7'] |
        {'same_cohort_delta_vs_baseline_pp': None} for s in sorted({r['frame'][0] for r in frames})})
    tables(out, {'clean': {'Clean': clean}, **arms})
    reports = list(REPORTS)
    for other, filename, data in (('p2', 'P1_DENOISE_FACTORIAL.json', p1), ('p1', 'P2_TARGET_BACKGROUND_FACTORIAL.json', p2)):
        if task == other:
            reports.remove(filename)
        else:
            write(out / filename, data)
    write(out / 'TARGET_PROTECTION_AUDIT.json', protection)
    write(out / 'SOURCE_LABEL_AUDIT.json', dict(preflight=labels, observed={w: [dict(frame=r['frame'], scans=r['weather'][w]['source'])
                                                                            for r in frames] for w in p1}))
    write(out / 'CONTRAST_DIAGNOSTICS.json', dict(probes=feature, bins=dict(distance=cfg['distance_m'], baseline_points=cfg['point_counts']),
                                               interpretation='fixed matched space, no causal contrast claim'))
    write(out / 'BOUNDARY_FP_REPORT.json', dict(lower_edges_m=cfg['boundary_distance_m'], weather=boundary))
    write(out / 'LAYER_ATTRIBUTION_REPORT.json', layer)
    write(out / 'FINAL_RESULTS.json', dict(contract=contract, mode=mode, clean=clean, weather=arms))
    write(out / 'RESEARCH_DECISION.json', dict(contract=contract, mode=mode, weather=decisions))
    text(out / 'FINAL_REPORT.md', '\n'.join(lines)+'\n')
    return tuple(reports)
