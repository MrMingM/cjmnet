"""Aggregate the frozen F protocol and evaluate each weather/operator separately."""
from collections import Counter
import csv
import io
import math

import numpy as np

from .common import ARMS, names_for
from .reference.evaluate import THRESHOLDS, ap_stats, paired_false_positives, stage_transitions
from scorw_diagnostics.core import text, write


def average(values):
    return float(np.mean(values)) if values else None


def metrics(rows):
    out = {str(round(level*100)): ap_stats([row['matches'][str(level)] for row in rows], level)
           for level in THRESHOLDS}
    return {**out, 'forward_seconds_mean': average([r['forward_seconds'] for r in rows])}


def percent(row):
    value = row['70']['ap']
    return 100*value if value is not None else None


def paired_scene(a, b, cfg):
    diffs = {s: a[s]-b[s] for s in a if a[s] is not None and b[s] is not None}
    x = np.asarray(list(diffs.values()))
    interval = None
    if len(x):
        rng = np.random.default_rng(cfg['seed'])
        sample = x[rng.integers(len(x), size=(cfg['bootstrap_samples'], len(x)))].mean(axis=1)
        interval = np.quantile(sample, [.025, .975]).tolist()
    leave = {s: average([t for v, t in diffs.items() if v != s]) for s in diffs}
    return dict(per_scene_pp=diffs, equal_scene_mean_pp=average(x.tolist()), paired_scene_interval_95_pp=interval,
                positive_scenes=int((x > 0).sum()), leave_one_scene_out_mean_pp=leave)


def compare_targets(cohort, bases, results, cfg):
    total, transition, strata = Counter(), Counter(), {}
    cases, errors = [], {}
    for (frame, observed), a, b in zip(cohort, bases, results, strict=True):
        transition.update(stage_transitions(a, b))
        fp = paired_false_positives(a, b)
        total.update(new_false_positives=fp['new'], removed_false_positives=fp['removed'])
        for i in fp['new_indices']:
            cases.append(dict(frame=frame, type='new_false_positive', box=b['boxes'][i], score=b['scores'][i]))
        for target, before in a['targets'].items():
            after, labels = b['targets'][target], observed[target]
            recovered = before['stage'] != 'detected' and after['stage'] == 'detected'
            lost = before['stage'] == 'detected' and after['stage'] != 'detected'
            total.update(recovered=int(recovered), lost=int(lost))
            if recovered or lost:
                cases.append(dict(frame=frame, target=target, type='recovered' if recovered else 'lost',
                                  before=before, after=after, observation=labels))
            if before['stage'] == after['stage'] == 'detected':
                for key in ('center_error_m', 'size_error_m', 'yaw_error_deg', 'matched_iou', 'matched_score'):
                    errors.setdefault(key, []).append(np.asarray(after[key])-np.asarray(before[key]))
            bins = [('ego_points', cfg['point_edges'], labels['ego_native_slots']),
                    ('ego_distance_m', cfg['distance_edges_m'], labels['distance_ego_m'])]
            groups = [k for k, v in labels.items() if isinstance(v, bool) and v]
            for kind, edges, value in bins:
                index = int(np.searchsorted(edges[1:], value, side='right'))
                high = edges[index+1] if index+1 < len(edges) else '+'
                groups.append(f'{kind}:[{edges[index]},{high})')
            for name in groups:
                item = strata.setdefault(name, Counter())
                item.update(targets=1, A0_detected=int(before['stage'] == 'detected'),
                            edited_detected=int(after['stage'] == 'detected'), recovered=int(recovered), lost=int(lost))
    total['net_recovered'] = total['recovered']-total['lost']
    return dict(target_counts=dict(total), first_failure_transitions=dict(transition), by_observation_and_size=strata,
                always_detected_mean_change={k: np.mean(v, axis=0).tolist() for k, v in errors.items()},
                always_detected_targets=len(errors.get('matched_iou', []))), cases


def attention_totals(rows):
    totals = {}
    for row in rows:
        for stride, values in row.get('attention', {}).items():
            totals.setdefault(stride, Counter()).update(values)
    report = {}
    for stride, raw in totals.items():
        extracted = {k: int(raw[k]) for k in ('sites', 'sources', 'requested_sites', 'no_valid_source_sites',
                                             'grid_sites', 'changed_sites', 'peer_pairs', 'fusion_components')}
        extracted['site_fraction'] = raw['sites']/raw['grid_sites'] if raw['grid_sites'] else None
        extracted['fusion_delta_rms'] = math.sqrt(raw['fusion_squared_delta']/raw['fusion_components']) if raw['fusion_components'] else None
        extracted['fusion_squared_delta'] = raw['fusion_squared_delta']
        for k in raw:
            if k in extracted or k == 'values':
                continue
            denom = raw['peer_pairs'] if 'cosine' in k else raw['values'] if k.startswith('value_norm') else raw['sites']
            extracted[k] = raw[k]/denom if denom else None
        report[stride] = extracted
    return report


def matching_totals(entries, arm, main, control):
    strata, totals, point_bins = {}, Counter(), {}
    for item in entries:
        for scale, row in item['control_matching'][arm].items():
            stat = strata.setdefault(scale, Counter())
            for k in ('requested_sites', 'sites', 'requested_sources', 'sources', 'incidental_site_overlap', 'incidental_source_overlap'):
                stat[k] += row[k]
                totals[k] += row[k]
            histogram = point_bins.setdefault(scale, {'requested': Counter(), 'matched': Counter()})
            for key, values in row['physical_point_source_bins'].items():
                histogram[key].update(dict(enumerate(values)))
    for scale, row in strata.items():
        row['site_fraction'] = row['sites']/row['requested_sites'] if row['requested_sites'] else None
        row['unmatched_sites'] = row['requested_sites']-row['sites']
        row['unmatched_sources'] = row['requested_sources']-row['sources']
        row['control_delta_rms'] = control[scale]['fusion_delta_rms']
        row['main_delta_rms'] = main[scale]['fusion_delta_rms']
        row['physical_point_source_bins'] = {key: [counts[i] for i in sorted(counts)]
                                             for key, counts in point_bins[scale].items()}
    def rms(data):
        n = sum(r['fusion_components'] for r in data.values())
        return math.sqrt(sum(r['fusion_squared_delta'] for r in data.values())/n) if n else None
    x, y = rms(main), rms(control)
    rule = next(iter(entries[0]['control_matching'][arm].values()))
    return dict(totals=dict(totals), per_stride=strata, coverage_sites=totals['sites']/totals['requested_sites'] if totals['requested_sites'] else None,
                coverage_sources=totals['sources']/totals['requested_sources'] if totals['requested_sources'] else None,
                main_amplitude_rms=x, control_amplitude_rms=y, amplitude_ratio=y/x if y is not None and x else None,
                exact_match_fields=rule['exact_match_fields'], physical_point_bin_edges=rule['physical_point_bin_edges'])


def decision(operator, cfg, performance, scene, matches, failures, source_verified, opportunity, phase):
    arm, *controls = names_for(operator, cfg)
    random, ordinary = controls[:-2], controls[-2:]
    a, b = percent(performance[arm]), percent(performance['A0'])
    q, o = [percent(performance[name]) for name in random], [percent(performance[name]) for name in ordinary]
    best = ordinary[int(np.argmax(o))] if None not in o else ordinary[0]
    compare = dict(base_pp=a-b if a is not None and b is not None else None,
                   random_mean_pp=a-average(q) if a is not None and None not in q else None,
                   ordinary_best_pp=a-max(o) if a is not None and None not in o else None,
                   ordinary_matched_pp=a-o[0] if a is not None and o[0] is not None else None,
                   ordinary_full_pp=a-o[1] if a is not None and o[1] is not None else None,
                   random_per_seed_pp={name: a-v if a is not None and v is not None else None for name, v in zip(random, q)})
    against_base, against_ordinary = paired_scene(scene[arm], scene['A0'], cfg), paired_scene(scene[arm], scene[best], cfg)
    against_random = paired_scene(scene[arm], {s: average([scene[n][s] for n in random]) if all(scene[n][s] is not None for n in random) else None for s in scene[arm]}, cfg)
    fps = performance[arm]['70']['FP']-performance['A0']['70']['FP']
    limit = max(1, cfg['fp_rate_budget']*performance['A0']['70']['FP'])
    paired_fp = failures[arm]['target_counts']
    observed_gain = paired_fp['net_recovered']
    lo, hi = cfg['amplitude_ratio_limits']
    match_ok, match_checks = {}, {}
    for name in (*random, ordinary[0]):
        row = matches[name]
        checks = {k: row[k] is not None and row[k] >= cfg['min_matching_fraction'] for k in ('coverage_sites', 'coverage_sources')}
        checks['amplitude_ratio'] = row['amplitude_ratio'] is not None and lo <= row['amplitude_ratio'] <= hi
        checks.update({f'stride_{stride}_coverage_sites': x['site_fraction'] >= cfg['min_matching_fraction']
                       for stride, x in row['per_stride'].items() if x['requested_sites'] >= 20})
        match_checks[name] = checks
        match_ok[name] = all(checks.values())
    robustness = against_base['positive_scenes'] >= cfg['minimum_positive_scenes'] and all(
        values['leave_one_scene_out_mean_pp'] and all(v is not None and v > 0 for v in values['leave_one_scene_out_mean_pp'].values())
        for values in (against_base, against_random, against_ordinary))
    threshold = {'base_pp': cfg['base_min_pp'], 'random_mean_pp': cfg['control_min_pp'], 'ordinary_best_pp': cfg['control_min_pp']}
    reasons = [k for k, gate in threshold.items() if compare[k] is None or compare[k]+1e-9 < gate]
    reasons += [k for k, passed in dict(net_recovery=observed_gain > 0, false_positives=fps <= limit and
               paired_fp['new_false_positives']-paired_fp['removed_false_positives'] <= limit,
               scene_robustness=robustness, source_labels=source_verified, matching=all(match_ok.values())).items() if not passed]
    if phase == 'smoke':
        status = 'engineering_only'
    elif not reasons:
        status = 'pilot_pass_full_eligible' if phase == 'pilot' else 'full_repeat_pass'
    elif not source_verified or not all(match_ok.values()):
        status = 'evidence_insufficient'
    else:
        status = 'stop_current_route'
    key = 'ego_missing_peer_support' if operator == 'A3' else 'any_missing_peer_support'
    fraction = opportunity['proportion_among_missed'].get(key)
    return dict(status=status, passes_full_gate=phase == 'pilot' and not reasons, reasons=reasons, contrasts=compare,
                versus_A0=against_base, versus_random=against_random, versus_A5=against_ordinary,
                strongest_A5_arm=best, matching_pass=match_ok, matching_checks=match_checks, false_positive_change=fps,
                false_positive_budget=limit, net_recovered=observed_gain, opportunity_fraction=fraction,
                opportunity_scarce=fraction is not None and fraction < cfg['opportunity_warning_fraction'])


def csv_file(path, rows):
    sink = io.StringIO()
    if rows:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    text(path, sink.getvalue())


def generate(target, mode, cfg, labels, observed, interventions, early, verified):
    performance, scenes, attention, matching, failure, scales, decisions, aptable, scene_rows, examples = {}, {}, {}, {}, {}, {}, {}, [], [], []
    scene_names = sorted({o['scene'] for o in observed})
    for weather in observed[0]['weather']:
        base = [o['weather'][weather]['A0'] for o in observed]
        cohort = [(f'{o["scene"]}/{o["stamp"]}', o['weather'][weather]['target_states']) for o in observed]
        entries = [r['weather'][weather] for r in interventions if weather in r['weather']]
        groups = {'A0': base}
        if entries:
            for name in entries[0]['arms']:
                if '_scale_' not in name:
                    groups[name] = [e['arms'][name] for e in entries]
        level = performance[weather] = {name: metrics(group) for name, group in groups.items()}
        scene_ap = scenes[weather] = {}
        for name, group in groups.items():
            row = level[name]
            aptable.append(dict(weather=weather, arm=name, frames=len(group), AP30_pct=percent({'70': row['30']}),
                                AP50_pct=percent({'70': row['50']}), AP70_pct=percent(row), **{k: row['70'][k] for k in ('GT', 'TP', 'FP', 'FN')},
                                forward_seconds_mean=row['forward_seconds_mean']))
            scene_ap[name] = {}
            for s in scene_names:
                ss = percent(metrics([d for f, d in zip(observed, group, strict=True) if f['scene'] == s]))
                scene_ap[name][s] = ss
                base_ap = scene_ap['A0'][s]
                scene_rows.append(dict(weather=weather, scene=s, arm=name, AP70_pct=ss,
                                       gain_vs_A0_pp=ss-base_ap if ss is not None and base_ap is not None else None))
        if not entries:
            continue
        diag = attention[weather] = {n: attention_totals(g) for n, g in groups.items() if n != 'A0'}
        matching[weather], failure[weather], scales[weather], decisions[weather] = {}, {}, {}, {}
        for name, g in groups.items():
            if name == 'A0':
                continue
            failure[weather][name], cases = compare_targets(cohort, base, g, cfg)
            if name in ARMS:
                examples.extend(dict(weather=weather, arm=name, **c) for c in cases)
            if name.startswith('A4_') or name.endswith('_matched'):
                matching[weather][name] = matching_totals(entries, name, diag[name.split('_')[1]], diag[name])
        for arm in ARMS:
            if arm not in groups:
                continue
            for name in sorted({n for e in entries for n in e['arms'] if n.startswith(f'{arm}_scale_')}):
                indices = [i for i, e in enumerate(entries) if name in e['arms']]
                g = [entries[i]['arms'][name] for i in indices]
                a0, main = [base[i] for i in indices], [groups[arm][i] for i in indices]
                scales[weather][name] = dict(frames=[cohort[i][0] for i in indices], A0=metrics(a0),
                    all_scales=metrics(main), this_scale=metrics(g), attention=attention_totals(g),
                    failure=compare_targets([cohort[i] for i in indices], a0, g, cfg)[0])
            decisions[weather][arm] = decision(arm, cfg, level, scene_ap, matching[weather], failure[weather],
                                               labels[weather]['verified'], early[weather], mode)
        if 'A1' in level and 'A2' in level:
            a1, a2 = percent(level['A1']), percent(level['A2'])
            performance[weather]['A2_minus_A1_AP70_pp'] = a2-a1 if a1 is not None and a2 is not None else None
    reports = dict(FINAL_RESULTS=dict(mode=mode, frames=[x[0] for x in cohort], results=performance, scene_AP70_pct=scenes,
                            exact_full_forward_verified=[list(x) for x in sorted(verified)]),
        OBSERVATION_STATE_AUDIT=dict(opportunities=early, frames=[dict(scene=o['scene'], stamp=o['stamp'],
            weather={w: {k: v for k, v in row.items() if k != 'A0'} for w, row in o['weather'].items()}) for o in observed]),
        SOURCE_LABEL_AUDIT=labels,
        INTERVENTION_COVERAGE={w: {a: {s: {k: v for k, v in x.items() if k in ('sites', 'sources', 'site_fraction', 'requested_sites', 'no_valid_source_sites', 'changed_sites', 'grid_sites')} for s, x in y.items()} for a, y in av.items()} for w, av in attention.items()},
        RANDOM_CONTROL_MATCHING=matching, ATTENTION_DIAGNOSTICS=attention, SCALE_DIAGNOSTICS=scales,
        FAILURE_STAGE_REPORT=failure, RESEARCH_DECISION=dict(mode=mode, weather=decisions,
          eligible={w: [a for a, v in arms.items() if v['passes_full_gate']] for w, arms in decisions.items()}))
    for name, report in reports.items():
        write(target / f'{name}.json', report)
    csv_file(target / 'AP_COMPARISON.csv', aptable)
    csv_file(target / 'SCENE_COMPARISON.csv', scene_rows)
    lines = ['# 恢复、误伤和新增误检', '', f'下列记录来自三种主干预，共 {len(examples)} 条。同一目标可能在不同干预中出现。', '']
    for c in examples:
        if c['type'] == 'new_false_positive':
            desc = f"新增误检（分数 {c['score']:.4f}，中心 XY {np.asarray(c['box'])[:, :2].mean(axis=0).round(2).tolist()}）"
        else:
            desc = f"目标 {c['target']}，{c['before']['stage']} → {c['after']['stage']}，自车有效点数 {c['observation']['ego_native_slots']}"
        lines.append(f"- {c['weather']} / {c['arm']} / {c['frame']}，{desc}。")
    text(target / 'FAILURE_CASES.md', '\n'.join(lines)+'\n')
    write_report(target, mode, performance, labels, early, decisions, failure)
    return reports['RESEARCH_DECISION']


def write_report(target, mode, performance, labels, early, decisions, failure):
    def value(v):
        return f'{v:+.2f}' if v is not None else '—'
    status = dict(engineering_only='仅工程验收', pilot_pass_full_eligible='允许全量复验', full_repeat_pass='全量复验通过',
                  evidence_insufficient='证据不足', stop_current_route='未达到继续研究门槛')
    title = {'A1': '仅移除受损内容', 'A2': '屏蔽并重新分配融合权重', 'A3': '替换自车查询'}
    lines = [f'# A1–A5 {mode} 结果', '', 'AP70 衡量车辆检测质量，要求检测框与目标框的重合度至少达到 70%。表中差值以百分点计。']
    if mode == 'full':
        lines += ['', '全量只复验同一配对验证集中通过子集门槛的天气和机制。其余结果保存在 Pilot 报告。']
    for w, arms in decisions.items():
        chance = early[w]['proportion_among_missed']
        lines += ['', f'## {w.capitalize()}', '',
                  f'- A0 的 AP70 为 {value(percent(performance[w]["A0"]))}%。',
                  f'- A0 漏检中，自车缺失且邻车仍有支持的比例为 {value(100*chance["ego_missing_peer_support"] if chance.get("ego_missing_peer_support") is not None else None)}%。',
                  f'- A0 漏检中，所有车辆均缺少可用观测的比例为 {value(100*chance["all_vehicles_no_usable_observation"] if chance.get("all_vehicles_no_usable_observation") is not None else None)}%。',
                  f'- 来源标记验收{"通过" if labels[w]["verified"] else "失败，已降级为点数代理"}。',
                  '', '| 干预 | 比 A0 | 比随机均值 | 比最强普通无点 | 恢复 / 误伤 / 新误检 | 判定 |', '|---|---:|---:|---:|---:|---|']
        for k, row in arms.items():
            delta, f = row['contrasts'], failure[w][k]['target_counts']
            lines.append(f'| {k} {title[k]} | {value(delta["base_pp"])} | {value(delta["random_mean_pp"])} | {value(delta["ordinary_best_pp"])} | {f["recovered"]} / {f["lost"]} / {f["new_false_positives"]} | {status[row["status"]]} |')
        if 'A2_minus_A1_AP70_pp' in performance[w]:
            lines += ['', f'A2 相对 A1 的变化为 {value(performance[w]["A2_minus_A1_AP70_pp"])} 个百分点。两者差值反映保留来源重新分配权重后的附加效果，需结合对应对照判断。']
        for k, row in arms.items():
            move = failure[w][k]['first_failure_transitions']
            lines += ['', f'{k} 恢复来源分解：原先没有合格框 {move.get("localization->detected", 0)} 个，原先分数不足 {move.get("classification_threshold->detected", 0)} 个，原先被重叠框筛选删除 {move.get("nms_suppression->detected", 0)} 个。' +
                      (' 可用邻车机会偏少。' if row['opportunity_scarce'] else '')]
        coarse = early[w].get('observation_by_stride', {})
        if any(stride in coarse for stride in ('4', '8')):
            lines += ['', '| 粗尺度步长 | 有资格干预的车·格 | 有合格细格但粗格未干预 | 含缺失细格且粗格仅剩 1–2 个有效回波、邻车仍有支持 |',
                      '|---:|---:|---:|---:|']
            for stride in ('4', '8'):
                if stride in coarse:
                    row = coarse[stride]
                    counts = [row[k]['source_cells'] for k in ('eligible', 'fine_eligible_but_coarse_ineligible',
                              'fine_missing_coarse_S3_one_or_two_usable_slots_with_peer_support')]
                    lines.append(f'| {stride} | {counts[0]} | {counts[1]} | {counts[2]} |')
            lines += ['', '每辆车的每个空间格单独计数。粗格覆盖不足时，指标只反映当前缺失规则命中的位置。少量残余回波可能来自地面或物体，统计本身无法辨别。']
    if 'fog' in decisions and 'snow' in decisions:
        opportunities = [early[w]['proportion_among_missed'].get('ego_missing_peer_support') for w in ('fog', 'snow')]
        lines += ['', '## 雾雪差异', '']
        if None not in opportunities:
            lines.append(f'自车缺失且邻车有支持的漏检比例，雪天比雾天高 {value(100*(opportunities[1]-opportunities[0]))} 个百分点（带符号）。该比例衡量能覆盖多少原漏检，还需结合表中的恢复、误伤和对照判断两种天气的实际效果。')
        else:
            lines.append('至少一种天气缺少可计算机会比例的漏检，无法比较覆盖机会。')
    passing = [f'{w}/{k}' for w, arms in decisions.items() for k, v in arms.items() if v['status'] in ('pilot_pass_full_eligible', 'full_repeat_pass')]
    lines += ['', '## 研究决策', '',
              f'通过本阶段门槛的天气与干预为 {"、".join(passing)}。结论限于通过的天气和干预算子。' if passing else
              '当前阶段没有达到继续研究门槛的天气和干预。若代表性子集与对照基本等效，暂停这条天气缺失融合路线，结合 A6、A7 判断单车编码的后续投入。',
              '', 'D2 评估标签对错误解释的增量。Source Utility 测试来源选择，历史收益较少且误伤风险高。CEIF 测试了局部干预与重评分等路线。本组固定原模型，将内容、权重和自车查询分别干预，并与匹配随机和普通无点策略比较。',
              '', '冻结 B0 训练时逐车混合抽样晴天和雾天，概率分别为 4/7 和 3/7，选模使用晴天验证集。训练采用目标框监督，逐点天气标签未参与监督。',
              '', '邻车保留类点比例只衡量当前格的点云。周围格的噪声仍可能经卷积进入该处特征。单车特征按原路径传到后续尺度，因此本组结论限于各尺度融合输出的干预。',
              '', '配对晴天与已记录回波的标签用于理想信息诊断。结果无法确定逐条射线的空域、遮挡或被替换原因。']
    text(target / 'FINAL_REPORT.md', '\n'.join(lines)+'\n')
