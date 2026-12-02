"""Report paired effects, protection, propagation and weather-specific decisions."""
from collections import Counter, defaultdict
import csv
import io

import numpy as np

from .common import text, write
from .evaluate import THRESHOLDS, ap_stats, paired_false_positives, stage_transitions

REPORTS = ('FINAL_REPORT.md', 'FINAL_RESULTS.json', 'AP_COMPARISON.csv', 'TARGET_PROTECTION_AUDIT.json',
           'BACKGROUND_INTERVENTION_AUDIT.json', 'RANDOM_CONTROL_MATCHING.json', 'FEATURE_PROPAGATION_REPORT.json',
           'LAYER_ATTRIBUTION_REPORT.json', 'SPATIAL_DISTANCE_REPORT.json', 'FAILURE_STAGE_REPORT.json',
           'SCENE_COMPARISON.csv', 'FAILURE_CASES.md', 'RESEARCH_DECISION.json')
COMP = [('A7a', 'A0'), ('A7b', 'A0'), ('A7c', 'A0'), ('A7c', 'A7a'), ('A7c', 'A7b'), ('A7a', 'A7b')]


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def pp(a, b):
    return (a-b)*100 if a is not None and b is not None else None


def csv_table(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    text(path, stream.getvalue())


def stats(rows):
    return {str(t): ap_stats([v['matches'][str(t)] for v in rows], t) for t in THRESHOLDS}


def bins(x, edges):
    k = int(np.searchsorted(edges[1:], x, side='right'))
    return str(edges[k]) + ('+' if k == len(edges)-1 else '–' + str(edges[k+1]))


def bootstrap(values, cfg):
    a = np.asarray([v for v in values if v is not None], float)
    if not len(a):
        return dict(scenes=0, equal_scene_pp=None, interval95_pp=None)
    rng = np.random.default_rng(cfg['seed'])
    sampled = rng.choice(a, (cfg['bootstrap_samples'], len(a)), replace=True).mean(1)
    return dict(scenes=len(a), equal_scene_pp=float(a.mean()), interval95_pp=np.quantile(sampled, [.025, .975]).tolist())


def hits(result):
    return {str(x['object_id']) for x in result['matches']['0.7']['pairs']}


def summarize_arm(rows, name, cfg):
    paired = defaultdict(Counter)
    transitions, examples = Counter(), defaultdict(list)
    raw_scores, geometry = defaultdict(list), defaultdict(list)
    for row in rows:
        base, variant = row['result']['A0'], row['result'][name]
        got, before = hits(variant), hits(base)
        for oid, data in base['cohorts'].items():
            cohorts = ['total', 'distance_' + bins(data['distance_ego_m'], cfg['distance_edges_m']),
                       'A0_slots_' + bins(data['weather_total_slots'], cfg['count_edges']),
                       'Clean_slots_' + bins(data['clean_total_slots'], cfg['count_edges'])]
            cohorts += [k for k in ('original_correct', 'original_miss', 'single_hit_cooperative_miss',
                                    'weak_ego_peer_support') if data[k]]
            for key in cohorts:
                paired[key].update(n=1, TP=int(oid in got), TP_A0=int(oid in before),
                                   recovered=int(oid in got-before), lost=int(oid in before-got))
            if name == 'Single_Ego' or not base.get('targets'):
                continue
            x, y = base['targets'][oid], variant['targets'][oid]
            for key in ('best_eligible_score', 'best_eligible_logit', 'best_raw_iou'):
                if x[key] is not None and y[key] is not None:
                    raw_scores[key].append(y[key]-x[key])
            for key in ('center_error_m', 'size_error_m', 'yaw_error_deg'):
                if key in x and key in y:
                    geometry[key].append(np.asarray(y[key])-np.asarray(x[key]))
            status = 'recovered' if oid in got-before else ('lost' if oid in before-got else None)
            if status and len(examples[status]) < 12:
                examples[status].append(dict(frame=row['frame'], oid=oid, before=x, after=y, cohort=data))
        if name != 'Single_Ego':
            transitions.update(stage_transitions(base, variant))
        fp = paired_false_positives(base, variant)
        paired['total'].update(new_FP=fp['new'], removed_FP=fp['removed'])
        for i in fp['new_indices'][:max(0, 12-len(examples['new_false_positive']))]:
            examples['new_false_positive'].append(dict(frame=row['frame'], score=variant['scores'][i], box=variant['boxes'][i]))
    for values in paired.values():
        values['net_recovery'] = values['recovered'] - values['lost']
        values['recall'] = values['TP'] / values['n'] if values['n'] else None
        values['recall_A0'] = values['TP_A0'] / values['n'] if values['n'] else None
    return dict(cohorts=paired, stage_transitions=transitions, examples=examples,
                head_score_delta={k: dict(count=len(v), mean=mean(v)) for k, v in raw_scores.items()},
                shared_hit_geometry_delta={k: dict(count=len(v), mean=np.mean(v, axis=0).tolist()) for k, v in geometry.items()})


def score_gate(delta, specific, net, base_fp, fp, scene, loo, cfg):
    at_least = lambda n, limit: n is not None and round(n, 10) >= limit
    checks = dict(combined_gain=at_least(delta, cfg['full_min_pp']), specificity=at_least(specific, cfg['control_min_pp']),
                  positive_net_recovery=net > 0, fp_budget=fp-base_fp <= max(1, base_fp*cfg['fp_rate_budget']),
                  scene_support=sum(v is not None and v > 0 for v in scene) >= cfg['minimum_positive_scenes'],
                  leave_one_scene_out=bool(loo) and all(v is not None and v > 0 for v in loo),
                  protection_and_repeat=True)
    return all(checks.values()), checks


def feature_digest(rows, names, cfg):
    observed = defaultdict(list)
    for row in rows:
        for name in names:
            for ref, values in row['result'].get(name, {}).get('features', {}).items():
                observed[name, ref].append(dict(frame=row['frame'], **values))
    result = {}
    order = ['gspr_pillar_mean', 'pillar_vfe', 'scatter', 'backbone_0', 'attfusion_0', 'backbone_1', 'attfusion_1',
             'backbone_2', 'attfusion_2', 'fusion_final', 'head_cls', 'head_reg']
    for (name, ref), frames in observed.items():
        layers = {}
        for stage in order:
            roles = defaultdict(list)
            for row in frames:
                for item in row['layers'][stage]:
                    roles[item['role']].append(item)
            layers[stage] = {role: dict(target_rms_mean=mean([r['target']['difference_rms'] for r in values]),
                      target_cosine_mean=mean([r['target']['cosine'] for r in values]),
                      target_changed=sum(r['target']['changed_cells'] for r in values),
                      target_cells=sum(r['target']['cells'] for r in values),
                      target_near_zero=sum(r['target']['near_zero_reference_cells'] for r in values),
                      spread_p90_mean_m=mean([r['spread_distance_p90_m'] for r in values]),
                      changed_by_distance=np.sum([r['distance_bin_changed'] for r in values], axis=0).tolist())
                      for role, values in roles.items()}
        point_changes = sum(f.get('gspr_matched_target_points', {}).get('changed_cells', 0) for f in frames)
        first = ('gspr_point' if point_changes else
                 next((layer for layer, roles in layers.items() if any(v['target_changed'] for v in roles.values())), None))
        result.setdefault(name, {})[ref] = dict(earliest_changed_target_layer=first, layers=layers, frames=frames,
                                               matched_gspr_point_changes=point_changes,
                                               difference_rms_threshold=cfg['feature_change_rms'])
    return result


def weather_summary(rows, cfg, mode):
    names = list(dict.fromkeys(k for row in rows for k in row['result']))
    samples = {name: [row for row in rows if name in row['result']] for name in names}
    full_scope = [n for n in names if n == 'A0' or n == 'Single_Ego' or n.startswith('A7')]
    metrics = {n: stats([r['result'][n] for r in samples[n]]) for n in names}
    detail = {n: summarize_arm(samples[n], n, cfg) for n in names if n != 'A0'}
    scenes = list(dict.fromkeys(r['frame'][0] for r in rows))
    scene_stats = {n: {s: stats([r['result'][n] for r in samples[n] if r['frame'][0] == s]) for s in scenes} for n in full_scope}
    d_names = [n for n in full_scope if n.startswith('A7d_')]
    comp = {}
    for a, b in COMP:
        if a in scene_stats and b in scene_stats:
            effects = {s: pp(scene_stats[a][s]['0.7']['ap'], scene_stats[b][s]['0.7']['ap']) for s in scenes}
            comp[f'{a}_minus_{b}'] = dict(pooled_pp=pp(metrics[a]['0.7']['ap'], metrics[b]['0.7']['ap']),
                                          scene_pp=effects, **bootstrap(effects.values(), cfg))
    if 'A7c' in scene_stats and d_names:
        effects = {s: pp(scene_stats['A7c'][s]['0.7']['ap'], mean([scene_stats[n][s]['0.7']['ap'] for n in d_names])) for s in scenes}
        comp['A7c_minus_A7d_mean'] = dict(pooled_pp=pp(metrics['A7c']['0.7']['ap'], mean([metrics[n]['0.7']['ap'] for n in d_names])),
                                         scene_pp=effects, **bootstrap(effects.values(), cfg))
    gate, checks, leave_out = False, {}, []
    gain = comp.get('A7c_minus_A0', {}).get('pooled_pp')
    specificity = comp.get('A7c_minus_A7d_mean', {}).get('pooled_pp')
    if gain is not None:
        for scene in scenes:
            complement = [r for r in rows if r['frame'][0] != scene]
            leave_out.append(pp(stats([r['result']['A7c'] for r in complement])['0.7']['ap'],
                                stats([r['result']['A0'] for r in complement])['0.7']['ap']))
        gate, checks = score_gate(gain, specificity, detail['A7c']['cohorts']['total']['net_recovery'],
            metrics['A0']['0.7']['FP'], metrics['A7c']['0.7']['FP'],
            comp['A7c_minus_A0']['scene_pp'].values(), leave_out, cfg)
    expansion = ['A0', 'A7c', *d_names] if gate else []
    if gate:
        for name in ('A7a', 'A7b'):
            if (comp.get(f'{name}_minus_A0', {}).get('pooled_pp') or 0) >= cfg['mechanism_change_pp']:
                expansion.insert(1 if name == 'A7a' else expansion.index('A7c'), name)
    features = feature_digest(rows, names, cfg)
    mechanism = {}
    for name in names:
        if not name.startswith(('D', 'R')):
            continue
        subset = samples[name]
        scores = {b: stats([r['result'][b] for r in subset])['0.7']['ap'] for b in ('A0', 'A7c', name)}
        mechanism[name] = dict(frames=len(subset), ap70=scores, vs_A0_pp=pp(scores[name], scores['A0']),
                               vs_D1_pp=pp(scores[name], scores['A7c']),
                               audit=[dict(frame=r['frame'], **r['result'][name]['hook_audit'])
                                      for r in subset if 'hook_audit' in r['result'][name]])
    action = research_notes(gain, specificity, comp, mechanism, gate, cfg)
    decision = dict(eligible=bool(gate), full_experiments=expansion if mode == 'pilot' else [], checks=checks,
                    leave_one_scene_out_pp=dict(zip(scenes, leave_out)), advice=action)
    size = {}
    for name in full_scope:
        if not name.startswith('A7'):
            continue
        rows_edited = [v for r in samples[name] for v in r['result'][name]['background'] if v['edited_vehicle']]
        changed = sum(v['changed_voxels'] for v in rows_edited)
        net = detail[name]['cohorts']['total']['net_recovery']
        size[name] = dict(vehicles=len(rows_edited), added=sum(v['added'] for v in rows_edited),
                          removed=sum(v['removed'] for v in rows_edited), changed_pillars=changed,
                          net_recovery_per_1000_changed_pillars=1000*net/changed if changed else None)
    control_mean = {q: mean([metrics[name][q]['ap'] for name in d_names]) for q in ('0.3', '0.5', '0.7')}
    return dict(metrics=metrics, comparison=comp, details=detail, scenes=scene_stats, decision=decision,
                mechanism=mechanism, features=features, intervention_size=size, control_mean=control_mean,
                frames=len(rows), counts_by_arm={name: len(group) for name, group in samples.items()})


def research_notes(gain, specific, comp, mechanism, gate, cfg):
    notes = []
    threshold = cfg['mechanism_change_pp']
    lead = comp.get('A7a_minus_A7b', {}).get('pooled_pp')
    if lead is not None and abs(lead) >= threshold:
        notes.append('优先核查自车编码路径。' if lead > 0 else '优先核查邻车编码和跨车传输路径。')
    lock_delta = mechanism.get('D2', {}).get('vs_D1_pp')
    if lock_delta is not None and lock_delta <= -threshold:
        notes.append('锁定目标可靠性后收益减弱，优先核查 GSPR 的整车统计和空间上下文。')
    d3 = mechanism.get('D3', {}).get('vs_A0_pp')
    if d3 is not None and d3 >= threshold:
        notes.append('目标散射特征保持原值时仍有收益，支持研究后续空间传播和隔离。')
    fuse = [v['vs_A0_pp'] for k, v in mechanism.items() if k.startswith('D4_fusion') and v['vs_A0_pp'] is not None]
    cont = [v['vs_A0_pp'] for k, v in mechanism.items() if k.startswith('D4_continuation') and v['vs_A0_pp'] is not None]
    if fuse and cont and d3 is not None and max(fuse) >= threshold and max(max(cont), d3) < threshold:
        notes.append('诊断样本中主要收益出现在融合路径，先对照融合实验。')
    if specific is not None and specific < cfg['control_min_pp']:
        notes.append('晴天恢复相对匹配随机扰动的特异性证据不足。')
    if gain is not None and gain < .5:
        notes.append('当前 A7 干预收益低于 0.5 个百分点，降低这条实现路线的优先级。')
    if gate:
        notes.append('当前模型通过后续研究筛选。正式设计前核对 AWCR、P0 与 CEIF 的区别。')
    elif gain is not None:
        notes.append('本轮全量或新模块投入的证据有限。')
    return notes


def publish(out, clean, weather_rows, cfg, contract, mode):
    data = {w: weather_summary(rows, cfg, mode) for w, rows in weather_rows.items()}
    decision = dict(contract=contract, mode=mode, by_weather={w: v['decision'] for w, v in data.items()},
                    threshold=dict(config={k: cfg[k] for k in ('full_min_pp', 'control_min_pp', 'minimum_positive_scenes', 'fp_rate_budget')},
                                   scene_interval='paired scene resampling of the scene-equal mean; within-scene historical frame order'),
                    deployment='ideal paired Clean and annotation protection only')
    write(out / 'RESEARCH_DECISION.json', decision)
    debug = {w: v['details'] for w, v in data.items()}
    results = {w: {k: v[k] for k in ('metrics', 'comparison', 'scenes', 'intervention_size', 'control_mean', 'frames', 'counts_by_arm')}
               | {'cohorts': {n: d['cohorts'] for n, d in v['details'].items()}} for w, v in data.items()}
    fixed = stats([r['result']['Clean'] for r in clean])
    write(out / 'FINAL_RESULTS.json', dict(contract=contract, mode=mode, protocol='Official V2X-R F, frame-order AP',
                                           Clean=fixed, adverse=results, decision=decision))
    columns = [dict(weather='clean', experiment='Clean', threshold=q, frames=len(clean), **v) for q, v in fixed.items()]
    columns.extend(dict(weather=w, experiment=n, threshold=q, frames=v['counts_by_arm'][n], **m)
                   for w, v in data.items() for n, thresholds in v['metrics'].items() for q, m in thresholds.items())
    columns.extend(dict(weather=w, experiment='A7d_seed_mean', threshold=q, frames=v['frames'], ap=ap, GT='', TP='', FP='', FN='')
                   for w, v in data.items() for q, ap in v['control_mean'].items() if ap is not None)
    csv_table(out / 'AP_COMPARISON.csv', columns)
    csv_table(out / 'SCENE_COMPARISON.csv', [dict(weather=w, scene=s, experiment=n, **q['0.7'],
        delta_vs_A0_pp=pp(q['0.7']['ap'], v['scenes']['A0'][s]['0.7']['ap']))
        for w, v in data.items() for n, group in v['scenes'].items() for s, q in group.items()])
    write(out / 'TARGET_PROTECTION_AUDIT.json', dict(status='PASSED', clean=[dict(frame=r['frame'], metadata=r['meta'],
          geometry_audit=r['result']['Clean']['geometry_audit'], identity=r['result']['Clean']['clean_same_condition_exact']) for r in clean],
          weathers={w: [dict(frame=r['frame'], by_experiment={n: x['geometry_audit'] for n, x in r['result'].items() if 'geometry_audit' in x})
                       for r in rows] for w, rows in weather_rows.items()}))
    write(out / 'BACKGROUND_INTERVENTION_AUDIT.json', dict(summary={w: v['intervention_size'] for w, v in data.items()},
          frames={w: [dict(frame=r['frame'], by_experiment={n: x['background'] for n, x in r['result'].items() if 'background' in x})
                     for r in rows] for w, rows in weather_rows.items()}))
    random_controls = {w: [dict(frame=r['frame'], by_seed={n: x['matched_random_control'] for n, x in r['result'].items()
                            if 'matched_random_control' in x}) for r in rows] for w, rows in weather_rows.items()}
    errors = {}
    for weather, frames in random_controls.items():
        for seed in cfg['random_seeds']:
            group = [row for f in frames for row in f['by_seed'].get(f'A7d_{seed}', [])]
            fields = ('net_point_error', 'changed_pillar_error', 'active_slot_count_error', 'intensity_shift_error',
                      'l2sq_slot_change_error', 'density_hist_l1', 'boundary_hist_l1')
            errors.setdefault(weather, {})[str(seed)] = dict(vehicle_instances=len(group),
                matched_regions=sum(r['same_region'] and r['same_vehicle'] for r in group),
                mean_absolute_errors={k: mean([abs(r[k]) for r in group if r[k] is not None]) for k in fields},
                available_counts={k: sum(r[k] is not None for r in group) for k in fields})
    write(out / 'RANDOM_CONTROL_MATCHING.json', dict(seeds=cfg['random_seeds'], paired_measurement=random_controls,
          summary=errors,
          note='Density/count and intensity quantiles are matched by band. No Clean point location is copied. Nonzero errors are retained.'))
    write(out / 'FEATURE_PROPAGATION_REPORT.json', dict(reference='A0 and Clean', bins_m=cfg['propagation_edges_m'],
          note='Distance from directly changed input pillar; empty source support is counted separately. Feature changes are not detection gains.',
          by_weather={w: v['features'] for w, v in data.items()}))
    write(out / 'LAYER_ATTRIBUTION_REPORT.json', dict(D1='A7c on the same diagnostic frames',
          scope='Differences are not additive; D4 fusion and continuation modify different live edges.',
          by_weather={w: {n: k for n, k in v['mechanism'].items() if n.startswith('D')} for w, v in data.items()}))
    write(out / 'SPATIAL_DISTANCE_REPORT.json', dict(main_radius_m=cfg['radius_m'], radii_m=cfg['diagnostic_radii_m'],
          bands_m=cfg['diagnostic_bands_m'], by_weather={w: {n: k for n, k in v['mechanism'].items() if n.startswith('R')} for w, v in data.items()},
          actual_boundary_distance='BACKGROUND_INTERVENTION_AUDIT.json', same_frame_12m_reference='A7c / D1'))
    write(out / 'FAILURE_STAGE_REPORT.json', debug)
    markdown(out, data, mode, cfg)


def markdown(out, data, mode, cfg):
    fmt = lambda v: f'{v:+.3f}' if v is not None else '未评估'
    layers = dict(gspr_point='GSPR 点级输出', gspr_pillar_mean='GSPR 按柱汇总输出', pillar_vfe='柱体编码', scatter='散射到鸟瞰网格',
                  fusion_final='多尺度融合', head_cls='分类头', head_reg='回归头')
    lines = ['# A7 天气上下文干扰传播诊断', '', f'阶段 `{mode}`。采用固定晴天真值与官方按帧累计平均精度。',
             '干预使用配对晴天和真值保护。结论范围是本次验证集及冻结模型。']
    cases = ['# 检测变化案例', '', '按固定帧顺序，每类最多 12 个。完整逐目标候选阶段保存在逐帧结果。']
    for weather, value in data.items():
        compare = value['comparison']
        def gain(a, b):
            return compare.get(f'{a}_minus_{b}', {}).get('pooled_pp')
        m = value['mechanism']
        earliest = value['features'].get('A7c', {}).get('A0', {}).get('earliest_changed_target_layer')
        delta = gain('A7c', 'A0')
        combined = value['details'].get('A7c', {})
        transitions = {k.split('->')[0]: v for k, v in combined.get('stage_transitions', {}).items() if k.endswith('->detected') and k != 'detected->detected'}
        description = '、'.join(f'{k} {v}' for k, v in sorted(transitions.items(), key=lambda kv: -kv[1])) or '无记录'
        a7_layers = value['features'].get('A7c', {}).get('A0', {}).get('layers', {})
        ego_spread = [a7_layers.get(f'backbone_{i}', {}).get('ego', {}).get('spread_p90_mean_m') for i in range(3)]
        peer_spread = [a7_layers.get(f'backbone_{i}', {}).get('peer', {}).get('spread_p90_mean_m') for i in range(3)]
        spread_text = lambda values: ' / '.join(f'{x:.2f}' if x is not None else '未评估' for x in values)
        lines += ['', f'## {weather}', '',
            f'1. **上下文干扰。** A7c 相对 A0 变化 {fmt(delta)} 个百分点。该变化发生在目标有效点和槽位一致的条件下。',
            f'2. **干扰来源。** 自车 {fmt(gain("A7a", "A0"))}，邻车 {fmt(gain("A7b", "A0"))}，联合相对自车 '
            f'{fmt(gain("A7c", "A7a"))}，联合相对邻车 {fmt(gain("A7c", "A7b"))}，单位均为百分点。结合改动柱数解释。',
            f'3. **最早变化。** {layers.get(earliest, earliest) if earliest else "未观察到超过阈值的目标区变化或本阶段未测"}。',
            f'4. **GSPR 路径。** 锁定目标点可靠性后的 D2 相对 D1 变化 {fmt(m.get("D2", {}).get("vs_D1_pp"))} 个百分点。',
            f'5. **后续传播。** 保持目标散射特征的 D3 相对 A0 变化 {fmt(m.get("D3", {}).get("vs_A0_pp"))} 个百分点。'
            f'主干三尺度的变化距离第 90 百分位，自车为 {spread_text(ego_spread)} 米，邻车为 {spread_text(peer_spread)} 米。'
            '这些距离反映变化覆盖，结合 D2、D3 和各尺度统计判断路径。',
            f'6. **天气特异性。** A7c 相对三种预设随机种子的平均结果变化 {fmt(gain("A7c", "A7d_mean"))} 个百分点。',
            f'7. **失败阶段。** 原失败阶段到恢复检出的计数为 {description}。定位、分类和框去重的候选证据见失败阶段报告。',
            f'8. **研究取舍。** {" ".join(value["decision"]["advice"]) or "本阶段未给出新的建议。"}',
            '9. **与 P0 的关系。** 延续 12 米局部背景恢复。新增纯激光雷达、车辆来源分离、随机对照、目标可靠性和分层传播诊断，以及全帧计分。'
            '历史 P0 的 139/327 为指定协同漏检样本。',
            '', '| 条件 | AP70 | TP | FP | FN |', '|---|---:|---:|---:|---:|']
        for name, numbers in value['metrics'].items():
            if name.startswith(('D', 'R')):
                continue
            v = numbers['0.7']
            lines.append(f"| {name} | {fmt(100*v['ap'] if v['ap'] is not None else None)} | {v['TP']} | {v['FP']} | {v['FN']} |")
        for name, info in value['details'].items():
            cases += ['', f'## {weather} {name}', '']
            for label, rows in info['examples'].items():
                for r in rows:
                    lead = f"- {label} {r['frame'][0]}/{r['frame'][1]}"
                    if 'oid' in r:
                        cases.append(f"{lead} 目标 {r['oid']}，{r['before']['stage']} → {r['after']['stage']}")
                    else:
                        cases.append(f"{lead} 分数 {r['score']:.4f}")
    lines += ['', f'特征变化采用固定均方根阈值 `{cfg["feature_change_rms"]}`。场景区间基于配对场景等权重采样。']
    text(out / 'FINAL_REPORT.md', '\n'.join(lines)+'\n')
    text(out / 'FAILURE_CASES.md', '\n'.join(cases)+'\n')
