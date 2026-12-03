"""Score sealed comparisons, complete PR curves, and independent mechanism gates."""
from collections import Counter, defaultdict

import numpy as np

from gspr_joint_degradation_diagnostics.common import config as stage1, tabulate
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial
from scorw_diagnostics.core import text

from .common import D, T, checked, read, require, write

T_FACTORS = dict(encoding={'T1': 1, 'T0': -1}, cooperation={'T2': 1, 'T0': -1}, joint={'T3': 1, 'T0': -1},
                 cooperation_after_encoding={'T3': 1, 'T1': -1}, encoding_after_cooperation={'T3': 1, 'T2': -1},
                 interaction={'T3': 1, 'T1': -1, 'T2': -1, 'T0': 1})


def pr_curve(rows, reference_fp, reference_tp):
    scores = np.asarray([x for row in rows for x in row['score']])
    order = np.argsort(-scores, kind='stable')
    # Fixed, observable score thresholds. Include whole tied score groups.
    edge = np.r_[scores[order][:-1] != scores[order][1:], True] if len(scores) else np.zeros(0, bool)
    counts = [[x for row in rows for x in row[k]] for k in ('tp', 'fp')]
    tp, fp = [np.r_[0, np.cumsum(np.asarray(a, dtype=int)[order])[edge]] for a in counts]
    gt = sum(r['gt'] for r in rows)
    allowed = tp[fp <= reference_fp]
    eligible = fp[tp >= reference_tp]
    recall = tp / max(gt, 1)
    precision = tp / np.maximum(tp+fp, 1)
    return dict(gt=gt, scores=[None, *scores[order][edge].tolist()], tp=tp.tolist(), fp=fp.tolist(),
                recall=recall.tolist(), precision=precision.tolist(),
                baseline_fp=reference_fp, baseline_tp=reference_tp,
                equal_fp_budget_recall=float(allowed.max()/gt) if len(allowed) and gt else None,
                equal_recall_fp=int(eligible.min()) if len(eligible) else None)


def policies(job, names):
    result = {n: {n: 1, 'base': -1} for n in names if n != 'base'}
    if job == 'D2':
        result |= {f'retained_vs_{n}': {'retained': 1, n: -1} for n in ('added', 'random', 'uniform')}
    if job == 'D3':
        result.update(centroid_pool_interaction={'weighted_masked': 1, 'weighted': -1, 'masked': -1, 'base': 1})
    if job == 'D4':
        result |= {f'complement_vs_{n}': {'complementary': 1, n: -1} for n in ('matched', 'random', 'plain_0.5', 'branch')}
    return result


def summarize_weather(frames, official, job):
    groups = sorted({k for r in frames for k in r['arms']})
    base = [r['arms']['base'] for r in frames]
    ref = count_scores(base, official)['0.7']
    tables, curves, strata = {}, {}, {}
    for name in groups:
        data = [r['arms'][name] for r in frames if name in r['arms']]
        values = count_scores(data, official)
        curves[name] = pr_curve([r['matches']['0.7'] for r in data], ref['FP'], ref['TP'])
        for q, row in values.items():
            row['precision'] = row['TP']/max(row['TP']+row['FP'], 1)
            row['recall'] = row['TP']/row['GT'] if row['GT'] else None
            row['threshold'] = q
        tables[name] = values
        table = defaultdict(Counter)
        for r in frames:
            for k, counts in r['stratified'].get(name, {}).items():
                table[k].update(counts)
        strata[name] = {k: dict(v, recall=v['tp']/v['gt'], net_recovery=v['recovered']-v['lost'],
                            recovery_of_baseline_misses=v['recovered']/(v['gt']-v['baseline_tp'])
                            if v['gt'] > v['baseline_tp'] else None) for k,v in table.items()}
    comparisons = factorial(frames, policies(job, groups), stage1(), official)
    controls = {}
    if job == 'D2':
        matching = [r['diagnostic']['matching'] for r in frames if 'matching' in r['diagnostic']]
        budgets = {k: sum(row['total_weight'][k] for row in matching) for k in ('retained','added','random','uniform')}
        controls = dict(weight_budget=budgets, exact_matched=sum(x['exact_matched'] for x in matching),
                        eligible=sum(x['eligible'] for x in matching),
                        comparable=bool(budgets['retained'] and all(abs(v-budgets['retained']) <= max(1e-5, .01*budgets['retained'])
                                                                  for v in budgets.values())))
    if job == 'D4':
        sampled = [{name: v['communication'] for name,v in r['layer_statistics'].items() if 'communication' in v} for r in frames]
        norm_a = sum(row.get('complementary', {}).get('delta_sq',0.) for row in sampled)
        norm_b = sum(row.get('matched', {}).get('delta_sq',0.) for row in sampled)
        controls = dict(complementary_delta_sq=norm_a, matched_delta_sq=norm_b,
                        comparable=bool(norm_a and abs(norm_a-norm_b) <= max(1e-6,.02*norm_a)))
    timing = {name: forward_times(frames, name) for name in groups}
    return dict(frames=len(frames), scores=tables, comparisons=comparisons, pr70=curves, strata=strata, controls=controls,
                timing_seconds_mean=timing,
                scenes={scene: {n: count_scores([r['arms'][n] for r in frames if r['frame'][0] == scene and n in r['arms']], official)
                             for n in groups} for scene in sorted({r['frame'][0] for r in frames})})


def forward_times(frames, arm):
    result = defaultdict(list)
    for row in frames:
        for name, value in row['arms'].get(arm, {}).get('timing_s', {}).items():
            result[name].append(value)
    return {k: float(np.mean(v)) for k,v in result.items()}


def formula_rows(data, job):
    rows = []
    for weather, report in data.items():
        for name, measures in report['scores'].items():
            for threshold, rec in measures.items():
                curve = report['pr70'][name]
                delta = report['comparisons'].get(name,{}) if threshold == '0.7' else {}
                interval = delta.get('scene_paired_interval95_pp') or [None,None]
                measures_at_threshold = dict(historical_frame_order_ap=None, **{k: v for k,v in rec.items() if k != 'historical_frame_order_ap'})
                measures_at_threshold['historical_frame_order_ap'] = rec.get('historical_frame_order_ap')
                rows.append(dict(job=job, weather=weather, arm=name, **measures_at_threshold,
                    delta_pp=delta.get('pooled_pp'), scene_ci_low=interval[0], scene_ci_high=interval[1],
                    equal_fp_budget_recall=curve['equal_fp_budget_recall'] if threshold == '0.7' else None,
                    equal_recall_fp=curve['equal_recall_fp'] if threshold == '0.7' else None))
    return rows


def publish_job(folder, rows, job, official, extra):
    weather = {}
    for w in rows[0]['by_weather']:
        same = [dict(r['by_weather'][w], frame=r['frame']) for r in rows]
        weather[w] = summarize_weather(same, official, job)
    write(folder/'METRICS.json', weather)
    write(folder/'MECHANISM.json', dict(job=job, extra=extra, frames=[dict(frame=r['frame'], weather={w: {
              n: result[n] for n in ('observations', 'diagnostic', 'layer_statistics', 'selection', 'trimmed')}
              for w, result in r['by_weather'].items()}) for r in rows]))
    return ('METRICS.json', 'MECHANISM.json')


def paired_training(root, mode):
    training = {}
    for tag in T:
        folder = root/mode/tag/'training'
        if checked(folder):
            training[tag] = read(folder/'TRAINING_LOSS_REPORT.json')
    if not training:
        return dict(status='pending', groups=[]), training
    first = next(iter(training.values()))
    matches = [t for t, row in training.items() if row['common_input'] == first['common_input'] and
               row['shared'] == first['shared'] and all(a['counts'] == b['counts'] for a,b in zip(row['epochs'], first['epochs'], strict=True))]
    if len(matches) != len(training):
        status = 'different_training_inputs'
    else:
        status = 'verified' if len(training) == 4 else 'partial'
    return dict(status=status, groups=list(training), matching=matches, epoch_input_hashes=first['common_input'],
                initializer=first['shared']['m1'], point_weight=first['shared']['cfg']['point_weight']), training


def trained_comparison(loc, fairness, groups):
    if fairness['status'] != 'verified' or not all(t in groups for t in T):
        return {}, {}
    from .evaluate import strata_targets

    scopes = [loc/'pilot'/t/'detection' for t in T]
    indexes = [read(folder/'RESULT_INDEX.json') for folder in scopes]
    if any(set(q) != set(indexes[0]) for q in indexes):
        raise ValueError('Four-way fixed evaluation does not share the same coverage')
    results = defaultdict(list)
    transitions = defaultdict(lambda: defaultdict(Counter))
    for name in sorted(indexes[0]):
        cached = []
        for scope, index in zip(scopes, indexes, strict=True):
            path = scope/'frames'/name
            require(path, index[name])
            raw = read(path)
            cached.append((raw['key'], raw['payload']))
        x, _ = cached[0]
        if any(k['frame'] != x['frame'] or k['assets'] != x['assets'] for k,_ in cached[1:]):
            raise ValueError('Four-way fixed evaluation compares different input frames')
        for w in ('clean','fog','snow'):
            payload = [row['by_weather'][w] for _,row in cached]
            if any(p['ids'] != payload[0]['ids'] for p in payload):
                raise ValueError('Four-way fixed evaluation compares different target identities')
            arms = {t: p['arms']['base'] for t,p in zip(T,payload,strict=True)}
            results[w].append(dict(frame=x['frame'], arms=arms))
            for tag in T[1:]:
                stratified = strata_targets(arms['T0'], arms[tag], payload[0]['ids'], payload[0]['observations'])
                for layer, item in stratified.items():
                    transitions[w,tag][layer].update(item)
    paired = {w: {tag: {name: dict(v, recall=v['tp']/v['gt'], net_recovery=v['recovered']-v['lost'])
                       for name,v in transitions[w,tag].items()} for tag in T[1:]} for w in results}
    return {w: factorial(rows, T_FACTORS, stage1(), True) for w,rows in results.items()}, paired


def supported(r):
    return (r.get('pooled_pp') is not None and r['pooled_pp'] >= 1 and r.get('stable_positive')
            and r.get('fp_budget_pass', True) and r.get('net_recovery', 1) > 0)


def decisions(diag, factorial_report, trained, paired):
    decisions = {}
    for w in ('fog', 'snow'):
        factors = factorial_report.get(w, {})
        p2 = diag.get('D2', {}).get(w, {}).get('comparisons', {})
        p4 = diag.get('D4', {}).get(w, {}).get('comparisons', {})
        ordinary = [p2.get(f'retained_vs_{n}', {}) for n in ('added','random','uniform')]
        assembly = [p4.get(f'complement_vs_{n}', {}) for n in ('matched','random','plain_0.5','branch')]
        measured_2, measured_3 = bool(p2), bool(p4)
        enc = all(supported(r) for r in ordinary) and diag['D2'][w]['controls']['comparable'] if measured_2 else None
        comp = all(supported(r) for r in assembly) and diag['D4'][w]['controls']['comparable'] if measured_3 else None
        val = trained.get('T1', {}).get(w, {}).get('comparisons', {}).get('without_uncertainty', {})
        uncertainty_delta = val.get('pooled_pp')
        lineage_switch = trained.get('T2', {}).get(w, {}).get('comparisons', {}).get('without_complement', {}).get('pooled_pp')
        strata = paired.get(w, {})
        sparse_net = sum(strata.get('T1', {}).get(f'slots:{k}', {}).get('net_recovery', 0) for k in ('1–2', '3–5', '6–20'))
        complementary_net = strata.get('T2', {}).get('coverage:complementary', {}).get('net_recovery', 0)
        def priority(effect, mechanism):
            value = effect.get('pooled_pp')
            if value is None:
                return 'pending'
            if value < .5:
                return 'limited'
            if mechanism and supported(effect):
                return 'priority' if value >= 2 else 'recheck'
            return 'inconclusive'

        encoding = priority(factors.get('encoding', {}), enc and sparse_net > 0 and uncertainty_delta is not None and uncertainty_delta <= -.5)
        cooperation = priority(factors.get('cooperation', {}), comp and complementary_net > 0 and lineage_switch is not None and lineage_switch <= -.5)
        decisions[w] = dict(weak_true_observation_hypothesis=enc, complementary_vs_ordinary_and_random=comp,
            encoding_short_training_screen=encoding, cooperation_short_training_screen=cooperation,
            encoding_full_training_candidate=encoding in ('priority', 'recheck'),
            cooperation_full_training_candidate=cooperation in ('priority', 'recheck'),
            encoding_sparse_target_net=sparse_net if factors else None, cooperation_complementary_target_net=complementary_net if factors else None,
            interaction=supported(factors.get('interaction', {})) if factors else None, provisional_only=True)
    return decisions


def mechanism_totals(manifest, weather):
    groups = Counter()
    selection = defaultdict(Counter)
    center = defaultdict(Counter)
    padding = defaultdict(Counter)
    occupancy = defaultdict(Counter)
    if manifest:
        for frame in manifest['frames']:
            row = frame['weather'].get(weather, {})
            for target in row.get('observations', []):
                groups[target['point_stratum']] += 1
                groups['peer_only'] += int(not target['ego_retained'] and target['peer_retained'] > 0)
                groups['peer_novel'] += int(target['complement']['peer_new'] > 0)
                groups['both_with_novel_peer'] += int(target['ego_retained'] > 0 and target['complement']['peer_new'] > 0)
            for name, item in row.get('selection', {}).items():
                selection[name].update({k: v for k,v in item.items() if isinstance(v, int)})
            detail = row.get('diagnostic', {})
            for n, item in detail.get('centroid', {}).items():
                center[n].update(item)
            for n, item in detail.get('padding', {}).items():
                padding[n].update(item)
            for n in ('true', 'estimated'):
                item = detail.get(n, {})
                occupancy[n].update({k: v for k,v in item.items() if k != 'duplicate_fraction'})
                fraction = item.get('duplicate_fraction')
                if fraction is not None:
                    occupancy[n].update(frames_with_occupancy=1, duplicate_fraction_sum=fraction)
    for item in center.values():
        if item['pillars']:
            for name in ('original', 'weighted'):
                item[f'{name}_mean_error_m'] = item[f'{name}_error_sum']/item['pillars']
    for item in padding.values():
        if item['channels']:
            for event in ('padding_tied_or_won', 'padding_strictly_won'):
                item[event+'_fraction'] = item[event]/item['channels']
    return dict(target_counts=groups, selection=selection, centroid=center, padding=padding,
                occupancy={n: q for n,q in occupancy.items() if q})


def effect_text(row):
    value = row.get('pooled_pp')
    if value is None:
        return '待评估'
    fp = row.get('net_fp')
    suffix = f'，误检变化 {fp:+d} 个' if fp is not None else ''
    return f'{value:+.3f} 个百分点{suffix}'


def mechanism_lines(w, diag, totals, factors, flags):
    d1, d2, d3, d4 = (diag.get(n, {}).get(w, {}).get('comparisons', {}) for n in ('D1','D2','D3','D4'))
    if w == 'scorw_fog':
        d1 = diag.get('D1_scorw', {}).get(w, {}).get('comparisons', {})
    summary = totals.get('D1_scorw' if w == 'scorw_fog' else 'D1', {}).get(w, {})
    counts = summary.get('target_counts', {})
    center = totals.get('D3', {}).get(w, {}).get('centroid', {}).get('mixed', {})
    padding = totals.get('D3', {}).get(w, {}).get('padding', {})
    occupancy = totals.get('D4', {}).get(w, {}).get('occupancy', {}).get('true', {})
    result = [f'- 全车零有效点目标 {counts.get("0", 0)} 个，只有邻车有点 {counts.get("peer_only", 0)} 个，仍有自车点且邻车带来新增空间占用 {counts.get("both_with_novel_peer", 0)} 个。'
              if counts else '- 目标观测覆盖待统计。',
              f'- 只恢复零点目标 {effect_text(d1.get("zero", {}))}。只恢复非零点目标 {effect_text(d1.get("positive", {}))}。只恢复 1–20 点目标 {effect_text(d1.get("sparse_1_20", {}))}。这些是离线几何恢复对照。']
    if w == 'scorw_fog':
        return result
    result += [f'- 真实弱点增强减去匹配噪点增强 {effect_text(d2.get("retained_vs_added", {}))}，减去同总量随机增强 {effect_text(d2.get("retained_vs_random", {}))}。',
               f'- 混合噪声柱原始与加权中心对理想中心的平均误差分别为 {center["original_mean_error_m"]:.4f} 米和 {center["weighted_mean_error_m"]:.4f} 米。'
               if 'original_mean_error_m' in center else '- 混合噪声柱的质心误差待统计。',
               f'- 只改变加权质心 {effect_text(d3.get("weighted", {}))}，只屏蔽填充槽 {effect_text(d3.get("masked", {}))}。']
    channels = sum(p['channels'] for p in padding.values())
    if channels:
        result.append(f'- 填充槽严格赢过有效槽 {sum(p["padding_strictly_won"] for p in padding.values())/channels:.2%} 的柱体输出通道。')
    if occupancy:
        result.append(f'- 核验后的邻车新增占用总数为 {occupancy["peer_new"]:,} 个逐帧格子，重复覆盖另列于互补报告。')
    result += [f'- 普通半幅回注 {effect_text(d4.get("plain_0.5", {}))}。互补回注相对等幅普通回注 {effect_text(d4.get("complement_vs_matched", {}))}，相对只进检测分支 {effect_text(d4.get("complement_vs_branch", {}))}。',
               f'- 创新二独立收益 {effect_text(factors.get("encoding", {}))}，创新三独立收益 {effect_text(factors.get("cooperation", {}))}，联合收益 {effect_text(factors.get("joint", {}))}，交互项 {effect_text(factors.get("interaction", {}))}。']
    if flags:
        choices = {'pending': '待验证', 'priority': '优先推进', 'recheck': '值得延长训练复验',
                   'limited': '三轮短训证据有限', 'inconclusive': '仍需机制对照或目标分层支持'}
        result.append(f'- 创新二{choices[flags["encoding_short_training_screen"]]}。创新三{choices[flags["cooperation_short_training_screen"]]}。')
    return result


def final(loc):
    diag, manifests, trained, tables = {}, {}, {}, []
    for name in (*D, *T, 'D1_scorw'):
        stem = loc/'pilot'/name
        if name in T:
            stem /= 'detection'
        if checked(stem):
            report = read(stem/'METRICS.json')
            if name in T:
                trained[name] = report
            else:
                diag[name] = report
            manifest = stem/'MECHANISM.json'
            manifests[name] = read(manifest)
            tables += formula_rows(report, name)
    fairness, history = paired_training(loc, 'pilot')
    result, paired = trained_comparison(loc, fairness, trained)
    flags = decisions(diag, result, trained, paired)
    totals = {name: {w: mechanism_totals(manifest, w) for w in diag[name]} for name,manifest in manifests.items() if name in diag}
    reports = {
        'D1_OBSERVABILITY_REPORT.json': {d: dict(metrics=diag.get(d), observations=manifests.get(d), totals=totals.get(d)) for d in ('D1','D1_scorw')},
        'D2_EVIDENCE_DISTRIBUTION.json': dict(evidence=manifests.get('D2'), summary=diag.get('D2')),
        'D3_CENTROID_REPORT.json': dict(centroid={w: v['centroid'] for w,v in totals.get('D3', {}).items()}, summary=diag.get('D3')),
        'D3_PADDING_COMPETITION.json': dict(padding={w: v['padding'] for w,v in totals.get('D3', {}).items()}, summary=diag.get('D3')),
        'D4_GEOMETRY_COMPLEMENTARITY.json': dict(observations=manifests.get('D4'), summary=diag.get('D4'), totals=totals.get('D4')),
        'D4_COMMUNICATION_REPORT.json': dict(frame_records=communication(manifests.get('D4')), trained={t: communication(manifests.get(t)) for t in ('T2','T3')},
                                              measured_wire_bytes=None, explanation='One-process materialized tensor and transport format accounting'),
        'TRAINING_FAIRNESS_AUDIT.json': fairness, 'TRAINING_LOSS_REPORT.json': history,
        'T0_T3_FACTORIAL_REPORT.json': dict(status='measured' if result else 'pending', by_weather=result, paired_vs_T0=paired),
        'MODULE_SWITCH_DIAGNOSTICS.json': trained,
        'RESEARCH_DECISION.json': dict(status='measured' if result else 'pending', by_weather=flags, automatic_extension=False)
    }
    for filename, data in reports.items():
        write(loc/filename,data)
    for job, filename in (('D1','D1_RESTRICTED_RESTORATION.csv'), ('D2','D2_WEIGHT_INTERVENTION.csv'),
                          ('D3','D3_FACTORIAL_COMPARISON.csv'), ('D4','D4_FEEDBACK_COMPARISON.csv'), ('T','T0_T3_AP_COMPARISON.csv')):
        tabulate(loc/filename,[row for row in tables if row['job'].startswith(job)])
    lines = ['# 几何编码与跨车回注机制诊断', '', f'匹配训练审计 {fairness["status"]}。']
    for w, name in (('clean', 'V2X-R 晴天'), ('fog', 'V2X-R 雾天'), ('snow', 'V2X-R 雪天'), ('scorw_fog', 'SCOR-W-Fog')):
        lines += ['', f'## {name}', '', *mechanism_lines(w, diag, totals, result.get(w, {}), flags.get(w, {}))]
    lines += ['', '单项开关在已有权重上诊断。三轮短训用于决定是否投入完整训练，跨数据集效果仍待复验。',
              '柱体和场景明细、原始误检门槛与等误检预算召回率均见配套报告。部署通信延迟和实际传输字节仍待实测。']
    text(loc/'FINAL_REPORT.md', '\n'.join(lines)+'\n')


def communication(record):
    if record is None:
        return None
    selected = []
    for frame in record['frames']:
        weather = {w: {n: v['communication'] for n,v in row['layer_statistics'].items() if 'communication' in v}
                   for w,row in frame['weather'].items()}
        selected.append(dict(frame=frame['frame'], weather=weather))
    return selected
