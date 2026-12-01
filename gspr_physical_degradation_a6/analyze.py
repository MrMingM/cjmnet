"""Stream frame data into paired comparisons and write the nine report artifacts."""
import csv
import io

import numpy as np

from scorw_diagnostics.core import write

from .common import MAIN, text
from .evaluate import Stratified, bootstrap_scores, comparable_pairs, false_positive_transitions, stats
from .feature_hooks import metric
from .interventions import cap_optical_depth, intensity_bin_edges

REPORTS = ('FINAL_REPORT.md', 'FINAL_RESULTS.json', 'AP_COMPARISON.csv', 'POINT_FLOW_REPORT.json',
           'INTENSITY_CORRECTION_REPORT.json', 'FEATURE_DIAGNOSTICS.json', 'SCENE_COMPARISON.csv',
           'FAILURE_CASES.md', 'RESEARCH_DECISION.json')
MATCH_FIELDS = ('gt', 'TP', 'FP', 'FN', 'tp', 'fp', 'score')


def combine(target, values):
    for key, value in values.items():
        if isinstance(value, dict):
            combine(target.setdefault(key, {}), value)
        else:
            target[key] = target.get(key, 0) + value


def write_csv(path, rows):
    with io.StringIO(newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        text(path, stream.getvalue())


def difference(left, right, scale=100):
    return None if left is None or right is None else (left - right) * scale


def ratio(a, b):
    return a / b if b else None


def interval(values):
    actual = values[np.isfinite(values)]
    return dict(valid_draws=len(actual), interval95_pp=np.quantile(actual, [.025, .975]).tolist() if len(actual) else None)


def selection(ap70, cfg):
    delta = {key: difference(value, ap70['A0']) for key, value in ap70.items() if key.startswith('A6') and '_' not in key}
    limited = cfg['limited_pp']
    candidate = cfg['full_candidate_pp']
    control = cfg['control_margin_pp']
    meets = lambda v, threshold: v is not None and round(v, 10) >= threshold
    status = {key: ('unavailable' if v is None else 'insufficient' if not meets(v, limited) else
                    'limited' if not meets(v, candidate) else 'candidate') for key, v in delta.items()}
    comparisons = {key: difference(ap70.get(a), ap70.get(b))
                   for key, a, b in (('A6d_vs_C1', 'A6d', 'C1'), ('A6b_vs_C2', 'A6b', 'C2'))}
    eligible = [key for key, value in status.items() if value == 'candidate' and (
        key != 'A6d' or meets(comparisons['A6d_vs_C1'], control))]
    variants = set(eligible)
    if 'A6c' in variants:
        variants.update(('A6a', 'A6b'))
    if 'A6b' in variants:
        variants.add('C2')
    if 'A6d' in variants:
        variants.add('C1')
    terms = [delta.get(key) for key in ('A6c', 'A6a', 'A6b')]
    interaction = None if None in terms else terms[0] - terms[1] - terms[2]
    return dict(delta_pp=delta, threshold_class=status, control_comparison_pp=comparisons,
                extra_value={k: meets(v, control) for k, v in comparisons.items()},
                interaction_pp=interaction, eligible=eligible,
                screening_scope='A6 interventions on the current frozen detector and SCOR-W-Fog validation only',
                geometry_sparsification_encoding='NOT_TESTED_BY_A6',
                full_variants=[key for key in MAIN if key in variants | {'A0', 'Clean'}] if eligible else [])


class Summary:
    def __init__(self, cfg, names):
        self.cfg, self.names = cfg, names
        self.metrics = {k: {} for k in names}
        self.diagnostic_ap = {k: [] for k in names}
        self.strata = {k: {dimension: Stratified(cfg[edges], dimension) for dimension, edges in (
            ('distance_m', 'target_distance_edges_m'), ('clean_points', 'target_point_edges'),
            ('fog_hard_effective_points', 'target_point_edges'))} for k in names}
        self.timing = {k: {} for k in names}
        self.transitions = {k: {} for k in names if k != 'A0'}
        self.transitions_scene = {}
        self.geometry = {}
        self.scores = {}
        self.cases = {k: {} for k in names if k != 'A0'}
        self.flow = dict(all_source_clouds={}, by_activity={}, by_experiment={}, by_scene={}, c2_matching=[])
        self.intensity_edges = intensity_bin_edges(cfg)
        self.intensity = {name: {axis: [{} for _ in edges] for axis, edges in self.intensity_edges.items()}
                          for name in ('all_emitted', 'a0_effective')}
        self.features = dict(per_frame=[], pooled={}, gspr_by_origin={})
        self.frames = 0
        self.input_times = []

    def _paired(self, shared, name, base, candidate):
        targets = shared['targets']
        left = set(base['matches']['0.7']['matched_gt'])
        right = set(candidate['matches']['0.7']['matched_gt'])
        recovered, lost = sorted(right - left), sorted(left - right)
        fp = false_positive_transitions(base, candidate)
        counts = dict(recovered=len(recovered), lost=len(lost), both=len(left & right), neither=len(targets['ids']) - len(left | right),
                      new_fp=fp['new'], removed_fp=fp['removed'], paired_fp=fp['shared'])
        combine(self.transitions[name], counts)
        combine(self.transitions_scene.setdefault(shared['scene'], {}).setdefault(name, {}), counts)
        for key, values in comparable_pairs(base, candidate).items():
            if values:
                tally = self.geometry.setdefault(name, {}).setdefault(key, dict(count=0, total=np.zeros_like(values[0], dtype=float)))
                tally['count'] += len(values)
                tally['total'] += np.sum(values, axis=0)
        if 'raw_targets' in candidate:
            for cohort, cohort_ids in (('a0_miss', sorted(set(range(len(targets['ids']))) - left)), ('a0_correct', sorted(left))):
                a, b = base['raw_targets'], candidate['raw_targets']
                summary = self.scores.setdefault(name, {}).setdefault(cohort, {})
                x = [a[i]['raw_best_score_iou70'] for i in cohort_ids]
                y = [b[i]['raw_best_score_iou70'] for i in cohort_ids]
                paired = [j - i for i, j in zip(x, y) if i is not None and j is not None]
                combine(summary, dict(count=len(x), common=len(paired), common_delta=sum(paired),
                    a0_has_candidate=sum(i is not None for i in x), variant_has_candidate=sum(i is not None for i in y),
                    delta_zero_when_no_candidate=sum((j or 0.) - (i or 0.) for i, j in zip(x, y)),
                    invalid_a0=sum(a[i]['invalid_overlapping_anchors'] for i in cohort_ids),
                    invalid_variant=sum(b[i]['invalid_overlapping_anchors'] for i in cohort_ids)))
        prefix = dict(scene=shared['scene'], timestamp=shared['timestamp'])
        for event, ids in (('recovered', recovered), ('lost', lost), ('new_fp', fp['new_indices'])):
            records = self.cases[name].setdefault(event, [])
            for i in ids[:max(0, 12 - len(records))]:
                if event == 'new_fp':
                    records.append(dict(**prefix, score=candidate['scores'][i], corners=candidate['boxes'][i]))
                else:
                    records.append(dict(**prefix, id=targets['ids'][i], distance_m=targets['distance_m'][i],
                                        clean_points=targets['clean_points'][i], a0=base['targets'][i], variant=candidate['targets'][i],
                                        raw_a0=base['raw_targets'][i] if 'raw_targets' in base else None,
                                        raw_variant=candidate['raw_targets'][i] if 'raw_targets' in candidate else None))

    def add(self, shared, results):
        self.frames += 1
        scene = shared['scene']
        self.input_times.append(shared['read_decode_s'])
        scene_flow = self.flow['by_scene'].setdefault(scene, {})
        for cav, record in shared['source_receipts'].items():
            fields = {k: record[k] for k in ('original', 'output', 'hard', 'weather', 'unknown', 'lost', 'unmodelled_near_field')}
            combine(self.flow['all_source_clouds'], fields)
            state = 'active' if cav in shared['active'] else 'inactive'
            combine(self.flow['by_activity'].setdefault(state, {}), fields)
        for cloud in shared['clouds']:
            for scope, axes in self.intensity.items():
                for axis, rows in axes.items():
                    for dest, source in zip(rows, cloud[scope][axis]):
                        combine(dest, source)
        feature_frame = dict(scene=scene, timestamp=shared['timestamp'], comparisons={}, raw_head_scores={})
        for name, result in results.items():
            packed = {q: {key: row[key] for key in MATCH_FIELDS} for q, row in result['matches'].items()}
            self.metrics[name].setdefault(scene, []).append(packed)
            for strat in self.strata[name].values():
                strat.add(shared['targets'], result)
            scope = 'observed' if shared['includes_features'] else 'regular'
            self.timing[name].setdefault(scope, []).append(result['timing_s'])
            if name != 'A0':
                self._paired(shared, name, results['A0'], result)
            combine(self.features['gspr_by_origin'].setdefault(name, {}), result['gspr_by_origin'])
            for cloud in result.get('point_flow', []):
                counts = {k: v for k, v in cloud.items() if k not in {'cav', 'weather_by_emitted_sensor_distance'}}
                for dest in (self.flow['by_experiment'].setdefault(name, {}), scene_flow.setdefault(name, {})):
                    combine(dest, counts)
                    bins = dest.setdefault('weather_by_emitted_sensor_distance', [{} for _ in self.cfg['source_distance_edges_m']])
                    for a, b in zip(bins, cloud['weather_by_emitted_sensor_distance']):
                        combine(a, b)
            if name == 'C2':
                for vehicle in result['c2_matching']:
                    self.flow['c2_matching'].append(dict(scene=scene, timestamp=shared['timestamp'], **vehicle))
            if shared['includes_features']:
                self.diagnostic_ap[name].append(packed['0.7'])
                feature_frame['raw_head_scores'][name] = result['raw_targets']
                if 'feature_pairs' in result:
                    feature_frame['comparisons'][name] = result['feature_pairs']
                    for reference, report in result['feature_pairs'].items():
                        combine(self.features['pooled'].setdefault(name, {}).setdefault(reference, {}), report)
        if shared['includes_features']:
            feature_frame['target_ids'] = shared['targets']['ids']
            self.features['per_frame'].append(feature_frame)

    def _synthesize(self):
        total, details, scene_rows = {}, {}, []
        for name, scenes in self.metrics.items():
            details[name] = {scene: {q: stats([r[q] for r in values]) for q in ('0.3', '0.5', '0.7')}
                             for scene, values in scenes.items()}
            total[name] = {q: stats([r[q] for values in scenes.values() for r in values]) for q in ('0.3', '0.5', '0.7')}
            for scene, data in details[name].items():
                row = data['0.7']
                scene_rows.append(dict(scene=scene, experiment=name, frames=len(scenes[scene]),
                                       global_AP70=row['global_ap'], historical_AP70=row['historical_frame_order_ap'],
                                       delta_vs_A0_pp=difference(row['global_ap'], details['A0'][scene]['0.7']['global_ap']),
                                       TP=row['TP'], FP=row['FP'], FN=row['FN'], GT=row['gt'],
                                       **{k: self.transitions_scene.get(scene, {}).get(name, {}).get(k, 0)
                                          for k in ('recovered', 'lost', 'new_fp', 'removed_fp')}))
        rng = np.random.default_rng(self.cfg['seed'])
        scenes = list(self.metrics['A0'])
        draws = rng.integers(len(scenes), size=(self.cfg['scene_resamples'], len(scenes)))
        resampled = {name: bootstrap_scores([[r['0.7'] for r in self.metrics[name][scene]] for scene in scenes], draws)
                     for name in self.names if name in MAIN}
        paired = {name: interval(100 * (v - resampled['A0'])) for name, v in resampled.items() if name != 'A0'}
        for a, b in [('A6d', 'C1'), ('A6b', 'C2')]:
            if a in resampled and b in resampled:
                paired[f'{a}_vs_{b}'] = interval(100 * (resampled[a] - resampled[b]))
        if set(('A6c', 'A6a', 'A6b')) <= resampled.keys():
            paired['interaction'] = interval(100 * (resampled['A6c'] - resampled['A6a'] - resampled['A6b'] + resampled['A0']))
        return total, details, scene_rows, paired

    def publish(self, out, mode, calibration, contract_id):
        totals, scene_stats, scene_rows, paired = self._synthesize()
        ap70 = {k: v['0.7']['global_ap'] for k, v in totals.items()}
        decision = selection(ap70, self.cfg)
        exposure = self._publish_intensity(out, calibration)['a0_effective']['overall']
        decision['a6d_vs_c1_input'] = dict(maximum_gain=self.cfg['gain_max'], uniform_gain=calibration['uniform_gain'],
            detector_comparison_evaluated=decision['control_comparison_pp']['A6d_vs_C1'] is not None,
            cap_optical_depth=cap_optical_depth(self.cfg['gain_max']), a0_effective_hard_points=exposure['count'],
            **{key: exposure[key] for key in ('gain_cap_fraction', 'saturated_fraction', 'uniform_saturated_fraction',
                'uncapped_unsaturated_fraction', 'identical_to_uniform_fraction', 'mean_absolute_difference_vs_uniform')})
        decision.update(mode=mode, frame_count=self.frames, contract=contract_id,
                        next_action=('RUN_SELECTED_FULL_EXPLICITLY' if decision['full_variants'] else 'STOP_AFTER_PILOT')
                        if mode == 'pilot' else 'FULL_DEVELOPMENT_VALIDATION_COMPLETE',
                        paired_scene_intervals=paired, threshold_units='AP70 percentage points',
                        rule='Pilot: >=1.0 pp over A0; A6d also needs >=0.5 pp over C1. A6c carries its component arms.')
        write(out / 'RESEARCH_DECISION.json', decision)
        write_csv(out / 'SCENE_COMPARISON.csv', scene_rows)
        write_csv(out / 'AP_COMPARISON.csv', [dict(experiment=name, threshold=q, frames=sum(map(len, self.metrics[name].values())),
            **m, delta_vs_A0_pp=difference(m['global_ap'], totals['A0'][q]['global_ap']) if name in MAIN else None)
            for name, scores in totals.items() for q, m in scores.items()])
        self._publish_features(out)
        weather = self.flow['all_source_clouds']['weather']
        active_weather = self.flow['by_activity'].get('active', {}).get('weather', 0)
        effective = self.flow['by_experiment']['A0']['by_origin']['1']['effective']
        c2_counts = {}
        for vehicle in self.flow['c2_matching']:
            for group in vehicle['groups']:
                combine(c2_counts.setdefault('effective' if group['effective'] else 'not_effective', {}),
                        {k: group[k] for k in ('requested', 'matched', 'shortfall')})
        self.flow.update(distance_lower_edges_m=self.cfg['source_distance_edges_m'], c2_totals=c2_counts,
                         A0_effective_weather_fraction_all=ratio(effective, weather),
                         A0_effective_weather_fraction_active=ratio(effective, active_weather),
                         definition='A0 effective means an actual valid four-feature slot entering GSPR/PillarVFE. Inactive sources use verified generation receipt totals.')
        write(out / 'POINT_FLOW_REPORT.json', self.flow)
        timing = {name: {scope: {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
                         for scope, rows in groups.items()} for name, groups in self.timing.items()}
        overhead = {name: {scope: {key: v - timing['A0'][scope][key] for key, v in values.items()}
                           for scope, values in groups.items()} for name, groups in timing.items()}
        geometry = {name: {key: dict(paired_targets=value['count'], mean_delta=(value['total']/value['count']).tolist())
                           for key, value in measurements.items()} for name, measurements in self.geometry.items()}
        write(out / 'FINAL_RESULTS.json', dict(mode=mode, contract=contract_id, frames=self.frames, results=totals, scenes=scene_stats,
              paired_scene_intervals=paired, paired_targets=self.transitions, paired_per_scene=self.transitions_scene,
              paired_box_geometry=geometry, target_strata={name: {key: s.summary() for key, s in value.items()}
                                                           for name, value in self.strata.items()},
              stratum_note='Distance FP use prediction distance, matched predictions use GT distance. Point cohorts report recall only.',
              timing=dict(mean_seconds=timing, overhead_vs_a0_seconds=overhead, shared_read_decode_s=float(np.mean(self.input_times)),
                          note='Observed frames include feature hooks. Voxel time includes exact slot tracing. Shared input hash I/O and reporting excluded.'),
              decision=decision))
        self._publish_text(out, mode, ap70, totals, decision, effective, weather, c2_counts)

    def _publish_features(self, out):
        pooled = self.features['pooled']
        for pairs in pooled.values():
            for report in pairs.values():
                report['stages'] = {stage: {region: metric(v) for region, v in values.items()}
                                    for stage, values in report['stages'].items()}
        base = pooled['Clean']['A0_to_Clean']['stages']
        movement = {}
        for name, pairs in pooled.items():
            if 'Clean' not in pairs:
                continue
            movement[name] = {layer: {region: difference(base[layer][region]['relative_l2'], v['relative_l2'], 1)
                                      for region, v in values.items()} for layer, values in pairs['Clean']['stages'].items()}
        for cohorts in self.scores.values():
            for record in cohorts.values():
                record['mean_delta_on_common_support'] = ratio(record['common_delta'], record['common'])
                record['mean_delta_zero_if_absent'] = ratio(record['delta_zero_when_no_candidate'], record['count'])
        diag_ap = {name: stats(rows) for name, rows in self.diagnostic_ap.items() if rows}
        attribution = {}
        for main, aux in (('A6a', 'A6a_frozen_gspr'), ('A6d', 'A6d_frozen_gspr'), ('A6b', 'A6b_fixed_slots')):
            if aux in diag_ap:
                base, left, right = (diag_ap[k]['global_ap'] for k in ('A0', main, aux))
                attribution[main] = dict(control=aux, standard_vs_a0_pp=difference(left, base),
                    control_vs_a0_pp=difference(right, base), standard_vs_control_pp=difference(left, right))
        self.features.update(relative_l2_reduction_vs_a0_to_clean=movement, target_scores=self.scores,
            feature_frame_ap70=diag_ap, feature_frame_attribution=attribution,
            scope='Only fixed representative frames. GSPR uses common original IDs; Clean comparisons use shared hard returns. '
                  'Pillar union is aligned and absent pillars are zero. Dense maps use the shared ego lattice and fixed GT footprints. '
                  'Detection-head masks use the actual anchor centres. '
                  'Point support can change between comparisons involving deletion. Stage differences are descriptive.')
        for origins in self.features['gspr_by_origin'].values():
            for row in origins.values():
                row['reliability_mean'] = ratio(row['reliability_sum'], row['count'])
                row['uncertainty_mean'] = ratio(row['uncertainty_sum'], row['count'])
        write(out / 'FEATURE_DIAGNOSTICS.json', self.features)

    def _publish_intensity(self, out, calibration):
        def normalize(row):
            n = row['count']
            for key in ('gain_cap', 'saturated', 'above_saturation', 'uniform_saturated', 'uncapped_unsaturated',
                        'identical_to_uniform', 'overcorrected', 'crossed_clean_from_below'):
                row[key + '_fraction'] = ratio(row[key], n)
            row['mean_absolute_difference_vs_uniform'] = ratio(row['absolute_difference_vs_uniform'], n)
            for state in ('before', 'after', 'uniform'):
                row['MAE_' + state] = ratio(row['absolute_error_' + state], n)
                row['RMSE_' + state] = float(np.sqrt(row['squared_error_' + state] / n)) if n else None
                row['bias_' + state] = ratio(row['signed_error_' + state], n)
        scopes = {}
        for scope, axes in self.intensity.items():
            overall = {}
            for row in axes['by_tau']:
                combine(overall, row)
            normalize(overall)
            for axis, rows in axes.items():
                edges = self.intensity_edges[axis]
                low, high = ('tau_low', 'tau_high_exclusive') if axis == 'by_tau' else (
                    'sensor_distance_low_m', 'sensor_distance_high_exclusive_m')
                for i, row in enumerate(rows):
                    row.update({low: edges[i], high: edges[i + 1] if i + 1 < len(edges) else None})
                    normalize(row)
            scopes[scope] = dict(overall=overall, **axes)
        write(out / 'INTENSITY_CORRECTION_REPORT.json', dict(calibration=calibration, scopes=scopes,
              intensity_range=[0, 1], maximum_gain=self.cfg['gain_max'], cap_optical_depth=cap_optical_depth(self.cfg['gain_max']),
              scope_note='Uses surviving hard-origin rows of active vehicles; compares against paired Clean offline. '
                         'Distance is measured from each source LiDAR. A6d/C1 differences use post-clipping float32 model inputs. '
                         'Uncapped unsaturated also requires positive Fog intensity. Overcorrected means strictly above Clean.'))
        return scopes

    def _publish_text(self, out, mode, ap70, total, decision, effective, weather, c2):
        fmt = lambda x: f'{x:+.3f}' if x is not None else '无数据'
        delta = decision['delta_pp']
        lines = ['# A6 天气物理退化诊断', '', f'本轮评估 {self.frames} 个协作帧。主指标为固定晴天真值、按全局分数排序的 AP70。'
                 '下表的增益单位为百分点。', '', '| 条件 | AP70 | 相对 A0（百分点） | 正确检出 | 误检 | 漏检 |',
                 '|---|---:|---:|---:|---:|---:|']
        for name in MAIN:
            if name not in ap70:
                continue
            row = total[name]['0.7']
            ap_text = f'{100 * ap70[name]:.3f}%' if ap70[name] is not None else '无数据'
            lines.append(f"| {name} | {ap_text} | {fmt(difference(ap70[name], ap70['A0']))} | {row['TP']} | {row['FP']} | {row['FN']} |")
        a, b, c = (delta.get(key) for key in ('A6a', 'A6b', 'A6c'))
        def finding(v):
            if v is None:
                return '本阶段未评估。'
            if v < self.cfg['limited_pp']:
                return f'变化 {fmt(v)} 个百分点，当前收益证据不足。'
            if v < self.cfg['full_candidate_pp']:
                return f'增益 {fmt(v)} 个百分点，证据有限。'
            return f'增益 {fmt(v)} 个百分点，达到预设的复验候选门槛。'
        extra = decision['control_comparison_pp']
        coverage = f'A0 中 {effective:,} 个天气点进入有效槽位，所选帧全部车辆共 {weather:,} 个天气点。'
        if weather:
            coverage += f'进入比例为 {100 * effective / weather:.2f}%。'
        if b is not None and b < self.cfg['limited_pp']:
            coverage += '删除效果需结合有效天气点数量和近场覆盖判断。'
        joint = ''
        if None not in (a, b, c):
            joint = (' 两项单独有正向变化，联合增益高于两项单独结果。' if min(a, b) > 0 and c > max(a, b)
                     else ' 当前结果未同时满足两项单独正向、联合增益超过两者。')
        future = ('当前逐路径校正达到复验筛选标准。' if 'A6d' in decision['eligible'] else
                  '理想强度恢复达到复验筛选标准，当前有界校正仍缺充分证据。' if 'A6a' in decision['eligible'] else '')
        exposure = decision['a6d_vs_c1_input']
        pct = lambda v: f'{100 * v:.1f}%' if v is not None else '无数据'
        gap = exposure['mean_absolute_difference_vs_uniform']
        gap_text = f'{gap:.4f}' if gap is not None else '无数据'
        physical = (f'增益上限 {exposure["maximum_gain"]}，C1 增益 {exposure["uniform_gain"]:.3f}。'
                    f'在 A0 有效硬回波中，{pct(exposure["gain_cap_fraction"])} 触及上限，'
                    f'{pct(exposure["saturated_fraction"])} 的 A6d 强度达到 1，'
                    f'{pct(exposure["identical_to_uniform_fraction"])} 的两组实际输入强度相同。'
                    f'两组平均绝对强度差为 {gap_text}。各源车距离分段见强度校正报告。')
        if extra['A6d_vs_C1'] is not None and not decision['extra_value']['A6d_vs_C1']:
            physical += '本配置下未达到相对 C1 的增益门槛。强度差异统计用于判断对照能否区分两种操作。'
        next_action = ('可手动启动全量复验' if decision['full_variants'] else '止于子集诊断') if mode == 'pilot' else '全量开发验证已完成'
        lines += ['', '## 七个研究问题', '',
                  f'1. **强度衰减。** 以 A6a 的理想强度恢复为主判断。{finding(a)} 它只恢复存活硬回波的强度。',
                  f'2. **残余天气噪声。** 理想删除 {finding(b)} {coverage} '
                  f'A6b 相对等量随机删除的变化为 {fmt(extra["A6b_vs_C2"])} 个百分点。',
                  f'3. **联合收益。** 联合干预 {finding(c)} 交互项为 {fmt(decision["interaction_pp"])} 个百分点。'
                  + joint
                  + ' 交互项只描述检测指标。',
                  f'4. **按路径校正。** 物理校正 {finding(delta.get("A6d"))} 相对统一放大为 {fmt(extra["A6d_vs_C1"])} 个百分点。'
                  + (' 达到额外价值门槛。' if decision['extra_value']['A6d_vs_C1'] else '') + physical,
                  '5. **特征变化。** 下表汇总固定观测帧上目标区域最早更接近晴天特征的阶段。单层变化只提供线索。',
                  f'6. **本轮复验筛选。** {next_action}。{future} 达到筛选标准的条件为 '
                  f'{"、".join(decision["eligible"]) or "无"}。这些门槛只用于所测的输入干预。'
                  '针对回波被替换、柱内点变少和空柱的点柱与鸟瞰特征编码，仍待专门实验。'
                  '配对场景差值和重采样区间见结构化结果。',
                  '7. **适用范围。** SCOR-W-Fog 没有真实天气标定。历史全量数据未记录无输出事件，天气回波集中在源车附近 0–3 米，'
                  '每个场景只有一个固定天气场。上述模拟条件限制了机制覆盖。全量复验与筛选来自同一验证集，属于开发验证。',
                  '', '| 条件 | 目标区最早可见的特征变化 | 晴天相对误差降低量 |', '|---|---|---:|']
        stage_notes = self.features['relative_l2_reduction_vs_a0_to_clean']
        order = ('gspr_reliability', 'gspr_uncertainty', 'pillar_vfe', 'scatter', 'backbone_scale_0', 'backbone_scale_1',
                 'backbone_scale_2', 'attfuse_scale_0', 'attfuse_scale_1', 'attfuse_scale_2', 'attfuse_decoded',
                 'head_classification', 'head_regression')
        for name in ('A6a', 'A6b', 'A6c', 'A6d'):
            if name not in stage_notes:
                continue
            earliest = next((key for key in order if (stage_notes[name].get(key, {}).get('target') or 0) > 0), None)
            lines.append(f'| {name} | {earliest or "未观察到"} | {fmt(stage_notes[name][earliest]["target"]) if earliest else "—"} |')
        lines += ['', f'随机删除有效槽位匹配缺额为 {c2.get("effective", {}).get("shortfall", "未评估")}。'
                  '精确的补位数量、可靠性复用及固定原始有效点集合的结果见对应报告。',
                  '', f'运行阶段 `{mode}`。AP 按帧累计口径见 `AP_COMPARISON.csv`。']
        text(out / 'FINAL_REPORT.md', '\n'.join(lines) + '\n')
        failures = ['# 配对变化案例', '', '按固定场景和时间顺序列出各组最先遇到的案例。每类最多 12 条。原始分数只在固定观测帧提取。']
        for name, cases in self.cases.items():
            failures += ['', f'## {name}', '', str(self.transitions[name]), '',
                         '| 变化 | 场景/帧 | 目标 | 距离（米） | 原始分数（A0 → 当前） |', '|---|---|---|---:|---|']
            for event, records in cases.items():
                for row in records:
                    score = [(row.get(key) or {}).get('raw_best_score_iou70') for key in ('raw_a0', 'raw_variant')]
                    label = {'recovered': '恢复', 'lost': '丢失', 'new_fp': '新增误检'}[event]
                    failures.append(f"| {label} | {row['scene']}/{row['timestamp']} | {row.get('id', '—')} | "
                                    f"{row.get('distance_m', 0):.2f} | {' → '.join(str(x) if x is not None else '—' for x in score)} |")
            write(out / name / 'FAILURE_CASES.json', cases)
        text(out / 'FAILURE_CASES.md', '\n'.join(failures) + '\n')
