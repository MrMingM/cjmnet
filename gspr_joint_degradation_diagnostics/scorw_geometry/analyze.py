"""SCOR-W optical, geometric and frozen-reliability report generation."""
from collections import Counter

from ..common import text, write
from ..scoring import factorial, render_effect, summarize, tables
from ..v2xr_joint.analyze import supported

GEOMETRY = dict(target_geometry={'G3': 1, 'G1': -1}, full_geometry={'G4': 1, 'G1': -1},
    added_background_geometry={'G4': 1, 'G3': -1}, intensity_sparse={'G2': 1, 'G1': -1},
    intensity_target_geometry={'G5': 1, 'G3': -1}, intensity_full_geometry={'G6': 1, 'G4': -1},
    interaction_target={'G5': 1, 'G3': -1, 'G2': -1, 'G1': 1},
    interaction_full={'G6': 1, 'G4': -1, 'G2': -1, 'G1': 1},
    hard_only_interaction_target={'G3_hard_only': 1, 'G3': -1, 'G2': -1, 'G1': 1},
    hard_only_interaction_full={'G4_hard_only': 1, 'G4': -1, 'G2': -1, 'G1': 1},
    target_quantization_sensitivity={'G3_quantized': 1, 'G3': -1},
    full_quantization_sensitivity={'G4_quantized': 1, 'G4': -1},
    target_fixed_background_vs_native={'G3_fixed_background': 1, 'G3': -1},
    target_fixed_background_vs_denoise={'G3_fixed_background': 1, 'G1': -1})
INTENSITY = {'A6d_vs_G0': {'A6d': 1, 'G0': -1}, **{f'A6d_vs_{n}': {'A6d': 1, n: -1} for n in ('C3', 'C4', 'C5')}}
FROZEN = dict(A6a_with_live_GSPR={'A6a': 1, 'A6a_frozen_gspr': -1},
              A6d_with_live_GSPR={'A6d': 1, 'A6d_frozen_gspr': -1},
              A6a_when_locked={'A6a_frozen_gspr': 1, 'G0': -1},
              A6d_when_locked={'A6d_frozen_gspr': 1, 'G0': -1},
              A6a_when_live={'A6a': 1, 'G0': -1}, A6d_when_live={'A6d': 1, 'G0': -1},
              denoise_without_refill={'A6b_fixed_slots': 1, 'G0': -1}, refill={'G1': 1, 'A6b_fixed_slots': -1})
REPORTS = ('FINAL_REPORT.md', 'FINAL_RESULTS.json', 'AP_COMPARISON.csv', 'GEOMETRY_RESTORATION_AUDIT.json',
           'INTENSITY_CORRECTION_REPORT.json', 'VOXEL_RESTORATION_REPORT.json', 'GEOMETRY_INTENSITY_FACTORIAL.json',
           'FROZEN_GSPR_DIAGNOSTICS.json', 'SCENE_COMPARISON.csv', 'RESEARCH_DECISION.json')


def physical_summary(rows):
    totals = {}
    for frame in rows:
        for arm, observations in frame['provenance'].items():
            merged = totals.setdefault(arm, dict(flow=Counter(), cloud_stats=Counter(), density_after_minus_before=[0]*33))
            for row in observations:
                merged['flow'].update(row['stages'])
                merged['cloud_stats'].update({k: v for k, v in row.items() if isinstance(v, int)})
                merged['density_after_minus_before'] = [a+b for a, b in zip(merged['density_after_minus_before'],
                                                                            row['density_after_minus_before'], strict=True)]
    for item in totals.values():
        stats = item['cloud_stats']
        item['fraction_of_recovered_that_quantizes_to_zero'] = stats['quantized_zero']/stats['recovered_points'] if stats['recovered_points'] else None
    return totals


def optical_summary(rows, cfg):
    values = {}
    for frame in rows:
        for arm, observations in frame['intensity'].items():
            item = values.setdefault(arm, dict(overall=Counter(), distance=[Counter() for _ in cfg['control_distance_m']]))
            for row in observations:
                item['overall'].update(row['overall'])
                for dest, counts in zip(item['distance'], row['by_distance'], strict=True):
                    dest.update(counts)
    for item in values.values():
        for row in (item['overall'], *item['distance']):
            n = row['count']
            row['saturation_fraction'] = row['saturated']/n if n else None
            row['mean_absolute_delta'] = row['absolute_delta_sum']/n if n else None
    matched = {}
    a = values['A6d']['overall']
    for arm in ('C3', 'C4', 'C5'):
        b = values[arm]['overall']
        amplitude = abs(a['mean_absolute_delta']-b['mean_absolute_delta']) if a['count'] and b['count'] else None
        saturation = abs(a['saturation_fraction']-b['saturation_fraction']) if a['count'] and b['count'] else None
        matched[arm] = dict(mean_absolute_delta_error=amplitude, saturation_fraction_gap=saturation,
            passed=a['count'] == b['count'] and amplitude is not None and saturation is not None and
                   amplitude <= cfg['intensity_control_max_mean_delta_error'] and saturation <= cfg['intensity_control_max_saturation_gap'])
    return values, matched


def publish(out, rows, calibration, history, cfg, mode, contract):
    arms = summarize(rows, 'G0', cfg, False)
    geo, corrected, frozen = (factorial(rows, definitions, cfg, False) for definitions in (GEOMETRY, INTENSITY, FROZEN))
    physical = physical_summary(rows)
    optical, matched = optical_summary(rows, cfg)
    geom_effect = geo['full_geometry'].get('pooled_pp')
    bright_effect = geo['intensity_sparse'].get('pooled_pp')
    optical_supported = all(details['passed'] and supported(corrected[f'A6d_vs_{name}']) for name, details in matched.items())
    geometry_supported = supported(geo['target_geometry']) or supported(geo['full_geometry'])
    research = dict(contract=contract, mode=mode, stable_geometry_signal=geometry_supported, path_beyond_simple_controls=optical_supported,
        optical_comparability=matched, retain_direction_one_for_independent_recheck=geometry_supported and optical_supported,
        apparent_geometry_increment_larger=geometry_supported and geom_effect is not None and bright_effect is not None and geom_effect > bright_effect,
        frozen_GSPR_signal={name: supported(frozen[f'{name}_with_live_GSPR']) for name in ('A6a', 'A6d')},
        unverified_physical_gap_attribution=True, automatic_training=False)
    tables(out, {'fog': arms})
    write(out / 'FINAL_RESULTS.json', dict(contract=contract, mode=mode, primary_protocol='fixed Clean GT, global AP', arms=arms))
    write(out / 'GEOMETRY_RESTORATION_AUDIT.json', dict(totals=physical, frames=[dict(frame=r['frame'], source=r['provenance'],
        historical_gt=r['historical_gt'], original_input_hashes=r['A0_input']) for r in rows]))
    write(out / 'VOXEL_RESTORATION_REPORT.json', dict(totals=physical, frames=[dict(frame=r['frame'], **r['capacity']) for r in rows]))
    write(out / 'GEOMETRY_INTENSITY_FACTORIAL.json', geo)
    write(out / 'INTENSITY_CORRECTION_REPORT.json', dict(calibration=calibration, validation_effective_hard=optical, comparison=corrected,
                                                       comparability=matched, distance_lower_edges_m=cfg['control_distance_m']))
    write(out / 'FROZEN_GSPR_DIAGNOSTICS.json', dict(historical_A6_probe=history, comparison=frozen,
        features=[dict(frame=r['frame'], by_arm=r['feature']) for r in rows if r['feature']]))
    write(out / 'RESEARCH_DECISION.json', research)
    lines = ['# P3 SCOR-W-Fog', '', '主指标使用固定晴天真值和跨帧全局分数排序。逐帧累计 AP 见同一对照表。',
             '', '补回位置来自完整来源记录。仅恢复几何的条件用原始位置的光学厚度衰减强度，来源不明确的回波维持原状。']
    for label, name in [('目标几何', 'target_geometry'), ('全图几何', 'full_geometry'), ('额外的背景几何', 'added_background_geometry'),
                        ('稀疏输入下的强度恢复', 'intensity_sparse'), ('目标几何后的强度恢复', 'intensity_target_geometry'),
                        ('全图几何后的强度恢复', 'intensity_full_geometry'), ('目标范围交互', 'interaction_target'), ('全图交互', 'interaction_full')]:
        lines.append(f'\n- {label}，{render_effect(geo[name])}。')
    for arm in ('C3', 'C4', 'C5'):
        lines.append(f'\n- A6d 比 {arm}，{render_effect(corrected[f"A6d_vs_{arm}"])}。输入幅度和饱和匹配 {"通过" if matched[arm]["passed"] else "不足"}。')
    lines += ['', '光学和几何干预只描述当前模拟输入下的可改善空间。联合交互含补回点自身的强度处理，另外保留只恢复幸存点强度的探针对照。']
    text(out / 'FINAL_REPORT.md', '\n'.join(lines)+'\n')
    return REPORTS
