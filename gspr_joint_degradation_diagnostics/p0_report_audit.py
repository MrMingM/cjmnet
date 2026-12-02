"""Audit sealed A7 Pilot reports and their original six probe receipts on CPU."""
from collections import Counter, defaultdict
from statistics import mean

from gspr_context_propagation_a7.analyze import REPORTS
from scorw_diagnostics.ap_audit import ap

from .common import check_digest, checked_complete, digest, identity, read, receipt, text, write

OUTPUTS = ('P0_AUDIT_REPORT.md', 'P0_LAYER_SUMMARY.json', 'P0_CONTROL_MATCHING_SUMMARY.json', 'P0_RESEARCH_DECISION.json')
STAGES = ('gspr_point', 'gspr_pillar_mean', 'pillar_vfe', 'scatter', 'backbone_0', 'attfusion_0',
          'backbone_1', 'attfusion_1', 'backbone_2', 'attfusion_2', 'fusion_final', 'head_cls', 'head_reg')


def source(pilot):
    contract, complete = read(pilot / 'CONTRACT.json'), checked_complete(pilot)
    if contract['request']['mode'] != 'pilot' or set(complete['outputs']) != {*REPORTS, 'RESULT_INDEX.json'}:
        raise ValueError('P0 requires an original sealed A7 Pilot, with all reports')
    decision, results = (read(pilot / f'{n}.json') for n in ('RESEARCH_DECISION', 'FINAL_RESULTS'))
    if any(r['contract'] != contract['id'] or r['mode'] != 'pilot' for r in (decision, results)):
        raise ValueError('A7 decision or scored report does not bind the Pilot')
    if set(decision['by_weather']) != {'fog', 'snow'} or set(results['adverse']) != {'fog', 'snow'}:
        raise ValueError('A7 Pilot is missing required weather cohorts')
    return contract, complete


def trace_note(row):
    feature = row.get('features', {}).get('A0', {})
    layers = feature.get('layers', {})
    point = feature.get('gspr_matched_target_points', {})
    changed = {key: value for key, value in layers.items() if any(v['target']['changed_cells'] for v in value)}
    if point.get('changed_cells'):
        changed['gspr_point'] = True
    return dict(first=next((s for s in STAGES if s in changed), None), matched_gspr_points=point,
                hook_audit=row.get('hook_audit', {}),
                target_rms={k: [dict(role=x['role'], rms=x['target']['difference_rms'], cells=x['target']['cells'],
                                    changed=x['target']['changed_cells']) for x in vs] for k, vs in layers.items()},
                backbone_spread={k: [dict(agent=x['agent'], role=x['role'], p90_m=x['spread_distance_p90_m'],
                                 affected_without_direct_edit=x['changed_without_directly_edited_vehicle']) for x in layers[k]]
                                 for k in ('backbone_0', 'backbone_1', 'backbone_2') if k in layers})


def read_probes(pilot, contract):
    request = contract['request']
    index = read(pilot / 'RESULT_INDEX.json')
    if [x['index'] for x in index] != request['frames']:
        raise ValueError('A7 result index differs from the ordered Pilot frame selection')
    rows = [x for x in index if x['index'] in request['probes']]
    if len(rows) != 6 or len({x['frame'][0] for x in rows}) != 6:
        raise ValueError('Expected original one-probe-per-scene A7 Pilot')
    for item in rows:
        name = f"{item['index']:06d}.json"
        entry = pilot / 'frames' / name
        check_digest(entry, item['sha256'])
        saved = read(entry)
        key = saved['key']
        if key['contract'] != contract['id'] or key['frame'] != item['frame']:
            raise ValueError('A7 probe receipt has the wrong frame or contract')
        manifest = receipt(entry, key)['result_hashes']
        by_weather = {}
        for weather in ('fog', 'snow'):
            group = by_weather[weather] = {}
            for experiment, sha in manifest[weather].items():
                if experiment not in {'A0', 'A7c', 'D2', 'D3'} and not experiment.startswith('D4_'):
                    continue
                path = pilot / weather / experiment / 'frames' / name
                check_digest(path, sha)
                group[experiment] = receipt(path, dict(key, weather=weather, experiment=experiment))
            group['D1'] = group.pop('A7c')
        yield item['frame'], by_weather


def run(pilot, out):
    contract, complete = source(pilot)
    old = read(pilot / 'LAYER_ATTRIBUTION_REPORT.json')['by_weather']
    propagation = read(pilot / 'FEATURE_PROPAGATION_REPORT.json')['by_weather']
    controls = read(pilot / 'RANDOM_CONTROL_MATCHING.json')
    spatial = read(pilot / 'SPATIAL_DISTANCE_REPORT.json')
    protection = read(pilot / 'TARGET_PROTECTION_AUDIT.json')
    explain, per_frame = {}, defaultdict(list)
    for frame, results in read_probes(pilot, contract):
        for weather, experiments in results.items():
            row = {'frame': frame, 'arms': {}}
            for name, value in experiments.items():
                metrics = value['matches']['0.7']
                row['arms'][name] = dict(ap70=ap([metrics], False), tp=sum(metrics['tp']), fp=sum(metrics['fp']),
                                         gt=metrics['gt'], **trace_note(value))
            per_frame[weather].append(row)
    lines = ['# P0 A7 逐层核查', '', '每个场景只有一帧探针。AP、特征和空间格均作为线索。']
    for weather, frames in per_frame.items():
        published = propagation[weather].get('A7c', {}).get('A0', {})
        rows = []
        for stage in STAGES:
            roles = published.get('layers', {}).get(stage, {})
            if roles:
                rows.append(dict(stage=stage, roles=roles))
        explain[weather] = dict(original_attribution=old[weather], D1_layers=rows,
            D1_earliest=published.get('earliest_changed_target_layer'), probes=frames,
            by_scene={f['frame'][0]: f['arms'] for f in frames}, spatial=spatial['by_weather'][weather],
            protection_fields=sorted(protection), paired_D2_D3=paired_paths(frames))
        lines += ['', f'## {weather}', '', f'- D1 最早出现的目标区变化层为 `{explain[weather]["D1_earliest"]}`。',
                  '- D2 与 D1 的目标可靠性和逐层误差、D3 散射图保护后的变化，以及 D4 各路径的同帧比较，见逐层汇总。',
                  '- 自车和邻车的三个尺度传播距离按帧保留。随机对照的柱数、点数、强度和幅度误差单列。']
        for key in ('D2', 'D3'):
            metric = old[weather].get(key, {})
            if metric:
                lines.append(f'- {key} 与 D1 的同帧 AP70 差为 {metric["vs_D1_pp"]} 个百分点，共 {metric["frames"]} 帧。')
        d2 = explain[weather]['paired_D2_D3']['D2']['paired_target_rms_vs_D1']['gspr_point']
        if d2['frames']:
            lines.append(f'- 锁定可靠性后，{d2["frames_with_lower_deviation"]}/{d2["frames"]} 帧的匹配目标点输出偏差下降。')
    notes = dict(status='mechanism_clues_only', source_contract=contract['id'], source_outputs=complete['outputs'],
            probes_per_scene=1, planned_v2xr_probes_per_scene=5, expand_probe_path_audit=True,
            independent_unit='scene; individual features and cells are descriptive')
    write(out / 'P0_LAYER_SUMMARY.json', explain)
    write(out / 'P0_CONTROL_MATCHING_SUMMARY.json', dict(summary=controls['summary'], seeds=controls['seeds'],
                                                    per_frame=controls['paired_measurement'], note=controls['note']))
    write(out / 'P0_RESEARCH_DECISION.json', notes)
    text(out / 'P0_AUDIT_REPORT.md', '\n'.join(lines)+'\n')
    return {name: digest(out / name) for name in OUTPUTS}


def contract_for(pilot, code):
    contract, complete = source(pilot)
    request = dict(task='p0', source=code, pilot=str(pilot), original=contract['id'], receipts=complete['outputs'])
    return dict(id=identity(request), request=request)


def paired_paths(frames):
    result = {}
    for variant in ('D2', 'D3'):
        available = [r['arms'] for r in frames if variant in r['arms']]
        deltas = {}
        for stage in STAGES:
            values = []
            for row in available:
                def rms(name):
                    if stage == 'gspr_point':
                        return row[name]['matched_gspr_points'].get('difference_rms')
                    samples = [x['rms'] for x in row[name]['target_rms'].get(stage, []) if x['rms'] is not None]
                    return mean(samples) if samples else None
                a, b = rms('D1'), rms(variant)
                if a is not None and b is not None:
                    values.append(b-a)
            deltas[stage] = dict(frames=len(values), mean_target_rms_delta=mean(values) if values else None,
                                 frames_with_lower_deviation=sum(v < 0 for v in values))
        result[variant] = dict(frames=len(available), first_stage_hist=Counter(r[variant]['first'] or 'none' for r in available),
                               paired_target_rms_vs_D1=deltas)
    return result
