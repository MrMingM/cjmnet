"""Aggregate only sealed, common-frame evidence and preserve missing outcomes."""
from collections import defaultdict

import numpy as np

from gspr_context_propagation_a7.common import receipt
from gspr_joint_degradation_diagnostics.common import config as stage1_config, tabulate
from gspr_joint_degradation_diagnostics.scoring import factorial, render_effect
from gspr_joint_degradation_diagnostics.v2xr_joint.analyze import P1, P2, supported

from .common import HERE, checked, read, require, text, write


def artifact(folder, name):
    complete = checked(folder)
    return read(folder / name) if complete and name in complete['outputs'] else None


def paired_frames(a, b):
    first, second = [read(x / 'CONTRACT.json') for x in (a, b)]
    for key in ('frames', 'fixed', 'labels', 'policy'):
        if first['request'][key] != second['request'][key]:
            raise ValueError(f'Frozen model comparisons differ in {key}')
    index_a, index_b = [read(x / 'RESULT_INDEX.json') for x in (a, b)]
    if index_a.keys() != index_b.keys() or len(index_a) != len(first['request']['frames']):
        raise ValueError('Frozen frame coverage differs')
    result = defaultdict(list)
    for relative in sorted(index_a):
        frames = []
        keys = []
        for folder, index, contract in ((a, index_a, first), (b, index_b, second)):
            path = folder / 'frames' / relative
            require(path, index[relative])
            key = read(path)['key']
            if key['contract'] != contract['id']:
                raise ValueError('Frozen result belongs to another checkpoint or scope')
            keys.append(key)
            frames.append(receipt(path, key))
        if (keys[0]['assets'] != keys[1]['assets'] or keys[0]['frame'] != keys[1]['frame'] or
                keys[0]['frame'] != first['request']['frames'][int(relative[:-5])-1]):
            raise ValueError('Frozen comparisons use different original scan hashes or frame order')
        for weather in ('fog', 'snow'):
            x, y = [frame['weather'][weather] for frame in frames]
            if x['truth'] != y['truth']:
                raise ValueError('Frozen comparison target and support registration differs')
            result[weather].append(dict(frame=x['frame'], arms={**{'left_'+k: v for k, v in x['arms'].items()},
                                **{'right_'+k: v for k, v in y['arms'].items()}}))
    return result


def comparison(a, b, policies, scheme):
    signed = {name: {**{'left_'+k: -v for k, v in weights.items()}, **{'right_'+k: v for k, v in weights.items()}}
              for name, weights in policies.items()}
    return {w: factorial(frames, signed, scheme, True) for w, frames in paired_frames(a, b).items()}


def reliability_effect(left, right, scheme):
    def value(rec, key):
        return rec['added_positive'][key]

    result = {}
    for key in ('auroc', 'auprc'):
        a, b = [value(r['all']['all'], key) for r in (left, right)]
        if left['scenes'].keys() != right['scenes'].keys():
            raise ValueError('Point reliability scene sets differ')
        differences = {}
        for name, x in left['scenes'].items():
            y = right['scenes'][name]
            if any(x.get(k) != y.get(k) for k in ('retained', 'added', 'slots', 'unknown')):
                raise ValueError('Models used different labelled point-slot populations')
            l, r = value(x, key), value(y, key)
            differences[name] = r-l if l is not None and r is not None else None
        array = np.asarray([x for x in differences.values() if x is not None])
        rng = np.random.default_rng(scheme['seed'])
        ci = (np.quantile(array[rng.integers(len(array), size=(scheme['scene_bootstrap_samples'], len(array)))].mean(1), [.025, .975]).tolist()
              if len(array) else None)
        delta = b-a if a is not None and b is not None else None
        result[key] = dict(delta=delta, by_scene=differences, scene_paired_interval95=ci,
                           positive=bool(delta is not None and delta > 0 and len(array) >= 4 and ci[0] > 0
                                         and (array > 0).mean() >= scheme['scene_positive_fraction']))
    return result


def contrasts(folder, weather):
    from scipy.stats import spearmanr

    index = read(folder / 'RESULT_INDEX.json')
    groups = defaultdict(list)
    for f, sha in index.items():
        path = folder / 'frames' / f
        require(path, sha)
        row = read(path)['payload']['weather'][weather]
        if not row['feature']:
            continue
        for arm in ('V2', 'V3', 'V4', 'V5'):
            reports = row['feature'][arm]['fusion_final']
            if len(reports) != 1:
                raise ValueError('Unexpected fused target/background feature population')
            metrics = reports[0]['metrics']
            if metrics is None:
                continue
            groups[arm].append((row['frame'][0], metrics['norm_difference'], row['effects'][arm]['net_recovery']))

    def measure(rows):
        left, right = ([r[n] for r in rows] for n in (1, 2))
        return dict(frames=len(rows), spearman=float(spearmanr(left, right)[0])
                    if len(rows) >= 3 and len(set(left)) > 1 and len(set(right)) > 1 else None)

    return {arm: dict(overall=measure(rows), scenes={s: measure([r for r in rows if r[0] == s])
                   for s in sorted({r[0] for r in rows})}, interpretation='association only, fixed probes') for arm, rows in groups.items()}


def publish(root, mode):
    scope = root / mode
    scope.mkdir(parents=True, exist_ok=True)
    scheme = stage1_config()
    p4a, p4c, training, pm, scenes, summary = {}, {}, {}, {}, [], []
    for stage, models, results in (('p4a', ('M0', 'M1', 'M2'), p4a), ('p4c', ('S0', 'S1'), p4c)):
        for tag in models:
            folder = scope / f'{stage}_{tag}'
            data = artifact(folder, 'DETECTION.json')
            if data is None:
                missing = artifact(folder, 'MISSING.json')
                status = scope / 'jobs' / f'{stage}_{tag}.json'
                result = read(status) if status.is_file() else {}
                results[tag] = (dict(missing, status=f'{missing["status"]}_checkpoint') if missing else
                                dict(status='stopped', reason=result.get('error')) if result.get('status') == 'stopped' else {'status': 'pending'})
                continue
            results[tag] = dict(status='measured', **data)
            pm[tag] = artifact(folder, 'POINT_RELIABILITY.json')
            for w, item in data['weather'].items():
                for name, arm in item['scores'].items():
                    for scene, values in arm['scene_ap70'].items():
                        scenes.append(dict(stage=stage, model=tag, weather=w, arm=name, scene=scene, **values))
                    main = arm['ap']['0.7']
                    summary.append(dict(stage=stage, model=tag, weather=w, arm=name, frames=arm['frames'], **main,
                                        recovery_of_base_misses=(arm['paired_counts'].get('recovered', 0)/item['scores']['V0']['ap']['0.7']['FN']
                                                                 if item['scores']['V0']['ap']['0.7']['FN'] else None)))
            summary.append(dict(stage=stage, model=tag, weather='clean', arm='Clean', frames=data['frames'],
                                **data['clean']['0.7'], recovery_of_base_misses=None))
    for tag in ('S0', 'S1', 'F0', 'F1', 'F2', 'F3'):
        folder = scope / f'p4b_{tag}'
        result = artifact(folder, 'TRAINING_LOSS_REPORT.json')
        if result or (folder / 'GRADIENT_CHECK.json').is_file():
            training[tag] = result or dict(status='uncommitted', gradient_check=read(folder / 'GRADIENT_CHECK.json'))

    audit = artifact(scope / 'source', 'TRAIN_SOURCE_LABEL_AUDIT.json')
    readiness = artifact(scope / 'p5_prepare', 'CROSS_DATASET_READINESS.json')
    for name, result in (('TRAIN_SOURCE_LABEL_AUDIT.json', audit), ('CROSS_DATASET_READINESS.json', readiness)):
        write(scope / name, result if result is not None else {'status': 'pending'})
    pairing = artifact(scope / 'pair', 'TRAIN_PAIR.json')
    historic_effects = {}
    for tag in ('M1', 'M2'):
        if 'weather' in p4a['M0'] and 'weather' in p4a[tag]:
            historic_effects[f'{tag}_minus_M0'] = comparison(scope/'p4a_M0', scope/f'p4a_{tag}', P1, scheme)
    pair, decisions = {}, {}
    if pairing and all('weather' in r for r in p4c.values()):
        d = comparison(scope/'p4c_S0', scope/'p4c_S1', P1 | {k: v for k, v in P2.items() if k != 'background_raw'}, scheme)
        for w, deltas in d.items():
            reliability = reliability_effect(pm['S0']['weather'][w], pm['S1']['weather'][w], scheme)
            good = all(q['positive'] for q in reliability.values())
            trained = p4c['S1']['weather'][w]
            data = trained['target']
            background = deltas['background_raw']
            raw, after = data['background_raw'], data['background_after_target']
            interval = background.get('scene_paired_interval95_pp')
            overlap = bool(good and background.get('pooled_pp') is not None and interval and
                           background['pooled_pp'] <= -scheme['ap_limited_pp'] and interval[1] < 0)
            first = p4c['S0']['weather'][w]['target']
            sign = (raw.get('pooled_pp') is not None and after.get('pooled_pp') is not None and
                    raw['pooled_pp'] < 0 < after['pooled_pp'])
            decisions[w] = dict(point_discrimination_improved=good, supervision_and_context_overlap=overlap,
                independent_context_candidate=good and supported(raw) and supported(trained['denoise']['background_after_denoise']),
                sign_reversal=sign, positive_interaction=supported(data['interaction']),
                joint_candidate=supported(after) and supported(data['interaction']) and supported(first['background_after_target'])
                        and supported(first['interaction']),
                automation_scope='resource screening on one matched training seed; verify AWCR distinction and replicate before module design')
            pair[w] = dict(comparisons=deltas, point_reliability=reliability,
                           feature_contrast={tag: contrasts(scope/f'p4c_{tag}', w) for tag in ('S0', 'S1')})

    tabulate(scope / 'P4A_EXISTING_CHECKPOINT_COMPARISON.csv', [v for v in summary if v['stage'] == 'p4a'])
    tabulate(scope / 'S0_S1_DETECTION_COMPARISON.csv', [v for v in summary if v['stage'] == 'p4c'])
    tabulate(scope / 'SCENE_COMPARISON.csv', scenes)
    write(scope / 'P4A_COMPARISON.json', dict(models=p4a, changes=historic_effects))
    write(scope / 'TRAINING_LOSS_REPORT.json', dict(models=training, paired_training=pairing))
    write(scope / 'POINT_RELIABILITY_REPORT.json', dict(models=pm))
    for key in ('denoise', 'target'):
        name = 'P4C_DENOISE_FACTORIAL.json' if key == 'denoise' else 'P4C_TARGET_BACKGROUND_FACTORIAL.json'
        write(scope / name, {tag: dict(status='measured', weather={w: row[key] for w, row in value['weather'].items()},
                        target_state={w: row['target_state'] for w, row in value['weather'].items()})
              if 'weather' in value else {'status': value['status']} for tag, value in p4c.items()})
    write(scope / 'SUPERVISION_CONTEXT_INTERACTION.json', dict(status='measured' if pair else 'pending', weather=pair))
    write(scope / 'RESEARCH_DECISION.json', dict(mode=mode, weather=decisions, screening_eligible=mode == 'pilot',
        historical_status={k: v['status'] for k, v in p4a.items()}, train_source=audit['status'] if audit else 'pending',
        residual_context=('evaluate_scene_stable_residual_and_AWCR_distinction' if any(d['independent_context_candidate'] for d in decisions.values())
                          else 'not_ready' if decisions and mode == 'pilot' else 'pending_paired_pilot'),
        merge_into_physics='await_P3_and_target_background_evidence', physical='await_P3', p5='preparation_only'))
    text(scope / 'NOVELTY_COMPARISON.md', (HERE / 'NOVELTY_COMPARISON.md').read_text(encoding='utf-8'))
    report = ['# 第二阶段 GSPR 受控监督与跨数据集复验', '', f'范围 `{mode}`。烟测用于链路验收。', '', '## 1. 历史训练配方与雪天背景恢复']
    for tag, data in p4a.items():
        if 'weather' not in data:
            report.append(f'- {tag} 的结果状态为 `{data["status"]}`。')
            continue
        for w in ('fog', 'snow'):
            report.append(f'- {tag} {w} 原始背景恢复 {render_effect(data["weather"][w]["denoise"]["background_raw"])}。')
    for tag, results in historic_effects.items():
        report.append(f'- {tag} 的雪天背景收益变化为 {render_effect(results["snow"]["background_raw"])}。配方中多种天气的比例同时改变。')
    report += ['', '## 2–6. 点级识别、背景独立性与目标—背景交互']
    for model in ('S0', 'S1'):
        fallback = training.get(model, {}).get('shared', {}).get('init_fallback')
        if fallback:
            note = fallback.get('reason') or fallback.get('file')
            report.append(f'- {model} 从已核验的 B0 初始化。历史 T1 状态为 `{fallback["status"]}`，记录为 `{note}`。')
    if decisions and mode == 'pilot':
        for w, state in decisions.items():
            trained = p4c['S1']['weather'][w]
            report += [f'- {w} 点级识别改善为 `{state["point_discrimination_improved"]}`，原始背景收益变化 {render_effect(pair[w]["comparisons"]["background_raw"])}。',
                       f'- {w} 监督后去噪基础上的背景收益为 {render_effect(trained["denoise"]["background_after_denoise"])}，独立候选为 `{state["independent_context_candidate"]}`。',
                       f'- {w} 监督后目标恢复追加背景为 {render_effect(trained["target"]["background_after_target"])}，交互为 {render_effect(trained["target"]["interaction"])}，联合候选为 `{state["joint_candidate"]}`。']
    else:
        report.append('等待匹配训练验收和两个冻结模型的正式验证。')
    report += ['', '## 7–8. P3 与跨数据集复验', '', '方向一及是否并入上下文处理仍待 P3。P5 当前只核验可用数据和所支持的对照。',
               'OPV2V-W 需通过配对验证；独立物理复验须有原始点来源及必要的逐路径光学量。',
               '见 [数据准备报告](CROSS_DATASET_READINESS.json) 和 [AWCR 机制对比](NOVELTY_COMPARISON.md)。']
    text(scope / 'STAGE2_REPORT.md', '\n'.join(report)+'\n')
