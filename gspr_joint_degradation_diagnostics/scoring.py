"""Score common frame cohorts and keep detection and mechanism evidence separate."""
from collections import Counter

import numpy as np

from scorw_diagnostics.ap_audit import ap

from .common import tabulate

THRESHOLDS = ('0.3', '0.5', '0.7')


def average(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def count_scores(rows, official_f):
    result = {}
    for q in THRESHOLDS:
        matches = [r['matches'][q] for r in rows]
        gt = sum(m['gt'] for m in matches)
        tp, fp = (sum(sum(m[k]) for m in matches) for k in ('tp', 'fp'))
        if official_f:
            from gspr_context_propagation_a7.evaluate import ap_stats

            result[q] = ap_stats(matches, float(q))
        else:
            result[q] = dict(ap=ap(matches, True), historical_frame_order_ap=ap(matches, False), GT=gt, TP=tp, FP=fp, FN=gt-tp)
    return result


def matched(row, target_ids):
    m = row['matches']['0.7']
    if 'pairs' in m:
        positions = {str(t): i for i, t in enumerate(target_ids)}
        return {positions[str(p['object_id'])] for p in m['pairs']}
    return set(m['matched_gt'])


def strata(rows, name, base, cfg):
    grouped = {}
    for frame in rows:
        truth = frame['truth']
        a = matched(frame['arms'][base], truth['ids'])
        b = matched(frame['arms'][name], truth['ids'])
        for key, edges in (('distance_m', cfg['distance_m']), ('weather_points', cfg['point_counts'])):
            for i, x in enumerate(truth[key]):
                bin_index = int(np.searchsorted(edges[1:], x, side='right'))
                cell = grouped.setdefault(f'{key}:{edges[bin_index]}', Counter())
                cell.update(targets=1, base_hits=int(i in a), arm_hits=int(i in b),
                            recovered=int(i in b-a), lost=int(i in a-b))
    return {key: dict(value, arm_recall=value['arm_hits']/value['targets'], base_recall=value['base_hits']/value['targets'])
            for key, value in grouped.items()}


def summarize(rows, base, cfg, official_f):
    out = {}
    for name in dict.fromkeys(k for row in rows for k in row['arms']):
        cohort = [row for row in rows if name in row['arms']]
        values = [row['arms'][name] for row in cohort]
        details = Counter()
        for row in cohort:
            details.update(row['effects'].get(name, {}))
        scene = {}
        for s in sorted({f['frame'][0] for f in cohort}):
            selection = [row for row in cohort if row['frame'][0] == s]
            score = count_scores([row['arms'][name] for row in selection], official_f)['0.7']
            ref = count_scores([row['arms'][base] for row in selection], official_f)['0.7']['ap']
            scene[s] = dict(score, same_cohort_delta_vs_baseline_pp=100*(score['ap']-ref) if score['ap'] is not None and ref is not None else None)
        labels = tuple(cohort[0]['arms'][name]['timing_s'])
        out[name] = dict(frames=len(cohort), ap=count_scores(values, official_f), scene_ap70=scene,
                         paired_counts=dict(details), timing_s={k: average([x['timing_s'][k] for x in values]) for k in labels},
                         stratification=strata(cohort, name, base, cfg) if name != base else {})
    return out


def factorial(rows, policy, cfg, official_f):
    out = {}
    for label, weights in policy.items():
        valid = [row for row in rows if all(name in row['arms'] for name in weights)]
        if not valid:
            out[label] = dict(status='not_measured', arms=weights, frames=0)
            continue

        def contrast(cohort):
            ap70 = {n: count_scores([row['arms'][n] for row in cohort], official_f)['0.7']['ap'] for n in weights}
            return 100*sum(v*ap70[k] for k, v in weights.items()) if None not in ap70.values() else None

        scenes = {s: contrast([row for row in valid if row['frame'][0] == s]) for s in sorted({f['frame'][0] for f in valid})}
        values = np.asarray([v for v in scenes.values() if v is not None])
        rng = np.random.default_rng(cfg['seed'])
        draws = rng.integers(len(values), size=(cfg['scene_bootstrap_samples'], len(values))) if len(values) else None
        interval = np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist() if draws is not None else None
        pooled = contrast(valid)
        positive = int((values > 0).sum())
        stable = (len(values) >= 4 and interval is not None and interval[0] > 0 and
                  positive/len(values) >= cfg['scene_positive_fraction'])
        evidence = ('insufficient' if pooled is None or pooled < cfg['ap_limited_pp'] else
                    'limited' if pooled < cfg['ap_recheck_pp'] else
                    'priority' if pooled >= cfg['ap_priority_pp'] and stable else 'recheck')
        out[label] = dict(status='measured', arms=weights, frames=len(valid), scene_count=len(values), pooled_pp=pooled,
                          scene_equal_pp=average(values.tolist()), scene_pp=scenes, scene_paired_interval95_pp=interval,
                          positive_scenes=positive, stable_positive=stable, evidence=evidence)
        if set(weights.values()) == {-1, 1} and len(weights) == 2:
            left, right = (next(n for n, v in weights.items() if v == polarity) for polarity in (-1, 1))
            a, b = (count_scores([row['arms'][name] for row in valid], official_f)['0.7'] for name in (left, right))
            out[label].update(net_recovery=b['TP']-a['TP'], net_fp=b['FP']-a['FP'],
                              fp_budget_pass=b['FP']-a['FP'] <= max(1, cfg['fp_rate_budget']*a['FP']))
    return out


def tables(out, summaries):
    ap_rows, scene_rows = [], []
    for weather, arms in summaries.items():
        for name, item in arms.items():
            ap_rows.extend(dict(weather=weather, arm=name, frames=item['frames'], threshold=q, **m)
                           for q, m in item['ap'].items())
            scene_rows.extend(dict(weather=weather, arm=name, scene=s, **q) for s, q in item['scene_ap70'].items())
    tabulate(out / 'AP_COMPARISON.csv', ap_rows)
    tabulate(out / 'SCENE_COMPARISON.csv', scene_rows)


def render_effect(value):
    estimate = value.get('pooled_pp')
    interval = value.get('scene_paired_interval95_pp')
    if estimate is None:
        return '未评估'
    suffix = f'，场景区间 [{interval[0]:+.3f}, {interval[1]:+.3f}]' if interval is not None else ''
    return f'{estimate:+.3f} 个百分点，{value["frames"]} 帧{suffix}'
