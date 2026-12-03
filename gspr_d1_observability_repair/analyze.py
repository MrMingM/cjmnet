"""Publish intervention validity, fixed-cohort detection and coverage diagnostics."""
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from gspr_evidential_geometry_cooperation.summaries import pr_curve
from gspr_joint_degradation_diagnostics.common import config as stage1, tabulate
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial, matched
from scorw_diagnostics.core import text

from .common import R_ARMS, S_ARMS, WEATHERS, write


def targets_stratified(rows, arm):
    groups = defaultdict(Counter)
    for row in rows:
        ids = [x['id'] for x in row['observations']]
        a, b = (matched(row['arms'][n],ids) for n in ('R0',arm))
        for i, obs in enumerate(row['observations']):
            p = obs['effective_retained']
            n = len(obs['vehicles'])
            distance = obs['distance_m']
            for group in ('all', f'points:{obs["stratum"]}', f'coarse_points:{0 if not p else "1–20" if p <= 20 else "21+"}',
                          f'distance:{"0–30" if distance < 30 else "30–60" if distance < 60 else "60+"}', f'vehicles:{n}'):
                groups[group].update(gt=1, baseline_detected=int(i in a), detected=int(i in b), recovered=int(i in b-a), harmed=int(i in a-b))
    return {k: dict(v, recall=v['detected']/v['gt'], net_recovery=v['recovered']-v['harmed'],
                    fraction_of_baseline_misses_recovered=v['recovered']/(v['gt']-v['baseline_detected']) if v['gt'] > v['baseline_detected'] else None)
            for k,v in groups.items()}


def coverage(rows, arm):
    total, reasons, outside = Counter(), Counter(), Counter()
    for r in rows:
        item = r['interventions'].get(arm)
        if item is None:
            continue
        total.update({k:item.get(k,0) for k in ('eligible','identity_protection_accepted','accepted','with_clear_reference','eligible_legacy_self_overlap',
                                                'eligible_sensor_columns','recovered','harmed','historical_restored','legacy_replay_restored',
                                                'legacy_replay_matches_history')})
        total.update({k+'_frames':int(item[k]) for k in ('raw_changed','input_changed','effective_content_changed','inference_executed',
                                                          'shared_prediction_cache','reused_baseline','prediction_changed')})
        reasons.update(item.get('excluded', {}))
        for car in item['per_vehicle']:
            total.update({k: car[k] for k in ('added_points','deleted_points','modified_pillars','restored_effective_points',
                                              'donor_rows_dropped_capacity','cut_donor_pillars','protected_slots',
                                              'added_distinct_multiset_rows','deleted_distinct_multiset_rows')})
            outside.update(car['outside_target_box_points'])
    return dict(total, excluded=dict(reasons), outside_target_box_points=outside,
                target_coverage=total['accepted']/total['eligible'] if total['eligible'] else None,
                status='measured' if total['effective_content_changed_frames'] else 'no_effective_content_change')


def geometry_coverage(rows, cfg):
    rows = [(scene,r) for scene,r in rows if r['retained_points'] and r['joint_clean_coverage'] is not None]
    buffers = defaultdict(list)
    b = cfg['coverage_bins']
    for scene, r in rows:
        l,w,_ = r['dimensions_m']
        key = (scene,r['retained_points'],int(r['distance_m']/b['distance_m']),int(l/b['length_m']),int(w/b['width_m']),
               int(r['noise_fraction']/b['noise_fraction']),r['cavs'])
        buffers[key].append(r)
    controlled = []
    for key, group in buffers.items():
        median = float(np.median([r['joint_clean_coverage'] for r in group]))
        high = [r['detected'] for r in group if r['joint_clean_coverage'] > median]
        low = [r['detected'] for r in group if r['joint_clean_coverage'] <= median]
        if high and low:
            controlled.append(dict(stratum=list(key), high_targets=len(high), low_targets=len(low), high_detected=sum(high), low_detected=sum(low),
                                   difference=float(np.mean(high)-np.mean(low)), weight=min(len(high),len(low))))
    mixed = sum(r['weight'] for r in controlled)
    report = dict(targets=len(rows), strata=controlled, eligible_scene_count=len({s for s,_ in rows}),
                  weighted_high_minus_low_recall=sum(r['difference']*r['weight'] for r in controlled)/mixed if mixed else None,
                  matched_effective_count_each_side=mixed, model={'status':'insufficient_scene_or_class_coverage'})
    if not rows:
        return report
    scene = np.asarray([s for s,_ in rows])
    y = np.asarray([int(r['detected']) for _,r in rows])
    x0 = np.asarray([[np.log1p(r['retained_points']),r['distance_m'],*r['dimensions_m'],r['noise_fraction'],r['cavs']] for _,r in rows])
    add = np.asarray([[r['occupied_union'],r['joint_clean_coverage'],r['length_coverage'],r['width_coverage'],r['concentration']] for _,r in rows])
    if len(np.unique(scene)) < 4 or min(np.bincount(y,minlength=2)) < b['minimum_per_class']:
        return report
    by_model = {}
    for name, matrix in [('point_count_controls',x0),('plus_geometry',np.column_stack((x0,add)))]:
        probability = np.zeros(len(y))
        for group in np.unique(scene):
            test = scene == group
            train = ~test
            if len(np.unique(y[train])) < 2:
                return report
            x = (matrix-matrix[train].mean(0))/np.maximum(matrix[train].std(0),1e-8)
            x = np.column_stack((np.ones(len(y)),x))
            def objective(weight):
                z = x[train]@weight
                loss = np.mean(np.logaddexp(0,z)-y[train]*z)+.01*np.square(weight[1:]).sum()/2
                grad = x[train].T@(expit(z)-y[train])/len(z)+.01*np.r_[0.,weight[1:]]
                return loss, grad
            fit = minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
            if not fit.success:
                return dict(report,model={'status':'fit_did_not_converge'})
            probability[test] = expit(x[test]@fit.x)
        loss = -y*np.log(np.clip(probability,1e-10,1))-(1-y)*np.log(np.clip(1-probability,1e-10,1))
        positives, negatives = y.sum(), (1-y).sum()
        auc = (rankdata(probability)[y == 1].sum()-positives*(positives+1)/2)/(positives*negatives)
        by_model[name] = dict(auc=float(auc), log_loss=float(loss.mean()), scene_log_loss={s:float(loss[scene==s].mean()) for s in np.unique(scene)})
    report['model'] = dict(status='leave_one_scene_out', models=by_model, auc_change=by_model['plus_geometry']['auc']-by_model['point_count_controls']['auc'],
                           log_loss_reduction=by_model['point_count_controls']['log_loss']-by_model['plus_geometry']['log_loss'])
    return report


def publish(folder, frames, cfg, legacy):
    identity = [{k:r[k] for k in ('frame','target_ids','identity')} for r in frames]
    status = Counter(x['status'] for frame in identity for x in frame['identity'])
    write(folder/'TARGET_IDENTITY_MATCHING.json',dict(thresholds=cfg['identity'], status=status, frames=identity))
    records = {w:[dict(row['weather'][w],frame=row['frame']) for row in frames] for w in WEATHERS}
    arms = (*R_ARMS,*S_ARMS,'V4_history')
    scores, restrictions, spaces, scene_table, metrics, decisions = {}, [], [], [], {}, {}
    protection, parity, degradation, complement, models = {}, {}, {}, {}, {}
    for w, rows in records.items():
        sets = {name:[r['arms'][name] for r in rows] for name in arms}
        scores[w] = {name:count_scores(inputs,True) for name,inputs in sets.items()}
        policy = {n:{n:1,'R0':-1} for n in arms if n not in ('R0','S0')}
        policy.update(S1_minus_S2={'S1':1,'S2':-1}, spatial_interaction={'S3':1,'S1':-1,'S2':-1,'S0':1}, Rall_minus_V4={'Rall':1,'V4_history':-1})
        pairs = factorial(rows,policy,dict(stage1(),scene_bootstrap_samples=cfg['bootstrap_samples'],seed=cfg['seed']),True)
        scene_names = sorted({r['frame'][0] for r in rows})
        base = scores[w]['R0']['0.7']
        cover = {n:coverage(rows,n) for n in arms if n not in ('R0','S0','V4_history')}
        for key, record in pairs.items():
            if any(cover[n]['status'] != 'measured' for n in record['arms'] if n in cover):
                record.update(status='insufficient_intervention', pooled_pp=None, scene_equal_pp=None,
                              scene_paired_interval95_pp=None, scene_pp={}, stable_positive=False, evidence='insufficient')
        protection[w] = dict(arms=cover, per_frame=[dict(frame=r['frame'], arms=r['interventions']) for r in rows])
        metrics[w] = dict(scores=scores[w], comparisons=pairs, status={n:c['status'] for n,c in cover.items()},
                          stratified={n:targets_stratified(rows,n) for n in arms})
        for n in arms:
            compare = pairs.get(n,{})
            interval = compare.get('scene_paired_interval95_pp') or [None,None]
            curve = pr_curve([r['matches']['0.7'] for r in sets[n]],base['FP'],base['TP'])
            c = cover.get(n,{})
            raw = scores[w][n]['0.7']['ap']
            strat = metrics[w]['stratified'][n]['all']
            valid = c.get('status') != 'no_effective_content_change'
            timing = [x['timing_s']['forward'] for x,r in zip(sets[n],rows,strict=True) if n not in cover or r['interventions'][n]['inference_executed']]
            dest = spaces if n.startswith('S') else restrictions
            dest.append(dict(weather=w,arm=n,status=c.get('status','frozen_reference'),ap30=scores[w][n]['0.3']['ap'],ap50=scores[w][n]['0.5']['ap'],ap70=raw,
                             gt=base['GT'],tp=scores[w][n]['0.7']['TP'],fp=scores[w][n]['0.7']['FP'],fn=scores[w][n]['0.7']['FN'],
                             delta_pp=compare.get('pooled_pp') if valid else None, ci_low=interval[0] if valid else None,ci_high=interval[1] if valid else None,
                             recovered=strat['recovered'], harmed=strat['harmed'],net_recovery=strat['net_recovery'],equal_fp_recall=curve['equal_fp_budget_recall'],
                             target_coverage=c.get('target_coverage'), inference_frames=c.get('inference_executed_frames'),
                             forward_seconds_mean=float(np.mean(timing)) if timing else None))
            for s in scene_names:
                score = count_scores([r['arms'][n] for r in rows if r['frame'][0] == s],True)['0.7']
                scene_table.append(dict(weather=w, arm=n, scene=s, status=c.get('status','frozen_reference'), ap70=score['ap'],
                                        difference_pp=compare.get('scene_pp',{}).get(s) if valid else None,gt=score['GT'],tp=score['TP'],fp=score['FP'],fn=score['FN']))
        for name in ('S1_minus_S2','spatial_interaction'):
            q = pairs[name]
            interval = q.get('scene_paired_interval95_pp') or [None,None]
            valid = all(cover[n]['status']=='measured' for n in q['arms'] if n in cover)
            spaces.append(dict.fromkeys(spaces[0]) | dict(weather=w,arm=name,status='measured' if valid else 'insufficient_intervention',
                delta_pp=q.get('pooled_pp') if valid else None,ci_low=interval[0] if valid else None,ci_high=interval[1] if valid else None))
        spatial = [(r['frame'][0], x) for r in rows for x in r['spatial']['targets']]
        totals = defaultdict(Counter)
        for _,target in spatial:
            cohorts = ['all','positive' if target['retained_points'] else 'zero','detected' if target['detected'] else 'missed']
            if target['retained_points'] and not target['detected']:
                cohorts.append('positive_missed')
            for group in cohorts:
                totals[group].update(target['pillar_counts'])
                totals[group]['targets'] += 1
        parity[w] = dict(compare=pairs['Rall_minus_V4'], frames=[dict(frame=r['frame'], **r['parity']) for r in rows])
        degradation[w] = dict(totals=totals, ambiguous_columns=sum(r['spatial']['ambiguous_sensor_columns'] for r in rows),
                              frames=[dict(frame=r['frame'], targets=r['spatial']['targets']) for r in rows])
        complement[w] = {k:dict(sensor_columns=t['S2'], peer_supported=t['S2_peers_have_observation'], all_missing=t['S2_all_vehicles_missing'],
                               supported_fraction=t['S2_peers_have_observation']/t['S2'] if t['S2'] else None,
                               ego_peer_supported=t['S3_ego_missing_peer_supported'], ego_all_missing=t['ego_missing_all_vehicles_missing'],
                               unique_joint_missing=t['S4_unique_clean_cells_all_missing']) for k,t in totals.items()}
        models[w] = geometry_coverage(spatial,cfg)
        decisions[w] = decision(pairs,cover,complement[w].get('positive_missed',{}),models[w],cfg['minimum_detection_effect_pp'],len(frames))
    outputs = {'TARGET_PROTECTION_AUDIT.json': protection, 'INTERVENTION_COVERAGE_REPORT.json': {w:v['arms'] for w,v in protection.items()},
               'D1_OBSERVABILITY_REPORT.json': dict(metrics=metrics, targets=[dict(frame=r['frame'], **{w:r['weather'][w]['observations'] for w in WEATHERS}) for r in frames]),
               'D1_FULL_RESTORATION_PARITY.json': parity, 'PILLAR_DEGRADATION_REPORT.json': degradation,
               'CROSS_VEHICLE_COMPLEMENTARITY.json': complement, 'MATCHED_GEOMETRY_COVERAGE_REPORT.json': models,
               'RESEARCH_DECISION.json': decisions}
    for name, data in outputs.items():
        write(folder/name,data)
    tables = {'D1_RESTRICTED_RESTORATION.csv':restrictions,'SPATIAL_RESTORATION_COMPARISON.csv':spaces,'SCENE_COMPARISON.csv':scene_table}
    for name, rows in tables.items():
        tabulate(folder/name,rows)
    render(folder,frames,legacy,protection,metrics,decisions,complement,models)
    return ('TARGET_IDENTITY_MATCHING.json','FINAL_REPORT.md',*outputs,*tables)


def decision(pairs, coverage, complement, geometry, threshold, frames):
    def stable(name):
        effect = pairs[name]
        return coverage[name]['status'] == 'measured' and effect.get('stable_positive') and effect.get('pooled_pp',0) >= threshold
    difference = pairs['S1_minus_S2'].get('scene_paired_interval95_pp')
    priority = 'inconclusive'
    if frames != 180 or not all(coverage[n]['status']=='measured' for n in ('S1','S2','Rpositive')):
        priority = 'insufficient_coverage'
    elif stable('S1') and difference and difference[0] > 0:
        priority = 'PillarVFE'
    elif stable('S2') and difference and difference[1] < 0:
        priority = 'Scatter_or_Backbone_0'
    elif coverage['S3']['status']=='measured' and all(pairs[n]['pooled_pp'] is not None and abs(pairs[n]['pooled_pp']) < threshold for n in ('Rpositive','S1','S2','S3')):
        priority = 'lower_priority_for_this_oracle'
    return dict(priority=priority, paired_difference95_pp=difference,
                cross_vehicle_priority=bool(priority=='Scatter_or_Backbone_0' and complement.get('supported_fraction') is not None and complement['supported_fraction'] > .5),
                matching_evidence=geometry['model']['status'], thresholds=dict(pp=threshold, peer_supported_majority=.5), oracle_only=True)


def render(folder, frames, legacy, protection, metrics, decisions, complement, models):
    lines = ['# V2X-R D1 修复与空间退化诊断','',f'冻结 S1，本报告含 {len(frames)} 个配对帧。', '',
             '历史四项受限恢复均未执行推理，旧零差值来自直接复用基线。' if legacy['no_inference_confirmed'] else
             '历史回执中存在实际推理帧，旧零差值的成因需结合覆盖和预测记录检查。']
    def change(comp, counts, name):
        value = comp[name]['pooled_pp']
        return f'{value:+.3f} 个百分点' if counts[name]['status']=='measured' and value is not None else '未形成有效输入对照'
    for w, label in [('fog','雾天'),('snow','雪天')]:
        comp, cover = metrics[w]['comparisons'], protection[w]['arms']
        n = complement[w].get('positive_missed',{})
        frac = n.get('supported_fraction')
        fit = models[w]['model']
        lines += ['',f'## {label}','',
                  f'- 历史非零点恢复的保护筛选在 {cover["Rpositive"]["legacy_replay_matches_history"]}/{len(frames)} 帧重现。候选中有 {cover["Rpositive"]["eligible_legacy_self_overlap"]} 个会和自己的另一份框重叠。修复后有 {cover["Rpositive"]["accepted"]} 个目标通过筛选并有晴天参考，{cover["Rpositive"]["effective_content_changed_frames"]} 帧实际改变了有效点柱。',
                  f'- 非零点目标恢复 {change(comp,cover,"Rpositive")}，1–20 点目标 {change(comp,cover,"Rsparse")}，21 点以上目标 {change(comp,cover,"Rdense")}。',
                  f'- 柱内稀疏恢复 {change(comp,cover,"S1")}，整柱缺失恢复 {change(comp,cover,"S2")}，联合恢复 {change(comp,cover,"S3")}。',
                  f'- 非零点漏检目标共有 {n.get("sensor_columns",0)} 个按车计的缺失柱，其中 {n.get("peer_supported",0)} 个在邻车上有保留回波。比例 {frac:.2%}。' if frac is not None else '- 未观测到可计算跨车补偿比例的缺失柱。',
                  f'- 同点数空间覆盖诊断的按场景留一 AUC 变化为 {fit["auc_change"]:+.4f}，对数损失减少 {fit["log_loss_reduction"]:+.4f}。' if fit['status']=='leave_one_scene_out' else '- 同点数空间覆盖诊断只报告分层对照，统计模型证据不足。',
                  f'- 后续接入判定为 `{decisions[w]["priority"]}`。实际恢复范围与逐场景结果见配套报告。']
    lines += ['', '组内晴天回放会共同改变几何、密度和强度。R 系列按历史柱区域替换，会报告柱内框外点的变化。S 系列保留框外天气点和已占用的有效槽。',
              '来源标签表示模拟器保留回波。跨车可补偿比例只表明邻车留有观测，检测收益与实际系统部署效果仍需独立验证。']
    text(folder/'FINAL_REPORT.md','\n'.join(lines)+'\n')
