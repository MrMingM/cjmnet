"""Verify paired outputs, then compute scene intervals and offline target subsets."""
from collections import defaultdict
from contextlib import ExitStack
import sys

import numpy as np
import shapely

from extract import ROOT, atomic_json, identity, lr, read_json, sha256
from fit import measure
from protocol import SEED, WEATHERS, stable

GROUPS=('T0','T1','T2')
METHODS=(*GROUPS,'T2_no_B_LiDAR','T2_shuffled_label')


def target_region(xy,index,frame,digests):
    path=lr.LR0/'final_evaluation/predictions/clean'/f'{index:06d}.json'
    if sha256(path)!=digests[index]:
        raise ValueError('Archived target-region source changed')
    item=read_json(path)
    if item['frame_key']!=frame:
        raise ValueError('Offline target region has wrong scene/timestamp')
    if not item['official_gt']:
        return np.zeros(len(xy),dtype=bool)
    corners=np.asarray([t['corners'] for t in item['official_gt']])
    regions=shapely.polygons(corners[:,:4,:2])
    return shapely.intersects(shapely.points(xy)[:,None],regions).any(1)


def grouped_scores(traces):
    label,pred,shuffled=(np.concatenate(x) for x in zip(*traces))
    return {name:measure(shuffled if name=='T2_shuffled_label' else label,pred[:,i])
            for i,name in enumerate(METHODS)}


def paired(scenes, a,b,metric='pr_auc'):
    deltas=[m[b][metric]-m[a][metric] for m in scenes if m[b][metric] is not None and m[a][metric] is not None]
    if not deltas:
        return dict(scenes=0,mean=None,ci95=None)
    d=np.asarray(deltas)
    draws=np.random.default_rng(SEED).integers(len(d),size=(2000,len(d)))
    return dict(scenes=len(d),mean=float(d.mean()),
                ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist() if len(d)>1 else None)


def summarize(mode):
    root=ROOT/mode
    manifest=read_json(root/'CACHE_MANIFEST.json')
    source=lr.LR0/'final_evaluation/prediction_manifest.json'
    if sha256(source)!=read_json(ROOT/'CONTRACT.json')['sources'][str(source)]:
        raise ValueError('Archived prediction manifest changed')
    digests={r['index']:r['sha256'] for r in read_json(source)['files'] if r['condition']=='clean'}
    data=defaultdict(list)
    configs={}
    with ExitStack() as stack:
        predictions=[]
        for g in GROUPS:
            dest=root/g
            receipt=read_json(dest/'COMPLETE.json')
            if receipt['identity']!=identity([manifest['contract'],manifest['rows'],g]):
                raise ValueError(f'{g} did not use the shared cache')
            for file,checksum in receipt['sha256'].items():
                if sha256(dest/file)!=checksum:
                    raise ValueError(f'{g} evidence changed: {file}')
            predictions.append(stack.enter_context(np.load(dest/'PREDICTIONS.npz',allow_pickle=False)))
            configs[g]=read_json(dest/'CONFIG.json')
        for k in ('seed','epochs','batch_size','optimizer','lr','steps','parameters','fit_cells','selection_cells'):
            if configs['T1'][k]!=configs['T2'][k]:
                raise ValueError(f'T1/T2 training condition differs: {k}')
        for row in manifest['rows']:
            if row['split']!='test' or 'excluded' in row:
                continue
            file=root/'cache'/row['file']
            if sha256(file)!=row['sha256']:
                raise ValueError('Analysis cache changed')
            name=file.stem
            with np.load(file,allow_pickle=False) as cache:
                y,xy,lidar=(cache[k] for k in ('label','xy','lidar'))
            p=np.column_stack([a[name+'_p'] for a in predictions]+[
                predictions[2][name+'_c'],predictions[2][name+'_p']])
            if len(p)!=len(y) or not np.isfinite(p).all():
                raise ValueError('Predictions and common labels do not align')
            shuffled=np.random.default_rng(stable((SEED,*row['frame'],row['b']))).permutation(y)
            w,scene=row['weather'],row['frame'][0]
            near=target_region(xy,row['index'],row['frame'],digests)
            d=np.linalg.norm(xy,axis=1)
            masks={'all':np.ones(len(y),dtype=bool),'target':near,'background':~near,
                   'lidar0':lidar==0,'lidar1_5':(lidar>=1)&(lidar<=5),'lidar6+':lidar>=6,
                   '0_30m':d<30,'30_60m':d>=30,f"vehicles_{row['vehicles']}":np.ones(len(y),dtype=bool)}
            for label,m in masks.items():
                if m.any():
                    data[w,label,scene].append((y[m],p[m],shuffled[m]))

    result={}
    contrasts=(('T0','T1'),('T0','T2'),('T1','T2'),('T1','T2_no_B_LiDAR'),
               ('T2_no_B_LiDAR','T2'),('T2_shuffled_label','T2'))
    for w in WEATHERS:
        result[w]={}
        for group in sorted({k for a,k,_ in data if a==w}):
            keys=[k for k in data if k[:2]==(w,group)]
            all_rows=[row for k in keys for row in data[k]]
            by_scene={k[2]:grouped_scores(data[k]) for k in keys}
            pooled=grouped_scores(all_rows)
            delta={f'{b}-{a}':paired(by_scene.values(),a,b) for a,b in contrasts}
            result[w][group]=dict(pooled=pooled,scenes=by_scene,delta=delta)

    invariants=[r for r in manifest['rows'] if r.get('perturbation_invariant')]
    shifts=[r['hide_radar_relative_feature_l2'] for r in manifest['rows'] if 'hide_radar_relative_feature_l2' in r]
    audit=dict(perturbation_invariant_samples=len(invariants),
               feature_shift_observations=len(shifts),median_relative_l2=float(np.median(shifts)),
               feature_shift_90_percentile=float(np.quantile(shifts,.9)),
               shuffled_summary={w:result[w]['all']['delta']['T2-T2_shuffled_label'] for w in result},
               permutation_note='Label permutation within frame preserves prevalence and is paired across weather')
    atomic_json(root/'CACHE_AUDIT.json',dict(sampling=manifest['sampling'],source_frames=manifest['source_frames'],
                frozen=manifest['frozen'],contract=manifest['contract']))
    atomic_json(root/'LEAKAGE_AND_ABLATION.json',audit)
    atomic_json(root/'METRICS.json',result)
    for g in GROUPS:
        atomic_json(root/g/'TEST_METRICS.json',{w:{label:dict(pooled=i['pooled'][g],
            scenes={s:r[g] for s,r in i['scenes'].items()}) for label,i in rows.items()}
            for w,rows in result.items()})
    report(root,mode,result,audit)
    files=('FINAL_REPORT.md','METRICS.json','CACHE_AUDIT.json','LEAKAGE_AND_ABLATION.json')
    atomic_json(root/'COMPLETE.json',dict(status='complete',mode=mode,
                sha256={f:sha256(root/f) for f in files}))


def fmt(v):
    return '—' if v is None else f'{v:.5f}'


def report(root,mode,data,audit):
    lines=['# 跨车 Radar 回波预测第一阶段','',
           '只训练轻量回波预测头。F0 参数和批归一化统计冻结。回波预测结果仅评价本实验的共享网格。','',
           '| 天气 | 分层 | 方法 | 正样本 | 负样本 | 正类比例 | PR-AUC | ROC-AUC | Brier | 召回 | 误报率 |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for w,grouped in data.items():
        for label,row in grouped.items():
            for g,m in row['pooled'].items():
                vals=[str(m[k]) for k in ('positives','negatives')]+[fmt(m[k]) for k in (
                    'prevalence','pr_auc','roc_auc','brier','recall','fpr')]
                lines.append(f'| {w} | {label} | {g} | '+' | '.join(vals)+' |')
    lines+=['','分场景结果保存在 METRICS.json。召回与误报率使用固定概率阈值 0.5。','',
            '| 天气 | 分层 | 对照 | 有效场景 | 平均 PR-AUC 差 | 95% 场景区间 |',
            '|---|---|---|---:|---:|---|']
    for w,grouped in data.items():
        for label,row in grouped.items():
            for name,d in row['delta'].items():
                lines.append(f"| {w} | {label} | {name} | {d['scenes']} | {fmt(d['mean'])} | {d['ci95']} |")
    stable_gain=lambda x:x['scenes']>=4 and x['ci95'] is not None and x['ci95'][0]>0
    contrasts=[data[w]['all']['delta']['T2-T1'] for w in ('fog','snow')]
    targets=[data[w].get('target',{}).get('delta',{}).get('T2-T1',
               dict(scenes=0,mean=None,ci95=None)) for w in ('fog','snow')]
    passed=all(stable_gain(audit['shuffled_summary'][w]) for w in ('fog','snow'))
    base_gain=[data[w]['all']['delta']['T2-T0'] for w in ('fog','snow')]
    meaningful=any(stable_gain(d) for d in contrasts)
    limited=any(d['scenes']<4 for d in contrasts+targets)
    verdict=('继续' if all(map(stable_gain,contrasts+targets+base_gain)) and passed else
             '暂缓' if meaningful or limited or not passed else '终止')
    if mode=='smoke':
        verdict='冒烟结果，仅检验链路'
    lines+=['','## 主要比较','',
            '| 天气 | 单车 − 基础统计 | 协同 − 单车 | 移除 B 激光雷达后的协同 − 单车 | 保留 − 移除 B 激光雷达 | 目标区域协同 − 单车 | 背景区域协同 − 单车 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for w in WEATHERS:
        d=data[w]['all']['delta']
        keys=('T1-T0','T2-T1','T2_no_B_LiDAR-T1','T2-T2_no_B_LiDAR')
        values=[d[k]['mean'] for k in keys]+[data[w].get(g,{}).get('delta',{}).get('T2-T1',{}).get('mean')
                                             for g in ('target','background')]
        lines.append(f'| {w} | '+' | '.join(fmt(v) for v in values)+' |')
    lines+=['','## 判断',f'**{verdict}**。正式判据使用 Fog 和 Snow 的配对场景区间、目标区域和标签置换对照。',
            f"真实 B 雷达输入扰动后隐藏特征不变的样本数 {audit['perturbation_invariant_samples']}。"
            f"隐藏前后融合特征相对变化的中位数 {audit['median_relative_l2']:.4f}。",
            '移除 B 车 LiDAR 的分数来自同一 T2 预测头。差值包含输入移除导致的分布变化。'
            '共同网格由距离和相机裁剪的几何代理定义，未量测真实雷达视场或遮挡。'
            '验证天气共享雷达测量与标签。六个场景的区间不宜作独立大样本结论。',
            '训练场景内的选模留出适用于本轮预测头，冻结 F0 原始训练已使用正式训练集。'
            '检测验证集的结果属于回波预测，尚未检验重建监督对检测的影响。']
    (root/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    summarize(sys.argv[1])
