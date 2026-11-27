"""Summarize common-budget and equal-FP envelope comparisons."""
import argparse

from v2xr_griq_candidate_protection.data import MODES, WEATHERS, bind, read, save, sha, work_root
from v2xr_griq_v2.evaluate import IOU, aps


def comparison(smoke):
    root=work_root(smoke)
    sig=sha(root/'SHARED.json')
    k=read(root/'BUDGET.json')['selected']
    data={}
    for n in ('P3','P4','P5'):
        path=root/n
        m=read(path/'COMPLETE.json')
        if m['shared']!=sig or any(sha(path/p)!=h for p,h in m['files'].items()):
            raise ValueError(f'Completed result changed: {n}')
        data[n]=read(path/'metrics.json')
    lines=['# 候选保护与恢复实验','',
           f'共同主预算为每帧最多 {k} 个新候选，使用训练校准场景锁定。三天气各 {len(read(root/"SHARED.json")["frames"]["clean"])} 帧。','',
           '| 天气 | 方案 | F AP30 / AP50 / AP70 | 低分恢复 TP30/50/70 | 低分 FP30/50/70 |',
           '|---|---|---|---|---|']
    matched={}
    curves={}
    for w in WEATHERS:
        records={}
        for n,g in data.items():
            rows=g['weather'][w]
            if records and records['P0']!=rows['P0']:
                raise ValueError('Baseline differs across recovery workers')
            records |= rows
        curves[w]={n:{str(t):dict(**a['F'][str(t)],
                             low_fp=a['counts'][str(t)]['all']['low_fp'],
                             recovered=a['counts'][str(t)]['all']['recovered_by_low'])
                      for t in IOU} for n,a in records.items()}
        for n in ['P0','P1','P2',*(f'{a}_{mode}_k{k}' for a in data for mode in MODES)]:
            r=records[n]
            acc=' / '.join(f'{x*100:.3f}' for x in aps(r['F']))
            rec=' / '.join(str(r['counts'][str(t)]['all']['recovered_by_low']) for t in IOU)
            fp=' / '.join(str(r['counts'][str(t)]['all']['low_fp']) for t in IOU)
            lines.append(f'| {w} | {n} | {acc} | {rec} | {fp} |')
        matched[w]={}
        for mode in MODES:
            for tier in IOU:
                t=str(tier)
                key=f'P4_{mode}_k{k}'
                fp=records[key]['counts'][t]['all']['low_fp']
                row={}
                overall_fp=records[key]['F'][t]['fp']
                overall={}
                for family in ('P3_','P5_','P4_matched_raw_','F0_threshold_'):
                    options=[(n,p['counts'][t]['all'] | dict(total_fp=p['F'][t]['fp'])) for n,p in records.items() if n.startswith(family)
                             and ('threshold' in n or f'_{mode}_k' in n) and 'matched_raw' not in n.removeprefix(family)]
                    def frontier(field,budget):
                        allowed=[(n,p) for n,p in options if p[field]<=budget]
                        return max(allowed,key=lambda a:(a[1]['recovered_by_low'],-a[1]['lost'],-a[1][field]),default=None)
                    row[family]=frontier('low_fp',fp)
                    overall[family]=frontier('total_fp',overall_fp)
                matched[w][f'{mode}/{t}']=dict(P4=records[key]['counts'][t]['all'] | dict(total_fp=overall_fp),
                                              low_fp_frontier=row,total_fp_frontier=overall,
                                              interpretation='offline attainable points; operating budget is selected on train calibration scenes')
    lines+=['','各冻结预算点的三协议结果见各组 metrics.json。独立误检预算对照见 FINAL_RESULTS.json。'
              '离线误检对齐只用于诊断。最终方案采用训练场景锁定的共同预算。','',
            '新增低分误检按最终低分锚框中未获官方真值匹配的数量计。'
            '已保护原框的版本在追加前检查与原框的重叠，并保留原框原分及匹配优先级。']
    save(root/'FINAL_RESULTS.json',dict(shared=sig,selected_k=k,groups=data,curves=curves,matched_fp=matched))
    (root/'FINAL_COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    bind(root/'COMPLETE.json',dict(shared=sig,files={name:sha(root/name) for name in
         ('FINAL_RESULTS.json','FINAL_COMPARISON.md')}))
    print('COMPLETE CANDIDATE PROTECTION',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    comparison(p.parse_args().smoke)
