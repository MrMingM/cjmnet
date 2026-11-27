"""Join the independent hypotheses with conservative, recorded decision criteria."""
import argparse
import numpy as np
from v2xr_radar_gspr_complement_audit.common import OUT,WEATHERS,bind,read,root,sha


def contrast(st,key,group='all'):
    return st.get(key,{}).get(group,{})


def significant(a,positive=True):
    b=a.get('block95')
    return bool(b and (b[0]>0 if positive else b[1]<0))


def report(out,smoke):
    a=read(out/'SPATIAL_EVIDENCE.json')['region_results']
    d=read(out/'TARGET_LEVEL_RESULTS.json')
    s=read(out/'NETWORK_STAGES.json')
    warn=read(out/'DATA_AUDIT.json')
    t=a['target']['observed_only']['increment'].get('observed_gspr',{})
    g=a['grid']['observed_only']['increment'].get('observed_gspr',{})
    r=a['d1']['contrasts']
    radar=contrast(r,'D_minus_B')
    damaged=contrast(r,'D_minus_B','degraded')
    shuffle=contrast(r,'E_minus_D')
    radar_degraded=significant(damaged) and significant(shuffle,False)
    h1=significant(t) and significant(g)
    h2=significant(radar) and radar_degraded
    weather={}
    for w,v in d['weather'].items():
        m=v['modalities']
        delta=100*(m['R0']['F']['0.7']['ap']-m['R1']['F']['0.7']['ap'])
        changed=v['comparisons'].get('R1/0.7/degraded/radar_on',{})
        missed=changed.get('control_only',0)+changed.get('neither',0)
        truth=m['R0']['F']['0.7']['gt']
        weather[w]=dict(ap70_pp=delta,net_targets=changed.get('R0_only',0)-changed.get('control_only',0),
                        still_missed=missed,comparison=changed,gt=truth,
                        delta_interval=m['R1'].get('paired_R0_minus_control',{}).get('interval_pp',[None,None,None])[2])
    # A measurable prevalence of missed boxes alone cannot prove a recoverable fusion gain.
    gap=s['contrasts'].get('S3_0_minus_S2_joint',{}).get('degraded_radar_observed',{})
    readable=s['contrasts'].get('S2_joint_minus_S0_LiDAR',{}).get('degraded_radar_observed',{})
    gap_hint=h2 and significant(readable) and significant(gap,False) and any(
        weather[w]['still_missed']>0 for w in ('fog','snow'))
    # A stage probe by itself does not establish a usable causal fusion opportunity.
    h3=False
    decision='E'
    if not smoke:
        if significant(radar) and significant(shuffle,False) and not h1 and t.get('block95') and g.get('block95'):
            decision='C'
        elif radar.get('block95') and radar['block95'][1]<=0 and damaged.get('block95') and damaged['block95'][1]<=0:
            decision='D'
    reasons={
       'C':'雷达提供独立增量。当前逐点可靠性在控制点数、距离后的稳定退化识别证据不足，尚不能据此采用可靠性引导。',
       'D':'本轮探针在整体和受损子组均未测得正向独立增量。',
       'E':'现有区间、阶段探针或受控开关尚不足以把观测信息转化为可恢复的融合收益，也无法证实 F0 已充分利用。'
    }
    lines=['# Radar 与 GSPR 互补性研究判断','',f'**判定 {decision}**。{reasons[decision]}','',
           f'- GSPR 控制点数和距离且当前有观测时，目标 ΔAUC 为 {t.get("auc")}，区间 {t.get("block95")}。网格为 {g.get("auc")}，区间 {g.get("block95")}。',
           f'- 雷达条件增量与空间对应。整体 D−B {radar}，实际退化区域 D−B {damaged}。打乱 E−D {shuffle}。',
           '- 冻结模型的真实检测。']
    for w,x in weather.items():
        lines.append(f'  - {w} 的完整模型减去关雷达 F AP70 为 {x["ap70_pp"]:+.3f} 个百分点。受损且有雷达目标的净匹配变化为 {x["net_targets"]:+d}，完整模型仍漏检 {x["still_missed"]} 个。')
    lines += [f'- 阶段定位。S2 拼接相对 LiDAR 点柱图在受损有雷达样本的变化为 {readable}。第一层混合主干相对拼接为 {gap}。读出衰减与漏检并存的迹象为 {gap_hint}。',
              '- 融合缺口。以上是阶段可读性和冻结模型依赖的联合迹象。开关干预存在分布偏移。',
              '',f'配对检查发现 {warn["projected_differences"]} 帧天气对的投影雷达内容不同，{warn["voxel_content_differences"]} 对的有效体素点不同。'
              '跨天气推断使用匹配条件或同时报告受影响子组。区间只描述本次场景内帧块波动。']
    (out/'FINAL_RESEARCH_DECISION.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    table=['# 冻结 F0 四项诊断','',
           '| 天气 | R0 F AP30/50/70 | R0−R1 F AP30/50/70（百分点） | R0−R2 F AP30/50/70（百分点） |',
           '|---|---|---|---|']
    for w in WEATHERS:
        m=d['weather'][w]['modalities']
        def ap(key):
            return np.asarray([100*m[key]['F'][k]['ap'] for k in ('0.3','0.5','0.7')])
        fmt=lambda x:' / '.join(f'{z:.3f}' for z in x)
        table.append(f'| {w} | {fmt(ap("R0"))} | {fmt(ap("R0")-ap("R1"))} | {fmt(ap("R0")-ap("R2"))} |')
    table+=['','D0/D1 观察质量及独立信息见 SPATIAL_EVIDENCE.json。D2 全三协议和逐目标结果见 '
            'TARGET_LEVEL_RESULTS.json，D3 阶段探针与原始形状见 NETWORK_STAGES.json。']
    (out/'FINAL_COMPARISON.md').write_text('\n'.join(table)+'\n',encoding='utf8')
    names=['DATA_AUDIT.json','BASELINE_REPLAY.json','D0_GSPR_VALIDITY.md','D1_RADAR_INFORMATION.md',
           'D2_RADAR_USAGE.md','D3_FUSION_STAGES.md','TARGET_LEVEL_RESULTS.json','SPATIAL_EVIDENCE.json',
           'FINAL_COMPARISON.md','FINAL_RESEARCH_DECISION.md','NETWORK_STAGES.json','RADAR_PAIRS.json',
           'GSPR_THRESHOLD.json','STAGE_PLAN.json','TARGET_ROWS.jsonl.gz']
    bind(out/'COMPLETE.json',dict(status='smoke' if smoke else 'complete',decision=decision,contract=sha(OUT/'CONTRACT.json'),
         hypotheses={'H1':h1,'H2':h2,'H3':h3},artifacts={p:sha(out/p) for p in names}))
    print('COMPLETE COMPLEMENT AUDIT',decision,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    q=p.parse_args()
    report(root(q.smoke),q.smoke)
