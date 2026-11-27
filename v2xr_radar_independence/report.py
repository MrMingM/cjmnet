"""Paired official detection metrics, target support and scene-held-out probes."""
from collections import Counter, defaultdict
import gzip
import json

import numpy as np

from v2xr_radar_source_audit.interventions import require
from v2xr_radar_source_audit.report import new_fps, rate_table
from v2xr_radar_source_audit.run import read, sha, write

WEATHERS=("clean","fog","snow")
PRIMARY=("R4-R2","R0-R2","R0-R1","R3-R1","double-single")
ENDS=("AP30","AP50","AP70","TP","FP")


def frames(out,stage,w,binding):
    p=out/stage/w
    m=read(p/"COMPLETE.json")
    expected={"smoke":12,"screen":120,"full":829}[stage]
    require(m["binding"]==binding and len(m["files"])==expected,"Wrong stage frame manifest")
    for name,h in sorted(m["files"].items()):
        f=p/name
        require(sha(f)==h,f"Cached frame hash differs {f}")
        x=read(f)
        require(x["weather"]==w and name==f"{x['index']:04d}.json","Wrong cached frame")
        yield x


def entry(row,mode):
    return row["outputs"][row["aliases"][mode]]


def diff(high,low):
    a,b=high["metrics"]["hits"],low["metrics"]["hits"]
    return sorted(a.keys()-b.keys()),sorted(b.keys()-a.keys())


def rates(values):
    st=rate_table(values)
    q=st["0.7"]
    return np.array([st[t]["ap"] if st[t]["ap"] is not None else np.nan for t in ("0.3","0.5","0.7")]
                    +[q["tp"],q["fp"]])


def finite(x):
    return [float(a) if np.isfinite(a) else None for a in x]


def paired(items,draws=500):
    if not items:
        return dict(n=0)
    scene=defaultdict(list)
    for i,(s,_,_) in enumerate(items):
        scene[s].append(i)
    def effect(ids):
        return rates([items[i][1] for i in ids])-rates([items[i][2] for i in ids])
    raw=effect(range(len(items)))
    per_scene={s:dict(n=len(ids),delta=dict(zip(ENDS,finite(effect(ids)),strict=True)))
               for s,ids in scene.items()}
    cuts=[[v[i:i+16] for i in range(0,len(v),16)] for v in scene.values()]
    rng=np.random.default_rng(20261116)
    values=np.asarray([effect([i for b in cuts for ix in rng.integers(len(b),size=len(b)) for i in b[ix]])
                       for _ in range(draws)])
    ci={}
    for k,x in zip(ENDS,values.T,strict=True):
        good=x[np.isfinite(x)]
        ci[k]=np.quantile(good,[.025,.975]).tolist() if len(good) else None
    return dict(n=len(items),delta=dict(zip(ENDS,finite(raw),strict=True)),ci95=ci,scenes=per_scene,
                positive_scenes=sum(r["delta"]["TP"]>0 for r in per_scene.values()),draws=draws,block=16)


def target_bucket(row,target):
    points=target["points"]
    return ("all", "lidar_no_points" if not sum(target["lidar"]) else "lidar_present",
            "radar_sources_"+str(min(2,sum(v>0 for v in points))))


def transitions(summary,row,name,high,low):
    a,b=entry(row,high),entry(row,low)
    helped,harmed=map(set,diff(a,b))
    f0,f1=new_fps(a,b)
    results=summary.setdefault(name,defaultdict(Counter))
    results["all"].update(fp_new=len(f0),fp_gone=len(f1),frames=1)
    for t in row["truth"]:
        label=t["id"]
        for g in target_bucket(row,t):
            results[g].update(n=1,restored=int(label in helped),lost=int(label in harmed),
                              both=int(label in a["metrics"]["hits"] and label in b["metrics"]["hits"]),
                              neither=int(label not in a["metrics"]["hits"] and label not in b["metrics"]["hits"]))
    return dict(restored=sorted(helped),lost=sorted(harmed),fp_new=f0,fp_gone=f1)


def strata(v,edges):
    return int(np.searchsorted(edges,v,side="right"))


def equal_target(t,z,pair):
    a,b=pair
    one,two=z["single"],z["double"]
    if one["points"][a]==0 or min(two["points"][a],two["points"][b])==0 or t["angle"] is None:
        return None
    n1,n2=one["points"][a],two["points"][a]+two["points"][b]
    c1,c2=one["coverage"][a],two["union"]
    d1,d2=t["distance"][a],min(t["distance"][a],t["distance"][b])
    matched=(strata(n1,(2,6,21))==strata(n2,(2,6,21)) and
             strata(c1,(2,4,8))==strata(c2,(2,4,8)) and
             strata(d1,(30,60))==strata(d2,(30,60)))
    return dict(matched=matched,
        A=[n1,n2,two["points"][b],d1,d2,t["distance"][b],sum(t["lidar"]),len(t["points"])],
        B=[c1,c2,two["new"]], C=[t["angle"]])


def weather_result(out,stage,w,binding,detail):
    totals=defaultdict(list)
    per_scene=defaultdict(lambda:defaultdict(list))
    comparisons=defaultdict(list)
    target_stats={}
    ctrl=Counter()
    sample=[]
    max_error=[0.,0.]
    for row in frames(out,stage,w,binding):
        s=row["key"][0]
        for k in ("R0","R1","R2","R3","R4"):
            r=entry(row,k)
            totals[k].append(r)
            per_scene[s][k].append(r)
        for i,v in enumerate(row["checks"]["R0"]):
            max_error[i]=max(max_error[i],v)
        pairs={name:tuple(name.split("-")) for name in PRIMARY}
        for name in row["aliases"]:
            if name.startswith(("R4/","R5/","R6/")) and name!="R6/anchor":
                pairs[name]=("R0",name) if name.startswith("R5/") else (
                    name,"R6/anchor" if name.startswith("R6/") else "R2")
        if row["control"]:
            ctrl[row["control"]["status"]]+=1
            if row["control"]["status"]=="matched":
                pairs["eq2-eq1"]=("eq2","eq1")
        detail_row={}
        for name,(a,b) in pairs.items():
            if a not in row["aliases"] or b not in row["aliases"]:
                continue
            if name in PRIMARY or name=="eq2-eq1":
                comparisons[name].append((s,entry(row,a),entry(row,b)))
            else:
                # Unique rank/source ID contributions retain matching and FP statistics in details.
                totals[name].append(entry(row,a))
                totals[name+"/paired_reference"].append(entry(row,b))
                per_scene[s][name].append(entry(row,a))
                per_scene[s][name+"/paired_reference"].append(entry(row,b))
            detail_row[name]=transitions(target_stats,row,name,a,b)
        if "eq2-eq1" in detail_row:
            restored,lost=(set(detail_row["eq2-eq1"][x]) for x in ("restored","lost"))
            for t,z in zip(row["truth"],row["control"]["target"],strict=True):
                v=equal_target(t,z,row["pair"])
                if v is not None:
                    hit2=t["id"] in entry(row,"eq2")["metrics"]["hits"]
                    hit1=t["id"] in entry(row,"eq1")["metrics"]["hits"]
                    outcome=("help" if t["id"] in restored else "harm" if t["id"] in lost
                             else "both_success" if hit1 and hit2 else "both_fail")
                    sample.append(dict(**v,scene=s,weather=w,outcome=outcome,id=t["id"],index=row["index"]))
        if detail is not None:
            detail.write(json.dumps(dict(weather=w,index=row["index"],key=row["key"],ids=row["ids"],
                        flags=row["flags"],pair=row["pair"],slots=row["slot_assignment"],truth=row["truth"],
                        control=row["control"],contrasts=detail_row),allow_nan=False)+"\n")
        if stage=="smoke":
            require(row["checks"]["restored_bitwise"] and all(k+"_C1" in row["checks"] for k in ("R0","R1","R2","R3")),
                    "Incomplete C1 controls or exact restore")
    effects={name:paired(v,500 if stage=="full" else 1) for name,v in comparisons.items()}
    if stage!="full":
        for v in effects.values():
            v.pop("ci95",None)
    if stage=="full":
        from v2xr_radar_source_audit.run import F0
        formal=read(F0/"final_evaluation"/"summary.json")["results"][w]
        test=rate_table(totals["R0"])
        for t in ("0.3","0.5","0.7"):
            old=formal["matches"]["F"][t]
            require(all(test[t][k]==old[k] for k in ("tp","fp","fn","gt")) and
                    abs(test[t]["ap"]-formal["AP"]["F"]["ap"+str(int(float(t)*100))])<=.0002,
                    f"R0 formal aggregate differs {w}/{t}")
    return dict(n=len(totals["R0"]),max_r0_archive_error=max_error,
                totals={m:dict(n=len(v),F=rate_table(v)) for m,v in totals.items()},
                scenes={s:{m:dict(n=len(v),F=rate_table(v)) for m,v in a.items()} for s,a in per_scene.items()},
                paired=effects,targets=target_stats,point_control=ctrl),sample


def passes(d):
    x=d["paired"].get("double-single",{})
    return x.get("n",0)>=40 and x["delta"]["TP"]>=5 and x["positive_scenes"]>=3


def report(out,stage,binding):
    weather=WEATHERS[1:] if stage=="screen" else WEATHERS
    results,rows={},[]
    path=out/f"{stage}_TRANSITIONS.jsonl.gz"
    temp=path.with_suffix(".tmp.gz")
    with gzip.open(temp,"wt",encoding="utf8") as f:
        for w in weather:
            print("D4_REPORT",stage,w,flush=True)
            data,sample=weather_result(out,stage,w,binding,f)
            results[w]=data
            rows.extend(sample)
    temp.replace(path)
    identity=read(out/"IDENTITY.json")
    frozen=read(out/"frozen"/"INPUT_IDENTITY.json")
    manifests={w:sha(out/stage/w/"COMPLETE.json") for w in weather}
    base=dict(binding=binding,input_identity=identity,stage=stage,weather=results,
              lane_manifests=manifests,details_sha256=sha(path))
    if stage=="smoke":
        require(sum(d["point_control"]["matched"] for d in results.values())>0,"Equal-point path did not run")
        write(out/"PREFLIGHT.json",dict(**base,status="passed",weight=frozen["weight"],protocol=frozen["protocol"],
              environment=dict(torch=__import__("torch").__version__,hip=__import__("torch").version.hip),
              unit_test_log_sha256=sha(out/"logs"/"unit_tests.log")))
        print("D4_PREFLIGHT_PASS",flush=True)
        return
    if stage=="screen":
        passed=all(passes(results[w]) for w in weather)
        write(out/"SCREEN.json",dict(**base,advance=passed))
        print("D4_SCREEN_PASS" if passed else "D4_SCREEN_STOP",flush=True)
        if not passed:
            (out/"FINAL_REPORT.md").write_text(render(results,"小规模筛选未达到事前门槛，研究方向暂止。正式三天气、等点数和跨天气检验未执行。"),
                                               encoding="utf8")
        return
    write(out/"D4_1_RESULTS.json",base)
    from .probes import control, cross_weather
    evidence=control(rows,results)
    fit=cross_weather(rows)
    write(out/"D4_2_RESULTS.json",evidence)
    write(out/"D4_3_RESULTS.json",fit)
    stable=all(passes(results[w]) and results[w]["paired"]["double-single"]["ci95"]["TP"][0]>0
               for w in ("fog","snow"))
    sufficient=all(evidence["weather"].get(w,{}).get("sufficient",False) for w in ("fog","snow"))
    angle=sufficient and fit["angle_pass"]
    status=("实际第二来源的收益未跨天气通过正式门槛，终止方向四。" if not stable else
            "第二来源在冻结 F0 有收益。当前证据不足以支持独立观测建模，终止该方向。"
            if not angle else "第二来源收益和角度代理均通过预设门槛，可继续验证该机制。")
    final=render(results,status,evidence,fit,stable,angle)
    (out/"FINAL_REPORT.md").write_text(final,encoding="utf8")
    (out/"AI_CONTEXT_APPEND.md").write_text(
        "## D4 冻结 F0 的第二来源 Radar 诊断\n\n"
        +status+"\n\n"+final.split("## 三天气")[1].split("## 条件控制")[0].strip()+"\n"
        +"完整证据见 D4 服务器目录的 FINAL_REPORT.md。\n",encoding="utf8")
    names=("D4_1_RESULTS.json","D4_2_RESULTS.json","D4_3_RESULTS.json","FINAL_REPORT.md","AI_CONTEXT_APPEND.md")
    write(out/"COMPLETE.json",dict(binding=binding,files={n:sha(out/n) for n in names}))
    print("COMPLETE_D4",flush=True)


def render(results,status,evidence=None,fit=None,stable=None,angle=None):
    lines=["# D4 冻结 F0 的多车 Radar 诊断","",status,"","## 三天气检测证据","",
           "| 天气 | 对照 | 帧 | 恢复 / 丢失 | 净匹配 | 新增 / 消失误检 |",
           "|---|---|---:|---:|---:|---:|"]
    for w,d in results.items():
        for name in PRIMARY:
            r=d["targets"].get(name,{}).get("all")
            if r:
                lines.append(f"| {w} | {name} | {r['frames']} | {r['restored']} / {r['lost']} | "
                             f"{r['restored']-r['lost']:+d} | {r['fp_new']} / {r['fp_gone']} |")
    lines+=["","## 条件控制","","所有数值均在固定真值和冻结检测器下获得。"
            "同一帧使用同样的 LiDAR 和车辆元数据。场景内区间只描述这六个场景的评测波动。"]
    if evidence is not None:
        lines += ["","- Q1 第二来源在两个恶劣天气的正式配对增益均通过门槛：" + str(stable) + "。",
                  "- Q2 等点数结果及严格分组样本见下表。当前控制无法判定点数、距离和覆盖是否足以解释全部变化。",
                  "- Q3 共同支持和双向跨天气的角度增量门槛均通过：" + str(angle) + "。",
                  "- Q4 目标增益和误检代价分别见上表。各组的净误检差和区间见 D4_1_RESULTS.json。",""]
        for w,d in evidence["weather"].items():
            lines.append(f"- {w} 等点数后仅保留框内点数、覆盖和最近车辆距离分档一致的 {d['n']} 个目标，"
                         f"涉及 {d['scenes']} 个场景。帮助 / 伤害为 {d['outcomes'].get('help',0)} / {d['outcomes'].get('harm',0)}。"
                         f"对照样本门槛通过状态为 {d['sufficient']}。")
        lines.append(f"- 角度代理在两个跨天气方向均达到预设要求：{fit['angle_pass']}。")
        lines.append("- 点数、空间覆盖和距离能否解释全部额外收益取决于共同支持样本及保留的混杂。"
                     "角度使用车辆位姿代理，实验无法测量传感器误差的统计独立性。")
        lines+=["","逐场景 AP、配对区间、每辆车的边际影响及误检明细见 D4 三份 JSON 和逐帧压缩记录。"]
    return "\n".join(lines)+"\n"
