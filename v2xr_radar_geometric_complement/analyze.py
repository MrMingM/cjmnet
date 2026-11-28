"""Four independent analyses over shared frozen predictions and local controls."""
from collections import Counter, defaultdict
import gzip
from pathlib import Path

import numpy as np

from .collect import bundle, classify
from .io import WEATHERS, atomic, committed, json_dumps, read, require, sha
from .statistics import paired, positive, probes, scene_interval, sufficient

QUALITY=("iou","center","length","width","yaw")


def load(out,stage,binding):
    frames,local=[],[]
    expected=12 if stage=="smoke" else 829
    for w in WEATHERS:
        for i in range(expected):
            p=bundle(stage,w,i,out)
            require(committed(p,binding),f"Incomplete frame {p}")
            receipt=read(p)
            shared=Path(receipt["shared"])
            require(committed(shared,binding) and sha(shared)==receipt["shared_sha256"],
                    "Shared frame cache mismatch")
            frame=read(shared)
            require(frame["index"]==i and frame["weather"]==w,"Frame identity mismatch")
            frames.append(frame)
            for rel,h in receipt["local_manifest"].items():
                file=out/rel
                require(committed(file,binding) and sha(file)==h,"Local counterfactual cache changed")
                record=read(file)
                require(record["index"]==i and record["weather"]==w,"Local label/frame mismatch")
                local.append(record)
    for i in range(expected):
        a=[f for f in frames if f["index"]==i]
        require(all(f["key"]==a[0]["key"] and f["pair"]==a[0]["pair"] and
                    f["canonical_radar_sha256"]==a[0]["canonical_radar_sha256"] and
                    f["canonical_points"]==a[0]["canonical_points"] and
                    f["ids"]==a[0]["ids"] and f["fixed_sha256"]==a[0]["fixed_sha256"] for f in a),
                "Cross-weather intervention pairing is not exact")
    return frames,local


def d43(frames):
    from v2xr_radar_independence.probes import cross_weather
    rows=[]
    statuses=Counter()
    for frame in frames:
        statuses[frame["weather"]+"/"+frame["equal_status"]]+=1
        for t in frame["geometry"]:
            eq=t["equal"]
            if eq is not None:
                outcome=classify(t["hits"]["eq1"],t["hits"]["eq2"])
                rows.append(dict(**eq,scene=frame["key"][0],index=frame["index"],
                                 weather=frame["weather"],id=t["id"],outcome=outcome))
    result=cross_weather(rows)
    result["weather"]={w:dict(n=len(r),counts=dict(Counter(x["outcome"] for x in r)),
                              sufficient=sufficient(r),matched_n=sum(x["matched"] for x in r))
                       for w in WEATHERS for r in [[x for x in rows if x["weather"]==w]]}
    result["matched_subset"]=cross_weather([r for r in rows if r["matched"]])
    result["angle_pass"]=bool(result["angle_pass"] and
                             all(result["weather"][w]["sufficient"] for w in ("fog","snow")))
    result["input_status"]=dict(statuses)
    result["decision"]="支持" if result["angle_pass"] else (
        "不支持" if all(result["weather"][w]["sufficient"] for w in ("fog","snow")) else "证据不足")
    return result


def loss_band(x):
    if x is None:
        return "unknown"
    if x==0:
        return "0"
    return "(0,.25]" if x<=.25 else "(.25,.75]" if x<=.75 else "(.75,1]"


def target_rows(frames):
    by={(r["index"],t["id"]):t for r in frames if r["weather"]=="clean" for t in r["geometry"]}
    rows=[]
    for frame in frames:
        for t in frame["geometry"]:
            old=by[frame["index"],t["id"]]
            hit=t["hits"]
            clean=old["hits"]
            change=int(hit["double"])-int(hit["single"])
            base=int(clean["double"])-int(clean["single"])
            pair=frame["pair"]
            qual=t["quality"]
            values={}
            for k in QUALITY:
                values[k]=qual["double"][k]-qual["single"][k]
            s=qual["single"]["hit"]
            d=qual["double"]["hit"]
            rows.append(dict(scene=frame["key"][0],weather=frame["weather"],index=frame["index"],
                id=t["id"],points_loss=t["count_loss"],coverage_loss=t["coverage_loss"],
                coverage_band=loss_band(t["coverage_loss"]),point_band=loss_band(t["count_loss"]),
                quadrant_missing=t["quadrant_missing"],
                clean_single=int(clean["single"]),single=int(s),double=int(d),
                outcome=classify(s,d),hit_delta=change,relative_clean=change-base,
                restored=int(d and not s),lost=int(s and not d),baseline_miss=int(not s),
                common_hit=int(s and d), radar_n=sum(t["source"]["points"]),
                lidar_n=t["current_n"],distance=min(t["source"]["distance"][p] for p in pair),
                **values))
    return rows


def degradation_regression(rows):
    scenes=sorted({r["scene"] for r in rows})
    coeff=[]
    details={}
    for s in scenes:
        data=[r for r in rows if r["scene"]==s and r["coverage_loss"] is not None]
        if len(data)<10 or len({r["coverage_loss"] for r in data})<2:
            continue
        x=np.asarray([[r["coverage_loss"],r["clean_single"],r["single"],
                        np.log1p(r["lidar_n"]),np.log1p(r["radar_n"]),r["distance"]] for r in data])
        scale=x.std(0);scale[scale==0]=1
        mean=x.mean(0)
        xx=np.column_stack((np.ones(len(x)),(x-mean)/scale))
        y=np.asarray([r["relative_clean"] for r in data],float)
        beta=np.linalg.lstsq(xx,y,rcond=None)[0]
        b=float(beta[1]/scale[0])
        coeff.append(b);details[s]=dict(n=len(data),coefficient=b)
    return dict(effect=scene_interval(coeff),scenes=details,
                method="Per-scene linear conditional association with weather marginal minus Clean marginal")


def d44(frames):
    rows=target_rows(frames)
    weather={}
    for w in WEATHERS:
        data=[r for r in rows if r["weather"]==w]
        groups={}
        criteria={"all":lambda r:True,"single_missed":lambda r:not r["single"],
                  "clean_single_missed":lambda r:not r["clean_single"],
                  "clean_single_success":lambda r:bool(r["clean_single"])}
        for kind in ("coverage","point"):
            key=kind+"_band"
            for band in ("unknown","0","(0,.25]","(.25,.75]","(.75,1]"):
                criteria[f"{kind}/{band}"]=lambda r,key=key,band=band:r[key]==band
        for name,select in criteria.items():
            sub=[r for r in data if select(r)]
            stats=paired(sub,("hit_delta","relative_clean","restored","lost",*QUALITY))
            counts=Counter(r["outcome"] for r in sub)
            misses=sum(r["baseline_miss"] for r in sub)
            stats.update(counts=counts,baseline_missed=misses,
                         recovery_fraction=counts["help"]/misses if misses else None,
                         common_hit_quality=paired([r for r in sub if r["common_hit"]],QUALITY))
            groups[name]=stats
        weather[w]=dict(groups=groups,regression=degradation_regression(data) if w!="clean" else None,
            inventory=dict(frames=sum(f["weather"]==w for f in frames),
                           fixed_targets=sum(f["target_count"] for f in frames if f["weather"]==w),
                           excluded_no_source_pair=sum(f["target_count"] for f in frames
                                                      if f["weather"]==w and f["pair"] is None),
                           eligible_targets=len(data)))
    intervals=[weather[w]["regression"]["effect"]["ci95"] for w in ("fog","snow")]
    good=all(v is not None and v[0]>0 for v in intervals)
    adequate=all(weather[w]["regression"]["effect"]["n_scenes"]>=4 and
                 sufficient([r for r in rows if r["weather"]==w]) for w in ("fog","snow"))
    return dict(weather=weather,decision="支持" if adequate and good else "不支持" if adequate else "证据不足",
                metric="Weather marginal minus same-target Clean marginal; coverage loss is relative to observed Clean",
                target_records=rows)


def local_effect(items,high,low):
    values=[]
    for r in items:
        hr=r["results"][high]
        controls=[r["results"][k] for k in low]
        q=hr["quality"]
        deltas={k:q[k]-float(np.mean([x["quality"][k] for x in controls])) for k in QUALITY}
        deltas["hit_delta"]=int(q["hit"])-float(np.mean([int(x["quality"]["hit"]) for x in controls]))
        deltas["fp_delta"]=hr["frame_fp"]-float(np.mean([x["frame_fp"] for x in controls]))
        common=bool(q["hit"] and all(x["quality"]["hit"] for x in controls))
        values.append(dict(scene=r["scene"],index=r["index"],**deltas,common=common))
    result=paired(values,("hit_delta","fp_delta",*QUALITY))
    result["common_hit"]=paired([r for r in values if r["common"]],QUALITY)
    result["distinct_frames"]=len({(r["scene"],r["index"]) for r in items})
    result["fp_unit"]="Average per target counterfactual, never a merged prediction pool"
    return result


def d45(local):
    report={}
    for w in WEATHERS:
        weather={}
        data=[r for r in local if r["weather"]==w]
        for label,step,tolerance in (("primary",.4,0),("grid_08",.8,0),("tolerance_04",.4,1)):
            sub=[r for r in data if r["scale"]==step and r["tolerance"]==tolerance]
            eligible=[r for r in sub if r["status"]=="eligible"]
            groups={}
            for name,select in (("all",lambda r:True),("spatial_controlled",lambda r:r["distance_matched"] and r["coverage_matched"])):
                chosen=[r for r in eligible if select(r)]
                groups[name]={n:local_effect(chosen,h,l) for n,h,l in
                       (("B2-B3","B2",["B3"]),("B2-B4mean","B2",["B4_0","B4_1","B4_2"]),
                        ("B1-B0","B1",["B0"]),("B4seed0-B0","B4_0",["B0"]),
                        ("B4seed1-B0","B4_1",["B0"]),("B4seed2-B0","B4_2",["B0"]))}
            weather[label]=dict(attempted=len(sub),eligible=len(eligible),status=dict(Counter(r["status"] for r in sub)),
                distance_matched=sum(r.get("distance_matched",False) for r in eligible),
                coverage_matched=sum(r.get("coverage_matched",False) for r in eligible),groups=groups)
        report[w]=weather
    def valid(w):
        v=report[w]["primary"]
        g=v["groups"]["all"]
        return v["eligible"]>=50 and all(g[n].get("n_scenes",0)>=4 and
                 g[n].get("ci95",{}).get("hit_delta",[0])[0]>0 for n in ("B2-B3","B2-B4mean")) and all(
                 v["groups"]["spatial_controlled"][n].get("n",0)>=50 and
                 v["groups"]["spatial_controlled"][n].get("n_scenes",0)>=4 and
                 v["groups"]["spatial_controlled"][n].get("ci95",{}).get("hit_delta",[0])[0]>0
                 for n in ("B2-B3","B2-B4mean"))
    support=all(valid(w) for w in ("fog","snow"))
    adequate=all(report[w]["primary"]["eligible"]>=50 and
                 report[w]["primary"]["groups"]["spatial_controlled"]["B2-B3"].get("n_scenes",0)>=4 and
                 report[w]["primary"]["groups"]["spatial_controlled"]["B2-B3"].get("n",0)>=50
                 for w in ("fog","snow"))
    return dict(weather=report,decision="支持" if support else "不支持" if adequate else "证据不足",
                global_AP="Not defined for separate per-target interventions",
                missed_penalties=dict(iou=0,center_m=20,length_m=10,width_m=10,yaw_rad=float(np.pi/2)),
                control="B0 retains target-exterior second-source background; B1-B0 is the local interior contribution")


def d46(frames):
    offline=[r for f in frames for r in f["offline_rows"]]
    candidates=[r for f in frames for r in f["candidate_rows"]]
    coverage={}
    for w in WEATHERS:
        selected=[f for f in frames if f["weather"]==w]
        totals=Counter()
        for f in selected:
            totals.update({k:v for k,v in f["candidate_coverage"].items() if isinstance(v,int)})
            if f["pair"] is None:
                totals["excluded_no_source_pair"]+=f["target_count"]
        coverage[w]=dict(totals)
    a,b=probes(offline),probes(candidates)
    def supports(report):
        experiments=report.get("experiments",{})
        return all(positive(experiments.get(v,{}),"help/C2-C1") and
                   positive(experiments.get(v,{}),"harm/C2-C1",("pr",))
                   for v in ("fog_to_snow","snow_to_fog"))
    adequate=all(sufficient([r for r in candidates if r["weather"]==w]) for w in ("fog","snow"))
    return dict(offline_gt=a,fixed_candidate=b,coverage=coverage,
                decision="支持" if adequate and supports(b) else "不支持" if adequate else "证据不足",
                labels="GT used only for offline target correspondence and supervision",
                oracle_reference="C3 uses paired Clean; C0-C2 exclude Clean and intervention outputs")


def format_value(v):
    return "—" if v is None else f"{v:.4f}"


def report(out,stage,binding):
    frames,local=load(out,stage,binding)
    destination=out/"smoke_reports" if stage=="smoke" else out
    destination.mkdir(parents=True,exist_ok=True)
    experiment=[d43(frames),d44(frames),d45(local),d46(frames)]
    record=experiment[1].pop("target_records")
    local_file=destination/"LOCAL_PAIR_DIAGNOSTICS.jsonl.gz"
    local_tmp=local_file.with_suffix(".tmp.gz")
    with gzip.open(local_tmp,"wt",encoding="utf8") as f:
        for r in local:
            f.write(json_dumps(r)+"\n")
    local_tmp.replace(local_file)
    details=destination/"TARGET_DIAGNOSTICS.jsonl.gz"
    temp=details.with_suffix(".tmp.gz")
    with gzip.open(temp,"wt",encoding="utf8") as f:
        for r in record:
            f.write(json_dumps(r)+"\n")
    temp.replace(details)
    files=[]
    for number,data in zip(range(3,7),experiment,strict=True):
        name=f"D4_{number}_RESULTS.json"
        atomic(destination/name,dict(stage=stage,binding=binding,**data))
        files.append(name)
    lines=["# 多车 Radar 与 LiDAR 几何补偿验证","",
           "冒烟仅验证链路，所有结果仅限此样本。" if stage=="smoke" else "三天气固定验证集，参数和BN均冻结。",
           "","| 问题 | 判定 | 数字证据文件 |","|---|---|---|"]
    questions=("角度有无独立价值","边际收益与LiDAR退化的关系","缺失几何选点优于重复或随机选点",
               "实际候选中的几何信息能否识别收益")
    for question,n,data in zip(questions,range(3,7),experiment,strict=True):
        lines.append(f"| {question} | {data['decision']} | D4_{n}_RESULTS.json |")
    lines+=["","D4-4 目标数和配对净恢复率差如下。区间为本六场景内连续16帧块重采样500次。","",
            "| 天气 | 目标 | 帮助 / 伤害 | 净恢复率及95%区间 | 相对Clean净恢复率变化 |",
            "|---|---:|---|---|---|"]
    for w,d in experiment[1]["weather"].items():
        g=d["groups"]["all"]
        if g["n"]:
            c=g["counts"]
            lines.append(f"| {w} | {g['n']} | {c.get('help',0)} / {c.get('harm',0)} | "
               f"{format_value(g['mean']['hit_delta'])} {g['ci95']['hit_delta']} | "
               f"{format_value(g['mean']['relative_clean'])} {g['ci95']['relative_clean']} |")
    lines+=["","D4-5主网格的局部目标干预如下，禁止用不同目标反事实的预测框组成全局AP。","",
            "| 天气 | 合法目标 | 场景数 | B2-B3净命中率差及95%区间 | B2-三随机均值差及区间 |",
            "|---|---:|---:|---|---|"]
    for w,d in experiment[2]["weather"].items():
        v=d["primary"];a=v["groups"]["all"]["B2-B3"];b=v["groups"]["all"]["B2-B4mean"]
        lines.append(f"| {w} | {v['eligible']} | {a.get('n_scenes',0)} | "
                     f"{a.get('mean',{}).get('hit_delta')} {a.get('ci95',{}).get('hit_delta')} | "
                     f"{b.get('mean',{}).get('hit_delta')} {b.get('ci95',{}).get('hit_delta')} |")
    lines+=["","D4-3采用旧D4的等点数代理探针，双向场景留出指标及区间保存在D4_3_RESULTS.json。"
            "D4-6候选覆盖不足和C3离线优势必须结合D4_6_RESULTS.json判读。"]
    for label,key in (("实际候选","fixed_candidate"),("已知GT框","offline_gt")):
        e=experiment[3][key].get("experiments",{})
        lines+=["",f"{label}的双向帮助预测C2-C1增量如下。"]
        for direction in ("fog_to_snow","snow_to_fog"):
            d=e.get(direction,{})
            inc=d.get("increments",{}).get("help/C2-C1",{})
            lines.append(f"- {direction}，样本 {d.get('evaluated',0)}，ROC {inc.get('roc')}，PR {inc.get('pr')}。")
    status="证据支持继续验证几何补偿引导方法。" if all(experiment[i]["decision"]=="支持" for i in (2,3)) else (
           "当前证据不支持继续开发几何互补引导融合网络。" if experiment[3]["decision"]=="不支持"
           else "证据不足，暂不开发新融合网络。")
    lines+=["",status,"","观测角度仅是代理。Clean观测不是完整真几何。"
            "B2/B3使用配对Clean和GT选点，是离线理想对照。B0保留新增来源目标外背景。"
            "候选输入只来自干预前0.2阈值的单来源最终框，GT用于离线标签，未覆盖目标单列。"
            "目标内采样是每次单独前向，误检代价按每目标反事实平均，不能相加视为新的检测成绩。"
            "所有区间仅表示已测场景评测波动，尚无跨训练种子或测试集验证。"]
    (destination/"FINAL_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    if stage=="smoke":
        require(all(f.get("restored_bitwise") or f["pair"] is None for f in frames),"No exact restore record")
        checked=sum(f.get("verified_box_membership_targets",0) for f in frames)
        require(checked>0 and all(f.get("verified_box_membership_targets")==f["target_count"]
                                  for f in frames if f["pair"] is not None),
                "Shared point-membership geometry check is incomplete")
        require(sum(f["equal_status"]=="matched" for f in frames)>0,"No real equal-point inference passed")
        require(sum(r["status"]=="eligible" for r in local)>0,"No real B2/B3/B4 intervention ran; smoke is incomplete")
        atomic(out/"PREFLIGHT.json",dict(status="passed",binding=binding,
              frames_per_weather=12,pairs=sum(f["pair"] is not None for f in frames),
              eligible_local=sum(r["status"]=="eligible" for r in local),
              verified_box_membership_targets=checked,
              box_membership_rule="OpenCOOD points_in_boxes_cpu",
              equal_point_frames=sum(f["equal_status"]=="matched" for f in frames),
              scientific_result_scope="smoke only",runtime=read(out/"ENVIRONMENT.json"),
              unit_tests_sha256=sha(out/"logs"/"unit_tests.log"),
              report_files={n:sha(destination/n) for n in files}))
        print("GEOMETRIC_SMOKE_PASS",flush=True)
    else:
        (out/"AI_CONTEXT_APPEND.md").write_text("## D4-3～D4-6 多车Radar几何补偿诊断\n\n"+
            status+"\n\n"+"\n".join(lines[4:])+"\n",encoding="utf8")
        names=files+["TARGET_DIAGNOSTICS.jsonl.gz","LOCAL_PAIR_DIAGNOSTICS.jsonl.gz","FINAL_REPORT.md","AI_CONTEXT_APPEND.md"]
        atomic(out/"COMPLETE.json",dict(status="complete",binding=binding,files={n:sha(out/n) for n in names}))
        print("COMPLETE_D4_GEOMETRIC_COMPLEMENT",flush=True)
