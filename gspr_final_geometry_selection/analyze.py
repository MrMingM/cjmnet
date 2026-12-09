"""Paired factorial analysis, deployment selection and independent baseline publication."""
from collections import Counter, defaultdict
import csv
import os
from statistics import mean
from pathlib import Path

from gspr_center_reconstruction_r0r3.analyze import match_ids
from gspr_center_reconstruction_r0r3.receipts import scope_frames
from gspr_context_propagation_a7.evaluate import paired_false_positives
from gspr_evidential_geometry_cooperation.summaries import pr_curve
from gspr_joint_degradation_diagnostics.common import config as score_config
from gspr_joint_degradation_diagnostics.scoring import count_scores, factorial
from scorw_diagnostics.core import text

from .common import WEATHER, checked, csv_report, digest, identity, read, setup_at, write

JOBS = ("J2","J3","J4")
PAIRS = {f"{a}-{b}":(a,b) for a,b in (
    ("R4","M0"),("M1","M0"),("J2","R4"),("J2","M0"),("J4","R4"),("J3","J2"),("J3","J4"),
    ("J4","M1"),("J3","M1"),("J3","M0"),("J3","J3_off"),("J4","J4_off"),("J3_off","J2"),
    ("J4_off","R4"),("J3","R4"),("J3_off","R4"),
)}
INTERACTIONS = {
    "I_ego":{"J4":1,"R4":-1,"M1":-1,"M0":1},
    "I_all":{"J3":1,"J2":-1,"M1":-1,"M0":1},
    "I_scope":{"J3":1,"J4":-1,"J2":-1,"R4":1},
}


def training(root,setup):
    reports={}
    for stage in ("smoke","train"):
        reports[stage]={}
        for job in JOBS:
            folder=root/stage/job
            if not checked(folder):
                raise ValueError(f"Missing committed {stage}/{job}")
            dat=read(folder/"TRAINING_LOSS_REPORT.json")
            expect=2 if stage=="smoke" else 6
            if (len(dat["epochs"])!=expect
                    or any(x["counts"]["steps"]!=(4 if stage=="smoke" else 1010) for x in dat["epochs"])):
                raise ValueError(f"Wrong update schedule {job}/{stage}")
            reports[stage][job]=dat
        a,b,c=(reports[stage][k] for k in JOBS)
        if (len({(x["initial"]["shared"],x["initial"]["rng"],x["initial"]["geometry"]) for x in (a,b,c)})!=1
                or a["initial"].get("feedback") is not None or b["initial"]!=c["initial"]
                or b["extra_parameters"]!=c["extra_parameters"]):
            raise ValueError("Shared initialization, Geometry or Feedback fairness failed")
        pair = lambda v: [(e["input_sha"],e["pair_sha"],e["counts"],e["learning_rates"]) for e in v["epochs"]]
        if pair(a)!=pair(b) or pair(b)!=pair(c) or (stage=="train" and
                ([x["input_sha"] for x in a["epochs"]]!=setup["refs"]["M0"]["inputs"]
                 or [x["pair_sha"] for x in a["epochs"]]!=setup["refs"]["R4"]["pairs"])):
            raise ValueError("Student inputs differ between groups or from history")
    return reports


def strata(t):
    yield "all"
    yield "points:"+t["point_group"]
    for k in ("peer_only","locally_missing","multi_visible"):
        if t[k]:
            yield k


def compact(pred):
    return dict(matches={k:{n:v[n] for n in ("score","fp","tp","gt")} for k,v in pred["matches"].items()})


def analyze_frames(root,setup):
    stages={}
    streams={}
    for v in ("M0","M1","R4",*JOBS):
        if v in setup["refs"]:
            ref=setup["refs"][v]
            path,sha,source=Path(ref["scopes"]["full6"]["path"]),ref["weight"],ref["source"]
            if (digest(path/"RESULT_INDEX.json")!=ref["scopes"]["full6"]["index"]
                    or read(path/"CONTRACT.json")["id"]!=ref["scopes"]["full6"]["contract"]):
                raise ValueError(f"Historical full validation provenance differs: {v}")
        else:
            path=root/"evaluation"/v/"full6"
            sha=read(root/"train"/v/"epochs/06/EPOCH.json")["hashes"]["weights.pth"]
            source=setup["source"]
            if read(path/"CONTRACT.json")["request"]["setup"]!=identity(setup):
                raise ValueError(f"New full validation belongs to a different preflight: {v}")
        streams[v]=scope_frames(path,v,source,sha)
        stages[v]=dict(weight=sha,contract=read(path/"CONTRACT.json")["id"],index=digest(path/"RESULT_INDEX.json"))
    frames=defaultdict(list)
    targets=defaultdict(Counter)
    effects=defaultdict(Counter)
    for rows in zip(*streams.values(),strict=True):
        key=rows[0]["key"]
        if any(r["key"]["frame"]!=key["frame"] or r["key"]["assets"]!=key["assets"] for r in rows):
            raise ValueError("Historical and new model inputs differ")
        for w in WEATHER:
            weather={v:r["payload"]["weather"][w] for v,r in zip(streams,rows,strict=True)}
            ref=weather["J2"]
            for v, data in weather.items():
                if any(data[k]!=ref[k] for k in ("fixed_ids","slot_sha","roster")):
                    raise ValueError(f"Different physical frame participants/inputs: {v} {key['frame']} {w}")
                if v in JOBS and data["truth"]!=ref["truth"]:
                    raise ValueError("New fixed target observations differ across groups")
            pred={v:data["arms"]["base"]["prediction"] for v,data in weather.items()}
            pred.update({v+"_off":weather[v]["arms"]["off"]["prediction"] for v in ("J3","J4")})
            hits={v:set(match_ids(p)) for v,p in pred.items()}
            raw={v:sum(p["matches"]["0.7"]["fp"]) for v,p in pred.items()}
            for label,(a,b) in PAIRS.items():
                gained,lost=hits[a]-hits[b],hits[b]-hits[a]
                added=len(paired_false_positives(pred[b],pred[a]))
                removed=raw[b]-raw[a]+added
                effects[w,label].update(recovered=len(gained),lost=len(lost),new_fp=added,removed_fp=removed)
                for t in ref["truth"]:
                    i=t["id"]
                    for group in strata(t):
                        targets[w,label,group].update(gt=1,base_tp=int(i in hits[b]),tp=int(i in hits[a]),
                                                     recovered=int(i in gained),lost=int(i in lost))
            frames[w].append(dict(frame=key["frame"],arms={k:compact(v) for k,v in pred.items()}))
    policy={k:{a:1,b:-1} for k,(a,b) in PAIRS.items()} | INTERACTIONS
    compare, score, scenes = {},[],[]
    for w, rows in frames.items():
        if len(rows)!=829:
            raise ValueError("Full comparison missing frames")
        values={v:[r["arms"][v] for r in rows] for v in rows[0]["arms"]}
        scores={v:count_scores(x,True) for v,x in values.items()}
        if any(z["GT"]!=6224 for r in scores.values() for z in r.values()):
            raise ValueError("Full comparison fixed GT denominator differs")
        compare[w]=factorial(rows,policy,score_config(),True)
        for v, measures in scores.items():
            score.extend(dict(weather=w,job=v,iou=i,**p) for i,p in measures.items())
        for k,result in compare[w].items():
            scenes.extend(dict(weather=w,contrast=k,scene=s,ap70_pp=x) for s,x in result["scene_pp"].items())
            if k in PAIRS:
                a,b=PAIRS[k]
                old=scores[b]["0.7"]
                curves=[pr_curve([f["matches"]["0.7"] for f in values[v]],old["FP"],old["TP"]) for v in (a,b)]
                result.update(effects[w,k],budget_fp=old["FP"],reference_tp=old["TP"],
                              net_recovery=effects[w,k]["recovered"]-effects[w,k]["lost"],
                              recall_at_fp=curves[0]["equal_fp_budget_recall"],
                              baseline_recall_at_fp=curves[1]["equal_fp_budget_recall"],
                              fp_at_recall=curves[0]["equal_recall_fp"],
                              baseline_fp_at_recall=curves[1]["equal_recall_fp"])
    target_rows=[dict(weather=w,contrast=c,stratum=g,**v,net=v["recovered"]-v["lost"])
                 for (w,c,g),v in sorted(targets.items())]
    return compare,score,scenes,target_rows,stages


def decide(c, cfg):
    """Conservative exploration rules, with raw evidence and counterexamples retained."""
    ref,risk=cfg["reference_pp"],cfg["risk_pp"]
    candidates={}
    for tag in ("J2","J3","J3_off","J4","J4_off"):
        key=tag+"-R4"
        rows={w:c[w][key] for w in WEATHER}
        snow=rows["snow"]
        smaller_supported = (snow["pooled_pp"]>0 and snow.get("net_recovery",0)>0 and snow["net_fp"]<0
                             and (snow.get("scene_paired_interval95_pp") or [0])[0]>0)
        possible=(snow["pooled_pp"]>=ref or smaller_supported) and snow["net_fp"]<=0 and snow["positive_scenes"]>=4
        possible=possible and all(rows[w]["pooled_pp"]>=-risk for w in WEATHER)
        fb_name=tag.split("_")[0]
        inference={w:c[w][f"{fb_name}-{fb_name}_off"]["pooled_pp"] for w in WEATHER} if fb_name!="J2" else {}
        if tag in ("J3","J4"):
            switch=c["snow"][f"{tag}-{tag}_off"]
            possible=possible and switch["pooled_pp"]>0 and switch["positive_scenes"]>=4
            possible=possible and all(d>=-risk for d in inference.values())
        candidates[tag]=dict(eligible=possible,snow_pp=snow["pooled_pp"],delta={w:rows[w]["pooled_pp"] for w in WEATHER},
                             snow_fp=snow["net_fp"],positive_scenes=snow["positive_scenes"],inference=inference,
                             risks=[w for w in WEATHER if rows[w]["pooled_pp"] < -risk])
    eligible=[k for k,v in candidates.items() if v["eligible"]]
    cost={"J2":0,"J3_off":0,"J4_off":0,"J4":1,"J3":1}
    if eligible:
        top=max(candidates[k]["snow_pp"] for k in eligible)
        close=[k for k in eligible if top-candidates[k]["snow_pp"]<ref]
        pick=min(close,key=lambda k:(cost[k],candidates[k]["snow_fp"],-candidates[k]["snow_pp"]))
    else:
        pick="R4"
    return dict(recommended=pick,candidates=candidates,reference_pp=ref,risk_pp=risk,seed=cfg["seed"],
                automatic_followup=False,
                reason="exploratory: snow AP, false positives, scene agreement, weather risk, inference switch and cost")


def geometry_comparison(root):
    result=[]
    references={}
    for v in ("R4",*JOBS):
        folder=root/"evaluation"/v/"full6"
        with (folder/"EGO_PEER_GEOMETRY_REPORT.csv").open(encoding="utf8",newline="") as f:
            values=list(csv.DictReader(f))
        for r in values:
            k=tuple(r[s] for s in ("weather","group","stratum"))
            if v=="R4":
                references[k]=r
            base=references[k]
            if any(r[s]!=base[s] for s in ("anchors","positive")):
                raise ValueError(f"Same-cohort source geometry anchor counts differ: {v}, {k}")
            d={s+"_delta_vs_R4":float(r[s])-float(base[s]) if r[s] and base[s] else None
               for s in ("precision","recall","auroc","auprc","error_m","median_m","p90_m")}
            result.append(dict(job=v,**r,**d))
    return result


def matched_geometry(root):
    result = []
    reference = {}
    for v in ("R4",*JOBS):
        path = root/"evaluation"/v/"full6/MATCHED_TARGET_GEOMETRY_REPORT.csv"
        with path.open(encoding="utf8",newline="") as f:
            rows = list(csv.DictReader(f))
        values = {}
        for r in rows:
            if r["matched"] != "True":
                continue
            key = tuple(r[k] for k in ("weather","scene","timestamp","object_id","ego_cav","peer_cav"))
            values[key] = tuple(float(r[k]) for k in ("ego_error","peer_error","ego_zero","peer_zero"))
        if v == "R4":
            reference = values
        if values.keys() != reference.keys():
            raise ValueError(f"Different same-target matched source cohort: {v}")
        for w in WEATHER:
            ids = [k for k in values if k[0]==w]
            if ids:
                ego,peer,z_ego,z_peer = (mean(values[k][j] for k in ids) for j in range(4))
                result.append(dict(job=v,weather=w,pairs=len(ids),ego_m=ego,peer_m=peer,ego_zero_m=z_ego,
                                   peer_zero_m=z_peer,peer_minus_ego_m=peer-ego,
                                   peer_delta_vs_R4_m=mean(values[k][1]-reference[k][1] for k in ids)))
    return result


def index(root, group, names):
    domains = {n:digest(root/n) for n in names}
    write(root/group,dict(outputs=domains,id=identity(domains)))


def matched_report(root,task=None):
    setup=setup_at(root,"J2")
    train=training(root,setup)
    compare,scores,scenes,targets,scopes=analyze_frames(root,setup)
    decision=decide(compare,setup["settings"])
    names=[]
    def j(name,v):
        write(root/name,v)
        names.append(name)
    def c(name,v):
        csv_report(root/name,v)
        names.append(name)
    j("TRAINING_FAIRNESS_AUDIT.json",
      dict(status="verified",source=setup["source"],s1=setup["s1"],
           groups={phase:{k:dict(initial=r["initial"],epochs=[e["input_sha"] for e in r["epochs"]])
                          for k,r in data.items()} for phase,data in train.items()}))
    j("SHARED_INITIALIZATION_AUDIT.json",{v:r["initial"] for v,r in train["train"].items()})
    for name in ("BASELINE_EQUIVALENCE_REPORT.json","SMOKE_TEST_REPORT.json","GRADIENT_PATH_REPORT.json"):
        j(name,{v:{"train":read(root/"smoke"/v/name),
                  **({"evaluate":read(root/"evaluation"/v/"smoke"/name)} if name=="BASELINE_EQUIVALENCE_REPORT.json" else {})}
                for v in JOBS})
    j("GEOMETRY_SCOPE_FACTORIAL_REPORT.json",dict(scopes=scopes,weather=compare))
    j("INTERACTION_EFFECT_REPORT.json",{w:{k:compare[w][k] for k in INTERACTIONS} for w in WEATHER})
    j("RESEARCH_DECISION.json",decision)
    c("HISTORICAL_M0_M1_R4_COMPARISON.csv",scores)
    c("TARGET_STRATIFIED_COMPARISON.csv",targets)
    c("SCENE_COMPARISON.csv",scenes)
    fb=("J3-J3_off","J4-J4_off","J3_off-J2","J4_off-R4")
    c("FEEDBACK_FULL_SWITCH_REPORT.csv",(dict(weather=w,contrast=k,**compare[w][k]) for w in WEATHER for k in fb))
    c("FEEDBACK_TARGET_STRATIFIED_REPORT.csv",(v for v in targets if v["contrast"] in fb))
    j("FEEDBACK_FEATURE_CHANGE_REPORT.json",
      {v:read(root/"evaluation"/v/"full6/FEEDBACK_FEATURE_CHANGE_REPORT.json") for v in ("J3","J4")})
    geometry = geometry_comparison(root)
    pairs = matched_geometry(root)
    c("EGO_PEER_GEOMETRY_REPORT.csv",geometry)
    c("MATCHED_TARGET_GEOMETRY_REPORT.csv",pairs)
    j("COMPLEXITY_REPORT.json",{v:{"parameters":read(root/"evaluation"/v/"full6/PARAMETERS.json"),
                                   "runtime":read(root/"evaluation"/v/"full6/COMPLEXITY_REPORT.json")}
                                 for v in ("R4",*JOBS)})
    for phase,name in (("pilot3","PILOT_AP_COMPARISON_EPOCH3.csv"),("pilot6","PILOT_AP_COMPARISON_EPOCH6.csv"),
                       ("full6","FULL_VAL_AP_COMPARISON_EPOCH6.csv")):
        values=[]
        for v in JOBS:
            with (root/"evaluation"/v/phase/"AP_COMPARISON.csv").open(encoding="utf8",newline="") as f:
                values.extend(dict(job=v,**r) for r in csv.DictReader(f))
        c(name,values)
    lines=["# J2–J4 结构筛选","",f"当前建议采用 **{decision['recommended']}**。六轮匹配微调使用同一 S1 权重、同一批逐车 T2 学生输入。主结果使用第 6 轮、829 帧、每种天气 6,224 个固定真值。","",
           "| 对照 | 晴 AP70 差 | 雾 AP70 差 | 雪 AP70 差 | 雪误检净变化 | 雪净检出 | 雪正向场景 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k in (*PAIRS,*INTERACTIONS):
        d=[compare[w][k] for w in WEATHER]
        lines.append("| " + " | ".join([k,*(f"{v['pooled_pp']:+.3f}" for v in d),str(d[-1].get("net_fp","—")),
                                       str(d[-1].get("net_recovery","—")),str(d[-1]["positive_scenes"])+"/6"])+" |")
    lines.extend(["","AP 差值以百分点计。合并帧估计和等权场景配对重采样区间分别保存在完整对照表中。",
                  "J3/J4 的同权重开关直接衡量推理路径。关闭后的跨模型差是不同训练路径保留下来的整体差异。",
                  "", "## 邻车辅助任务", "",
                  "| 天气 | 模型 | 邻车前景召回率 | 相对 R4 变化 | 同目标匹配数 | 邻车中心误差相对 R4 变化 |",
                  "|---|---|---:|---:|---:|---:|"])
    by_pair={(r["job"],r["weather"]):r for r in pairs}
    for r in geometry:
        if r["group"]=="peer" and r["stratum"]=="all" and r["recall"]:
            p=by_pair.get((r["job"],r["weather"]))
            geo_delta = f"{p['peer_delta_vs_R4_m']:+.4f} 米" if p else "—"
            lines.append(f"| {r['weather']} | {r['job']} | {float(r['recall']):.2%} | {100*r['recall_delta_vs_R4']:+.2f} pp | {p['pairs'] if p else 0} | {geo_delta} |")
    lines.extend(["", "邻车辅助任务与检测收益使用各自指标。误检与漏检按同一批物理目标审计。",
                  "", "## 雾雪的检出与误检", ""])
    for w in ("fog","snow"):
        for v,b in (("J2","R4"),("J3","J4")):
            row=compare[w][f"{v}-{b}"]
            lines.append(f"- {w} {v} 对 {b} 的 AP70 变化为 {row['pooled_pp']:+.3f}，多检出 {row['recovered']}，丢失 {row['lost']}，新增误检 {row['new_fp']}，消除误检 {row['removed_fp']}。")
    lines.extend(["","结果限于一个种子和六个场景，结构仍需从零正式训练、多随机种子和独立数据集检验。"])
    text(root/"MODEL_SELECTION_REPORT.md","\n".join(lines)+"\n")
    names.append("MODEL_SELECTION_REPORT.md")
    index(root,"MATCHED_REPORT_INDEX.json",names)


def baseline_report(root):
    train=root/"train/J0"
    if not checked(train):
        raise ValueError("Missing sealed J0 training")
    report=read(train/"J0_TRAINING_HISTORY.json")
    cfg=read(root/"FINAL_20E_COMMON_CONTRACT.json")
    if report["total_updates"]!=20200 or cfg["status"]!="verified":
        raise ValueError("Missing native 20-epoch fairness evidence")
    names=[]
    for output,phase in (("J0_EPOCH20_FULL_RESULTS.json","epoch20"),("J0_BEST_CLEAN_RESULTS.json","best_clean")):
        folder=root/"evaluation/J0"/phase
        if not checked(folder):
            raise ValueError(f"Missing official J0 evaluation: {folder}")
        write(root/output,dict(contract=read(folder/"CONTRACT.json"),scores=read(folder/"METRICS.json")))
        names.append(output)
    for name in ("J0_INITIALIZATION_REPORT.json","J0_TRAINING_HISTORY.json","J0_T2_SAMPLING_AUDIT.json"):
        write(root/name,read(train/name))
        names.append(name)
    f=root/"evaluation/J0/epoch20"
    write(root/"J0_COMPLEXITY_REPORT.json",dict(parameters=read(f/"PARAMETERS.json"),
                                               runtime=read(f/"COMPLEXITY_REPORT.json")))
    names.append("J0_COMPLEXITY_REPORT.json")
    records=read(root/names[0])["scores"]
    lines=["# J0 裸官方 AttFuse 正式基线","",
           f"从随机初始化完成 20 轮、{report['total_updates']} 次优化更新。实际逐车 T2 采样和共同训练合同已核验。未来从零训练的模型应逐项复核这份公共合同。",
           "", "| 天气 | 固定第 20 轮 F AP30 | AP50 | AP70 |", "|---|---:|---:|---:|"]
    for w in WEATHER:
        p=records[w]["base"]["F"]
        lines.append("| "+w+" | "+" | ".join(f"{p[q]['ap']:.3%}" for q in ("0.3","0.5","0.7"))+" |")
    lines.extend(["",f"次结果使用 Clean O AP70 最高的第 {report['best_clean']} 轮，精确并列取最早轮。",
                  "J0 的 20 轮基线与六轮微调的结构筛选分别报告。"])
    text(root/"J0_FINAL_REPORT.md","\n".join(lines)+"\n")
    names.extend(["J0_FINAL_REPORT.md","FINAL_20E_COMMON_CONTRACT.json"])
    index(root,"J0_REPORT_INDEX.json",names)


def reuse_j0(root, original):
    """Publish a portable copy of the sealed reports without opening J0 for training."""
    index_name = "J0_REPORT_INDEX.json"
    sealed = read(original/index_name)
    files = {
        "J0_EPOCH20_FULL_RESULTS.json", "J0_BEST_CLEAN_RESULTS.json", "J0_INITIALIZATION_REPORT.json",
        "J0_TRAINING_HISTORY.json", "J0_T2_SAMPLING_AUDIT.json", "J0_COMPLEXITY_REPORT.json",
        "J0_FINAL_REPORT.md", "FINAL_20E_COMMON_CONTRACT.json",
    }
    if set(sealed["outputs"]) != files or identity(sealed["outputs"]) != sealed["id"]:
        raise ValueError(f"Invalid J0 report index: {original/index_name}")
    for name, sha in sealed["outputs"].items():
        if digest(original/name) != sha:
            raise ValueError(f"Published J0 result changed: {original/name}")
    history = read(original/"J0_TRAINING_HISTORY.json")
    common = read(original/"FINAL_20E_COMMON_CONTRACT.json")
    matched = read(root/"RUN_CONTRACT.json")
    if (history["total_updates"] != 20200 or [x["epoch"] for x in history["epochs"]] != list(range(1,21))
            or common["status"] != "verified"):
        raise ValueError("J0 does not have a completed 20-epoch contract")
    for name, phase, epoch in (
        ("J0_EPOCH20_FULL_RESULTS.json", "epoch20", 20),
        ("J0_BEST_CLEAN_RESULTS.json", "best_clean", history["best_clean"]),
    ):
        report = read(original/name)
        request = report["contract"]["request"]
        if (identity(request) != report["contract"]["id"] or request["scope"] != phase or request["epoch"] != epoch
                or request["variant"] != "J0" or request["code"] != common["source"]
                or request["frame_keys"] != matched["full"] or request["fixed"] != matched["history"]["fixed"]
                or tuple(request["conditions"]) != WEATHER
                or any(report["scores"][w]["base"]["F"]["0.7"]["GT"] != 6224 for w in WEATHER)):
            raise ValueError(f"J0 evaluation does not match the fixed cohort: {original/name}")
    copied = root/"reused_j0"
    copied.mkdir(exist_ok=True)
    for name in sorted(files | {index_name}):
        target = copied/name
        partial = target.with_suffix(target.suffix+".partial")
        partial.write_bytes((original/name).read_bytes())
        if name != index_name and digest(partial) != sealed["outputs"][name]:
            raise ValueError(f"J0 report changed during reuse: {original/name}")
        os.replace(partial,target)
    write(copied/"J0_REUSE.json",dict(original=str(original), original_source=common["source"],
                                     original_index_sha=digest(copied/index_name), recovery_source=matched["source"]))
    return [f"reused_j0/{x}" for x in sorted(files | {index_name,"J0_REUSE.json"})]


def final(root):
    reports=[]
    reused=[]
    existing = os.environ.get("J_J0_RESULT_ROOT")
    if existing and (root/"MATCHED_REPORT_INDEX.json").is_file() and not (root/"J0_REPORT_INDEX.json").exists():
        reused = reuse_j0(root,Path(existing).expanduser().resolve())
    for name,index_name in (("MODEL_SELECTION_REPORT.md","MATCHED_REPORT_INDEX.json"),
                             ("J0_FINAL_REPORT.md","J0_REPORT_INDEX.json")):
        base = "reused_j0/" if name == "J0_FINAL_REPORT.md" and reused else ""
        idx = root/(base+index_name)
        if idx.is_file():
            seal=read(idx)
            if any(digest(root/(base+n))!=sha for n,sha in seal["outputs"].items()):
                raise ValueError(f"Changed published report: {index_name}")
            reports.append((base+name,base+index_name))
    if not reports:
        print("No completed structure selection or J0 baseline report yet",flush=True)
        return
    pending=[x for x in ("MODEL_SELECTION_REPORT.md","J0_FINAL_REPORT.md") if x not in {Path(r[0]).name for r in reports}]
    lines=["# V2X-R 最终结构筛选与官方基线","","两条结果分别归档。"]
    if reused:
        lines.extend(["","J0 引用已完成的原始运行。来源合同与报告哈希见 [J0 复用记录](reused_j0/J0_REUSE.json)。"])
    for name,_ in reports:
        lines.extend(["",f"[{Path(name).name}]({name})","",(root/name).read_text(encoding="utf8").split("\n",1)[1].strip()])
    if pending:
        lines.extend(["","待完成的报告为 "+", ".join(pending)+"。"])
    text(root/"FINAL_REPORT.md","\n".join(lines)+"\n")
    index(root,"REPORT_INDEX.json",["FINAL_REPORT.md",*(x for pair in reports for x in pair),*reused])
