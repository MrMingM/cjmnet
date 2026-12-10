"""Read completed runs, compare matched frames, and publish research evidence."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from gspr_context_propagation_a7.evaluate import box_error, paired_false_positives
from gspr_joint_degradation_diagnostics.common import tabulate
from gspr_joint_degradation_diagnostics.scoring import count_scores
from scorw_diagnostics.core import text

from .common import GROUPS, WEATHER, checked, digest, read, score_runtime, write
from .evaluate import payload
from .training import fold


ARMS = ("00","10","01","11")
CONTRASTS = (("D1","D0"),("D2","D1"),("D3","D2"),("D3","D1"),("D3","D0"),
             ("D2","D2/off"),("D3","D3/off"),("D3","D3/shared"),("D3","D3/soft"),("D3","D3/mask11"))


def verify_shared(rows):
    for a,b in combinations(rows,2):
        x,y = rows[a],rows[b]
        if any(x[0]["initial"][k]!=y[0]["initial"][k] for k in ("native","rng_before","rng_after")):
            raise ValueError(f"{a}/{b} official initial parameters or RNG differ")
        for left,right in zip(x,y):
            if left["input_sha"]!=right["input_sha"]:
                raise ValueError(f"{a}/{b} received different data/order at epoch {left['epoch']}")
            if a!="D0" and b!="D0" and left["logical_stage"]<=3:
                keys=("native","gspr")
                if any(left[k]!=right[k] or left["initial"][k]!=right["initial"][k] for k in keys):
                    raise ValueError(f"{a}/{b} Stage A common parameters or running statistics differ")
                if left["smoke"].get("first_heads") != right["smoke"].get("first_heads"):
                    raise ValueError(f"{a}/{b} Stage A initial head values differ")
                if left["smoke"].get("stage_a_updates") != right["smoke"].get("stage_a_updates"):
                    raise ValueError(f"{a}/{b} Stage A common weights or buffers differ after a smoke update")
        if {a,b}=={"D2","D3"} and x[0]["initial"]["extras"]!=y[0]["initial"]["extras"]:
            raise ValueError("D2/D3 extra parameter initialization differs")


def fairness(root):
    smoke = {j:read(root/"smoke"/j/"TRAINING_HISTORY.json") for j in GROUPS if checked(root/"smoke"/j)}
    verify_shared(smoke)
    for a,b in combinations([j for j in smoke if j!="D0"],2):
        for w in WEATHER:
            paths=[root/"evaluation"/j/"01"/"smoke"/w for j in (a,b)]
            if not all(checked(p) for p in paths):
                raise ValueError(f"Missing sealed weather smoke for {a}/{b}")
            for r in sorted((paths[0]/"frames").glob("*.json.gz")):
                x,y=payload(r),payload(paths[1]/"frames"/r.name)
                if x["key"]["input"]!=y["key"]["input"] or x["payload"]["arms"]!=y["payload"]["arms"]:
                    raise ValueError(f"{a}/{b} Stage A decoded smoke predictions differ: {w}/{r.name}")
    audit=dict(groups=list(smoke),pair_checks=len(list(combinations(smoke,2))),
               initial={j:r[0]["initial"] for j,r in smoke.items()})
    write(root/"SHARED_INITIALIZATION_AUDIT.json",audit)
    print(f"PASS smoke fairness for {list(smoke)}", flush=True)


def read_scope(root,job,scope,w,indices,validation_keys):
    folder=root/"evaluation"/job/"20"/scope/w
    seal=checked(folder)
    if not seal:
        return None
    rows=[]
    request=read(folder/"CONTRACT.json")["request"]
    if request["indices"]!=indices or request["scope"]!=scope or request["weather"]!=w:
        raise ValueError(f"Unexpected analysis cohort: {folder}")
    for i in indices:
        record=payload(folder/f"frames/{i:04d}.json.gz")
        if record["key"]["contract"]!=seal["contract"] or record["payload"]["frame"]!=validation_keys[i]:
            raise ValueError(f"Frame receipt identity differs: {folder}/{i}")
        rows.append(record["payload"]|{"index":i,"input_sha":record["key"]["input"]})
    return dict(rows=rows,scores=read(folder/"METRICS.json")["scores"],seal=digest(folder/"COMPLETE.json"))


def groups(root,info,scope):
    indices=list(range(info["config"]["validation_frames"])) if scope=="full20" else info["pilot"]
    jobs=GROUPS if scope=="full20" else ("D3",)
    result={}
    for j in jobs:
        found={w:read_scope(root,j,scope,w,indices,info["validation_keys"]) for w in WEATHER}
        result[j]={w:r for w,r in found.items() if r is not None}
    return {j:r for j,r in result.items() if r}


def arm_rows(cached,w,cohort=None):
    shared = {}
    for job, weather in cached.items():
        if w not in weather:
            continue
        for r in weather[w]["rows"]:
            if cohort is not None and r["index"] not in cohort:
                continue
            index = r["index"]
            out = shared.setdefault(index,dict(index=index,frame=r["frame"],arms={},choices={},
                                               input_sha=r["input_sha"],targets=r.get("targets")))
            if (r["frame"]!=out["frame"] or r["input_sha"]!=out["input_sha"]
                    or r.get("targets")!=out["targets"]):
                raise ValueError(f"Unmatched detector inputs at {w}/{index}")
            out["arms"].update({job if k=="full" else f"{job}/{k}":v for k,v in r["arms"].items()})
            if "target_choices" in r:
                out["choices"][job]=r["target_choices"]
    return [shared[i] for i in sorted(shared)]


def paired_pilot(full,fixed,weather,indices):
    pilot=arm_rows(full,weather,set(indices))
    by_index={row["index"]:row for row in pilot}
    for row in arm_rows(fixed,weather):
        baseline=by_index.get(row["index"])
        if (baseline is None or "D3" not in baseline["arms"] or baseline["frame"]!=row["frame"]
                or baseline["input_sha"]!=row["input_sha"]):
            raise ValueError(f"D3 fixed-combination replay input differs from full evaluation: {weather}/{row['index']}")
        baseline["arms"].update(row["arms"])
    return pilot


def score(rows,arm):
    return count_scores([{"matches":r["arms"][arm]["fixed"]} for r in rows],True)["0.7"]


def at_budget(rows,arm,budget):
    unique_score=defaultdict(lambda:[0,0])
    gt=0
    for row in rows:
        v=row["arms"][arm]["fixed"]["0.7"]
        gt+=v["gt"]
        for s,t,f in zip(v["score"],v["tp"],v["fp"],strict=True):
            unique_score[s][0]+=t
            unique_score[s][1]+=f
    tp=fp=0
    for s in sorted(unique_score,reverse=True):
        t,f=unique_score[s]
        if fp+f>budget:
            break
        tp+=t
        fp+=f
    return tp/gt if gt else None


def compare(rows,info,w,left,right,scope):
    pair=[row for row in rows if left in row["arms"] and right in row["arms"]]
    if not pair:
        return None,[],[]
    by_scene=defaultdict(list)
    for row in pair:
        by_scene[row["frame"][0]].append(row)
    ref,arm=(score(pair,m) for m in (left,right))
    provenance=dict(scope=scope,weather=w,comparison=f"{right}-{left}")
    scenes=[]
    for scene,cohort in sorted(by_scene.items()):
        a,b=(score(cohort,m) for m in (left,right))
        delta=100*(b["ap"]-a["ap"]) if a["ap"] is not None and b["ap"] is not None else None
        scenes.append(provenance|dict(scene=scene,frames=len(cohort),GT=a["GT"],ap70_delta_pp=delta,
                       ap70_baseline=a["ap"],ap70_variant=b["ap"]))
    values=np.asarray([r["ap70_delta_pp"] for r in scenes if r["ap70_delta_pp"] is not None])
    interval=None
    if len(values):
        rng=np.random.default_rng(info["config"]["seed"])
        samples=rng.choice(values,size=(10000,len(values)),replace=True).mean(axis=1)
        interval=np.quantile(samples,[.025,.975]).tolist()
    counts=Counter()
    strata=defaultdict(Counter)
    location=[[],[]]
    paired_location=[[],[]]
    for row in pair:
        a,b=(row["arms"][m] for m in (left,right))
        matches=[{str(p["object_id"]):p for p in r["fixed"]["0.7"]["pairs"]} for r in (a,b)]
        ai,bi=(set(m) for m in matches)
        fp=paired_false_positives(a|{"matches":a["fixed"]},b|{"matches":b["fixed"]})
        counts.update(new_correct=len(bi-ai),lost_correct=len(ai-bi),new_fp=fp["new"],removed_fp=fp["removed"])
        target={str(g["object_id"]):np.asarray(g["corners"]) for g in info["fixed_gt"][row["index"]]}
        for side,(pred,found) in enumerate(zip((a,b),matches,strict=True)):
            for k,p in found.items():
                err=box_error(np.asarray(pred["boxes"][p["prediction_index"]]),target[k])
                vec=[err["center_error_m"],*err["size_error_m"],err["yaw_error_deg"]]
                location[side].append(vec)
                if k in ai&bi:
                    paired_location[side].append(vec)
        for obs in row["targets"] or ():
            k=obs["id"]
            route=row["choices"].get(right,{}).get(k,{})
            for vehicle,select in (("ego",slice(0,1)),("neighbor",slice(1,None)),("all",slice(None))):
                l,r=(sum(obs[m][select]) for m in ("lidar","radar"))
                state="both" if l and r else "lidar_only" if l else "radar_only" if r else "neither"
                distance=int(np.searchsorted((20,40,60,100),obs["distance"],side="right"))
                lc=int(np.searchsorted((1,5,21,101),l,side="right"))
                rc=int(np.searchsorted((1,5,21,101),r,side="right"))
                for column,value in (("modality",state),("distance_m",("0–20","20–40","40–60","60–100","100+")[distance]),
                                     ("lidar_points",("0","1–4","5–20","21–100","101+")[lc]),
                                     ("radar_points",("0","1–4","5–20","21–100","101+")[rc])):
                    cell=strata[(vehicle,column,value)]
                    cell.update(GT=1,base_hits=int(k in ai),hits=int(k in bi),recovered=int(k in bi-ai),lost=int(k in ai-bi))
                    cell.update(f"{name}_{ARMS[selection]}" for name,selection in route.items())
    def errors(rows):
        return np.mean(rows,axis=0).tolist() if rows else None

    delta=100*(arm["ap"]-ref["ap"]) if arm["ap"] is not None and ref["ap"] is not None else None
    summary=provenance|dict(frames=len(pair),pooled_ap70_delta_pp=delta,scene_mean_pp=float(values.mean()) if len(values) else None,
         scene_low95_pp=interval[0] if interval else None,scene_high95_pp=interval[1] if interval else None,
         base_AP70=ref["ap"],variant_AP70=arm["ap"],base_TP=ref["TP"],variant_TP=arm["TP"],
         base_FP=ref["FP"],variant_FP=arm["FP"],base_FN=ref["FN"],variant_FN=arm["FN"],
         **dict(counts),fp_budget=ref["FP"],base_recall_at_budget=at_budget(pair,left,ref["FP"]),
         variant_recall_at_budget=at_budget(pair,right,ref["FP"]),base_geometry_error=errors(location[0]),
         variant_geometry_error=errors(location[1]),paired_base_geometry_error=errors(paired_location[0]),
         paired_variant_geometry_error=errors(paired_location[1]),common_detections=len(paired_location[0]))
    target_rows=[provenance|dict(vehicle=v,bin_type=c,bin=k,**counts,
                         **{f"{name}_{arm}":counts[f"{name}_{arm}"] for name in ("cls","reg") for arm in ARMS
                            if f"{name}_{arm}" not in counts},
                         base_recall=counts["base_hits"]/counts["GT"],variant_recall=counts["hits"]/counts["GT"])
                 for (v,c,k),counts in sorted(strata.items())]
    return summary,scenes,target_rows


def utility_tables(data):
    routing,utility,interactions,regret,divergence,occupancy=[],[],[],[],[],[]
    for job,weather in data.items():
        for w,record in weather.items():
            total={}
            for row in record["rows"]:
                if "utility" in row:
                    fold(total,row["utility"])
            if not total:
                continue
            for task in ("cls","reg"):
                r=total[task]
                key=dict(job=job,weather=w,task=task)
                n=r["n"]
                for i,k in enumerate(ARMS):
                    eligible=r["eligible"][i]
                    routing.append(key|dict(combo=k,active=n,legal=eligible,best=r["best"][i],chosen=r["selected"][i],
                        mean_probability=r["probability"][i]/n if n else None,
                        mean_target_probability=r["target_probability"][i]/n if n else None,
                        mean_candidate_loss=r["candidate_loss"][i]/eligible if eligible else None))
                utility.append(key|dict(active=n,correct=r["correct"],negative=r["negative_choice"],
                    missed_positive=r["missed_positive"],any_gain=r["any_gain"],above_cost=r["passed_threshold"],
                    mean_best=r["best_utility"]/n if n else None,mean_selected=r["combined_utility"]/n if n else None,
                    **total["composition"]))
                for name,val in r["interaction_groups"].items():
                    interactions.append(key|dict(stratum=name,**val))
                for name,val in r["correction_by_occupancy"].items():
                    occupancy.append(key|dict(stratum=name,**val,mean_l2=val["l2_sum"]/val["cells"] if val["cells"] else None))
                for policy,value in (("learned",r["regret"]),*r["counterfactual_regret"].items()):
                    regret.append(key|dict(policy=policy,active=n,sum=value,mean=value/n if n else None))
            divergence.append(dict(job=job,weather=w,**total["divergence"]))
    return dict(ROUTING_DISTRIBUTION=routing,COUNTERFACTUAL_UTILITY_REPORT=utility,TASK_INTERACTION_REPORT=interactions,
                UTILITY_REGRET_REPORT=regret,TASK_PREFERENCE_DIVERGENCE=divergence,RESIDUAL_OCCUPANCY_REPORT=occupancy)


def decision(main,mechanism,cfg,complete,fair):
    mean={}
    for right,left in CONTRASTS:
        name=f"{right}-{left}"
        weather={x["weather"]:x["pooled_ap70_delta_pp"] for x in main if x["comparison"]==name}
        mean[name]=dict(per_weather_pp=weather,weather_mean_pp=(weather["fog"]+weather["snow"])/2
             if all(weather.get(w) is not None for w in ("fog","snow")) else None)
    def gain(key,minimum):
        n=mean[key]["weather_mean_pp"]
        return n is not None and n>=minimum

    d3=mean["D3-D1"]["per_weather_pp"]
    d32=mean["D3-D2"]["per_weather_pp"]
    active=[r for r in mechanism["COUNTERFACTUAL_UTILITY_REPORT"] if r["job"]=="D3" and r["weather"]!="clean"]
    reg=[r for r in mechanism["UTILITY_REGRET_REPORT"] if r["job"]=="D3" and r["weather"]!="clean"]
    def regret(policy):
        return sum(r["sum"] for r in reg if r["policy"]==policy)

    flags=dict(gspr=gain("D1-D0",1e-12),shared_gain=gain("D2-D1",1e-12),
        independent_vs_d1=gain("D3-D1",cfg["weather_gain_pp"]),
        independent_vs_d2=gain("D3-D2",cfg["independent_gain_pp"]),
        bypass_inference=gain("D3-D3/off",1e-12),independent_inference=gain("D3-D3/shared",1e-12),
        within_weather_risk=all(v.get(w) is not None and v[w]>=-cfg["weather_risk_pp"] for v in (d3,d32) for w in WEATHER))
    if not complete or not fair:
        finding="partial_or_unmatched"
    elif all(flags[k] for k in ("independent_vs_d1","independent_vs_d2","bypass_inference","independent_inference","within_weather_risk")):
        finding="independent_route_supported_for_followup"
    elif flags["shared_gain"] and not flags["independent_vs_d2"]:
        finding="shared_route_only"
    elif gain("D3-D1",1e-12) and not flags["bypass_inference"]:
        finding="training_contribution_unresolved_at_inference"
    elif active and not sum(r["above_cost"] for r in active):
        finding="no_candidate_above_cost"
    elif active and regret("learned")>=regret("00"):
        finding="router_failed_to_improve_regret_over_00"
    else:
        finding="thresholds_not_met_review_task_preferences_and_target_strata"
    return dict(finding=finding,comparisons=mean,checks=flags,complete=complete,matched_training=fair,
                third_innovation="not_tested",seed=cfg["seed"],geometry_error_columns=["center_m","length_m","width_m","height_m","yaw_deg"])


def report(root,info):
    full=groups(root,info,"full20")
    fixed=groups(root,info,"fixed20")
    histories={j:read(root/"train"/j/"TRAINING_HISTORY.json") for j in GROUPS if checked(root/"train"/j)}
    smoke={j:read(root/"smoke"/j/"TRAINING_HISTORY.json") for j in GROUPS if checked(root/"smoke"/j)}
    pilot_scores=[]
    for j in histories:
        for epoch in info["config"]["pilot_epochs"]:
            for w in WEATHER:
                folder=root/"evaluation"/j/f"{epoch:02d}"/"pilot"/w
                if checked(folder):
                    pilot_scores.extend(dict(job=j,epoch=epoch,**r) for r in read(folder/"METRICS.json")["scores"])
    verify_shared(histories)
    ap=[dict(job=j,epoch=20,**r) for d in (full,fixed) for j,weather in d.items()
        for item in weather.values() for r in item["scores"]]
    contrasts,scenes,strata=[],[],[]
    for w in WEATHER:
        all_rows=arm_rows(full,w)
        pilot=paired_pilot(full,fixed,w,info["pilot"])
        for scope,rows,orders in (("full20",all_rows,CONTRASTS),("fixed20",pilot,tuple(("D3",f"D3/{k}") for k in ARMS))):
            for right,left in orders:
                summary,scene,target=compare(rows,info,w,left,right,scope)
                if summary:
                    contrasts.append(summary)
                    scenes.extend(scene)
                    strata.extend(target)
    mechanism=utility_tables(full)
    tables=dict(FULL_VAL_AP_COMPARISON=[r for r in ap if r["scope"]=="full20"],
        PILOT_AP_COMPARISON=pilot_scores+[r for r in ap if r["scope"]=="fixed20"],SCENE_COMPARISON=scenes,
        TARGET_STRATIFIED_COMPARISON=strata,PAIRED_DETECTION_COMPARISON=contrasts,
        FROZEN_INTERVENTION_REPORT=[r for r in contrasts if "/" in r["comparison"]],**mechanism)
    for name,rows in tables.items():
        tabulate(root/f"{name}.csv",rows)
    docs={k:{j:read(root/stage/j/k) for j in source}
          for k,stage,source in (("SMOKE_TEST_REPORT.json","smoke",smoke),("LOSS_EQUIVALENCE_REPORT.json","smoke",smoke),
          ("GRADIENT_PATH_REPORT.json","smoke",smoke),("BYPASS_GRADIENT_REPORT.json","train",histories),
          ("MEMORY_RUNTIME_REPORT.json","train",histories))}
    docs["TRAINING_HISTORY.json"]=histories
    docs["MEMORY_RUNTIME_REPORT.json"]={"train":docs["MEMORY_RUNTIME_REPORT.json"],
                                       "smoke":{j:read(root/"smoke"/j/"MEMORY_RUNTIME_REPORT.json") for j in smoke}}
    assessed=decision([r for r in contrasts if r["scope"]=="full20"],mechanism,info["config"],
                      set(full)==set(GROUPS) and all(set(data)==set(WEATHER) for data in full.values())
                      and set(fixed.get("D3",{}))==set(WEATHER),set(histories)==set(GROUPS))
    modules,_=score_runtime(info["paths"]["runtime"])
    docs["RESEARCH_DECISION.json"]=assessed
    docs["SCORING_RUNTIME.json"]=modules
    for name,value in docs.items():
        write(root/name,value)
    lines=["# V2X-R 双模态条件任务效用","",
        f"四组第 20 轮对比完整性为 `{assessed['complete']}`，训练配对核对为 `{assessed['matched_training']}`。",
        f"阶段判断为 `{assessed['finding']}`，每组使用同一个预设训练种子。","",
        "| 对比 | 晴天 | 雾天 | 雪天 | 恶劣天气平均 |","|---|---:|---:|---:|---:|"]
    def pp(v):
        return "待测" if v is None else f"{v:+.3f}"

    for key,result in assessed["comparisons"].items():
        lines.append("| "+" | ".join([key,*(pp(result["per_weather_pp"].get(w)) for w in WEATHER),
                                      pp(result["weather_mean_pp"])])+" |")
    lines.extend(["","差值以固定晴天真值的 AP70 百分点计，按官方顺序逐帧累积。场景表给出六个场景的差值及等权场景重采样区间。",
        "目标表按自车、邻车和全车拆分。雷达框内点属于几何观测，可能包含杂波和多径。固定误检预算使用相同分数阈值规则扫描，并保留同分并列。",
        "候选效用使用离线真值计算。该数据只用于诊断选择遗憾。冻结软路由对照衡量现有权重的软推理表现。新跨车融合机制尚未评测。",""])
    text(root/"RESULTS.md","\n".join(lines))
    files=[*docs,*(f"{k}.csv" for k in tables),"RESULTS.md","RUN_CONTRACT.json","DATA_IDENTITY.json",
           "POINT_LABEL_AUDIT.json","SOURCE_SHA256.json","SHARED_INITIALIZATION_AUDIT.json"]
    write(root/"REPORT_INDEX.json",dict(files={k:digest(root/k) for k in files if (root/k).is_file()},
        full20={j:{w:r["seal"] for w,r in items.items()} for j,items in full.items()},
        fixed20={j:{w:r["seal"] for w,r in items.items()} for j,items in fixed.items()}))
    print(f"PASS report {root/'RESULTS.md'} full20={list(full)}",flush=True)
