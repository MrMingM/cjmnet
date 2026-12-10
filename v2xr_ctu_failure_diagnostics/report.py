"""Generate paired detection and mechanism reports from sealed frozen outputs."""
from collections import Counter, defaultdict
import csv
import io

import numpy as np

from gspr_context_propagation_a7.evaluate import ap_stats, box_error, overlap_xy
from scorw_diagnostics.core import text
from v2xr_conditional_task_utility.evaluate import payload

from .common import JOBS, WEATHER, checked, digest, read, require, write
from .point_audit import DISTANCES, HIST_STEPS, hit_ids
from .scan_report import Scan


def csv_file(folder,name,rows):
    stream=io.StringIO()
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text(folder/name,stream.getvalue())


def add(total,row):
    for k,v in row.items():
        if isinstance(v,dict):
            add(total.setdefault(k,{}),v)
        elif isinstance(v,list):
            series=total.setdefault(k,[0]*len(v))
            for i,x in enumerate(v):
                series[i]+=x
        else:
            total[k]=total.get(k,0)+v


def rounded_q(h,i):
    n=sum(h.values())
    if not n:
        return None
    need=(n-1)*i
    running=0
    for k,v in sorted(h.items()):
        running+=v
        if running>need:
            return k
    raise ValueError("Histogram count differs")


class PointTables:
    def __init__(self):
        self.items=defaultdict(dict)
        self.overlap=Counter()
        self.transforms=Counter()
        self.maxima=Counter()

    def observe(self,detail):
        for table in ("point","pfn","coord","recenter"):
            for r in detail[table]:
                key=json_key(r["key"])
                acc=self.items[table].setdefault(key,{})
                for kind,v in r["metrics"].items():
                    q=acc.setdefault(kind,dict(n=0,sum=0.,hist=Counter()))
                    q["n"]+=v["n"]
                    q["sum"]+=v["sum"]
                    q["hist"].update(dict(v.get("hist",())))
        self.overlap.update(detail["overlap"])
        for r in detail["transforms"]:
            self.transforms.update(matrices=1,physical_slots=r["physical_slots"])
            for k in ("raw_xyz_max_m","roundtrip_max_m"):
                self.maxima[k]=max(self.maxima[k],r[k])

    def finish(self,weather):
        out=defaultdict(list)
        for table,d in self.items.items():
            for key,metrics in sorted(d.items()):
                main=dict(weather=weather,**dict(key))
                for m,v in metrics.items():
                    step=HIST_STEPS.get(m)
                    qs={}
                    if step is not None:
                        for p in (10,50,90):
                            q=rounded_q(v["hist"],p/100)
                            qs[f"p{p}"]=(q*step if q is not None else None)
                    out[table].append(main|dict(metric=m,n=v["n"],mean=v["sum"]/v["n"] if v["n"] else None,**qs))
                if table=="pfn":
                    for stage in ("linear","bn","relu","pool"):
                        b,u=(metrics.get(f"{k}_{stage}_l2",{}) for k in ("base","unit"))
                        if b and u:
                            out[table].append(main|dict(metric=f"{stage}_base_over_unit",
                                  n=b["n"],mean=b["sum"]/u["sum"] if u["sum"] else None))
        for name,n in sorted(self.overlap.items()):
            out["overlap"].append(dict(weather=weather,category_pair=name,pillars=n))
        if self.transforms:
            out["matrix"].append(dict(weather=weather,**self.transforms,**self.maxima))
        for p in ("1","2","3-5","6-20","21+"):
            for dist in DISTANCES:
                for version,table,metric in (("original","point","bn"),("original","point","u"),
                                             ("sensor","coord","bn"),("sensor","coord","u")):
                    pair=[dict(group="known_slots",source=k,points=p,axis="sensor_point_3d",distance=dist)
                          for k in ("retained","added")]
                    field=metric if version=="original" else "sensor_"+metric
                    r,a=[self.items[table].get(json_key(q),{}).get(field,{}).get("hist",{}) for q in pair]
                    pos,neg=sum(a.values()),sum(r.values())
                    lower=0
                    credits=0
                    for k in sorted(set(r)|set(a)):
                        credits+=a.get(k,0)*(lower+.5*r.get(k,0))
                        lower+=r.get(k,0)
                    out["separation"].append(dict(weather=weather,points=p,distance=dist,metric=metric,coordinates=version,
                       retained=neg,added=pos,auroc_high_means_added=credits/(pos*neg) if pos and neg else None))
        return out


def json_key(d):
    return tuple(sorted(d.items()))


def false_indices(arm):
    hits={p["prediction_index"] for p in arm["fixed"]["0.7"]["pairs"]}
    return [int(i) for i in np.argsort(-np.asarray(arm["scores"])) if i not in hits]


def paired_fp(base,alt):
    a,b=false_indices(base),false_indices(alt)
    coords=np.asarray(base["boxes"],dtype=np.float32).reshape(-1,8,3)
    boxes=np.asarray(alt["boxes"],dtype=np.float32).reshape(-1,8,3)
    open_=list(a)
    new=[]
    for j in b:
        iou=overlap_xy(coords[open_,:4,:2],boxes[j,:4,:2])
        if len(iou) and iou.max()>=.7:
            open_.pop(int(iou.argmax()))
        else:
            new.append(j)
    return set(new),set(open_)


def pairs_for(job,names):
    base={"E1":"Learned","E2":"Bias00","E3":"D0","E4":"Base"}[job]
    pairs=[(base,n) for n in names if n!=base]
    if job=="E1":
        pairs.extend((k,"OracleIndependentZeroCost") for k in ("Fixed00","OracleSharedZeroCost","OracleIndependentCost015"))
        pairs.extend(("Fixed00",k) for k in ("OracleClsOnly","OracleRegOnly"))
    return pairs


def score(rows):
    result=ap_stats(rows,.7)
    return result["ap"]


def scene_report(frames,base,arm,seed):
    names=sorted(set(k for k,_,_ in frames))
    result=[]
    for scene in names:
        s=[(a,b) for name,a,b in frames if name==scene]
        a,b=(score([v[i] for v in s]) for i in (0,1))
        result.append(dict(scene=scene,frames=len(s),GT=sum(x["gt"] for x,_ in s),
                           delta_pp=100*(b-a) if a is not None and b is not None else None))
    x=np.asarray([r["delta_pp"] for r in result if r["delta_pp"] is not None])
    lower,upper=(np.quantile(np.random.default_rng(seed).choice(x,(10000,len(x)),replace=True).mean(1),[.025,.975])
                 if len(x) else (None,None))
    return result,dict(scene_equal_mean_pp=float(x.mean()) if len(x) else None,scene_low95_pp=lower,
                       scene_high95_pp=upper,positive_scenes=int((x>0).sum()),active_scenes=len(x))


def target_strata(obs):
    d_m=obs["distance"]
    yield "distance_m",DISTANCES[int(np.searchsorted((20,40,60,100),d_m,side="right"))]
    if d_m<40:
        yield "distance_m","0-40"
    if d_m>=60:
        yield "distance_m","60+"
    for group,span in (("ego",slice(0,1)),("neighbor",slice(1,None)),("all",slice(None))):
        l=int(sum(obs["lidar"][span])>0)
        r=int(sum(obs["radar"][span])>0)
        yield "observed_"+group,("neither","radar_only","lidar_only","both")[2*l+r]


class Detection:
    def __init__(self,job,weather,arms,seed):
        self.job,self.weather,self.seed=job,weather,seed
        self.effects={k:Counter() for k in pairs_for(job,arms)}
        self.cohorts=defaultdict(list)
        self.strata=defaultdict(Counter)
        self.noise=defaultdict(dict)

    def observe(self,item,gt):
        scene=item["frame"][0]
        arms=item["arms"]
        for arm,data in item.get("noise",{}).items():
            add(self.noise[arm],data)
        for (l,r),effect in self.effects.items():
            a,b=arms[l],arms[r]
            af,bf=a["fixed"]["0.7"],b["fixed"]["0.7"]
            self.cohorts[l,r].append((scene,{k:af[k] for k in ("gt","tp","fp")},{k:bf[k] for k in ("gt","tp","fp")}))
            i,j=hit_ids(a),hit_ids(b)
            effect.update(new_correct=len(j-i),lost_correct=len(i-j),tp_base=len(i),tp_arm=len(j))
            if self.job=="E4":
                new,gone=paired_fp(a,b)
                noise=item["noise_fp"]
                if len(new)-len(gone)!=sum(bf["fp"])-sum(af["fp"]):
                    raise ValueError("Paired false positives do not reconcile")
                effect.update(new_fp=len(new),removed_fp=len(gone),
                              new_fp_overlap_noise=len(new&set(noise[r])),removed_fp_overlap_noise=len(gone&set(noise[l])),
                              base_fp_overlap_noise=len(noise[l]),variant_fp_overlap_noise=len(noise[r]))
                past=set(item["historical_d0_hits"])-i
                effect.update(historical_D1_lost=len(past),historical_D1_recovered=len(j&past))
                common=i&j
                targets={str(g["object_id"]):np.asarray(g["corners"]) for g in gt}
                for prefix,x in (("base",a),("variant",b)):
                    for match in x["fixed"]["0.7"]["pairs"]:
                        oid=str(match["object_id"])
                        if oid not in common:
                            continue
                        d=box_error(np.asarray(x["boxes"][match["prediction_index"]]),targets[oid])
                        effect.update({f"{prefix}_center_m":d["center_error_m"],f"{prefix}_yaw_deg":d["yaw_error_deg"],
                                       **{f"{prefix}_{k}_m":z for k,z in zip(("length","width","height"),d["size_error_m"],strict=True)}})
                effect["common_geometry_n"]+=len(common)
            if self.job in ("E1","E4"):
                for obj in item["targets"]:
                    k=obj["id"]
                    for grouping,binning in target_strata(obj):
                        specialized=self.strata[l,r,grouping,binning]
                        specialized.update(gt=1,base_tp=k in i,tp=k in j,recovered=k in j-i,lost=k in i-j)
                        if self.job=="E4":
                            specialized.update(historical_D1_lost=k in past,historical_D1_recovered=k in j&past)

    def finish(self,baseline_metrics):
        contrasts,scenes,st,noise=[],[],[],[]
        for (l,r),values in self.effects.items():
            key=dict(job=self.job,weather=self.weather,base=l,arm=r)
            measured,frac=scene_report(self.cohorts[l,r],l,r,self.seed)
            scenes.extend(key|s for s in measured)
            f=baseline_metrics[l]
            g=baseline_metrics[r]
            out=key|dict(base_AP70=f["ap"],AP70=g["ap"],delta_pp=100*(g["ap"]-f["ap"]),
                         base_FP=f["FP"],FP=g["FP"],base_FN=f["FN"],FN=g["FN"],**frac)|dict(values)
            if self.job=="E4":
                n=values["historical_D1_lost"]
                restore=values["historical_D1_recovered"]
                out["historical_D1_recovery_rate"]=restore/n if n else None
                out["original_D1_loss_rate"]=values["lost_correct"]/values["tp_base"] if values["tp_base"] else None
                n=values["common_geometry_n"]
                for k in values:
                    if k.endswith(("_m","_deg")):
                        out[k+"_mean"]=out.pop(k)/n if n else None
            contrasts.append(out)
        for (l,r,kind,value),v in sorted(self.strata.items()):
            n=v.get("historical_D1_lost",0)
            st.append(dict(job=self.job,weather=self.weather,base=l,arm=r,group=kind,bin=value,**v,
                           historical_D1_recovery_rate=v["historical_D1_recovered"]/n if n else None))
        for arm,populations in self.noise.items():
            for label,data in populations.items():
                base=data["base_pool"]
                edit=data["pool"]
                n=base["n"]
                noise.append(dict(weather=self.weather,arm=arm,group=label,pillars=n,
                                  base_norm=base["sum"]/n if n else None,norm=edit["sum"]/n if n else None,
                                  ratio=edit["sum"]/base["sum"] if base["sum"] else None,
                                  zero_fraction=data["zero"]["sum"]/n if n else None,
                                  base_zero_fraction=data["base_zero"]["sum"]/n if n else None))
        return contrasts,scenes,st,noise


def ap_by(metrics):
    return {r["arm"]:r for r in metrics if r["protocol"]=="F" and r["iou"]=="0.7"}


def use_metric(rows,scores,kind):
    key="cost" if kind=="Cost" else "beta"
    scale=100 if kind=="Cost" else 10
    width=3 if kind=="Cost" else 2
    return [r|{f"F_{v}":n for v,n in scores[f"{kind}{round(r[key]*scale):0{width}d}"].items()
                if v in ("ap","TP","FP","FN")} for r in rows]


def replay_weather(folder,job,w,info):
    mark=checked(folder)
    if not mark:
        raise ValueError(f"Completed job is missing weather results: {folder}")
    met=read(folder/"METRICS.json")
    score_map=ap_by(met["scores"])
    rows=Detection(job,w,score_map,info["config"]["seed"])
    points=PointTables() if job=="E3" else None
    scan=Scan() if job=="E2" else None
    route={}
    clipped=Counter()
    ema=None
    for i in range(len(info["validation_keys"])):
        key=f"frames/{i:04d}.json.gz"
        row=payload(folder/key)
        x=row["payload"]
        if row["key"]["contract"]!=mark["contract"] or x["frame"]!=info["validation_keys"][i] or x["index"]!=i:
            raise ValueError(f"Misaligned frame in report: {folder/key}")
        rows.observe(x,info["fixed_gt"][i])
        if points is not None:
            points.observe(payload(folder/f"detail/{i:04d}.json.gz"))
        if job in ("E1","E2"):
            m=x["mechanism"]
            add(route,m["choices"])
            clipped.update(m.get("shared_clipped_choice_difference",{}))
            got={k:m[k] for k in ("ema","ema_floor","floor_applied")}
            if ema is None:
                ema=got
            elif ema!=got:
                raise ValueError("Frozen EMA differs across frames")
        if scan is not None:
            scan.collect(folder/f"utility/{i:04d}.npz")
    scan_tables=scan.finish(w,route,ema) if scan is not None else ([],[],[])
    cost,bias,rank=scan_tables
    if scan is not None:
        cost,bias=use_metric(cost,score_map,"Cost"),use_metric(bias,score_map,"Bias")
    return met,rows.finish(score_map),points.finish(w) if points else {},route,dict(clipped),(cost,bias,rank),ema


def avg_weather(ap,job,arm):
    lookup={(r["job"],r["weather"],r["arm"]):r["ap"] for r in ap if r["protocol"]=="F" and r["iou"]=="0.7"}
    v=[lookup.get((job,w,arm)) for w in ("fog","snow")]
    return 50*sum(v) if None not in v else None


def decision(ap,contrasts,targets,point,noise,cost,bias,rank,coord):
    d={}
    e1={k:avg_weather(ap,"E1",k) for k in ("Learned","Fixed00","OracleIndependentZeroCost",
                                          "OracleSharedZeroCost","OracleIndependentCost015","OracleClsOnly","OracleRegOnly")}
    if e1["Fixed00"] is not None:
        x=e1["OracleIndependentZeroCost"]-e1["Fixed00"]
        category="stop_current_output_bypass_priority" if x<.8 else "limited_potential" if x<1.5 else "study_utility_training"
        d["E1"]=dict(screen=category,oracle_vs_fixed00_pp=x,oracle_vs_learned_pp=e1["OracleIndependentZeroCost"]-e1["Learned"],
                     independent_vs_shared_pp=e1["OracleIndependentZeroCost"]-e1["OracleSharedZeroCost"],
                     zero_vs_cost015_pp=e1["OracleIndependentZeroCost"]-e1["OracleIndependentCost015"],
                     cls_only_vs_00_pp=e1["OracleClsOnly"]-e1["Fixed00"],reg_only_vs_00_pp=e1["OracleRegOnly"]-e1["Fixed00"])
    if cost:
        d["E2"]=dict(cost0_minus_cost015_pp=avg_weather(ap,"E2","Cost000")-avg_weather(ap,"E2","Cost015"),
            opportunity=[r for r in cost if r["cost"] in (0.,.15) and r["population"]=="positive" and r["weather"]!="clean"],
            discrimination=[r for r in rank if r["cost"]==.15 and r["population"]=="positive" and r["weather"]!="clean"],
            best_observed_bias=[dict(beta=b,weather_mean=avg_weather(ap,"E2",f"Bias{round(b*10):02d}"),
             regret_no_higher_than_00=all(r["regret"]<=r["regret_00"] for r in bias if r["beta"]==b and
                         r["cost"]==.15 and r["population"]=="all" and r["weather"]!="clean"))
                                for b in sorted({r["beta"] for r in bias})])
        z=e1["Fixed00"]
        if z is not None:
            d["E2"]["bias_exceeds_00_with_no_higher_regret"]=any(
                r["weather_mean"]>z and r["regret_no_higher_than_00"] for r in d["E2"]["best_observed_bias"])
    if point:
        p=[r for r in point["pfn"] if r["group"]=="lost_D0_D1" and r["source"]=="retained"
           and r["axis"]=="sensor_point_3d" and r["distance"] in ("60-100","100+") and r["points"] in ("1","2")
           and r["metric"]=="pool_base_over_unit" and r["mean"] is not None]
        q=[r for r in point["separation"] if r["points"] in ("1","2") and r["distance"] in ("60-100","100+")
           and r["auroc_high_means_added"] is not None]
        changes=[r for r in coord if r["group"]=="known_slots" and r["source"]=="retained" and r["axis"]=="sensor_point_3d"
                 and r["metric"] in ("abs_range_error","abs_elevation_error","delta_r","delta_br","delta_bn","delta_u")]
        d["E3"]=dict(far_sparse_lost_pool_ratio=p,noise_separation=q,
                     retained_coordinate_change=changes)
    if noise:
        effects=[]
        for arm in dict.fromkeys(r["arm"] for r in contrasts if r["job"]=="E4"):
            m={r["weather"]:r for r in contrasts if r["job"]=="E4" and r["arm"]==arm}
            ns={r["weather"]:r["ratio"] for r in noise if r["arm"]==arm and r["group"]=="pure_added"}
            far={r["weather"]:r["tp"]-r["base_tp"] for r in targets
                 if r["arm"]==arm and r["group"]=="distance_m" and r["bin"]=="60-100"}
            effects.append(dict(arm=arm,AP70_delta_pp={w:v["delta_pp"] for w,v in m.items()},far_60_100_net_tp=far,
                d0_reference_recovered={w:v["historical_D1_recovered"] for w,v in m.items()},
                base_hit_loss={w:v["lost_correct"] for w,v in m.items()},pure_noise_pfn_ratio=ns,
                net_fp={w:v["new_fp"]-v["removed_fp"] for w,v in m.items()},
                fp_noise_overlap_delta={w:v["new_fp_overlap_noise"]-v["removed_fp_overlap_noise"] for w,v in m.items()}))
        d["E4"]=effects
    return d


def render(dec):
    out=["# D 系列失效归因与 GSPR 稀疏观测保护","",
         "各组使用封存的第 20 轮权重和固定的双模态晴天真值。所有对照均为冻结诊断。",""]
    if "E1" in dec:
        r=dec["E1"]
        out.extend(["## 旁路候选和任务独立性","",
            f"雾雪平均 AP70 上，独立零代价理想选择比固定 00 高 {r['oracle_vs_fixed00_pp']:+.3f} 个百分点，"
            f"比学习路由高 {r['oracle_vs_learned_pp']:+.3f}，比共享理想选择高 {r['independent_vs_shared_pp']:+.3f}。"
            f"去掉 0.15 后相对原代价理想选择的差值为 {r['zero_vs_cost015_pp']:+.3f} 个百分点。",
            f"分类和回归分别单独理想选择相对 00 的效果是 {r['cls_only_vs_00_pp']:+.3f}、{r['reg_only_vs_00_pp']:+.3f} 个百分点。",
            {"stop_current_output_bypass_priority":"理想选择收益低于 0.8 个百分点，当前输出旁路暂缓优先开发。",
             "limited_potential":"理想选择收益在 0.8 至 1.5 个百分点之间，结合误检和场景稳定性判断。",
             "study_utility_training":"理想选择收益达到 1.5 个百分点，值得继续核查效用监督和可预测性。"}[r["screen"]],
            "理想选择需要真值，用于归因，不能部署。它优化逐格损失，AP70 的严格数学上限仍未知。",""])
    if "E2" in dec:
        r=dec["E2"]
        out.extend(["## 代价和决策偏置","",
            f"原截断公式下，代价 0 相对 0.15 的冻结理想选择雾雪平均差为 {r['cost0_minus_cost015_pp']:+.3f} 个百分点。"])
        pairs={(x["weather"],x["task"],x["cost"]):x for x in r["opportunity"]}
        for w in ("fog","snow"):
            for task in ("cls","reg"):
                l,h=(pairs[w,task,c] for c in (0.,.15))
                name="分类" if task=="cls" else "回归"
                out.append(f"{w} 的正目标{name}格中，代价由 0 改为 0.15 时有正净效用的格数由 {l['net_positive']} 降为 {h['net_positive']}（共 {h['n']} 格）。")
        flag=r.get("bias_exceeds_00_with_no_higher_regret")
        if flag is not None:
            out.append("至少有一个扫描偏置同时改善固定 00 的天气成绩且未提高遗憾。" if flag else
                       "扫描范围内，没有同时改善固定 00 天气成绩且保持遗憾不升的偏置。")
        out.extend(["偏置只改变当前权重的决策门槛。重新训练并改变损失代价的效果仍待验证。",""])
    if "E3" in dec:
        out.extend(["## 稀疏回波、填充槽和传感器坐标",""])
        r=dec["E3"]
        pool=[x for x in r["far_sparse_lost_pool_ratio"] if x["n"]]
        q=[x["mean"] for x in pool]
        out.append(f"D0 检出且 D1 丢失目标的远距 1–2 点柱中，原乘权与单位乘权的池化范数比为 {min(q):.3f} 至 {max(q):.3f}（有值的分层）。" if q else
                   "D0 检出且 D1 丢失目标的远距 1–2 点柱中，当前归档缺少可比较的范数比。")
        for k,name in (("bn","噪声信念"),("u","不确定度")):
            by_scope={s:[x for x in r["noise_separation"] if x["metric"]==k and x["coordinates"]==s]
                      for s in ("original","sensor")}
            key=lambda x:(x["weather"],x["points"],x["distance"])
            base={key(x):x["auroc_high_means_added"] for x in by_scope["original"]}
            changed=[x["auroc_high_means_added"]-base[key(x)] for x in by_scope["sensor"] if key(x) in base]
            if base:
                out.append(f"远距稀疏格以{name}区分添加与保留回波的分层曲线下面积为 {min(base.values()):.3f} 至 {max(base.values()):.3f}（高值判为添加，随机水平 0.5）。")
            if changed:
                out.append(f"改用实际采集传感器坐标后，{name}在相同分层的面积变化为 {min(changed):+.3f} 至 {max(changed):+.3f}。")
        out.extend(["详表同时记录填充槽夺取池化通道、实际柱心残差和逆变换校验。特征幅度差需要与检测恢复配对，才能支持误杀解释。",""])
    if "E4" in dec:
        out.extend(["## 保幅与坐标干预","",
            "| 对照 | 晴 AP70 差 | 雾 AP70 差 | 雪 AP70 差 | 60–100 米净检出（晴/雾/雪） | 净误检（晴/雾/雪） |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for x in dec["E4"]:
            out.append("| "+" | ".join([x["arm"],*(f"{x['AP70_delta_pp'][w]:+.3f}" for w in WEATHER),
                      " / ".join(f"{x['far_60_100_net_tp'].get(w,0):+d}" for w in WEATHER),
                      " / ".join(f"{x['net_fp'][w]:+d}" for w in WEATHER)])+" |")
        good=[x["arm"] for x in dec["E4"] if x["arm"] in ("EvidenceCappedPeak","NonNoiseRetention","SparseEvidenceRetention")
              and all(v>=0 for v in x["AP70_delta_pp"].values()) and any(v>0 for v in x["far_60_100_net_tp"].values())
              and all(v<=0 for v in x["net_fp"].values()) and all(v<=1 for v in x["pure_noise_pfn_ratio"].values() if v is not None)]
        out.extend(["","满足三天气 AP70 不降、存在远距净恢复且本次误检和纯噪声响应均不增的保幅组为 "+
                    ("、".join(good) if good else "无")+"。这一保守筛选同时保留全部单项读数。",
                    "传感器坐标的整体干预与仅乘权干预分别列出。该坐标修正会改变冻结 GSPR 的输入分布，重新训练效果仍待验证。",
                    "误检与纯天气格的重叠只表示空间关联。",""])
    if set(dec)!={"E1","E2","E3","E4"}:
        out.extend(["当前只有部分任务完成。其余问题留待对应任务的封存结果。",""])
    return "\n".join(out)


def report(root,old,info):
    from v2xr_conditional_task_utility.common import score_runtime

    score_runtime(info["paths"]["runtime"])
    tables=defaultdict(list)
    all_ap,contrasts,scenes,noise=[],[],[],[]
    auditors={k:{} for k in ("BASELINE_REPLAY_AUDIT","FROZEN_WEIGHT_AUDIT","MEMORY_RUNTIME_REPORT")}
    e3=defaultdict(list)
    cost,bias,rank=[],[],[]
    contract={}
    for j in JOBS:
        scope=root/j/"run"
        if not checked(scope):
            continue
        contract[j]=read(root/j/"preflight/RUN_CONTRACT.json")
        for k in auditors:
            auditors[k][j]=read(scope/f"{k}.json")
        if j=="E4":
            # Historical D0 membership is valid on this job independently of the E3 worker.
            auditors["BASELINE_REPLAY_AUDIT"][j]["D0"]="sha-verified per-frame historical reference"
        for w in WEATHER:
            met,(cr,sr,targets,no),pd,route,clip,sw,ema=replay_weather(scope/w,j,w,info)
            ap=[dict(job=j,**r) for r in met["scores"]]
            all_ap.extend(ap)
            contrasts.extend(cr)
            scenes.extend(sr)
            noise.extend(no)
            if j=="E1":
                tables["E1_ORACLE_AP"].extend(ap)
                tables["E1_TASK_CONTRAST"].extend(cr)
                tables["E1_TARGET_STRATIFIED"].extend(targets)
                for name,v in route.items():
                    for task in ("cls","reg"):
                        for population,bins in v[task].items():
                            tables["E1_SELECTION_DISTRIBUTION"].append(dict(weather=w,arm=name,task=task,
                              population=population,**dict(zip(("00","10","01","11"),bins,strict=True)),
                              different_at_positive=v["different_at_positive"],different_all=v["different_all"],
                              clipped_shared_difference=clip.get(task) if name=="OracleSharedZeroCost" else None))
            elif j=="E2":
                a,b,c=sw
                cost.extend(a)
                bias.extend(b)
                rank.extend(c)
                tables["E2_DETECTION_AP"].extend(ap)
            elif j=="E3":
                for k,v in pd.items():
                    e3[k].extend(v)
                tables["E3_BASELINE_AP"].extend(ap)
            elif j=="E4":
                tables["E4_AP_COMPARISON"].extend(ap)
                tables["E4_TARGET_STRATIFIED"].extend(targets)
                tables["E4_PAIRED_COMPARISON"].extend(cr)
    if not contract:
        raise ValueError("No completed full E tasks are available for reporting")
    if cost:
        tables.update(E2_COST_SWEEP=cost,E2_LOGIT_BIAS_SWEEP=bias,E2_UTILITY_PREDICTABILITY=rank)
    if e3:
        tables.update(E3_POINT_EVIDENCE=e3["point"],E3_PFN_ACTIVATION=e3["pfn"],E3_SENSOR_COORDINATE_AUDIT=e3["coord"],
                      E3_SENSOR_MATRIX_CHECK=e3["matrix"],E3_RECENTER_AUDIT=e3["recenter"],
                      E3_STRATA_OVERLAP=e3["overlap"],E3_NOISE_SEPARATION=e3["separation"])
    if noise:
        tables["E4_NOISE_RESPONSE"]=noise
    tables["SCENE_COMPARISON"]=scenes
    result=decision(all_ap,contrasts,tables["E4_TARGET_STRATIFIED"] if noise else [],e3,noise,cost,bias,rank,e3["coord"])
    for k,v in tables.items():
        csv_file(root,k+".csv",v)
    for k,v in auditors.items():
        write(root/f"{k}.json",v)
    write(root/"RUN_CONTRACT.json",dict(historical=str(old),jobs=contract))
    write(root/"RESEARCH_DECISION.json",result)
    text(root/"RESULTS.md",render(result))
    files=[*(k+".csv" for k in tables),*(k+".json" for k in auditors),
           "RUN_CONTRACT.json","RESEARCH_DECISION.json","RESULTS.md","SOURCE_SHA256.json"]
    write(root/"REPORT_INDEX.json",dict(complete=list(contract),files={k:digest(root/k) for k in files},
                                        scopes={j:digest(root/j/"run/COMPLETE.json") for j in contract}))
    print(f"PASS E report {root/'RESULTS.md'} completed {list(contract)}",flush=True)
