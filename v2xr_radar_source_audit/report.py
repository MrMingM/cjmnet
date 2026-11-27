"""Score all protocols and paired source interventions using frozen match traces."""
from collections import Counter, defaultdict
import gzip
import json

import numpy as np

from .interventions import require
from .run import F0, GROUPS, IOU, PROTOCOLS, WEATHERS, matched_frames, read, sha, write

MODES = ("A","B","C","D","E1","E2","M")
CONTRASTS = {"A-B":("A","B"), "C-D":("C","D"), "A-C":("A","C"),
             "B-D":("B","D"), "A-D":("A","D"), "A-M":("A","M"),
             "E1-B":("E1","B"), "E2-B":("E2","B"), "E1-A":("E1","A"), "E2-A":("E2","A")}
INTERACTION = "interaction"
VARS = ("ego_lidar","neighbor_lidar","ego_radar","neighbor_radar","radar_sources","distance")
ENDS = ("ap30","ap50","ap70","tp","fp")


def rate_table(rows, indices=None, protocol="F"):
    from opencood.utils.eval_utils_opv2v import calculate_ap

    if indices is not None:
        rows = [rows[i] for i in indices]
    result = {}
    for t in IOU:
        key = str(t)
        values = [r["metrics"][protocol][key] for r in rows]
        stat = {k:[x for a in values for x in a[k]] for k in ("tp","fp","score")}
        stat["gt"] = sum(a["gt"] for a in values)
        tp,fp = sum(stat["tp"]),sum(stat["fp"])
        result[key] = dict(ap=calculate_ap({t:stat},t,False)[0] if stat["gt"] else None,
                           tp=tp,fp=fp,fn=stat["gt"]-tp,gt=stat["gt"])
    result["none"] = sum(r["pred"]["none"] for r in rows)
    return result


def vector(rows, indices=None):
    r=rate_table(rows,indices)
    return np.asarray([r[str(t)]["ap"] for t in IOU]+[r["0.7"]["tp"],r["0.7"]["fp"]],float)


def bootstrap(data, scenes):
    draws=300
    groups=defaultdict(list)
    for i,s in enumerate(scenes):
        groups[s].append(i)
    blocks=[[np.array(k[i:i+16]) for i in range(0,len(k),16)] for k in groups.values()]
    effect={}
    for name,modes in {**CONTRASTS,INTERACTION:("A","B","C","D")}.items():
        ids=np.asarray([i for i in range(len(scenes)) if all("pred" in data[m][i] for m in modes)])
        if not len(ids):
            effect[name]=dict(n=0)
            continue
        keep=set(ids)
        def contrast(sample):
            r=[vector(data[m],sample) for m in modes]
            return r[0]-r[1] if len(r)==2 else r[0]-r[1]-r[2]+r[3]
        full=contrast(ids)
        per_scene={s:contrast([i for i in v if i in keep]).tolist()
                   for s,v in groups.items() if any(i in keep for i in v)}
        local_rng=np.random.default_rng(20261115)
        samples=[]
        for _ in range(draws):
            sample=[int(i) for b in blocks for j in local_rng.integers(len(b),size=len(b))
                    for i in b[j] if i in keep]
            if sample:
                samples.append(contrast(sample))
        intervals={}
        for k, x in zip(ENDS,np.asarray(samples).T,strict=True):
            valid=x[np.isfinite(x)]
            intervals[k]=np.quantile(valid,(.025,.975)).tolist() if len(valid) else None
        def serial(a):
            return [float(x) if np.isfinite(x) else None for x in a]
        effect[name]=dict(n=len(ids), means=dict(zip(ENDS,serial(full),strict=True)),
                          confidence95=intervals, scenes={s:dict(zip(ENDS,serial(v),strict=True))
                                                          for s,v in per_scene.items()},
                          scenes_positive_tp=sum(v[3]>0 for v in per_scene.values()),
                          draws=draws, block_size=16)
    return effect


def new_fps(a,b):
    from collect import iou_matrix
    ai,bi=a["metrics"]["fp"],b["metrics"]["fp"]
    ab=np.asarray(a["pred"]["boxes"],np.float32).reshape(-1,8,3)[ai]
    bb=np.asarray(b["pred"]["boxes"],np.float32).reshape(-1,8,3)[bi]
    overlap=iou_matrix(ab,bb)
    ma,mb=set(),set()
    for i,j in sorted(zip(*np.where(overlap>=.5)),key=lambda ij:(-overlap[ij],*ij)):
        if i not in ma and j not in mb:
            ma.add(i)
            mb.add(j)
    return [x for i,x in enumerate(ai) if i not in ma],[x for i,x in enumerate(bi) if i not in mb]


def band(value, limits):
    return int(np.searchsorted(limits,value,side="right"))


def conditions(l,r,flags,distance):
    ego=flags.index(True)
    le, re=l[ego],r[ego]
    return dict(ego_lidar=le,neighbor_lidar=sum(l)-le,ego_radar=re,neighbor_radar=sum(r)-re,
                radar_sources=sum(n>0 for n in r),distance=float(distance),
                lidar_total=sum(l),radar_total=sum(r),scene_cars=len(flags),
                visible_cars=sum(a>0 or b>0 for a,b in zip(l,r,strict=True)))


def categories(x):
    return {
        "ego_lidar":("0","1-5",">5")[band(x["ego_lidar"],(1,6))],
        "neighbor_lidar":int(x["neighbor_lidar"]>0),
        "ego_radar":int(x["ego_radar"]>0), "neighbor_radar":int(x["neighbor_radar"]>0),
        "radar_sources":min(2,x["radar_sources"]),
        "distance":("0-30","30-60","60+")[band(x["distance"],(30,60))],
    }


def target_table(records):
    counts=defaultdict(Counter)
    for row in records:
        cat=categories(row)
        keys=["all",f"scene/{row['scene']}"]+[f"{k}/{v}" for k,v in cat.items()]
        if cat["ego_lidar"]=="0" and cat["neighbor_radar"]:
            keys+=["ego_lidar_zero_neighbor_radar",
                   f"ego_lidar_zero_neighbor_radar/neighbor_lidar_{cat['neighbor_lidar']}"]
        for name,(hi,lo) in CONTRASTS.items():
            a,b=row["hit"].get(hi),row["hit"].get(lo)
            if a is None or b is None:
                continue
            for sub in keys:
                counts[f"{name}/{sub}"].update(n=1, restored=int(a and not b),
                                               lost=int(b and not a), both=int(a and b),
                                               missed=int(not a and not b))
    return counts


def adjusted(rows):
    # Explicit common support. Equal contribution from each side within a bin;
    # weight bins by the smaller side to limit sparse/extrapolated comparisons.
    def compare(first,second):
        cells=defaultdict(lambda:[[],[]])
        for x in rows:
            if not (first(x) or second(x)):
                continue
            group=int(second(x))
            key=(x["scene"],band(x["distance"],(30,60)),band(x["lidar_total"],(1,6,21,81)),
                 band(x["radar_total"],(1,3,6,15,40)),x["scene_cars"],x["visible_cars"])
            cells[key][group].append([int(x["hit"]["A"]),int(x["hit"]["A"])-int(x["hit"]["B"]),
                                      int(x["hit"]["C"])-int(x["hit"]["D"])])
        all_counts=[sum(len(x[i]) for x in cells.values()) for i in (0,1)]
        common=[(k,a,b) for k,(a,b) in cells.items() if a and b]
        balance=[min(len(a),len(b)) for _,a,b in common]
        results=[np.mean(b,axis=0)-np.mean(a,axis=0) for _,a,b in common]
        return dict(before=all_counts,common_bins=len(common),scenes=sorted({k[0] for k,_,_ in common}),
                    retained=[sum(len(x[i]) for x in common) for i in (1,2)],
                    rates_difference=dict(zip(("A_recall","A-B","C-D"),
                                               np.average(results,axis=0,weights=balance).tolist(),strict=True))
                                     if common else None)
    return dict(multiple_vs_one=compare(lambda x:x["radar_sources"]==1,lambda x:x["radar_sources"]>=2),
                neighbor_vs_ego_single=compare(
                    lambda x:x["radar_sources"]==1 and not x["neighbor_radar"],
                    lambda x:x["radar_sources"]==1 and bool(x["neighbor_radar"])))


def weather_data(sample, targets_out, frames_out, smoke=False):
    from opencood.utils.box_utils import corner_to_center

    metrics={m:[] for m in MODES}
    scenes=[]
    targets=[]
    fp_groups=defaultdict(Counter)
    for a,pack in sample:
        scene=a["key"][0]
        scenes.append(scene)
        runs={m:r for lane in pack for m,r in lane["modes"].items()}
        for m,x in runs.items():
            metrics[m].append(x)
        points={m:v for lane in pack for m,v in lane["point_counts"].items()}
        require(all(v["lidar"][0]==points["A"]["lidar"][0] and v["radar"][0]==points["A"]["radar"][0]
                    for v in points.values()),"Per-target source counts changed across variants")
        obs_l,obs_r=(points["A"][s][0] for s in ("lidar","radar"))
        # Fixed box distance is recorded in each frame at collection.
        prefix=dict(weather=a["weather"],scene=scene,index=a["index"],timestamp=a["key"][1])
        for j, oid in enumerate(a["fixed_ids"]):
            evidence=conditions(obs_l[j],obs_r[j],a["ego_flags"],a["target_distance"][j])
            hit={m:(oid in x["metrics"]["hits"] if "metrics" in x else None) for m,x in runs.items()}
            row=dict(**prefix,id=oid,**evidence,hit=hit)
            targets.append(row)
            targets_out.write(json.dumps(row,allow_nan=False)+"\n")
        frame={}
        for name,(high,low) in CONTRASTS.items():
            if "metrics" not in runs[high] or "metrics" not in runs[low]:
                continue
            hh,ll=runs[high]["metrics"],runs[low]["metrics"]
            restored=sorted(hh["hits"].keys()-ll["hits"].keys())
            lost=sorted(ll["hits"].keys()-hh["hits"].keys())
            fp_added,fp_removed=new_fps(runs[high],runs[low])
            frame[name]=dict(restored=restored,lost=lost,fp_added=fp_added,fp_removed=fp_removed,
                             tp_delta=len(restored)-len(lost),fp_delta=len(fp_added)-len(fp_removed))
            for mode, idxs, side in ((high,fp_added,"new"),(low,fp_removed,"gone")):
                fp_groups[name]["all/"+side]+=len(idxs)
                fp_groups[name][f"scene/{scene}/{side}"]+=len(idxs)
                if mode not in points:
                    continue
                l,r=(points[mode][s][2] for s in ("lidar","radar"))
                corners=np.asarray(runs[mode]["pred"]["boxes"],np.float32).reshape(-1,8,3)[idxs]
                boxes=corner_to_center(corners,order="hwl")
                source=[]
                for i,b in zip(idxs,boxes,strict=True):
                    x=conditions(l[i],r[i],a["ego_flags"],np.linalg.norm(b[:2]))
                    source.append(dict(prediction_index=i,**x))
                    for key,v in categories(x).items():
                        fp_groups[name][f"{key}/{v}/{side}"]+=1
                    if not x["ego_lidar"] and x["neighbor_radar"]:
                        fp_groups[name]["ego_lidar_zero_neighbor_radar/"+side]+=1
                frame[name][side+"_fp_observation"]=source
        frame[INTERACTION]={k:frame["A-B"][k]-frame["C-D"][k] for k in ("tp_delta","fp_delta")}
        frames_out.write(json.dumps(dict(**prefix,contrasts=frame),allow_nan=False)+"\n")
    hist=read(F0/"final_evaluation/summary.json")["results"][sample[0][0]["weather"]]
    full={m:{p:rate_table([x for x in rows if "pred" in x],protocol=p) for p in PROTOCOLS}
          for m,rows in metrics.items()}
    for p in (() if smoke else PROTOCOLS):
        for t in IOU:
            result=full["A"][p][str(t)]
            old=hist["matches"][p][str(t)]
            require(all(result[k]==old[k] for k in ("tp","fp","fn","gt"))
                    and abs(result["ap"]-hist["AP"][p][f"ap{int(100*t)}"])<=.0002,
                    f"A differs from historical F0 report {p}/{t}")
    scene_tables={}
    for s in sorted(set(scenes)):
        idx=[i for i,k in enumerate(scenes) if k==s]
        scene_tables[s]=dict(frames=len(idx),models={m:{p:rate_table([rows[i] for i in idx if "pred" in rows[i]],protocol=p)
                                                     for p in PROTOCOLS} for m,rows in metrics.items()})
    return dict(totals=full,frames={m:sum("pred" in r for r in rows) for m,rows in metrics.items()},
                scenes=scene_tables,contrasts=bootstrap(metrics,scenes),targets=target_table(targets),
                false_positives=fp_groups,controlled=adjusted(targets))


def lines(name, headline, header=None):
    result=[f"# {name}","",headline,""]
    return result + ([] if header is None else [header,"|"+"|".join("---" for _ in header.strip("|").split("|"))+"|"])


def render(out, all_rows):
    result=lines("C1 冻结 F0 · 三天气评测","AP 为百分比。正确匹配 / 误检 / 漏检采用 IoU 0.7。E1/E2 仅报告等点数且保留来源的可配对帧。",
                 "| 天气 | 场景 | 组 | 协议 | 帧 | AP30 / AP50 / AP70 | 匹配 / 误检 / 漏检 | 真值 | None |")
    contribution=lines("邻车与主车雷达的条件贡献",
                       "区间由场景内连续 16 帧配对重采样 300 次得到，仅描述本次六个场景内部波动。AP 沿用历史官方统计顺序，差分之差只作描述。",
                       "| 天气 | 对照 | 有效帧 | AP30 / AP50 / AP70 差（百分点） | AP70 区间（百分点） | 净匹配（区间） | 净误检（区间） | 正向场景 |")
    detail=lines("逐目标与误检分层",
                 "恢复 / 丢失按同一帧的固定真值身份。新增 / 消失误检按框重叠做一对一空间配对。完整分组和逐场景见 RESULTS.json。",
                 "| 天气 | 对照 | 子组 | 目标 | 恢复 / 丢失 | 新增 / 消失误检（总计） |")
    for weather,d in all_rows.items():
        tables={"全体":dict(models=d["totals"],frames=829),**d["scenes"]}
        for scene,v in tables.items():
            for m,pairs in v["models"].items():
                for p,st in pairs.items():
                    ap=" / ".join("—" if st[str(t)]["ap"] is None else f"{100*st[str(t)]['ap']:.3f}" for t in IOU)
                    t=st["0.7"]
                    n=d["frames"][m] if scene=="全体" else v["frames"] if not m.startswith("E") else "等点数子集"
                    result.append(f"|{weather}|{scene}|{m}|{p}|{n}|{ap}|{t['tp']} / {t['fp']} / {t['fn']}|{t['gt']}|{st['none']}|")
        for name,h in d["contrasts"].items():
            if h["n"]==0:
                contribution.append(f"|{weather}|{name}|0|—|—|—|—|—|")
                continue
            a=h["means"]
            ci=h["confidence95"]
            def show(k,scale):
                v=ci[k]
                return "—" if v is None else f"[{v[0]*scale:+.3f}, {v[1]*scale:+.3f}]"
            ap=" / ".join(f"{100*a[k]:+.3f}" if a[k] is not None else "—" for k in ENDS[:3])
            contribution.append(f"|{weather}|{name}|{h['n']}|{ap}|{show('ap70',100)}|"
                                f"{a['tp']:+.0f} ({show('tp',1)})|{a['fp']:+.0f} ({show('fp',1)})|"
                                f"{h['scenes_positive_tp']}/{len(h['scenes'])}|")
            if name!=INTERACTION:
                ff=d["false_positives"][name]
                for g in ("all","ego_lidar_zero_neighbor_radar","neighbor_lidar/1","radar_sources/1","radar_sources/2"):
                    v=d["targets"].get(f"{name}/{g}",Counter())
                    detail.append(f"|{weather}|{name}|{g}|{v['n']}|{v['restored']} / {v['lost']}|"
                                  f"{str(ff['all/new'])+' / '+str(ff['all/gone']) if g=='all' else '见 JSON'}|")
    detail += ["","同场景、距离、两类点数和现场及可见车辆数的共同支持比较见下表。数值为右组减左组，以两组较小样本数加权。","",
               "| 天气 | 对照 | 共同支持保留 / 原始样本数 | 场景数 | F0 召回差 / 邻车净匹配率差（A−B / C−D） |",
               "|---|---|---|---:|---|"]
    for w,d in all_rows.items():
        for name,g in d["controlled"].items():
            delta=" / ".join(f"{v:+.4f}" for v in g["rates_difference"].values()) if g["rates_difference"] else "—"
            detail.append(f"|{w}|{name}|{g['retained']} / {g['before']}|{len(g['scenes'])}|{delta}|")
    adverse=[all_rows[w] for w in ("fog","snow")]
    def stable(d,name):
        e=d["contrasts"][name]
        ci=e["confidence95"]["ap70"]
        return e["means"]["tp"]>0 and ci is not None and ci[0]>0 and e["scenes_positive_tp"]>=4
    dependency=all(stable(d,m) for d in adverse for m in ("A-B","C-D"))
    controls=all(d["contrasts"][m]["n"] and d["contrasts"][m]["means"]["tp"]>0
                 for d in adverse for m in ("E1-B","E2-B","A-M"))
    def opportunity(d):
        e=d["targets"].get("A-B/ego_lidar_zero_neighbor_radar",Counter())
        m=d["controlled"]["neighbor_vs_ego_single"]["rates_difference"]
        return e["restored"]>e["lost"] and m is not None and m["A-B"]>0
    support=all(opportunity(d) for d in adverse)
    cost=any(d["contrasts"][m]["means"]["tp"]>0 and
             d["contrasts"][m]["means"]["fp"]>=d["contrasts"][m]["means"]["tp"]
             for d in adverse for m in ("A-B","C-D"))
    if cost and dependency:
        status="B · 先验证正负结果能否区分"
    elif dependency and controls and support:
        status="C · 可以继续验证 F0 的利用程度"
    else:
        status="A · 当前证据不足以进入模块设计"
    assessment=lines("科研判定",f"**{status}**")
    assessment += [f"- 两种恶劣天气均满足预注册条件依赖门槛：{dependency}。",
                   f"- 等点数和空间错配均支持位置来源解释：{controls}。",
                   f"- LiDAR 无点重点分组和共同支持调整均为正：{support}。",
                   f"- 至少一个恶劣天气的误检代价达到预设门槛：{cost}。",
                   "- 实际可核实的匹配、漏检和误检及场景方向见同目录三份报告。",
                   "- 置零、随机删点和镜像测量冻结模型对输入的依赖。随机删点会改变局部密度，镜像会改变场景几何关系。当前对照不足以证明传感器信息不可替代。",
                   "- 本轮无部署干预或可恢复收益上界，无法判定 F0 已充分利用，故不赋予 D。"]
    for name,rows in zip(("RESULTS","SOURCE_CONTRIBUTION","TARGET_ANALYSIS","SCIENTIFIC_ASSESSMENT"),
                         (result,contribution,detail,assessment),strict=True):
        path=out/f"{name}.md"
        temp=path.with_suffix(".tmp")
        temp.write_text("\n".join(rows)+"\n",encoding="utf8")
        temp.replace(path)


def report(out, stage):
    require(stage=="full","Reports require the full frozen panel")
    all_frames=defaultdict(list)
    for item in matched_frames(out,stage):
        all_frames[item[0]["weather"]].append(item)
    require(tuple(all_frames)==WEATHERS and all(len(v)==829 for v in all_frames.values()),
            "Three-weather formal inventory differs")
    files=("TARGET_TRANSITIONS.jsonl.gz","FRAME_DIFFERENCES.jsonl.gz")
    tmp=[out/(f+".tmp") for f in files]
    with gzip.open(tmp[0],"wt",encoding="utf8") as a,gzip.open(tmp[1],"wt",encoding="utf8") as b:
        results={}
        for w in WEATHERS:
            print("REPORT",w,flush=True)
            results[w]=weather_data(all_frames[w],a,b)
    for p,f in zip(tmp,files,strict=True):
        p.replace(out/f)
    write(out/"RESULTS.json",results)
    render(out,results)
    names=(*files,"RESULTS.json","RESULTS.md","SOURCE_CONTRIBUTION.md","TARGET_ANALYSIS.md","SCIENTIFIC_ASSESSMENT.md")
    write(out/"COMPLETE.json",dict(status="complete",input=sha(out/"INPUT_IDENTITY.json"),
                                   lanes={g:sha(out/"full"/g/"COMPLETE.json") for g in GROUPS},
                                   artifacts={n:sha(out/n) for n in names}))
    print("COMPLETE_RADAR_SOURCE_AUDIT",flush=True)
