"""Frozen inference and hashed frame reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import torch

from v2xr_radar_source_audit.run import (
    F0, WEIGHT, WEATHERS, import_runtime, loader, preflight, read, reference, sha, write,
)
from v2xr_radar_source_audit.interventions import capture, ego_mask, require

from .design import balanced_sample, conditions, describe, mask_radar, real_voxel_points, revoxel, screen_indices

HERE=Path(__file__).resolve().parent
C1=Path("/data/cjm/datasets/logs/v2xr-radar-source-audit-v1")
SMOKE=tuple(range(12))


def identity(out):
    (out/"frozen").mkdir(exist_ok=True)
    preflight(out/"frozen")
    c=read(C1/"COMPLETE.json")
    require(c["status"]=="complete" and sha(C1/"INPUT_IDENTITY.json")==c["input"],"Invalid C1 archive")
    for g,h in c["lanes"].items():
        require(sha(C1/"full"/g/"COMPLETE.json")==h,f"C1 lane manifest {g}")
    root=out/"IDENTITY.json"
    data=dict(frozen=sha(out/"frozen"/"INPUT_IDENTITY.json"),c1=sha(C1/"COMPLETE.json"),
              code={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".md",".py",".sh")})
    if root.exists():
        require(read(root)==data,"D4 source/input identity changed")
    else:
        write(root,data)
    return sha(root)


def norm_stats(pred, fixed):
    from v2xr_radar_gspr_complement_audit.usage import gt
    st, hit, fp=gt(pred,fixed,True)
    return dict(F={str(k):v for k,v in st.items()}, hits=hit[.7],fp=fp[.7])


def compare(got, old, got_st, old_st, key):
    from v2xr_radar_gspr_complement_audit.collect import baseline_check
    err=baseline_check(got,dict(prediction_boxes=old["boxes"],prediction_is_none=old["none"],
                                scores=old["scores"]),False,key)
    require(all({k:v for k,v in a.items() if k!="score"}==
                {k:v for k,v in old_st["F"][t].items() if k!="score"}
                for t,a in got_st["F"].items()), f"Official matching differs {key}")
    require({k:v["prediction"] for k,v in got_st["hits"].items()}==
            {k:v["prediction"] for k,v in old_st["hits"].items()},f"Target identity differs {key}")
    return err


def accept_cache(path,binding):
    marker=path.with_suffix(".sha256.json")
    if not marker.exists():
        return False
    require(read(marker)=={"binding":binding,"sha256":sha(path)},f"Invalid frame cache {path}")
    return True


def panel(out, stage, weather, binding):
    run=import_runtime()
    from context import load
    from opencood.tools.train_utils import to_device
    from v2xr_lr1.lr1_model import sensor_origins
    from v2xr_radar_gspr_complement_audit.collect import detector_payload
    from v2xr_radar_gspr_complement_audit.multicar_radar import audit_tags
    from v2xr_radar_gspr_complement_audit.observations import checked_radar
    from v2xr_weather_l012.data import tensor_digest

    torch.set_num_threads(1)
    require(torch.version.hip and torch.cuda.device_count()==1,"D4 requires one visible HaiGuang device")
    torch.use_deterministic_algorithms(True,warn_only=True)
    warnings.filterwarnings("error",message=r".*does not have a deterministic implementation.*")
    warnings.filterwarnings("default",message=r"^_histc_cuda does not have a deterministic implementation",
                            module=r"^gspr_ggca\.modules$")
    model, cfg, digest=load(run,"F0")
    require(digest==WEIGHT and not model.ra_on and not model.rb_on,"Wrong frozen detector")
    model=model.eval().requires_grad_(False).to("cuda:0")
    state=tensor_digest(model.state_dict())
    rng=torch.get_rng_state()
    frozen=read(out/"frozen"/"INPUT_IDENTITY.json")
    ds,_=run.build(cfg,condition=weather,visualize=True)
    require(len(ds)==829 and ds.native.proj_first,"Wrong data split or coordinate convention")
    pp=ds.native.post_processor
    require(float(pp.params["target_args"]["score_threshold"])==.2,"Native threshold changed")
    prep=ds.native.pre_processor
    selected=set(SMOKE) if stage=="smoke" else screen_indices(ds.keys) if stage=="screen" else set(range(829))
    work=out/stage/weather
    work.mkdir(parents=True,exist_ok=True)
    paths={i:work/f"{i:04d}.json" for i in sorted(selected)}
    todo={i for i,p in paths.items() if not accept_cache(p,binding)}
    c1_manifest={g:read(C1/"full"/g/"COMPLETE.json")["files"] for g in "ABCD"}
    torch.set_rng_state(rng)
    if todo:
        pipe=loader(ds,list(range(max(todo)+1)),weather,"validate",False)
        pipe.collate_fn=audit_tags(ds)
        for i,batch in enumerate(pipe):
            if i not in todo:
                continue
            obs,reg,d2=reference(weather,i,frozen["d2_contract"])
            require(list(ds.keys[i])==obs["key"],"Historical frame key changed")
            src=batch["ego"]
            signatures={s:tensor_digest(src["processed_"+s]) for s in ("lidar","radar")}
            require(signatures==d2["inputs"],f"Voxel inputs differ {weather}/{i}")
            raw=checked_radar(batch)
            require(raw["projected"]==obs["radar"]["projected"] and raw["voxel_points"]==obs["radar"]["voxel_points"],
                    f"Per-vehicle Radar observation differs {weather}/{i}")
            agents, files=map(list,zip(*batch["audit_agents"]))
            flags=ego_mask(src["record_len"],src["ego_flag"]).tolist()
            require(len(agents)==len(flags)==raw["cars"]==len(set(agents))==len(set(files)),"Source identity mismatch")
            file_rel=f"{weather}/{i:04d}.json"
            ca=C1/"full"/"A"/file_rel
            require(sha(ca)==c1_manifest["A"][file_rel],"C1 A archive changed")
            a=read(ca)
            gt_hash=hashlib.sha256(json.dumps([obs["fixed"],obs["native"]],sort_keys=True).encode()).hexdigest()
            require(a["vehicle_ids"]==agents and a["vehicle_radar_files"]==files and a["key"]==obs["key"]
                    and a["gt_sha"]==gt_hash and a["ego_flags"]==flags and a["inputs"]==signatures,
                    "C1 source order or truth mismatch")
            ego=to_device(src,"cuda:0")
            n=len(flags)
            points=real_voxel_points(src["processed_radar"],n)
            modes,pair=conditions(agents,list(map(len,points)),flags.index(True))
            boxes=np.asarray([x["box"] for x in obs["fixed"]],np.float32).reshape(-1,7)
            origins=sensor_origins(ego,torch.float32,"cpu").numpy()
            geom=describe(boxes,src["projected_radar"][0],origins,pair)
            lidar=a["point_counts"]["A"]["lidar"][0]
            require(all(sum(x["points"])==reg[j,9] and sum(lidar[j])==reg[j,0]
                        for j,x in enumerate(geom)),"Target evidence mismatches archived counts")
            cache, bev_reference={}, {}
            reference_lidar=None
            smoke=stage=="smoke"

            def forward(feed,label):
                nonlocal reference_lidar
                coords=feed["processed_radar"]["voxel_coords"][:,0].long().unique()
                with capture(model,feed,"A",smoke) as trace:
                    output=model(feed)
                require(all(torch.isfinite(v).all().item() for v in output.values()),"Nonfinite detection heads")
                if reference_lidar is None:
                    reference_lidar=trace["lidar_bev"]
                require(trace["lidar_bev"]==reference_lidar,"Radar intervention changed LiDAR")
                trace["nonempty_slots"]=coords.tolist()
                if smoke:
                    trace["head_hash"]=tensor_digest(output)
                pred=detector_payload(pp,ego,output)
                stats=norm_stats(pred,obs["fixed"])
                return dict(pred=pred,metrics=stats,trace=trace)

            with torch.inference_mode():
                for mode, slots in modes.items():
                    occupied=tuple(s for s in slots if len(points[s]))
                    key="mask:"+",".join(map(str,occupied))
                    if key not in cache:
                        feed=mask_radar(ego,slots)
                        got=forward(feed,mode)
                        require(got["trace"]["nonempty_slots"]==list(occupied),f"Radar residual or lost source {mode}")
                        cache[key]=got
                    bev_reference[mode]=key
                r0=cache[bev_reference["R0"]]
                old=d2["predictions"]["R0"]
                checks={"R0":compare(r0["pred"],old,r0["metrics"],norm_stats(old,obs["fixed"]),
                                     (weather,i,"D2-R0"))}
                if smoke:
                    for mode,g in (("R0","A"),("R1","D"),("R2","B"),("R3","C")):
                        path=C1/"full"/g/file_rel
                        require(sha(path)==c1_manifest[g][file_rel],"C1 control cache changed")
                        ref=read(path)["modes"][g]
                        got=cache[bev_reference[mode]]
                        checks[mode+"_C1"]=compare(got["pred"],ref["pred"],got["metrics"],ref["metrics"],
                                                  (weather,i,mode,g))
                    restored=forward(ego,"restored")
                    require(restored["trace"]["head_hash"]==r0["trace"]["head_hash"]
                            and restored["pred"]==r0["pred"],"R0 restoration differs")
                    checks["restored_bitwise"]=True
                ctrl=None
                if stage in ("smoke","full") and pair is not None:
                    sampled=balanced_sample(points,pair,20261116+i)
                    ctrl=dict(status="too_few_points")
                    if sampled is not None:
                        one,two,budget=sampled
                        rr=[revoxel(prep,src["processed_radar"],x) for x in (one,two)]
                        retained=[x[1] for x in rr]
                        ctrl=dict(status="native_point_budget_mismatch", budget=budget, retained=retained)
                        a0,b0=pair
                        if retained==[{a0:budget},{a0:budget//2,b0:budget//2}]:
                            ctrl["status"]="matched"
                            for label,(radar,_) in zip(("eq1","eq2"),rr,strict=True):
                                key="balanced:"+label
                                cache[key]=forward(dict(ego,processed_radar=to_device(radar,"cuda:0")),label)
                                bev_reference[label]=key
                            x1,x2=[describe(boxes,real_voxel_points(x[0],n),origins,pair) for x in rr]
                            ctrl["target"]=[dict(single=u,double=v) for u,v in zip(x1,x2,strict=True)]
                for j,x in enumerate(geom):
                    x["lidar"]=lidar[j]
                    x["id"]=str(obs["fixed"][j]["object_id"])
                    x["index"]=j
                frame=dict(index=i,key=obs["key"],weather=weather,ids=agents,files=files,flags=flags,
                           pair=list(pair) if pair is not None else None,
                           radar_points=list(map(len,points)),slot_assignment=modes,
                           gt_hash=gt_hash,inputs=signatures,checks=checks,truth=geom,
                           outputs=cache,aliases=bev_reference,control=ctrl)
                path=paths[i]
                write(path,frame)
                write(path.with_suffix(".sha256.json"),dict(binding=binding,sha256=sha(path)))
                todo.remove(i)
                if smoke or i%25==0 or not todo:
                    print(stage,weather,i,"remaining",len(todo),flush=True)
                if not todo:
                    break
    require(not todo and state==tensor_digest(model.state_dict()) and not model.training,"Incomplete or unfrozen inference")
    write(work/"COMPLETE.json",dict(binding=binding,files={p.name:sha(p) for p in paths.values()}))


def main():
    from .report import report
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("init","infer","report"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("smoke","screen","full"))
    p.add_argument("--weather",choices=WEATHERS)
    args=p.parse_args()
    if args.action=="init":
        identity(args.out)
    else:
        binding=sha(args.out/"IDENTITY.json")
        if args.action=="infer":
            panel(args.out,args.stage,args.weather,binding)
        else:
            import_runtime()
            report(args.out,args.stage,binding)


if __name__=="__main__":
    main()
