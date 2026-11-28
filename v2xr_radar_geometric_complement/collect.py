"""Shared data, exact source controls and local oracle counterfactuals."""
from collections import Counter
from pathlib import Path
import json
import os

import numpy as np
import torch

from . import geometry as g
from .io import WEATHERS, atomic, bind, commit, committed, read, require, sha
from .runtime import Runtime, compare, reference, stat, tensor_sha

SEED=20261116
SCALES=((.4,0),(.8,0),(.4,1))


def bundle(stage,weather,index,out):
    return out/"cache"/stage/weather/f"{index:04d}.json"


def npz_commit(path,binding,**data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.stem+".tmp.npz")
    np.savez_compressed(tmp,**data)
    tmp.replace(path)
    commit(path,binding)


def canonical(out,stage,index,binding,source=None,points=None,ids=None,origins=None,flags=None):
    p=out/"canonical"/stage/f"{index:04d}.npz"
    if committed(p,binding):
        with np.load(p,allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    require(source is not None,"Clean canonical input missing")
    fields={f"radar_{k}":v.numpy() for k,v in source["processed_radar"].items()}
    n=len(points)
    fields.update({f"points_{i}":x for i,x in enumerate(points)})
    fields.update(lidar=np.concatenate(source["projected_lidar"][0]),origins=origins,
                  ids=np.asarray(ids),flags=np.asarray(flags),count=np.asarray(n))
    npz_commit(p,binding,**fields)
    return fields


def cv_radar(can):
    return {k:torch.from_numpy(can["radar_"+k]) for k in ("voxel_features","voxel_coords","voxel_num_points")}


def digest_sample(sample):
    return {str(k):g.point_hash(v) for k,v in sample.items()}


def actual_radar(prep,native,sample,points_function,n):
    from v2xr_radar_independence.design import revoxel
    radar,retained=revoxel(prep,native,{k:v for k,v in sample.items() if len(v)})
    actual=points_function(radar,n)
    wanted={str(k):g.point_hash(v) for k,v in sample.items()}
    got={str(k):g.point_hash(actual[k]) for k in sample}
    require(wanted==got,"Revoxelizer did not retain exactly the requested real point multiset")
    require(all(not len(actual[k]) for k in range(n) if k not in sample),"Unexpected source survived revoxelization")
    return radar


def compatible_old(out,contract,weather,i,pair,signatures,canonical_hash,eq_geometry):
    roots=[]
    if os.environ.get("D4G_OLD_CACHE"):
        roots=[Path(os.environ["D4G_OLD_CACHE"])]
    else:
        roots=[Path("/data/new_disk/cjm_logs/v2xr-radar-independence-v1"),
               Path("/data/cjm/datasets/logs/v2xr-radar-independence-v1")]
    for root in roots:
        path=root/"full"/weather/f"{i:04d}.json"
        if not path.exists():
            continue
        if not (root/"IDENTITY.json").exists():
            continue
        identity=read(root/"IDENTITY.json")
        binding=sha(root/"IDENTITY.json")
        require(read(path.with_suffix(".sha256.json"))==dict(binding=binding,sha256=sha(path)),
                "Existing old D4 cache hash is corrupt")
        old=read(path)
        if (old.get("pair")!=list(pair) or old.get("inputs")!=signatures
                or canonical_hash!=signatures["radar"]):
            continue
        record=read(root/"frozen"/"INPUT_IDENTITY.json")
        if record["weight"]["sha256"]!=contract["weight_sha256"]:
            continue
        from .io import REUSED_PINS
        if any(identity.get("code",{}).get(k)!=v for k,v in REUSED_PINS.items()):
            continue
        control=old.get("control")
        if not control or control["status"]!="matched" or control["target"]!=eq_geometry:
            continue
        if old["inputs"]!=signatures:
            continue
        cached={k:old["outputs"][old["aliases"][k]] for k in ("eq1","eq2")}
        return cached,dict(path=str(path),sha256=sha(path))
    return None,None


def capture_frame(rt,src,obs,d2,can,agents,flags,index,weather,stage,out,binding):
    from v2xr_radar_independence.design import balanced_sample,conditions,describe,mask_radar,real_voxel_points
    from v2xr_radar_independence.report import equal_target
    from opencood.utils.box_utils import corner_to_center
    from opencood.utils import common_utils

    rt.lidar_hash=None
    native=rt.forward(src,obs["fixed"],"native-R0",stage=="smoke")
    error=compare(native["pred"],d2["predictions"]["R0"],obs["fixed"])
    old_inputs={s:tensor_sha(src["processed_"+s]) for s in ("lidar","radar")}
    if d2["inputs"] is not None:
        require(old_inputs==d2["inputs"],f"Archived native inputs changed {weather}/{index}")
    canonical_radar=cv_radar(can)
    canonical_hash=tensor_sha(canonical_radar)
    n=int(can["count"])
    points=[can[f"points_{i}"] for i in range(n)]
    modes,pair=conditions(agents,list(map(len,points)),flags.index(True))
    standard=dict(src,processed_radar=canonical_radar)
    boxes=np.asarray([x["box"] for x in obs["fixed"]],np.float32).reshape(-1,7)
    lidar=np.concatenate(src["projected_lidar"][0])
    clean=can["lidar"]
    base=dict(key=obs["key"],index=index,weather=weather,ids=agents,flags=flags,
              native_inputs=old_inputs,native_inputs_verified_historical=d2["inputs"] is not None,
              canonical_radar_sha256=canonical_hash,
              canonical_exact_native=canonical_hash==old_inputs["radar"],archive_error=error,
              fixed_sha256=__import__("hashlib").sha256(json.dumps(obs["fixed"],sort_keys=True).encode()).hexdigest(),
              target_count=len(boxes),pair=list(pair) if pair is not None else None,
              canonical_points=[g.point_hash(x) for x in points],
              geometry=[],offline_rows=[],candidate_rows=[],candidate_coverage={},
              equal_status="no_two_nonempty_sources",reuse=None,outputs={})
    if pair is None:
        base["excluded"]="Fewer than two real nonempty Radar sources"
        return base
    a,b=pair
    origins=can["origins"]
    all_geom=describe(boxes,points,origins,pair)
    results={}
    control=None

    def forward(sample,label):
        # A full source is kept byte-for-byte. Only the added source is revoxelized.
        radar=actual_radar(rt.prep,canonical_radar,sample,real_voxel_points,n)
        return rt.forward(dict(src,processed_radar=radar),obs["fixed"],label,stage=="smoke"),radar

    results["single"]=rt.forward(mask_radar(standard,(a,)),obs["fixed"],"single")
    results["double"]=rt.forward(mask_radar(standard,tuple(sorted(pair))),obs["fixed"],"double")
    if stage=="smoke":
        restored=rt.forward(src,obs["fixed"],"restored")
        require(native["head_hash"]==restored["head_hash"] and native["pred"]==restored["pred"],
                "Original native input restore changed heads or predictions")
        base["restored_bitwise"]=True
    sampled=balanced_sample(points,pair,SEED+index)
    if sampled is not None:
        one,two,budget=sampled
        rr=[actual_radar(rt.prep,canonical_radar,x,real_voxel_points,n) for x in (one,two)]
        counts=[sum(int(v) for v in z["voxel_num_points"]) for z in rr]
        require(counts==[budget,budget],"Equal-point effective budgets differ")
        eq_geom=[describe(boxes,real_voxel_points(z,n),origins,pair) for z in rr]
        eq=[dict(single=u,double=v) for u,v in zip(*eq_geom,strict=True)]
        old,receipt=compatible_old(out,rt.paths,weather,index,pair,old_inputs,canonical_hash,eq)
        for name,radar in zip(("eq1","eq2"),rr,strict=True):
            if old:
                old_row=old[name]
                results[name]=dict(pred=old_row["pred"],metrics=old_row["metrics"],tag=name,
                                   reused=True,lidar_hash=rt.lidar_hash)
            else:
                results[name]=rt.forward(dict(src,processed_radar=radar),obs["fixed"],name)
        base["reuse"]=receipt
        base["equal_status"]="matched"
        base["equal_budget"]=budget
    else:
        eq=None

    for j,(box,obj,t) in enumerate(zip(boxes,obs["fixed"],all_geom,strict=True)):
        oid=str(obj["object_id"])
        geom=g.degradation(box,clean,lidar)
        hit={k:oid in v["metrics"]["hits"] for k,v in results.items()}
        stats={k:g.quality(box,v["pred"],v["metrics"]["hits"].get(oid),corner_to_center)
               for k,v in results.items()}
        t["lidar"]=[geom["current_n"]]
        equal=None if eq is None else equal_target(t,eq[j],pair)
        base["geometry"].append(dict(id=oid,**geom,source=t,hits=hit,quality=stats,equal=equal))
        f=g.features(box,lidar,points[a],points[b],origins[list(pair)],
                     single_score(results["single"],oid),clean,vehicles=n)
        if stage=="smoke":
            expected=[geom["current_n"],t["points"][a],t["points"][b],
                      t["coverage"][a],t["coverage"][b]]
            require(f["C0"][:5]==expected,
                    f"Point or coverage counts differ for {weather}/{index}, target={oid}: "
                    f"per-box={f['C0'][:5]} reference={expected}")
        outcome=classify(hit["single"],hit["double"])
        base["offline_rows"].append(dict(id=oid,scene=obs["key"][0],index=index,weather=weather,
                                         outcome=outcome,features=f))
    if stage=="smoke":
        base["verified_box_membership_targets"]=len(boxes)
    base["outputs"]=results
    fixed_polys=common_utils.convert_format(np.asarray([x["corners"] for x in obs["fixed"]],np.float32).reshape(-1,8,3))
    candidates=np.asarray(results["single"]["pred"]["boxes"],np.float32).reshape(-1,8,3)
    decoded=corner_to_center(candidates,order="hwl")
    used=set()
    duplicate,unmapped=0,0
    for j,(box,corners,score) in enumerate(zip(decoded,candidates,results["single"]["pred"]["scores"],strict=True)):
        polygon=common_utils.convert_format(corners[None])[0]
        overlap=common_utils.compute_iou(polygon,fixed_polys)
        if not len(overlap) or float(np.max(overlap))<.3:
            unmapped+=1
            continue
        target=int(np.argmax(overlap))
        oid=str(obs["fixed"][target]["object_id"])
        if oid in used:
            duplicate+=1
            continue
        used.add(oid)
        hit=base["geometry"][target]["hits"]
        base["candidate_rows"].append(dict(id=oid,candidate=j,scene=obs["key"][0],index=index,weather=weather,
            outcome=classify(hit["single"],hit["double"]), features=g.features(
                box,lidar,points[a],points[b],origins[list(pair)],float(score),clean,vehicles=n),
            candidate_box=box.tolist(),candidate_score=float(score)))
    missing={str(x["object_id"]) for x in obs["fixed"]}-used
    base["candidate_coverage"]=dict(targets=len(boxes),represented=len(used),uncovered_ids=sorted(missing),
        uncovered_single_missed=sum(not base["geometry"][j]["hits"]["single"] for j,x in enumerate(obs["fixed"])
                                    if str(x["object_id"]) in missing),unmapped_predictions=unmapped,
        duplicate_target_predictions=duplicate,total_candidates=len(candidates))
    return base


def single_score(result,oid):
    hit=result["metrics"]["hits"].get(oid)
    return float(result["pred"]["scores"][hit["prediction"]]) if hit else 0.


def classify(single,double):
    return "both_success" if single and double else "harm" if single else "help" if double else "both_fail"


def local_controls(rt,src,obs,can,frame,stage,out,binding):
    from v2xr_radar_independence.design import real_voxel_points
    from opencood.utils.box_utils import corner_to_center
    from .legacy_helpers import new_fps
    if frame["pair"] is None:
        return []
    pair=frame["pair"]
    a,b=pair
    n=int(can["count"])
    points=[can[f"points_{i}"] for i in range(n)]
    lidar=np.concatenate(src["projected_lidar"][0])
    clean=can["lidar"]
    radar=cv_radar(can)
    records=[]
    inference_cache={}
    first=rt.forward(__import__("v2xr_radar_independence.design",fromlist=["mask_radar"]).mask_radar(
                     dict(src,processed_radar=radar),(a,)),obs["fixed"],"single-local-verify")
    require(first["pred"]==frame["outputs"]["single"]["pred"],"Local and shared input differ")

    for j,obj in enumerate(obs["fixed"]):
        oid=str(obj["object_id"])
        box=np.asarray(obj["box"],np.float32)
        for step,tol in SCALES:
            code=f"{step:g}_{tol}"
            cache=out/"local"/stage/frame["weather"]/f"{frame['index']:04d}"/f"{j:03d}_{code}.json"
            if committed(cache,binding):
                records.append(read(cache))
                continue
            context=g.select(points[b],clean,lidar,points[a],box,step,tol)
            schedule=g.plan(points[b],context,can["origins"][b],20261127+frame["index"]*100+j)
            item=dict(weather=frame["weather"],index=frame["index"],scene=frame["key"][0],id=oid,
                      scale=step,tolerance=tol,status=schedule["status"],
                      missing_points=int((context["category"]==1).sum()),
                      repeated_points=int((context["category"]==2).sum()),
                      unknown_points=int((context["category"]==0).sum()),results={})
            if schedule["status"]!="eligible":
                atomic(cache,item);commit(cache,binding);records.append(item)
                continue
            ids=context["ids"]
            outside=np.setdiff1d(np.arange(len(points[b])),ids,assume_unique=True)
            bg=points[b][outside]
            lists={"B0":outside,"B1":np.arange(len(points[b])),
                   **{k:np.sort(np.concatenate((outside,idx))) for k,idx in schedule["chosen"].items()}}
            item.update(budget=schedule["budget"],distance_matched=schedule["distance_matched"],
                        coverage_matched=schedule["coverage_matched"])
            first_coords=radar["voxel_coords"][:,0]==a
            first_hash=tensor_sha({k:v[first_coords] for k,v in radar.items()})
            local={}
            for label,idx in lists.items():
                sample={a:points[a],b:points[b][idx]}
                changed=actual_radar(rt.prep,radar,sample,real_voxel_points,n)
                # Keep first-source original pillars exactly, including within-pillar order.
                from opencood.tools.train_utils import to_device
                second_mask=changed["voxel_coords"][:,0]==b
                changed={k:torch.cat((radar[k][first_coords],v[second_mask]),0) for k,v in changed.items()}
                require(tensor_sha({k:v[changed["voxel_coords"][:,0]==a] for k,v in changed.items()})==first_hash,
                        "Local intervention changed first-source pillars")
                effective=real_voxel_points(changed,n)
                require(g.point_hash(effective[b][~g.inside(effective[b],box)])==g.point_hash(bg),
                        "Local counterfactual changed second-source background")
                selected=int(g.inside(effective[b],box).sum())
                if label not in ("B0","B1"):
                    require(selected==schedule["budget"],"Local effective target point budget mismatch")
                if label=="B0":
                    require(selected==0,"B0 retained interior second-source observations")
                signature=tensor_sha(changed)
                if signature not in inference_cache:
                    inference_cache[signature]=rt.forward(dict(src,processed_radar=changed),obs["fixed"],label)
                result=inference_cache[signature]
                if label=="B1":
                    compare(result["pred"],frame["outputs"]["double"]["pred"],obs["fixed"])
                quality=g.quality(box,result["pred"],result["metrics"]["hits"].get(oid),corner_to_center)
                local[label]=result
                item["results"][label]=dict(quality=quality,target_points=selected,
                    second_point_hash=g.point_hash(effective[b]), background_hash=g.point_hash(bg),
                    first_pillar_hash=first_hash, scores=result["pred"]["scores"])
            for label,result in local.items():
                added,gone=new_fps(result,local["B0"])
                item["results"][label].update(fp_added=len(added),fp_removed=len(gone),
                    frame_fp=len(result["metrics"]["fp"]),
                    target_frame_tp=len(result["metrics"]["hits"]))
            item["input_hashes"]=dict(lidar=tensor_sha(src["processed_lidar"]),first=first_hash,
                                     background=g.point_hash(bg))
            atomic(cache,item);commit(cache,binding);records.append(item)
    return records


def collect(out,stage,binding,role):
    import time
    require(role in ("shared","local0","local1"),"Unknown GPU role")
    contract=read(out/"CONTRACT.json")
    rt=Runtime(contract,out)
    for weather in WEATHERS:
        selected=range(12) if stage=="smoke" else range(829)
        if role!="shared":
            selected=[i for i in selected if i%2==int(role[-1])]
        def complete(i):
            p=(out/"shared"/stage/weather/f"{i:04d}.json") if role=="shared" else bundle(stage,weather,i,out)
            return committed(p,binding)
        todo=[i for i in selected if not complete(i)]
        if not todo:
            print("REUSED",stage,weather,flush=True)
            continue
        pipe,keys=rt.data(weather,max(todo)+1)
        remaining=set(todo)
        for i,batch in enumerate(pipe):
            if i not in remaining:
                continue
            if role!="shared":
                pending=out/"shared"/stage/weather/f"{i:04d}.json"
                started=time.monotonic()
                while not committed(pending,binding):
                    if time.monotonic()-started>3600:
                        raise TimeoutError(f"Waiting for shared input {pending}")
                    time.sleep(2)
            obs,d2=reference(Path(contract["reference"]),weather,i,Path(contract["f0"])/"final_evaluation")
            require(obs["key"]==keys[i],"Historical scene/timestamp inventory mismatch")
            src=batch["ego"]
            agents,paths=map(list,zip(*batch["audit_agents"]))
            from v2xr_radar_source_audit.interventions import ego_mask
            from v2xr_radar_independence.design import real_voxel_points
            from v2xr_lr1.lr1_model import sensor_origins
            flags=ego_mask(src["record_len"],src["ego_flag"]).tolist()
            require(len(agents)==len(flags)==len(set(agents))==len(set(paths)),"CAV source identity is ambiguous")
            origins=sensor_origins(src,torch.float32,"cpu").numpy()
            points=real_voxel_points(src["processed_radar"],len(agents))
            can=canonical(out,stage,i,binding,src if weather=="clean" else None,points,agents,origins,flags)
            require(can["ids"].tolist()==agents and can["flags"].tolist()==flags and
                    np.array_equal(can["origins"],origins),"Cross-weather source poses or order differ")
            native_points=[np.asarray(p) for p in src["projected_radar"][0]]
            p=out/"canonical"/stage/f"{i:04d}_raw.json"
            hashes=[g.point_hash(v) for v in native_points]
            if weather=="clean":
                bind(p,dict(ids=agents,hashes=hashes,key=obs["key"],files=paths))
            require(read(p)==dict(ids=agents,hashes=hashes,key=obs["key"],files=paths),
                    "Radar projection content changed across paired weather")
            from .io import committed as valid
            shared=out/"shared"/stage/weather/f"{i:04d}.json"
            if valid(shared,binding):
                row=read(shared)
            else:
                row=capture_frame(rt,src,obs,d2,can,agents,flags,i,weather,stage,out,binding)
                row["source_radar_files"]=paths
                row["physical_gpu"]=os.environ.get("ROCR_VISIBLE_DEVICES")
                atomic(shared,row);commit(shared,binding)
            if role=="shared":
                print("GC_SHARED",stage,weather,i,flush=True)
                remaining.remove(i)
                if not remaining:
                    break
                continue
            rt.lidar_hash=None
            require(row["native_inputs"]=={s:tensor_sha(src["processed_"+s]) for s in ("lidar","radar")},
                    "Local worker inputs differ from shared worker")
            if row["pair"] is not None:
                local=local_controls(rt,src,obs,can,row,stage,out,binding)
            else:
                local=[]
            final=dict(shared_sha256=sha(shared),shared=str(shared),local_files=len(local),
                       local_manifest={str((out/"local"/stage/weather/f"{i:04d}"/
                                      f"{j:03d}_{step:g}_{tol}.json").relative_to(out)):
                                      sha(out/"local"/stage/weather/f"{i:04d}"/f"{j:03d}_{step:g}_{tol}.json")
                                      for j in range(len(obs["fixed"])) for step,tol in SCALES}
                                      if row["pair"] is not None else {})
            atomic(bundle(stage,weather,i,out),final);commit(bundle(stage,weather,i,out),binding)
            print("GC_FRAME",stage,weather,i,"targets",len(obs["fixed"]),"local",len(local),flush=True)
            remaining.remove(i)
            if not remaining:
                break
        require(not remaining,"Incomplete selected frame collection")
        rt.verify_frozen()
    atomic(out/"lanes"/stage/(role+".json"),dict(binding=binding,role=role,status="complete"))
    print("GC_LANE_COMPLETE",stage,role,flush=True)
