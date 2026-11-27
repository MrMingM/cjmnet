"""Validate inputs, run one frozen detector lane, or finalize the smoke gate."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
import torch

from .interventions import capture, ego_mask, equal_points, require
from v2xr_radar_gspr_complement_audit.common import (
    F0, SEED, WEATHERS, import_runtime, loader, read, sha,
)

REF = Path("/data/cjm/datasets/logs/v2xr-radar-gspr-complement-audit-v1")
WEIGHT = "a5e12d10cde649c5a198b814277134ae06f8069a5b8e4d32505438c19b1fe8b1"
HERE = Path(__file__).resolve().parent
GROUPS = dict(A=("A",), B=("B","E1","E2"), C=("C","M"), D=("D",))
PHYSICAL = dict(zip(GROUPS, (4,5,6,7)))
SMOKE = tuple(range(8))
PROTOCOLS = ("F","O","O*")
IOU = (.3,.5,.7)


def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def preflight(out):
    run = import_runtime()
    from opencood.hypes_yaml import yaml_utils
    parent = read(F0/"CONTRACT.json")
    selected = read(F0/"selected.json")
    final = read(F0/"FINAL_RESULTS.json")
    group = read(F0/"GROUP_COMPLETE.json")
    require(final["status"] == "complete" and sha(F0/"FINAL_RESULTS.json") == group["files"]["FINAL_RESULTS.json"],
            "F0 final result differs")
    require(selected["epoch"] == 20 and selected["sha256"] == WEIGHT
            and sha(selected["checkpoint"]) == WEIGHT, "Wrong F0 checkpoint")
    require(sha(F0/"config.yaml") == parent["base_config"], "Wrong F0 config")
    marker = read(REF/"COMPLETE.json")
    require(marker["status"] == "complete" and sha(REF/"CONTRACT.json") == marker["contract"],
            "Wrong D2 contract")
    d2hash = {}
    for n in ("BASELINE_REPLAY.json", "TARGET_LEVEL_RESULTS.json", "RADAR_PAIRS.json"):
        d2hash[n] = sha(REF/n)
        require(d2hash[n] == marker["artifacts"][n], f"Wrong D2 reference file {n}")
    replay = read(REF/"BASELINE_REPLAY.json")
    require(replay["formal_verified"] and replay["frames"] == dict.fromkeys(WEATHERS, 829),
            "Historical D2 full replay not verified")
    f0ev = F0/"final_evaluation"
    summ = read(f0ev/"summary.json")
    require(summ["checkpoint_sha256"] == WEIGHT, "Formal result uses a different weight")
    files = ("gt_manifest.json","prediction_manifest.json")
    for n in files:
        require(sha(f0ev/n) == summ["artifacts"][n], f"Wrong frozen archive {n}")
    fixed = read(f0ev/"gt_manifest.json")["frames"]
    from diagnostics import LR0
    ref = read(LR0/"final_evaluation/gt_manifest.json")["frames"]
    fields = ("condition","index","frame_key","fixed_ids","fixed_gt_identity")
    require(len(fixed) == len(ref) == 3*829 and
            all(all(a[k]==b[k] for k in fields) for a,b in zip(fixed,ref,strict=True)),
            "F0 fixed targets differ from LR0 contract")
    ap = {}
    for w, expected in zip(WEATHERS, (.725222,.530766,.523537), strict=True):
        rows = [r for r in fixed if r["condition"] == w]
        require(len(rows)==829 and len({r["frame_key"][0] for r in rows})==6
                and sum(r["fixed_count"] for r in rows)==6235, f"Fixed targets differ {w}")
        ap[w] = summ["results"][w]["AP"]["F"]["ap70"]
        require(abs(ap[w]-expected) < 5e-7, f"Historical F AP70 differs {w}")
        for name in (f"D2_{w}.json",f"OBS_validate_{w}.json"):
            m = read(REF/name)
            require(m["contract"]==marker["contract"] and m["indices"]==list(range(829)),
                    f"Frozen frame manifest differs {name}")
            d2hash[name] = sha(REF/name)
    cfg = yaml_utils.load_yaml(str(F0/"config.yaml"))
    require(cfg["fusion"]["args"]["proj_first"] and
            cfg["preprocess"]["cav_lidar_range"][1] == -cfg["preprocess"]["cav_lidar_range"][4],
            "Expected ego projection and symmetric lateral extent for M")
    r = read(REF/"CONTRACT.json")
    runtime_files = {p:h for p,h in r["inputs"].items()
                     if p.endswith(("/intermediate_fusion_dataset.py","/point_pillar_intermediate_lrf.py",
                                    "/eval_utils_opv2v.py","/att_bev_backbone.py","/self_attn.py",
                                    "/v2xr_protocol_audit/evaluate.py"))}
    for p, h in runtime_files.items():
        require(sha(p)==h, f"Runtime changed {p}")
    extra = ("v2xr_radar_gspr_complement_audit/collect.py",
             "v2xr_radar_gspr_complement_audit/common.py",
             "v2xr_radar_gspr_complement_audit/observations.py",
             "v2xr_radar_gspr_complement_audit/multicar_radar.py",
             "v2xr_radar_gspr_complement_audit/usage.py",
             "v2xr_radar_evidence/collect.py", "v2xr_radar_evidence/context.py",
             "v2xr_lr1/lr1_model.py", "v2xr_lidar_radar_baseline/empty_input.py")
    result = dict(weight=dict(path=selected["checkpoint"],sha256=WEIGHT,epoch=20),
        historical_ap70=ap, f0_config=parent["base_config"], f0_final=group["files"]["FINAL_RESULTS.json"],
        frozen_gt=sha(f0ev/"gt_manifest.json"), frozen_predictions=sha(f0ev/"prediction_manifest.json"),
        d2_contract=marker["contract"], d2_files=d2hash, runtime_files=runtime_files,
        detector_runtime=str(run.RUNTIME), reference=str(REF), f0=str(F0),
        code={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py",".sh")
              or p.name=="EXPERIMENT_DESIGN.md"},
        reused_source={p:sha(HERE.parent/p) for p in extra},
        frames_per_weather=829, fixed_targets=6235, scenes=6,
        protocol={"F":"fixed Clean", "O":"native weather, exclude None",
                  "O*":"native weather, None counts as no predictions", "iou":IOU,
                  "score_threshold":.2})
    path = out/"INPUT_IDENTITY.json"
    if path.exists():
        require(read(path)==json.loads(json.dumps(result)), "Run input/code identity changed")
    else:
        write(path,result)
    print("PASS F0_WEIGHT_CONFIG_ARCHIVE_AND_PROTOCOL", flush=True)


def reference(weather, index, contract):
    from v2xr_radar_gspr_complement_audit.multicar_radar import cached
    obs, regions, h = cached(REF/"validate"/weather/f"{index:04d}.npz",contract)
    d2, _, _ = cached(REF/"D2"/weather/f"{index:04d}.npz",contract)
    require(d2["observations"]==h and d2["key"]==obs["key"], "Unpaired D2 cache")
    return obs, regions, d2


def records(ego, target_regions, pred):
    """Compute exact box point counts per vehicle using the frozen points-in-box function."""
    from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    from opencood.utils.box_utils import corner_to_center
    from v2xr_griq_experiments.features import occupied

    n = len(target_regions)
    counts = {}
    for sensor in ("lidar","radar"):
        streams = ego["projected_"+sensor][0]
        def per_cav(boxes):
            chosen = boxes[:,[0,1,2,5,4,3,6]].copy()
            def mask(points):
                if not len(points) or not len(chosen):
                    return np.zeros((len(chosen),len(points)), dtype=bool)
                return np.asarray(points_in_boxes_cpu(np.ascontiguousarray(points[:,:3],dtype=np.float32),
                                                     chosen),dtype=bool)
            masks=[mask(p) for p in streams]
            per=np.column_stack([m.sum(1) for m in masks])
            cov = [len(occupied(np.concatenate([p[m[i],:3] for p,m in zip(streams,masks,strict=True)])))
                   for i in range(len(boxes))]
            return per, cov
        p, cov = per_cav(target_regions)
        corners = np.asarray(pred["boxes"],np.float32).reshape(-1,8,3)
        boxes = corner_to_center(corners,order="hwl")
        q,_ = per_cav(boxes)
        require(p.shape[0]==n and np.all(np.isfinite(boxes)), "Malformed observation or prediction box")
        counts[sensor] = (p.tolist(),cov,q.tolist())
    return counts


def evaluate(pred, obs):
    from v2xr_radar_gspr_complement_audit.usage import gt
    from evaluate import statistics
    fixed,hits,fp = gt(pred,obs["fixed"],True)
    native,_,_ = gt(pred,obs["native"],False)
    return {"F":fixed,"O":statistics() if pred["none"] else native,"O*":native,
            "hits":hits[.7],"fp":fp[.7]}


def infer(out, stage, group):
    run = import_runtime()
    from context import load
    from opencood.tools.train_utils import to_device
    from v2xr_radar_gspr_complement_audit.collect import detector_payload
    from v2xr_radar_gspr_complement_audit.multicar_radar import audit_tags
    from v2xr_radar_gspr_complement_audit.observations import checked_radar
    from v2xr_weather_l012.data import tensor_digest

    smoke = stage == "smoke"
    work = out/stage/group
    work.mkdir(parents=True,exist_ok=True)
    expected=os.environ.get("ROCR_VISIBLE_DEVICES")
    require(expected in ("4","5","6","7") and torch.version.hip and torch.cuda.device_count()==1,
            "Expected one approved physical HaiGuang GPU")
    # Inference determinism is required for exact LiDAR comparison across GPU lanes.
    # The sole expected warning is an A1 read-only diagnostic histogram.
    torch.use_deterministic_algorithms(True, warn_only=True)
    warnings.filterwarnings("error", message=r".*does not have a deterministic implementation.*")
    warnings.filterwarnings("default", message=r"^_histc_cuda does not have a deterministic implementation",
                            module=r"^gspr_ggca\.modules$")
    model,cfg,weight = load(run,"F0")
    model = model.requires_grad_(False).eval().to("cuda:0")
    require(weight==WEIGHT and not model.ra_on and not model.rb_on, "Wrong frozen model switches")
    state = tensor_digest(model.state_dict())
    rng = torch.get_rng_state()
    identity = read(out/"INPUT_IDENTITY.json")
    binding = sha(out/"INPUT_IDENTITY.json")
    for w in WEATHERS:
        selected = SMOKE if smoke else tuple(range(829))
        ds,_ = run.build(cfg,condition=w,visualize=True)
        collate = audit_tags(ds)
        require(len(ds)==829 and ds.native.proj_first, "Loader inventory or projection changed")
        pp=ds.native.post_processor
        require(float(pp.params["target_args"]["score_threshold"])==.2, "Native score threshold changed")
        todo=[]
        for i in selected:
            p=work/w/f"{i:04d}.json"
            if p.exists():
                done=p.with_suffix(".sha256.json")
                if done.exists():
                    require(read(done)==dict(sha256=sha(p),input=binding), f"Broken cached frame {p}")
                    continue
            todo.append(i)
        # Dataloader seeds and worker assignment follow the historical full traversal.
        remaining=set(todo)
        if not remaining:
            print("REUSED",group,w,flush=True)
            continue
        torch.set_rng_state(rng)
        if smoke:
            # All frames before a chosen frame must still be read to preserve native worker RNG.
            scope=range(max(todo)+1)
        else:
            scope=range(829)
        # The wrapper preserves the original collator and adds read-only source identifiers.
        pipe=loader(ds,list(scope),w,"validate",False)
        pipe.collate_fn=collate
        for i,batch in enumerate(pipe):
            if i not in remaining:
                continue
            obs,regions,d2=reference(w,i,identity["d2_contract"])
            require(list(ds.keys[i])==obs["key"], "Scene/time identity changed")
            radar=checked_radar(batch)
            require(radar["projected"]==obs["radar"]["projected"]
                    and radar["voxel_points"]==obs["radar"]["voxel_points"], "Radar projection/voxel identity changed")
            native=batch["ego"]
            hashes={s:tensor_digest(native["processed_"+s]) for s in ("lidar","radar")}
            require(hashes==d2["inputs"], f"Native input hash differs {w}/{i}")
            flags=ego_mask(native["record_len"],native["ego_flag"])
            ids, paths=map(list,zip(*batch["audit_agents"]))
            require(len(ids)==len(flags)==radar["cars"]==len(set(ids))==len(set(paths)),
                    "Vehicle slot does not correspond to distinct physical source file")
            ego=to_device(native,"cuda:0")
            item=dict(weather=w,index=i,key=obs["key"],fixed_ids=[str(r["object_id"]) for r in obs["fixed"]],
                      gt_sha=hashlib.sha256(json.dumps([obs["fixed"],obs["native"]],sort_keys=True).encode()).hexdigest(),
                      inputs=hashes,vehicle_ids=ids,vehicle_radar_files=paths, ego_flags=flags.tolist(),
                      modes={},point_counts={},gpu=expected,
                      target_distance=regions[:len(obs["fixed"]),16].tolist())
            box=np.asarray([r["box"] for r in obs["fixed"]],np.float32).reshape(-1,7)
            with torch.inference_mode():
                if smoke:
                    baseline=model(ego)
                for mode in GROUPS[group]:
                    feed, control = (equal_points(ego,ego_mask(ego["record_len"],ego["ego_flag"]),
                                                 SEED+1009*int(mode[-1])+i)
                                     if mode.startswith("E") else (ego,None))
                    if feed is None:
                        item["modes"][mode]=dict(control=control)
                        continue
                    with capture(model,feed,mode,smoke) as trace:
                        result=model(feed)
                    require(all(torch.isfinite(v).all().item() for v in result.values()), "Nonfinite detection head")
                    if smoke and mode=="A":
                        require(all(torch.equal(v,baseline[k]) for k,v in result.items()), "A hook changes output")
                        trace["matches_unhooked_heads"]=True
                    if smoke:
                        trace["heads"]=tensor_digest(result)
                        trace["changes_from_unhooked"]=any(not torch.equal(v,baseline[k])
                                                            for k,v in result.items())
                    pred=detector_payload(pp,ego,result)
                    if mode in ("A","D"):
                        expected_pred=d2["predictions"]["R0" if mode=="A" else "R1"]
                        from v2xr_radar_gspr_complement_audit.collect import baseline_check
                        trace["archived_error"]=baseline_check(pred,dict(
                            prediction_boxes=expected_pred["boxes"], prediction_is_none=expected_pred["none"],
                            scores=expected_pred["scores"]),smoke,obs["key"])
                    metrics=evaluate(pred,obs)
                    if smoke and mode in ("A","D"):
                        old=evaluate(expected_pred,obs)
                        for key in PROTOCOLS:
                            for t in IOU:
                                require(all(metrics[key][t][k]==old[key][t][k] for k in ("gt","tp","fp")),
                                        f"Smoke match flags differ from D2 {mode}/{w}/{i}/{key}/{t}")
                        require({k:v["prediction"] for k,v in metrics["hits"].items()}==
                                {k:v["prediction"] for k,v in old["hits"].items()}, "Smoke target assignments changed")
                    item["modes"][mode]=dict(pred=pred,metrics=metrics,trace=trace,control=control)
                    if mode in GROUPS:
                        raw=records(native,box,pred)
                        require(all(np.array_equal(np.asarray(raw[sensor][0],dtype=int).reshape(len(box),len(flags)).sum(1),
                                                   regions[:len(box),k])
                                    for sensor,k in (("lidar",0),("radar",9))), "Point counts differ from frozen observations")
                        item["point_counts"][mode]=raw
            p=work/w/f"{i:04d}.json"
            write(p,item)
            write(p.with_suffix(".sha256.json"),dict(sha256=sha(p),input=binding))
            if smoke or len(remaining)%50==0:
                print("FRAME",stage,group,w,i,"remaining",len(remaining)-1,flush=True)
            remaining.remove(i)
            if not remaining:
                break
        require(not remaining, f"Missing frames {group}/{w}")
    require(state==tensor_digest(model.state_dict()) and not model.training, "Parameters or buffers changed")
    files={f"{w}/{i:04d}.json":sha(work/w/f"{i:04d}.json") for w in WEATHERS
           for i in (SMOKE if smoke else range(829))}
    write(work/"COMPLETE.json",dict(group=group,stage=stage,binding=binding,files=files,gpu=expected))
    print("PASS_LANE",stage,group,flush=True)


def load_group(out, stage, group, selected):
    path=out/stage/group
    complete=read(path/"COMPLETE.json")
    require(complete["binding"]==sha(out/"INPUT_IDENTITY.json") and complete["group"]==group
            and complete["stage"]==stage and len(complete["files"])==3*len(selected),"Lane verification differs")
    for w in WEATHERS:
        for i in selected:
            rel=f"{w}/{i:04d}.json"
            p=path/rel
            require(sha(p)==complete["files"][rel],f"Lane result hash changed {p}")
            yield read(p)


def matched_frames(out, stage):
    ids=SMOKE if stage=="smoke" else range(829)
    for sample in zip(*(load_group(out,stage,g,ids) for g in GROUPS),strict=True):
        a=sample[0]
        for r in sample:
            require(all(a[k]==r[k] for k in ("weather","index","key","fixed_ids","gt_sha",
                                             "inputs","vehicle_ids","vehicle_radar_files","ego_flags")),
                    "Lane input, ground truth or slot differs")
            require(a["modes"]["A"]["trace"]["lidar_bev"]==
                    next(iter(r["modes"].values()))["trace"]["lidar_bev"], "LiDAR BEV not exact across GPUs")
            for m in r["modes"].values():
                if "trace" in m:
                    require(m["trace"]["lidar_bev"]==a["modes"]["A"]["trace"]["lidar_bev"],
                            "Control changed LiDAR BEV")
        yield a, sample


def smoke_gate(out):
    import io
    from collections import defaultdict
    import_runtime()
    from .report import weather_data
    result=read(out/"INPUT_IDENTITY.json")
    table=Counter()
    changed=Counter()
    details=[]
    sample=defaultdict(list)
    for a,rows in matched_frames(out,"smoke"):
        sample[a["weather"]].append((a,rows))
        for r in rows:
            group=next(iter(r["modes"]))
            m=r["modes"][group]
            table[f"{a['weather']}/{group}"]+=1
            changed[group]+=int(m["trace"]["changes_from_unhooked"])
        require(a["modes"]["A"]["trace"]["matches_unhooked_heads"], "Missing A identity test")
        details.append(dict(weather=a["weather"],frame=a["index"],key=a["key"],vehicles=a["vehicle_ids"],
                            ego_flags=a["ego_flags"], modes={k:v.get("trace") for r in rows for k,v in r["modes"].items()}))
    require(all(changed[g]>0 for g in "BCD") and changed["A"]==0, "Inactive mask in smoke")
    diagnostic={w:weather_data(r,io.StringIO(),io.StringIO(),smoke=True)
                for w,r in sample.items()}
    result.update(status="smoke_passed", aggregate_logic="passed",
                  implementation=dict(deterministic_algorithms=True, permitted_warning="GGCA diagnostic histc only"),
                  smoke_counts={w:h["frames"] for w,h in diagnostic.items()}, sample_counts=dict(table), changed_heads=dict(changed),
                  evidence=details, unit_tests_sha256=sha(out/"unit_tests.log"),
                  output_directory=str(out), full_run="pending_user_launch")
    write(out/"PRECHECK.json",result)
    print("PASS_THREE_WEATHER_SMOKE",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("preflight","infer","gate","report"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("smoke","full"))
    p.add_argument("--group",choices=tuple(GROUPS))
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.action=="preflight":
        preflight(a.out)
    elif a.action=="infer":
        infer(a.out,a.stage,a.group)
    elif a.action=="gate":
        smoke_gate(a.out)
    else:
        import_runtime()
        from .report import report
        report(a.out,a.stage)


if __name__=="__main__":
    main()
