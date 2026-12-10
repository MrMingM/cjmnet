"""Verify accepted Train, fixed dual-modal Clean GT, and frozen code identities."""
from pathlib import Path
import ast

from gspr_stage2_supervision_validation.preflight import train_manifest
from .baseline import YAML
from .common import HERE, REPO, WEATHER, bound, checked, digest, identity, output_guard, read, require, seal, source_id, write
from .data import SUFFIX


def catalogue(path, folder, expected):
    data=read(path)
    entries={r["relative"]:r for r in data["files"]}
    keys=[]
    paths=[]
    for s in data["scenes"]:
        keys.extend([s["scene"],t] for t in s["timestamps"])
        for t in s["timestamps"]:
            for cav in s["agents"]:
                stem=f'{s["scene"]}/{cav}/{t}'
                for suffix in (".yaml","_camera0.png","_radar.pcd",*(SUFFIX[w]+".pcd" for w in WEATHER)):
                    rel=stem+suffix
                    f=folder/rel
                    if rel not in entries or f.stat().st_size!=entries[rel]["size"] or "test" in f.resolve().parts:
                        raise ValueError(f"Unregistered, changed-size or test input: {f}")
                    paths.append(rel)
    if len(keys)!=expected or len({tuple(k) for k in keys})!=expected:
        raise ValueError("Official accepted frame count differs")
    return keys,identity({p:entries[p]["sha256"] for p in paths}),len(paths)


def fixed_gt(paths, keys, cfg):
    from common import identity as official_identity

    file=paths["lr0_gt"]
    summary=read(file.with_name("summary.json"))
    if summary["status"]!="complete" or summary["frames"]!=829:
        raise ValueError("Expected the completed LR0 dual-modal fixed-GT replay")
    require(file,summary["artifacts"][file.name])
    source=read(file)
    rows=[r for r in source["frames"] if r["condition"]=="clean"]
    gt=[]
    for i,(k,row) in enumerate(zip(keys,rows,strict=True)):
        path=file.parent/"predictions"/"clean"/f"{i:06}.json"
        cached=read(path)
        if (k!=row["frame_key"] or cached["frame_key"]!=k or row["index"]!=i
                or official_identity(cached["official_gt"])!=row["fixed_gt_identity"]):
            raise ValueError(f"Historical dual-modal GT identity differs: {k}")
        gt.append(cached["official_gt"])
    if sum(map(len,gt))!=cfg["validation_targets"] or len({k[0] for k in keys})!=6:
        raise ValueError("Historical six-scene dual-modal fixed targets differ")
    return gt


def run(paths,resume):
    p={k:v for k,v in paths.items() if k!="output"}
    root=paths["output"]
    output_guard(paths)
    cfg=read(HERE/"config.json")
    source=source_id()
    prior=root/"preflight"
    if (prior/"CONTRACT.json").is_file():
        if not resume:
            raise ValueError("Preflight exists: use RESUME=1")
        old=read(prior/"CONTRACT.json")["request"]
        if old["source"]!=source or old["paths"]!={k:str(v) for k,v in p.items()}:
            raise ValueError("Run source or assets changed")
        if checked(prior):
            for name,sha in old["asset_hashes"].items():
                require(name,sha)
            return
    pins=read(REPO/"v2xr_official_repro/UPSTREAM.json")["files"]
    official=(YAML,"opencood/models/point_pillar_intermediate_lrf.py","opencood/loss/point_pillar_loss.py",
              "opencood/data_utils/datasets/opv2v/intermediate_fusion_dataset.py",
              "opencood/data_utils/datasets/opv2v/basedataset.py","opencood/utils/eval_utils_opv2v.py")
    for name in official: require(p["runtime"]/name,pins[name])
    hist=read(p["train_audit"])
    label_audit=Path(hist["train_audit"])
    require(label_audit,hist["train_audit_sha256"])
    labels=read(label_audit)
    tm=p["train"]/"manifest.json"
    train_manifest(p["train"],False)
    require(tm,labels["manifest_sha256"])
    verify=read(REPO/"gspr_stage2_supervision_validation/config.json")
    e01=read(REPO/"gspr_e01/settings.json")
    if (labels["status"]!="verified" or set(labels["green_levels"])!=set(WEATHER)
        or verify["point_weight"]!=cfg["point_weight"] or hist["point_weight"]!=cfg["point_weight"]
        or e01["draw_order"]["T2"]!=cfg["t2"] or e01["recipes"]["T2"]!=[3,2,2]):
        raise ValueError("Archived point supervision and T2 data contract differ")
    import sys
    sys.path.insert(0,str(REPO/"gspr_e01"))
    from gspr_e01.adapters import retrieve_tree
    from gspr_e01.e01_common import identity as sampler_digest

    base=p["runtime"]/official[-2]
    sampling=dict(method="BaseDataset.retrieve_base_data",scope="this training dataset instance only",
                  transformation="one randint(0,6) per CAV; only selected LiDAR suffix changes",
                  adapted_ast_identity=sampler_digest(ast.dump(retrieve_tree(base.read_text(encoding="utf8")),include_attributes=False)))
    train,train_id,ntrain=catalogue(tm,p["train"]/"train",cfg["train_frames"])
    val,val_id,nval=catalogue(p["val_manifest"],p["validation"],cfg["validation_frames"])
    if set(map(tuple,train))&set(map(tuple,val)):
        raise ValueError("Train and validation cohorts overlap")
    if val!=read(p["val_manifest"])["frame_keys"]:
        raise ValueError("Native validation order differs from audited order")
    gt=fixed_gt(p,val,cfg)
    pilot={tuple(x) for x in hist["frames"]}
    indices=[i for i,v in enumerate(val) if tuple(v) in pilot]
    if len(indices)!=cfg["pilot_frames"]:
        raise ValueError("Frozen Pilot frame keys are not a 180-frame subset")
    assets=[tm,p["val_manifest"],p["lr0_gt"],p["train_audit"],label_audit]
    info=dict(source=source,paths={k:str(v) for k,v in p.items()},config=cfg,official_yaml=pins[YAML],sampling=sampling,
              levels=labels["green_levels"],train_keys=train,validation_keys=val,pilot=indices,
              fixed_gt=gt,pilot_gt=sum(len(gt[i]) for i in indices),
              asset_hashes={str(x):digest(x) for x in assets},
              payload=dict(train=train_id,validation=val_id,train_files=ntrain,validation_files=nval,fixed_gt=identity(gt)))
    cid=bound(prior,info,resume)
    names=dict(**{"RUN_CONTRACT.json":info,"DATA_IDENTITY.json":info["payload"],"POINT_LABEL_AUDIT.json":labels})
    for name,row in names.items():
        write(prior/name,row)
        write(root/name,row)
    write(root/"SOURCE_SHA256.json",read(HERE/"SOURCE_SHA256.json"))
    seal(prior,cid,names)
    print(f'PASS data preflight Train 8083; validation 829/6235; Pilot 180/{info["pilot_gt"]}',flush=True)
