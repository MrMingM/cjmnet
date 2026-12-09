"""Paired, resumable official O/O*/F inference with isolated geometry inspection."""
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import torch

from gspr_center_reconstruction_attribution.adapter import register as register_r4
from gspr_center_reconstruction_attribution.evaluate import clean_with_exclusions
from gspr_center_reconstruction_r0r3.receipts import frame_scope, scope_frames
from gspr_context_propagation_a7.dataset_adapter import verify_pair
from gspr_context_propagation_a7.evaluate import match
from gspr_elga_mecc_diagnostics.evidence import maps
from gspr_evidential_geometry_cooperation.preflight import runtime
from gspr_joint_degradation_diagnostics.scoring import count_scores
from gspr_joint_degradation_diagnostics.v2xr_joint.dataset_adapter import Dataset
from gspr_observation_guided_center_reconstruction.evaluate import original_quality, target_data, truth
from gspr_stage2_supervision_validation.checkpoint_audit import set_weights

from .adapter import Adapter, Capture, POLICY, register
from .common import WEATHER, bound, checked, csv_report, digest, identity, read, require, seal, setup_at, write
from .complexity import parameters, probe
from .feedback_switch import check
from .geometry_diagnostics import observe, publish as geometry_reports


def original_protocol(pred, gt):
    from support import corner_array

    values = (None,None) if pred["none"] else (torch.tensor(pred["boxes"], dtype=torch.float32),
                                              torch.tensor(pred["scores"],dtype=torch.float32))
    return dict(none=pred["none"], boxes=pred["boxes"],scores=pred["scores"],
                matches=match(*values,gt,corner_array(gt)))


def protocol_scores(rows):
    result = dict(F=count_scores([x["prediction"] for x in rows],True))
    if all("original" in x for x in rows):
        native = [r["original"] for r in rows]
        result["O*"] = count_scores(native,True)
        result["O"] = count_scores([{"matches":{q:(m | {"gt":0} if x["none"] else m)
                                                for q,m in x["matches"].items()}} for x in native],True)
    return result


def physical_mask(sample, labels, device, native=False):
    coords = sample["ego"]["processed_lidar"]["voxel_coords"][:,0] if native else None
    shape = labels[0]["physical"].shape[1]
    vals = (np.zeros((int((coords==i).sum()),shape),bool) if native and scan.fallback else label["physical"]
            for i,(scan,label) in enumerate(zip(sample["scans"],labels,strict=True)))
    return torch.as_tensor(np.concatenate(list(vals)),device=device)


def infer(rt, ds, sample, callback=None, native=False):
    return rt.infer(ds,sample,sample["slots"],hooks=(callback,) if callback is not None else (),
                    candidate_trace=False,fingerprint=True,native=native)[0]


@torch.inference_mode()
def matched_frame(rt,ds,sample,clean,clear_labels,frozen,cfg,active,with_switch,geo,exclusions,gt,smoke,historical):
    verify_pair(clean,sample)
    boxes, labels = target_data(sample,cfg)
    obs = truth(sample,clear_labels,labels,cfg,original_quality(frozen,sample,ds,rt.device))
    ids = [x["id"] for x in obs]
    for t,i in zip(obs,range(len(obs)),strict=True):
        t["source_points"] = [int(v["points"][i]) for v in labels]
        t["multi_visible"] = sum(v>0 for v in t["source_points"])>1
    mask = physical_mask(sample,labels,rt.device)
    has = any(len(s.ids) for s in sample["slots"])
    def detector(feedback,capture=False,part=None,mask=mask):
        return (Capture if capture else Adapter)(rt.model,cfg,mask,geometry_scope=part,feedback_enabled=feedback)

    on = detector(active, True, "ego" if geo and not active else "all" if geo else None) if has and (
        geo or with_switch or smoke) else detector(active) if has else None
    base = infer(rt,ds,sample,on)
    if historical is not None:
        for key,value in (("slot_sha",sample["slot_input_sha256"]),("fixed_ids",ids),
                          ("roster",[s.cav for s in sample["scans"]])):
            if historical[key]!=value:
                raise ValueError(f"Historical R4 scope differs at {key}")
        for k in ("scores","boxes"):
            np.testing.assert_allclose(base[k],historical["arms"]["base"]["prediction"][k],
                                       atol=cfg["equivalence_atol"],rtol=cfg["equivalence_rtol"])
    def raw_o(pred,feedback):
        if any(s.fallback for s in sample["scans"]):
            old = detector(feedback,mask=physical_mask(sample,labels,rt.device,native=True))
            pred = infer(rt,ds,sample,old,native=True)
        return original_protocol(pred,gt)

    arms = dict(base=dict(prediction=base,original=raw_o(base,active)))
    output = dict(arms=arms,truth=obs,roster=[s.cav for s in sample["scans"]],fixed_ids=ids,
                  slot_sha=sample["slot_input_sha256"])
    if with_switch:
        if has:
            off = detector(False,True)
            off_pred = infer(rt,ds,sample,off)
            output["feedback"] = check(rt,ds,sample,on,off)
        else:
            off_pred = base
            output["feedback"] = dict(empty=True,ego_cells=0)
        arms["off"] = dict(prediction=off_pred,original=raw_o(off_pred,False))
    if has and geo:
        traced = maps(sample,boxes,exclusions,cfg)
        output["geometry"], output["matched_geometry"] = observe(rt.model,on,traced,boxes,ids,cfg)
    if has and smoke:
        off_aux = infer(rt,ds,sample,detector(active))
        with_aux = infer(rt,ds,sample,detector(active,part="all"))
        if any(off_aux[k]!=with_aux[k] for k in ("tensor_hashes","scores","boxes")):
            raise ValueError("Enabling training Geometry changed frozen detector prediction")
        output["geometry_off_exact"] = True
    return output


def publish(folder, rows, *, expect=None, geometry=False, smoke=False):
    data = defaultdict(lambda:defaultdict(list))
    result, feedback, probes = {}, defaultdict(list), defaultdict(list)
    n_parity = 0
    for row in rows:
        for w, value in row["payload"]["weather"].items():
            for arm, pred in value["arms"].items():
                data[w][arm].append(pred)
            if "feedback" in value:
                feedback[w].append(dict(frame=row["payload"]["frame"],**value["feedback"]))
            for arm, record in value.get("complexity",{}).items():
                probes[w].append(dict(arm=arm,frame=row["payload"]["frame"],**record))
            n_parity += int(value.get("geometry_off_exact",False))
    lines = []
    for w, arms in data.items():
        result[w] = {k:protocol_scores(v) for k,v in arms.items()}
        for k, protocols in result[w].items():
            if expect and protocols["F"]["0.7"]["GT"]!=expect:
                raise ValueError(f"Unexpected fixed GT denominator {w}/{k}")
            for protocol, scores in protocols.items():
                lines.extend(dict(weather=w,arm=k,protocol=protocol,iou=q,frames=len(arms[k]),**a)
                             for q,a in scores.items())
    files = ["METRICS.json","AP_COMPARISON.csv","COMPLEXITY_REPORT.json"]
    write(folder/"METRICS.json",result)
    csv_report(folder/"AP_COMPARISON.csv",lines)
    write(folder/"COMPLEXITY_REPORT.json",dict(samples=probes,method="two warmups, three synchronized readings; shared preprocessing/postprocess; probe MACs use separate forward"))
    if feedback:
        write(folder/"FEEDBACK_FEATURE_CHANGE_REPORT.json",feedback)
        files.append("FEEDBACK_FEATURE_CHANGE_REPORT.json")
    if smoke:
        if not n_parity:
            raise ValueError("No real frozen Geometry smoke equivalence compared")
        write(folder/"BASELINE_EQUIVALENCE_REPORT.json",dict(exact_frames_and_conditions=n_parity))
        files.append("BASELINE_EQUIVALENCE_REPORT.json")
    if geometry:
        files.extend(geometry_reports(folder,rows))
    return files


def matched(root,job,smoke,resume):
    setup = setup_at(root,job)
    cfg,history = setup["config"],setup["history"]
    stage = "smoke" if smoke else "train"
    train = root/stage/job
    if job != "R4" and not checked(train):
        raise ValueError(f"Missing sealed training of {job}/{stage}")
    rt,native = runtime(history)
    if rt.env != setup["runtime"]:
        raise ValueError("Native evaluation environment changed")
    set_weights(rt,history["s1"],history["s1_sha256"])
    prior = deepcopy(rt.model.gspr).eval().requires_grad_(False)
    if job=="R4":
        register_r4(rt.model,"R4",cfg)
        active = False
    else:
        _,active = register(rt.model,job,cfg,setup["m_config"])
    rt.model.to(rt.device).eval().requires_grad_(False)
    ds = Dataset(rt.paths,native,rt.hypes)
    if [list(k) for k in ds.keys]!=setup["full"] or ds.pins!=history["fixed"]:
        raise ValueError("Fixed evaluation inventory differs")
    pilot = [tuple(k) for k in setup["pilot"]]
    scopes = [("smoke",2)] if smoke else [("full6",6)] if job=="R4" else [("pilot3",3),("pilot6",6),("full6",6)]
    from gspr_elga_mecc_diagnostics.h2_frozen_evaluate import sample_smoke
    pilot_indices = [ds.keys.index(k) for k in pilot]
    probe_indices = sample_smoke(ds,pilot_indices,range(len(ds.keys)),dict(smoke_per_scene=2))
    from gspr_context_propagation_a7.common import select_even
    probe_keys = set(select_even(pilot, 3))
    for phase,epoch in scopes:
        full = phase=="full6"
        with_switch = active and (full or smoke)
        if job=="R4":
            ref = setup["refs"]["R4"]
            path,sha = Path(ref["path"]),ref["weight"]
            historical = iter(scope_frames(Path(ref["scopes"]["full6"]["path"]),"R4",ref["source"],sha))
        else:
            d = train/"epochs"/f"{epoch:02d}"
            path,sha = d/"weights.pth",read(d/"EPOCH.json")["hashes"]["weights.pth"]
            historical = None
        set_weights(rt,path,sha)
        selected = ds.keys if full else [ds.keys[i] for i in probe_indices] if smoke else pilot
        lookup = {k:ds.keys.index(k) for k in selected}
        folder = root/"evaluation"/job/phase
        source = ds.audit_source(list(lookup.values()),("fog","snow"))
        if not all(v["verified"] for v in source.values()):
            raise ValueError("Unverified held-out point origins")
        request = dict(variant=job,code=setup["source"],setup=identity(setup),scope=phase,epoch=epoch,weight=sha,
                       frames=[list(k) for k in selected],fixed=ds.pins,feedback_switch=with_switch,source_labels=source)

        def compute(key, assets):
            idx = lookup[key]
            clear, excluded = clean_with_exclusions(ds,idx) if full else (ds.read_labelled(idx,"clean",True),np.empty((0,7)))
            _, clear_labels = target_data(clear,cfg)
            results = {}
            # Match historical receipts by the key even if some current frames were already committed.
            old = None
            if historical is not None:
                for row in historical:
                    if tuple(row["payload"]["frame"]) == key:
                        if row["key"]["assets"] != assets:
                            raise ValueError("R4 historical input asset identity changed")
                        old = row["payload"]["weather"]
                        break
                if old is None:
                    raise ValueError("Missing historical R4 frame receipt")
            for w in WEATHER:
                s = clear if w=="clean" else ds.read_labelled(idx,w,True)
                gt = ds.frames[idx]["conditions"][w]["final_gt"]
                # R4 Geometry statistics use H3 membership; detection below uses the archived physical mask.
                row = matched_frame(rt,ds,s,clear,clear_labels,prior,cfg,active,with_switch,full,excluded,gt,smoke,
                                    old[w] if old is not None else None)
                if full and key in probe_keys and any(len(x.ids) for x in s["slots"]):
                    mask = physical_mask(s,target_data(s,cfg)[1],rt.device)
                    disabled = infer(rt,ds,s,Adapter(rt.model,cfg,mask,feedback_enabled=active))
                    tested = row["arms"]["base"]["prediction"]
                    if any(tested[k]!=disabled[k] for k in ("tensor_hashes","scores","boxes")):
                        raise ValueError("Trained frozen detection changed when Geometry was omitted")
                    row["geometry_off_exact"] = True
                    row["complexity"] = {"base":probe(rt,ds,s,lambda:Adapter(rt.model,cfg,mask,feedback_enabled=active),feedback=active)}
                    if active:
                        row["complexity"]["off"] = probe(rt,ds,s,lambda:Adapter(rt.model,cfg,mask))
                results[w]=row
            return dict(frame=list(key),weather=results)

        def summary(stream):
            rows = list(stream) if not full else stream
            if full:
                # Geometry and scores each stream the indexed files independently.
                files = publish(folder,rows,expect=6224)
                files.extend(geometry_reports(folder,scope_unsealed(folder)))
            else:
                files = publish(folder,rows,expect=None if smoke else 1200,smoke=smoke)
            write(folder/"PARAMETERS.json",parameters(rt.model,active))
            return [*files,"PARAMETERS.json"]

        def verify():
            require(path,sha)
            rt.check_state()

        frame_scope(folder,request,selected,lambda k:ds.frame_input(lookup[k]),compute,summary,verify,resume)


def scope_unsealed(folder):
    from gspr_center_reconstruction_r0r3.receipts import load
    return load(folder,read(folder/"CONTRACT.json"),read(folder/"RESULT_INDEX.json"))


def official(root,smoke,resume,epoch=None,clean_only=False,weight=None):
    from types import SimpleNamespace
    from .official_baseline_train import OfficialRuntime, choose_earliest
    setup = setup_at(root,"J0")
    tag = "smoke" if smoke else "train"
    train = root/tag/"J0"
    rt = OfficialRuntime(setup)
    import evaluate as protocol
    from predict import generate
    from common import link
    from support import patched
    from gspr_context_propagation_a7.common import select_even

    ds = Dataset(rt.paths,rt.native,rt.hypes)
    if ds.pins!=setup["fixed"]:
        raise ValueError("J0 fixed validation identity changed")
    history = None
    if clean_only:
        phases = [(f"{tag}/clean{epoch:02d}/{weight}",epoch)]
    else:
        if not checked(train):
            raise ValueError("J0 full eval requires sealed native training")
        history = read(train/"J0_TRAINING_HISTORY.json")
        if smoke:
            phases=[("smoke_all",1)]
        else:
            if history["total_updates"]!=20200:
                raise ValueError("J0 official update schedule is incomplete")
            best=choose_earliest(history["epochs"])["epoch"]
            phases=[("epoch20",20),("best_clean",best)]
    selected = ds.keys[:12] if smoke else ds.keys
    manifest = read(rt.paths["audit"]/"input_manifest.json")
    manifest["overlay"] = str(rt.paths["overlay"])
    native_contract = read(rt.paths["audit"]/"protocol.json")
    for w in WEATHER:
        native_contract["evaluated_configs"][w]["validate_dir"] = manifest["overlay"]
    evidence = dict(input_manifest=manifest,b=native_contract,frames=ds.frames,d1b_artifact_sha256=ds.pins)
    evidence["b"]["selected_frame_keys"] = [list(k) for k in ds.keys]
    sample_indices = select_even(ds.choose()[0], 3)
    for phase,n in phases:
        path = train/"epochs"/f"{n:02d}"/"weights.pth"
        sha = weight if clean_only else history["epochs"][n-1]["hashes"]["weights.pth"]
        folder=root/"evaluation"/"J0"/phase
        request=dict(variant="J0",code=setup["source"],setup=identity(setup),epoch=n,scope=phase,weight=sha,
                     frame_keys=[list(k) for k in selected],fixed=ds.pins,conditions=["clean"] if clean_only else list(WEATHER),
                     loader_workers=16,inference_seed=20261016,physical=os.environ["ROCR_VISIBLE_DEVICES"])
        require(path,sha)
        cid=bound(folder,request,resume or clean_only)
        if checked(folder):
            for entry in read(folder/"prediction_manifest.json")["files"]:
                require(entry["path"],entry["sha256"])
            continue
        assets={f"{i:04d}":identity(ds.frame_input(i)) for i in range(len(selected))}
        write(folder/"INPUT_ASSET_INDEX.json",assets)
        alias=folder/"evaluation_model"
        alias.mkdir(exist_ok=True)
        yaml_file=alias/"config.yaml"
        if not yaml_file.exists():
            yaml_file.write_bytes(rt.paths["yaml"].read_bytes())
        require(yaml_file,digest(rt.paths["yaml"]))
        for alias_name in ("0.pth","net_epoch0.pth"):
            link(path,alias/alias_name)
        args=SimpleNamespace(model_dir=str(alias),runtime_root=str(rt.paths["runtime"]),stage="all")
        contract=request | dict(identity=cid)
        manifests={w:generate(w,folder,args,evidence,contract) for w in request["conditions"]}
        with patched(protocol,"CONDITIONS",tuple(request["conditions"])):
            scores, _, _ = protocol.replay(folder,evidence,contract,manifests)
        metrics={}
        for w,row in scores.items():
            if not smoke and row["counts"]["fixed_gt"]!=6224:
                raise ValueError("Official fixed target count changed")
            metrics[w]=dict(base={p:{str(q/100):{"ap":values[f"ap{q}"]} for q in (30,50,70)}
                                      for p,values in row["AP"].items()},native=row)
        write(folder/"METRICS.json",metrics)
        files=["METRICS.json","INPUT_ASSET_INDEX.json","gt_manifest.json","prediction_manifest.json",
               "per_frame_metrics.jsonl","removed_gt_metrics.jsonl"]
        for w in request["conditions"]:
            for p in ("O","Ostar","F"):
                stat_file=f"stat_{w}_{p}.json"
                files.append(stat_file)
                for q,row in read(folder/stat_file).items():
                    tp,fp=sum(row["tp"]),sum(row["fp"])
                    metrics[w]["base"]["O*" if p=="Ostar" else p][q].update(
                        GT=row["gt"],TP=tp,FP=fp,FN=row["gt"]-tp)
            files.append(f"predictions/{w}/manifest.json")
        write(folder/"METRICS.json",metrics)
        if not clean_only:
            rt.model=rt.make().to(rt.device).eval().requires_grad_(False)
            set_weights(rt,path,sha)
            probes=defaultdict(list)
            if not smoke:
                for i in sample_indices:
                    for w in WEATHER:
                        sample=ds.read_frame(i,w)
                        if len(sample["ego"]["processed_lidar"]["voxel_coords"]):
                            probes[w].append(dict(arm="base",frame=list(ds.keys[i]),**probe(rt,ds,sample,None,bare=True)))
            write(folder/"COMPLEXITY_REPORT.json",dict(samples=probes,method="two warmups, three synchronized readings"))
            write(folder/"PARAMETERS.json",parameters(rt.model,False))
            files.extend(["PARAMETERS.json","COMPLEXITY_REPORT.json"])
            rt.check_state()
        require(path,sha)
        seal(folder,cid,files)
