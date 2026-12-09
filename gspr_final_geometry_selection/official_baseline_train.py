"""Independent, native random-initialization AttFuse with observed per-CAV T2 draws."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import monotonic
import os
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gspr_context_propagation_a7.common import array_sha, patched
from gspr_context_propagation_a7.model_adapter import Runtime
from gspr_center_reconstruction_attribution.paired_training_dataset import dataset
from gspr_observation_guided_center_reconstruction.train_receipts import recorded
from gspr_stage2_supervision_validation.checkpoint_audit import config_difference
from gspr_stage2_supervision_validation.training import epochs_on_disk

from .adapter import tensor_hashes
from .common import REPO, WEATHER, bound, checked, digest, identity, read, require, seal, setup_at, write


class OfficialRuntime(Runtime):
    def __init__(self, setup):
        from gspr_context_propagation_a7.common import HERE as A7

        if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("J0 requires one visible HIP device")
        self.paths = {k: Path(v) for k,v in setup["history"]["paths"].items()}
        sys.path.insert(0, str(REPO / "v2xr_official_repro"))
        from observe import bootstrap

        bootstrap(self.paths["runtime"])
        sys.path.append(str(REPO))
        sys.path[1:1] = [str(REPO/x) for x in ("gspr_repe","v2xr_protocol_audit","v2xr_fusion_pot/parallel")]
        from opencood.hypes_yaml import yaml_utils

        self.hypes = yaml_utils.load_yaml(str(self.paths["yaml"]))
        self.train_hypes = yaml_utils.load_yaml(setup["yaml"])
        self.train_hypes.update(root_dir=str(Path(setup["history"]["train"]) / "train"), train_sim=True,
                                eval_sim=False, sim_weather="_fog_0.060", validate_dir=str(self.paths["overlay"]))
        for name in ("model","preprocess","fusion","postprocess","loss"):
            where = config_difference(self.train_hypes[name],self.hypes[name],name)
            if where:
                raise ValueError(f"Official train and frozen evaluation config differ at {where}")
        h = self.train_hypes
        if (h["train_params"] != dict(batch_size=8, epoches=20, eval_freq=1, save_freq=1)
                or h["optimizer"] != dict(core_method="Adam", lr=0.002, args=dict(eps=1e-10, weight_decay=1e-4))
                or h["lr_scheduler"] != dict(core_method="multistep", step_size=[10,15], gamma=0.1)
                or h["model"]["core_method"] != "point_pillar_intermediate"
                or h["loss"]["core_method"] != "point_pillar_loss_opencood"):
            raise ValueError("Official 20-epoch training options differ")
        self.torch, self.device, self.observations = torch, torch.device("cuda:0"), []
        self.native = read(A7 / "config.json")
        self.backend = dict(cudnn_benchmark=torch.backends.cudnn.benchmark,
                            cudnn_deterministic=torch.backends.cudnn.deterministic,
                            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                            deterministic=torch.are_deterministic_algorithms_enabled())

    def make(self):
        from opencood.models.point_pillar_intermediate import PointPillarIntermediate

        return PointPillarIntermediate(self.train_hypes["model"]["args"])

    def check_state(self):
        if (any(m.training for m in self.model.modules()) or any(p.requires_grad for p in self.model.parameters())
                or self.state_sha() != self.state):
            raise ValueError("Frozen official evaluation changed model state")


def signature(native):
    ego = native["ego"]
    values = [v for k in ("processed_lidar","label_dict") for _,v in sorted(ego[k].items())]
    values += [ego[k] for k in ("record_len","object_bbx_center","object_bbx_mask")]
    return array_sha(*(v.numpy() if torch.is_tensor(v) else np.asarray(v) for v in values))


def rng_id(r):
    return identity(dict(python=repr(r["python"]), numpy=repr(r["numpy"][0])+array_sha(r["numpy"][1])+repr(r["numpy"][2:]),
                         cpu=array_sha(r["cpu"].numpy()), gpu=[array_sha(v.numpy()) for v in r["cuda"]]))


def audit_inputs(data, indices, seed_value):
    from checkpoint import rng, restore_rng, seed

    saved = rng()
    try:
        seed(seed_value)
        a = data.traced.native.collate_batch_train([data.traced.native[i] for i in indices])
        expected, after_a = signature(a), rng_id(rng())
        seed(seed_value)
        samples = [data[i] for i in indices]
        roster = [s["_paired"]["rosters"] for s in samples]
        for sample in samples:
            sample.pop("_paired")
        actual, _, info = data.traced.collate(samples)
        if signature(actual) != expected or rng_id(rng()) != after_a:
            raise ValueError("Readonly weather-label auditing changed native student inputs/GT or random states")
        return dict(student_gt_sha=expected, rng_sha=after_a, roster=roster, requested=indices, counts=info)
    finally:
        restore_rng(saved)


class ReadAudit:
    """Observe every native T2 LiDAR read, including attempts discarded for empty GT."""
    def __init__(self, paired):
        self.paired = paired

    def __len__(self):
        return len(self.paired)

    def __getitem__(self, index):
        from opencood.utils import pcd_utils

        traced = self.paired.traced
        retrieve = traced.native.retrieve_base_data
        attempts = []

        def observe(requested, *args, **kwargs):
            read_points = pcd_utils.pcd_to_np
            report = dict(index=int(requested), reads=[])
            attempts.append(report)

            def observe_points(path, *a, **kw):
                if kw.get("get_weather", False):
                    resolved = Path(path).resolve(strict=True)
                    rel = resolved.relative_to(traced.root).as_posix()
                    pair, weather = traced.pair_key(resolved)
                    report["reads"].append(dict(pair=pair, weather=weather, path=rel, sha=traced.hashes[rel]))
                return read_points(path, *a, **kw)

            with patched(pcd_utils, "pcd_to_np", observe_points):
                return retrieve(requested, *args, **kwargs)

        with patched(traced.native, "retrieve_base_data", observe):
            item = self.paired[index]
        side = item["_paired"]
        if side["attempts"] != [r["index"] for r in attempts] or not all(r["reads"] for r in attempts):
            raise ValueError("Raw T2 draw audit and native empty-GT attempts disagree")
        side["t2_attempts"] = attempts
        return item

    def collate(self, samples):
        return self.paired.collate(samples)


@contextmanager
def attempt_log(folder):
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "t2_attempts.partial"
    with gzip.open(temp, "wt", encoding="utf8") as stream:
        yield stream
    os.replace(temp, folder / "t2_attempts.jsonl.gz")


def choose_earliest(rows):
    if not rows or any(r["clean_O_AP70"] is None for r in rows):
        raise ValueError("Missing official Clean O metric for selection")
    return max(rows, key=lambda r: (r["clean_O_AP70"], -r["epoch"]))


def clean_eval(root, smoke, epoch, sha):
    tag = "smoke" if smoke else "train"
    folder = root / "evaluation" / "J0" / tag / f"clean{epoch:02d}" / sha
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH","")
    subprocess.run([sys.executable,"-B","-u","-m", __package__+".scheduler","--worker","j0-clean",
                    "--job","J0","--epoch",str(epoch),"--weight",sha, *(["--smoke"] if smoke else [])],
                   check=True, cwd=REPO, env=env)
    summary = read(folder/"METRICS.json")
    return summary["clean"]["base"]["O"]["0.7"]["ap"], folder/"METRICS.json"


def audited_config(setup):
    return setup["config"] | dict(height=100, width=352, stride=2, origin_xy=[-140.8,-40.0], step_xy=[0.8,0.8])


def run(root, smoke, resume):
    setup = setup_at(root,"J0")
    cfg, h = audited_config(setup), setup["history"]
    stage = "smoke" if smoke else "train"
    folder = root / stage / "J0"
    cid = bound(folder, dict(source=setup["source"], setup=identity(setup), stage=stage, job="J0"), resume)
    if checked(folder):
        return
    rt = OfficialRuntime(setup)
    from checkpoint import restore, rng, restore_rng, save, seed, state
    from models import integration
    from opencood.data_utils.datasets import build_dataset
    from opencood.loss.point_pillar_loss_opencood import PointPillarLossOpenCOOD
    from opencood.tools import train_utils

    seed(cfg["seed"])
    archived = rt.hypes
    rt.hypes = rt.train_hypes
    data, sampler = dataset(rt, h, cfg, True)
    rt.hypes = archived
    sample_indices = np.linspace(0,len(data)-1,32,dtype=int).tolist()
    manifest = read(Path(h["train"]) / "manifest.json")
    offset = 0
    for scene in manifest["scenes"]:
        if len(scene["agents"]) == 1:
            if offset not in sample_indices:
                sample_indices[-1] = offset
            break
        offset += len(scene["timestamps"])
    input_check = audit_inputs(data, sample_indices[:7]+sample_indices[-1:], cfg["seed"]+7001)
    if smoke:
        data.indices = sample_indices
    val_cfg = deepcopy(rt.train_hypes)
    val_cfg["train_sim"] = False
    valid = build_dataset(val_cfg, visualize=False, train=False)
    if len(valid) != 829 or valid.train or valid.eval_sim or valid.data_augmentor.train:
        raise ValueError("Official loss validation roster is not the full unaugmented Clean set")
    clean = Subset(valid,range(16)) if smoke else valid
    opts = dict(batch_size=8,num_workers=16,shuffle=True,pin_memory=True,drop_last=True,prefetch_factor=4)
    observed = ReadAudit(data)
    loader = DataLoader(observed,collate_fn=observed.collate,**opts)
    val_loader = DataLoader(clean,collate_fn=data.traced.native.collate_batch_train,**opts)
    before_init = rng()
    bare = rt.make()
    after_native = rng()
    initial = tensor_hashes(bare)
    restore_rng(before_init)
    # CPU audit replica only. Neither its parameters nor its outputs enter J0 training.
    future = integration.PointPillarGsprOfficial(rt.train_hypes["model"]["args"])
    future_hash = tensor_hashes(future)
    if any(initial[k] != future_hash.get(k) for k in initial) or rng_id(rng()) != rng_id(after_native):
        raise ValueError("GSPR registration changes official shared initialization or subsequent RNG")
    restore_rng(after_native)
    del future
    if any(k.startswith(("gspr.","og_")) for k in initial):
        raise ValueError("Bare native AttFuse unexpectedly contains new modules")
    model = bare.to(rt.device)
    criterion = PointPillarLossOpenCOOD(rt.train_hypes["loss"]["args"]).to(rt.device)
    opt = train_utils.setup_optimizer(rt.train_hypes, model)
    scheduler = train_utils.setup_lr_schedular(rt.train_hypes, opt, n_iter_per_epoch=len(loader))
    modules = rt.module_audit()
    direct = dict(common=cfg, source=setup["source"], train=setup["train"], t2_implementation=sampler,
                  sampler_sha=setup["sampler_sha"], native_sources=modules, native_backend=rt.backend,
                  upstream_identity=identity(setup["upstream"]), official_yaml_sha=digest(setup["yaml"]),
                  fixed=setup["fixed"], validation_manifest=digest(rt.paths["audit"]/"input_manifest.json"),
                  input_parity=input_check, shared_initial=initial, shared_initial_id=identity(initial),
                  rng_before_init=rng_id(before_init), rng_after_init=rng_id(after_native),
                  excluded_training_sources=["validation","test"], status="verified")
    contract_file = root / "FINAL_20E_COMMON_CONTRACT.json"
    if contract_file.is_file() and read(contract_file) != direct:
        raise ValueError("20-epoch common contract changed since acceptance")
    write(contract_file,direct)
    write(folder/"J0_INITIALIZATION_REPORT.json",dict(architecture=type(model).__name__, loss=type(criterion).__name__,
          shared=initial, identity=identity(initial), audit_future_equal=True))
    write(folder/"TRAINING_FAIRNESS_AUDIT.json",direct)
    n_epoch = 1 if smoke else 20
    rows = epochs_on_disk(folder,cid,n_epoch)
    if rows:
        restore(folder/"epochs"/f"{len(rows):02d}"/"state.pth", model,opt,scheduler,criterion,cid,len(rows))
    for epoch in range(len(rows)+1,n_epoch+1):
        start = monotonic()
        dest = folder/"epochs"/f"{epoch:02d}"
        model.train()
        loss_values, weather, all_draws = [], Counter(), Counter()
        counts = Counter()
        state_before = rng_id(rng())
        lr = [float(g["lr"]) for g in opt.param_groups]
        if len(loader)!=(4 if smoke else 1010):
            raise ValueError("Unexpected actual official epoch size")
        with attempt_log(dest) as trace:
            for step, (batch, _, audit, sides, _) in enumerate(recorded(loader,dest),1):
                native = train_utils.to_device(batch,rt.device)["ego"]
                native["epoch"] = epoch-1
                opt.zero_grad(set_to_none=True)
                out = model(native)
                if set(out) != {"psm","rm"}:
                    raise ValueError("J0 forward is not the native detection path")
                loss = criterion(out,native["label_dict"])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite J0 detection loss")
                loss.backward()
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise ValueError("Nonfinite J0 detection gradients")
                opt.step()
                loss_values.append(float(loss.detach()))
                for s in sides:
                    weather.update(s["conditions"])
                    all_draws.update(r["weather"] for attempt in s["t2_attempts"] for r in attempt["reads"])
                    trace.write(json.dumps(dict(step=step, requested=s["requested"], attempts=s["t2_attempts"]),
                                           ensure_ascii=True, allow_nan=False)+"\n")
                    counts.update(frames=1, retries=len(s["attempts"])-1, gt=len(s["ids"]),
                                  multi_vehicle=int(len(s["rosters"])>1),
                                  sparse=int(any(0<sum(int(x["points"][i]) for x in s["student"])<=20 for i in range(len(s["ids"])))))
                if step==1 or step%25==0 or step==len(loader):
                    write(folder/"TRAINING_STATUS.json",dict(epoch=epoch,step=step,epochs=n_epoch,last_committed=len(rows)))
                    print(f"J0 {stage} epoch {epoch}/{n_epoch} batch {step}/{len(loader)}",flush=True)
        if len(loss_values)!=len(loader) or not all(weather[w] for w in WEATHER) or not counts["multi_vehicle"] or not counts["sparse"]:
            raise ValueError(f"J0 actual sample schedule or smoke coverage failed: {counts}, {weather}")
        save(dest/"weights.pth",model.state_dict())
        weight = digest(dest/"weights.pth")
        model.eval()
        valid_losses = []
        with torch.no_grad():
            for val in val_loader:
                v = train_utils.to_device(val,rt.device)["ego"]
                v["epoch"] = epoch-1
                loss = criterion(model(v),v["label_dict"])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite J0 Clean native validation loss")
                valid_losses.append(float(loss))
        torch.cuda.empty_cache()
        ap, ap_file = clean_eval(root,smoke,epoch,weight)
        scheduler.step(epoch-1)
        save(dest/"state.pth",state(model,opt,scheduler,criterion,epoch,cid))
        if smoke:
            with torch.no_grad():
                current = model(native)
                restore(dest/"state.pth",model,opt,scheduler,criterion,cid,epoch)
                restored = model(native)
            for k in current:
                torch.testing.assert_close(current[k],restored[k],atol=0,rtol=0)
        row = dict(contract=cid,epoch=epoch,updates=len(loss_values),counts=counts,actual_weather=weather,all_draws=all_draws,
                   augmentation_calls=0,train_loss=sum(loss_values)/len(loss_values),
                   validation_loss=sum(valid_losses)/len(valid_losses), clean_O_AP70=ap,
                   clean_receipt=str(ap_file), clean_sha=digest(ap_file), rng_before=state_before,
                   lr=lr,next_lr=[float(g["lr"]) for g in opt.param_groups],seconds=monotonic()-start,
                   hashes={n:digest(dest/n) for n in ("weights.pth","state.pth","samples.jsonl.gz","t2_attempts.jsonl.gz")})
        write(dest/"EPOCH.json",row)
        rows.append(row)
    for row in rows:
        require(row["clean_receipt"],row["clean_sha"])
    reports = {"J0_T2_SAMPLING_AUDIT.json": [dict(epoch=r["epoch"], weather=r["actual_weather"], all_draws=r["all_draws"],
                                                  counts=r["counts"], samples_sha=r["hashes"]["samples.jsonl.gz"],
                                                  draw_trace_sha=r["hashes"]["t2_attempts.jsonl.gz"]) for r in rows],
               "J0_TRAINING_HISTORY.json":dict(epochs=rows,total_updates=sum(r["updates"] for r in rows),
                                             initial=identity(initial), best_clean=None if smoke else choose_earliest(rows)["epoch"])}
    if smoke:
        reports["SMOKE_TEST_REPORT.json"] = dict(restored_exact=True,official_clean_ap=rows[0]["clean_O_AP70"])
    for name,value in reports.items():
        write(folder/name,value)
    seal(folder,cid,[*reports,"J0_INITIALIZATION_REPORT.json","TRAINING_FAIRNESS_AUDIT.json",
                     *(f"epochs/{r['epoch']:02d}/{n}" for r in rows for n in (*r["hashes"],"EPOCH.json"))])
