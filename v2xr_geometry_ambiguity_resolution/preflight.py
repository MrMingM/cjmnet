"""Verify the immutable D run, scan Train-only support and seal a shared G contract."""
from collections import Counter
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_conditional_task_utility.data import Dataset as DDataset
from v2xr_conditional_task_utility.training import hashes
from v2xr_raygen_e0e3.stable_crop import configure

from .common import (HERE, JOBS, REPO, bound, checked, d, identity, old_checkpoint, original, read,
                     require, restore_common, seal, source_id, write)
from .distributions import NAMES
from .geometry_targets import associate
from .model import build

RUNTIME = (
    "models/point_pillar_intermediate_lrf.py", "models/common_modules/att_bev_backbone.py",
    "models/common_modules/self_attn.py", "models/common_modules/pillar_vfe.py",
    "data_utils/post_processor/voxel_postprocessor.py", "utils/transformation_utils.py", "utils/eval_utils_opv2v.py",
    "data_utils/datasets/opv2v/basedataset.py", "data_utils/datasets/opv2v/intermediate_fusion_dataset.py",
    "loss/point_pillar_loss.py", "hypes_yaml/V2X-R/L_4DR_Fusion/V2XR_AttFuse.yaml",
)


def anchor_grid(processor):
    anchors = processor.generate_anchor_box()
    if (processor.params["order"] != "hwl" or anchors.shape != (100, 352, 2, 7)
            or not np.array_equal(anchors[:, :, 0, :6], anchors[:, :, 1, :6])
            or not np.allclose(anchors[0, 0, 0, 4:6], [1.6, 3.9], atol=1e-6)
            or not np.allclose(np.diff(anchors[0, :, 0, 0]), .8, rtol=0, atol=1e-6)
            or not np.allclose(np.diff(anchors[:, 0, 0, 1]), .8, rtol=0, atol=1e-6)):
        raise ValueError("Official anchor dimensions or order differs")
    return anchors


class TrainingTargets(DDataset):
    def __getitem__(self, index):
        # A unique per-training-frame draw makes this coverage scan independently resumable.
        requested = index if self.indices is None else self.indices[index]
        random.seed(20261017 + requested)
        np.random.seed(20261017 + requested)
        item, rows, trace = super().__getitem__(index)
        ego = item["ego"]
        box = ego["object_bbx_center"][ego["object_bbx_mask"] > 0]
        _, _, _, values, _, audit = associate(ego["label_dict"], ego["anchor_box"], box)
        absolute = np.abs(values[:, :4])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite matched geometry values in Train {trace['frame']}")
        return dict(requested=requested, frame=trace["frame"], audit=audit, cells=len(values),
                    absolute_max=absolute.max(0, initial=0).tolist(),
                    supported=(absolute <= self.widths).sum(0).tolist(),
                    box_count=len(box), cars=len(rows))


def scan(folder, h, info, cfg, run_id):
    ds = TrainingTargets(h, info, "train")
    initial = np.asarray(cfg["range_half_widths"])
    ds.widths = initial
    if [list(k) for k in ds.keys] != info["train_keys"]:
        raise ValueError("Train frame roster differs")
    anchors = anchor_grid(ds.native.post_processor)
    n = len(ds)
    records = []
    for start in range(0, n, 256):
        end = min(start + 256, n)
        out = folder / "coverage" / f"{start:04d}.json"
        if out.exists():
            blob = read(out)
            if blob["contract"] != run_id or blob["sha"] != identity(blob["rows"]):
                raise ValueError(f"Train-only scan cache changed: {out}")
            rows = blob["rows"]
        else:
            ds.indices = list(range(start, end))
            loader = DataLoader(ds, batch_size=None, num_workers=cfg["workers"], collate_fn=unchanged)
            rows = list(loader)
            write(out, dict(contract=run_id, rows=rows, sha=identity(rows)))
        if [r["requested"] for r in rows] != list(range(start, end)):
            raise ValueError("Train-only coverage cache roster differs")
        records.extend(rows)
        print(f"TRAIN SUPPORT {end}/{n}", flush=True)
    cells = sum(x["cells"] for x in records)
    if not cells:
        raise ValueError("No finite Train geometry targets with an unambiguous identity")
    covered = np.sum([x["supported"] for x in records], axis=0)
    maximum = np.max([x["absolute_max"] for x in records], axis=0)
    before = covered / cells
    final = initial.copy()
    for i in np.flatnonzero(before < cfg["min_train_support_fraction"]):
        spacing = initial[i] / 8
        # Keep 17 bins and expand symmetrically using only the audited Train values.
        final[i] = np.ceil(maximum[i] / spacing) * spacing
    after_count = np.where(final >= maximum, cells, covered)
    after = after_count / cells
    cfg["range_half_widths"] = final.tolist()
    result = dict(frames=n, matched_positive_cells=cells, names=NAMES, initial_widths=initial.tolist(),
                  effective_widths=final.tolist(), coverage_before=[*before.tolist(), 1.],
                  coverage_after=[*after.tolist(), 1.],
                  max_train_absolute=maximum.tolist(),
                  out_of_range_before=[*(cells - covered).tolist(), 0],
                  out_of_range_after=[*(cells-after_count).tolist(), 0])
    audit = Counter()
    for row in records:
        audit.update(row["audit"])
    if not audit["positive_cells"]:
        raise ValueError("Train anchor identity audit yielded no positive positions")
    smoke_indices = sorted(range(n), key=lambda i: (-records[i]["cars"], i))[:8]
    smoke_indices.extend(i for i in np.linspace(0, n - 1, 32, dtype=int).tolist() if i not in smoke_indices)
    return anchors, result, dict(audit), smoke_indices[:32]


def unchanged(value):
    return value


def run(root, old, resume):
    info, _ = original(old)
    runtime = Path(info["paths"]["runtime"])
    d.protect(root, [Path(p) for p in info["paths"].values()])
    configure(torch)
    pins = read(REPO / "v2xr_official_repro/UPSTREAM.json")["files"]
    runtime_files = {"opencood/" + p: pins["opencood/" + p] for p in RUNTIME}
    for p, sha in runtime_files.items():
        require(runtime / p, sha)
    cfg = read(HERE / "config.json")
    if (info["pilot_gt"] != 1203 or len(info["pilot"]) != 180
            or sum(len(info["fixed_gt"][i]) for i in info["pilot"]) != 1203
            or len(info["train_keys"]) // cfg["batch_size"] != cfg["updates_per_epoch"]):
        raise ValueError("Historical Train/Pilot frame or GT count differs")
    checkpoint = old_checkpoint(old, info)
    h = official_hypes(info)
    request = dict(source=source_id(), historical_root=str(old), data_contract=identity(info), checkpoint=checkpoint,
                   runtime_files=runtime_files, torch=str(torch.__version__), recipe=info["config"]["t2"],
                   pilot=info["pilot"], pilot_gt=info["pilot_gt"],
                   nominal_config=cfg.copy())
    folder = root / "preflight"
    run_id = bound(folder, request, resume or (folder / "COMPLETE.json").is_file())
    if checked(folder):
        print("REUSE verified common preflight", flush=True)
        return
    anchors, support, target_audit, smoke_indices = scan(folder, h, info, cfg, run_id)
    from observe import module_inventory
    module_inventory(runtime)
    initial = {}
    for job in JOBS:
        torch.manual_seed(cfg["seed"])
        model, _ = build(h, info, cfg, job)
        restore_common(model, checkpoint)
        initial[job] = dict(shared=hashes(model.shared), gspr=hashes(model.shared.gspr),
            buffers=identity({n: t.tolist() for n, t in model.shared.named_buffers()}),
            extras=identity({n: v.tolist() for n, v in model.state_dict().items()
                             if not n.startswith("shared.")}) if job != "G0" else None)
    if len({x["shared"] for x in initial.values()}) != 1 or initial["G2"] != initial["G3"]:
        raise ValueError("Matched common parameters, normalization buffers or distribution initializations differ")
    result = request | dict(config=cfg, anchor_identity=identity(anchors.tolist()),
                            smoke_indices=smoke_indices)
    files = {"RUN_CONTRACT.json": result,
             "CHECKPOINT_IDENTITY.json": checkpoint, "SOURCE_SHA256.json": read(HERE / "SOURCE_SHA256.json"),
             "SHARED_INITIALIZATION_AUDIT.json": initial, "DISTRIBUTION_SUPPORT_AUDIT.json": support,
             "TARGET_ASSOCIATION_AUDIT.json": target_audit}
    for name, row in files.items():
        write(folder / name, row)
        write(root / name, row)
    evidence = [p.relative_to(folder).as_posix() for p in sorted((folder / "coverage").glob("*.json"))]
    seal(folder, run_id, [*files, *evidence])
    print(f"PASS preflight Train {len(info['train_keys'])}; Pilot 180/1203; full 829/6235", flush=True)
