"""Reuse the sealed G preflight or independently reproduce it from Train only."""
from pathlib import Path
import shutil
import unittest

import torch

from v2xr_conditional_task_utility.baseline import official_hypes
from v2xr_conditional_task_utility.training import hashes
from v2xr_geometry_ambiguity_resolution import common as g
from v2xr_geometry_ambiguity_resolution.model import build as build_g
from v2xr_geometry_ambiguity_resolution.preflight import anchor_grid, run as scan_g
from v2xr_raygen_e0e3.stable_crop import configure

from .common import HERE, JOBS, bound, checked, d, historical_root, identity, original, read, restore_common, seal, source_id, write
from .model import build
from .interventions import ATTRIBUTE


def extras(model, scopes=None):
    return identity({n: v.tolist() for n, v in model.state_dict().items()
                     if not n.startswith("shared.") and (scopes is None or n.split(".")[0] in scopes)})


def run(root, old, resume):
    info, _ = original(old)
    d.protect(root, [Path(p) for p in info["paths"].values()])
    if not torch.version.hip:
        raise RuntimeError("The historical run requires ROCm-enabled PyTorch")
    configure(torch)
    history = historical_root()
    reused = (history / "preflight/COMPLETE.json").is_file()
    if not reused:
        print("Original G preflight unavailable. Reproducing the train-only scan inside I.", flush=True)
        history = root / "reproduced_g_preflight"
        scan_g(history, old, True)
    frozen = history / "preflight"
    _, prior = g.setup(history, old)
    checkpoint = g.old_checkpoint(old, info)
    nominal = read(HERE / "config.json")
    protocol = read(HERE / "protocol.json")
    support = read(frozen / "DISTRIBUTION_SUPPORT_AUDIT.json")
    cfg = prior["config"]
    t2 = info["config"]["t2"]
    if (t2 != ["fog", "fog", "snow", "snow", "clean", "clean", "clean"]
            or prior["nominal_config"] != nominal or cfg != nominal or support["effective_widths"] != nominal["range_half_widths"]
            or support["frames"] != 8083 or support["matched_positive_cells"] != 139802
            or checkpoint["sha256"] != protocol["d1_sha256"] or prior["checkpoint"] != checkpoint or len(info["train_keys"]) != 8083
            or prior["pilot"] != info["pilot"] or len(info["pilot"]) != 180 or prior["pilot_gt"] != 1203
            or prior["recipe"] != t2 or prior["torch"] != str(torch.__version__)):
        raise ValueError("Historical G preflight, distribution ranges, initialization or recipe differs")
    contract = prior | dict(source=source_id(), g_source=prior["source"],
                            g_contract=identity(prior), g_root=str(historical_root()),
                            original_g_preflight=reused, data_payload=info["payload"],
                            historical_preflight_seal=identity(read(frozen / "COMPLETE.json")),
                            hip=torch.version.hip, geometry_weights=dict(foreground=.1, single=.2, cooperative=.3, regularizer=.01),
                            protocol=protocol)
    folder = root / "preflight"
    cid = bound(folder, contract, resume or (folder / "COMPLETE.json").is_file())
    if checked(folder):
        print("REUSE I preflight", flush=True)
        return
    tests = unittest.defaultTestLoader.discover(str(HERE / "tests"))
    synthetic = unittest.TextTestRunner(verbosity=2).run(tests)
    if not synthetic.wasSuccessful() or synthetic.skipped:
        raise ValueError("I synthetic checks did not all pass in the server Python environment")
    h = official_hypes(info)
    torch.manual_seed(cfg["seed"])
    historical, _ = build_g(h, info, cfg, "G3")
    common_scopes = {"encoder", "foreground", "attributes", "scales", "embed"}
    prior_extra = extras(historical)
    if prior_extra != read(frozen / "SHARED_INITIALIZATION_AUDIT.json")["G3"]["extras"]:
        raise ValueError("Reconstructed G3 extras differ from the historical receipt")
    del historical
    initial = {}
    for job in JOBS:
        torch.manual_seed(cfg["seed"])
        if job == "I0":
            model, _ = build(h, info, cfg, job)
            common_rng = torch.get_rng_state()
        else:
            model, _ = build(h, info, cfg, job)
            torch.testing.assert_close(torch.get_rng_state(), common_rng, rtol=0, atol=0)
        restore_common(model, checkpoint)
        initial[job] = dict(shared=hashes(model.shared), original=extras(model, common_scopes),
                            attribute=extras(model, {"attribute_weights"}) if job in ATTRIBUTE else None,
                            attribute_parameters=sum(p.numel() for p in model.attribute_weights.parameters())
                            if job in ATTRIBUTE else 0,
                            all_extras=extras(model), embed_parameters=sum(p.numel() for p in model.embed.parameters()))
        del model
    recorded = read(frozen / "SHARED_INITIALIZATION_AUDIT.json")["G3"]["shared"]
    if (any(x["shared"] != recorded or x["original"] != prior_extra for x in initial.values())
            or initial["I1"] != initial["I3"] or initial["I0"] != initial["I2"]):
        raise ValueError("I original or variant initialization differs")
    from observe import module_inventory
    files = {"RUN_CONTRACT.json": contract,
             "OFFICIAL_RUNTIME_INVENTORY.json": module_inventory(Path(info["paths"]["runtime"])),
             "PREFLIGHT_RESOURCE_REPORT.json": dict(output_disk_free_bytes=shutil.disk_usage(root).free,
                                                    torch=str(torch.__version__), hip=torch.version.hip,
                                                    rocm_smi=shutil.which("rocm-smi")),
             "SYNTHETIC_TEST_REPORT.json": dict(tests=synthetic.testsRun, all_passed=True), "CHECKPOINT_IDENTITY.json": checkpoint,
             "SOURCE_SHA256.json": read(HERE / "SOURCE_SHA256.json"),
             "SHARED_INITIALIZATION_AUDIT.json": initial, "DISTRIBUTION_SUPPORT_AUDIT.json": support,
             "TARGET_ASSOCIATION_AUDIT.json": read(frozen / "TARGET_ASSOCIATION_AUDIT.json")}
    for name, row in files.items():
        write(folder / name, row)
        write(root / name, row)
    seal(folder, cid, files)
    print("PASS I preflight Train 8083; stage 180/1203; full 829/6235", flush=True)
