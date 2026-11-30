"""Read the completed original training run and evaluate from its locked selection."""
import fcntl
import os
from pathlib import Path
import sys

from alignment import problem_count, weather_view


PATCH = Path(__file__).resolve().parent
SOURCE = Path(os.environ["OPV_SOURCE"]).resolve(strict=True)
sys.path[:0] = [str(SOURCE), str(SOURCE / "gspr_ggca"), str(SOURCE / "opv2v_gspr_a1")]

from opv2vw_a1_verify.kit import CFG, WEATHERS, bind, checkpoint_rows, fingerprint, hash_file, read, receipt, save, verify_package
from opv2vw_a1_verify.run import gpu_card, native


def load_training(run):
    contract = read(run / "CONTRACT.json")
    if contract["source"] != verify_package() or contract["protocol"] != CFG:
        raise ValueError("Original source or training protocol differs")
    train_id = fingerprint(contract)
    histories = {arm: checkpoint_rows(run / arm, train_id, arm) for arm in ("A0", "A1")}
    if any(len(rows) != CFG["epochs"] for rows in histories.values()):
        raise ValueError("Both original training arms must have complete checkpoints")
    for a, b in zip(histories["A0"], histories["A1"]):
        if any(a[k] != b[k] for k in ("schedule", "counts", "updates")):
            raise ValueError("Original training schedules differ")
    weights = {arm: rows[-1]["sha256"] for arm, rows in histories.items()}
    if read(run / "SELECTED.json") != dict(epoch=CFG["epochs"], rule="fixed before evaluation",
                                           weights=weights, contract=train_id):
        raise ValueError("Original locked checkpoint selection differs")
    config, base = (Path(contract[k]) for k in ("config", "weight"))
    for path, expected in ((config, contract["config_sha256"]), (base, CFG["base_sha256"])):
        if hash_file(path) != expected:
            raise ValueError(f"Original input changed: {path}")
    if read(run / "SMOKE.json")["contract"] != train_id:
        raise ValueError("Original smoke validation identity differs")
    val = run / "validation_clean"
    if not receipt(val, fingerprint([train_id, weights, None]), ("frames.jsonl", "metrics.json")):
        raise ValueError("Expected completed Clean validation from the original run")
    return contract, train_id, histories, weights, config, base, read(val / "metrics.json")


def evaluate(run, output, machine):
    import torch
    from opencood.hypes_yaml.yaml_utils import load_yaml
    from opv2vw_a1_verify.core import base_state, dataset, inventory, make_model
    from opv2vw_a1_verify.results import evaluate_group, report

    contract, train_id, histories, weights, config, base, val = load_training(run)
    if machine != contract["machine"]:
        raise ValueError("Use the original card, ROCm environment and native extension recorded in CONTRACT.json")
    hypes = load_yaml(str(config))
    for name in ("weather_augmentation", "wild_setting"):
        hypes.pop(name, None)
    hypes["train_params"]["max_cav"] = 5
    default_clean = Path(contract["train"]["clean"]["root"]).parent / "test"
    clean_root = Path(os.environ.get("OPV_CLEAN_TEST", default_clean)).resolve(strict=True)
    weather_root = Path(os.environ.get("OPV_TEST_WEATHER", "/data/new_disk/opv2v-w")).resolve(strict=True)
    clean = dataset(hypes, clean_root, False)
    scenes, keys, clean_sig, clean_yaml = inventory(clean, clean_root, (clean_root,))
    if len(keys) != CFG["test_frames"] or len(scenes) != CFG["test_scenes"]:
        raise ValueError("The native Clean test loader must have all expected frames and scenes")
    development_scenes = {p.name for split in ("train", "validation")
                          for p in Path(contract[split]["clean"]["root"]).iterdir() if p.is_dir()}
    if development_scenes & {s[0] for s in scenes}:
        raise ValueError("A test scene overlaps the original development splits")

    tests, audits = {"clean": clean}, {}
    for weather in WEATHERS[1:]:
        root = (weather_root / weather / "test").resolve(strict=True)
        if root == clean_root:
            raise ValueError(f"Weather root resolves to Clean test: {weather}")
        tests[weather] = dataset(hypes, clean_root, False)
        audits[weather] = weather_view(tests[weather], clean_root, root)
        result = audits[weather]
        print(f"TEST_ALIGNMENT {weather} usable_pcd={result['usable_pcd']}/{result['required_pcd']} "
              f"extra_pcd={result['extra_pcd']} extra_yaml={result['extra_loader_style_yaml']} "
              f"metadata={result['metadata_counts']}", flush=True)
    audit_path = output / "TEST_ALIGNMENT.json"
    audit = dict(clean_frames=len(keys), clean_scenes=len(scenes), fixed_clean_yaml_sha256=clean_yaml,
                 weather=audits)
    if any(problem_count(a) for a in audits.values()):
        save(output / "TEST_ALIGNMENT_FAILED.json", audit)
        raise ValueError(f"Missing/invalid weather scans or conflicting sensor poses. See {output / 'TEST_ALIGNMENT_FAILED.json'}")
    bind(audit_path, audit)
    test_contract = dict(train=train_id, weights=weights, clean_inventory=clean_sig, clean_root=str(clean_root),
                         alignment_sha256=hash_file(audit_path),
                         patch={p: hash_file(PATCH / p) for p in ("resume.py", "alignment.py")})
    bind(output / "TEST_CONTRACT.json", test_contract)
    identity = fingerprint(test_contract)
    if receipt(output, identity, ("FINAL_RESULTS.json", "FINAL_REPORT.md")):
        print(f"Already complete: {output / 'FINAL_REPORT.md'}", flush=True)
        return
    state = base_state(base)
    models = {}
    for arm in ("A0", "A1"):
        checkpoint = run / arm / f"epoch-{CFG['epochs']:02d}.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["epoch"] != CFG["epochs"] or payload["arm"] != arm or payload["contract"] != train_id:
            raise ValueError(f"Final checkpoint metadata differs for {arm}")
        model = make_model(hypes, state, arm == "A1")
        model.load_state_dict(payload["model"], strict=True)
        models[arm] = model.eval()
        del payload
    results, reference = {}, None
    for weather, data in tests.items():
        rows, results[weather] = evaluate_group(output / "test" / weather, data, keys,
                                               models, weights, identity, reference)
        if weather == "clean":
            reference = [row["gt_key"] for row in rows]
    report(output, identity, results, val, histories)
    print(f"COMPLETE {output / 'FINAL_REPORT.md'}", flush=True)


def main():
    run = Path(os.environ["OPV_RUN"]).resolve(strict=True)
    card = int(os.environ["ROCR_VISIBLE_DEVICES"])
    output = run / "eval_resume_v2"
    with (run / ".lock").open("a") as run_lock, (
            Path("/tmp") / f"opv2vw-a1-{os.getuid()}-gpu-{card}.lock").open("a") as gpu_lock:
        for lock in (run_lock, gpu_lock):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output.mkdir(exist_ok=True)
        machine = gpu_card(card)
        machine["native"] = native()
        evaluate(run, output, machine)


if __name__ == "__main__":
    main()
