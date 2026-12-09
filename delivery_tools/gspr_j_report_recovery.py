"""Recover the sealed J2–J4 CPU reports without changing the archived run."""
import argparse
from importlib import import_module
from inspect import getsource
import os
from pathlib import Path
import sys
from textwrap import dedent
import traceback

ARCHIVED_SOURCE = "4c1fccb4b106ad7ee45dd6c80c1cf843f73339ee662fd37b64dcb46fe78e1846"


def correct_false_positive_counts(analysis):
    source = dedent(getsource(analysis.analyze_frames))
    old = (
        '                added=len(paired_false_positives(pred[b],pred[a]))\n'
        '                removed=raw[b]-raw[a]+added\n'
    )
    new = (
        '                pair=paired_false_positives(pred[b],pred[a])\n'
        '                added,removed=pair["new"],pair["removed"]\n'
        '                if added-removed!=raw[a]-raw[b]:\n'
        '                    raise ValueError(f"False-positive pairing does not balance: {label} {w} {key[\'frame\']}")\n'
    )
    if source.count(old) != 1:
        raise ValueError("Unexpected archived false-positive aggregation code")
    # Preserve the committed source files and use the original analysis globals.
    exec(compile(source.replace(old, new), f"{__file__}:analyze_frames", "exec"), vars(analysis))


def boot_official_scorer(runtime):
    from gspr_stage2_supervision_validation.preflight import boot_cpu

    runtime = Path(runtime).resolve(strict=True)
    boot_cpu(runtime)
    scorer = import_module("opencood.utils.eval_utils_opv2v")
    from observe import module_inventory

    return module_inventory(runtime)[scorer.__name__]


def recover(source, root, baseline):
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        os.environ[name] = ""
    sys.path.insert(0, str(source))
    from gspr_final_geometry_selection.common import (
        HERE, digest, lock, protect, read, setup_at, write,
    )
    from gspr_final_geometry_selection.scheduler import Supervisor, can_report

    if HERE.parent != source:
        raise ValueError(f"Imported experiment sources from {HERE.parent}, expected {source}")
    protect(root, [source, baseline])
    if read(root/"SOURCE_SHA256.json") != read(HERE/"SOURCE_SHA256.json"):
        raise ValueError("Use the original dispatch-fix source tree for this result directory")
    os.environ["J_J0_RESULT_ROOT"] = str(baseline)

    with lock(root/".supervisor"):
        supervisor = Supervisor(root, resume=True)
        status = "report-recovery-matched"
        log = str(root/"run_all.log")
        supervisor.update(status, status="running", exit=None, physical=None, pid=os.getpid(), log=log)
        supervisor.log("START report-recovery-matched card=CPU")
        try:
            setup = setup_at(root, "J2")
            if setup["source"] != ARCHIVED_SOURCE:
                raise ValueError("Report recovery targets the sealed J dispatch-fix run")
            if not can_report(root, "matched"):
                raise ValueError("J2, J3, J4 and R4 full evaluation completion records are required")
            if not (baseline/"J0_REPORT_INDEX.json").is_file():
                raise FileNotFoundError(f"Missing completed J0 report index in {baseline}")
            scorer = boot_official_scorer(setup["history"]["paths"]["runtime"])
            from gspr_final_geometry_selection import analyze

            correct_false_positive_counts(analyze)
            supervisor.log(f"PASS official CPU scoring module {scorer['path']} SHA-256 {scorer['sha256']}")
            analyze.matched_report(root)
            supervisor.log("PASS structure selection report committed")
            analyze.final(root)
            combined = read(root/"REPORT_INDEX.json")
            if "reused_j0/J0_REUSE.json" not in combined["outputs"]:
                raise ValueError("Combined report is missing the verified original J0 reports")
            record = root/"REPORT_RECOVERY.json"
            write(record, dict(source=setup["source"], launcher_sha256=digest(Path(__file__).resolve()),
                               official_scorer=scorer, baseline=str(baseline),
                               false_positives="use actual new/removed counts; verify their net against frame counts",
                               scope="CPU report only; sealed training and evaluation inputs"))
            analyze.index(root,"REPORT_INDEX.json",[*combined["outputs"],record.name])
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            traceback.print_exc(file=sys.stdout)
            supervisor.update(status, status="failed", exit=1, physical=None, pid=os.getpid(), log=log, reason=reason)
            supervisor.log(f"STOP report-recovery-matched card=CPU exit=1 error={reason}")
            return 1
        supervisor.update(status, status="complete", exit=0, physical=None, pid=os.getpid(), log=log)
        supervisor.log(f"COMPLETE report-recovery-matched card=CPU exit=0 report={root/'FINAL_REPORT.md'}")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original dispatch-fix extraction directory")
    parser.add_argument("--out", type=Path, required=True, help="Existing J2–J4 result directory")
    parser.add_argument("--j0", type=Path, required=True, help="Existing completed J0 result directory")
    args = parser.parse_args()
    return recover(args.source.resolve(strict=True), args.out.resolve(strict=True), args.j0.resolve(strict=True))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc(file=sys.stdout)
        print(f"STOP report-recovery-matched card=CPU exit=1 error={type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
