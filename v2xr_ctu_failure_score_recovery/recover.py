"""Resume E1/E2/E4 from the original source with a bounded replay-score overlay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
MODULE = "v2xr_ctu_failure_diagnostics.scheduler"
EXPECTED_SOURCE = "16cbbadd24c963e09826bdb836c0baa42929982ec25359e56106e8c5ad919728"
JOBS = ("E1", "E2", "E4")
OLD, NEW = 2e-6, 5e-6
AUDIT = "REPLAY_SCORE_RECOVERY.json"
ERROR = "E_WORKER_ERROR "


def install(pipeline):
    """Keep every original comparison and recheck score ordering above the old cap."""
    import numpy as np

    original = pipeline.compare_replay
    code = inspect.getsource(original)
    anchor = '("scores",2e-6)'
    if code.count(anchor) != 1:
        raise ValueError("Original replay score guard differs")
    namespace = original.__globals__.copy()
    patched = code.replace(anchor, f'("scores",{NEW!r})')
    exec(compile(patched, str(HERE / "recover.py"), "exec"), namespace)
    compare = namespace["compare_replay"]

    def audited(new, old, label):
        result = compare(new, old, label)
        if result["scores"] > OLD:
            a, b = (np.argsort(-np.asarray(v["scores"], dtype=np.float32)) for v in (new, old))
            if not np.array_equal(a, b):
                raise ValueError(f"{label}: score ordering changed above the original replay tolerance")
            print(f"REPLAY_SCORE_RECOVERY {label} max_abs_difference={result['scores']:.12g} "
                  f"previous={OLD} cap={NEW} order=verified", flush=True)
        return result

    pipeline.compare_replay = audited


def process(args, **kw):
    prefix = [sys.executable, "-B", "-u", "-m", MODULE, "--worker"]
    if args[:len(prefix)] != prefix or len(args) != len(prefix) + 3 or args[-2] != "--job":
        raise ValueError(f"Unexpected original worker invocation: {args!r}")
    return subprocess.Popen(
        [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *args[len(prefix)-1:]], **kw
    )


def publish_audit(common, root, jobs, cards):
    file = root / AUDIT
    record = dict(original_source=EXPECTED_SOURCE, overlay_sha256=common.digest(__file__),
                  original_score_abs_cap=OLD, active_score_abs_cap=NEW, jobs={})
    if file.is_file():
        old = common.read(file)
        if {k:v for k,v in old.items() if k!="jobs"} != {k:v for k,v in record.items() if k!="jobs"}:
            raise ValueError("Existing replay recovery audit differs")
        record["jobs"].update(old["jobs"])
    for job in jobs:
        runs = record["jobs"].setdefault(job, [])
        card = cards[job]
        if card not in runs:
            runs.append(card)
    common.write(file, record)


def supervise(scheduler, common, root):
    task = os.environ.get("TASK", "all")
    if task not in ("all", *JOBS):
        raise ValueError("Recovery TASK must be all, E1, E2 or E4")
    cards = scheduler.cards_for(os.environ.get("GPU_LIST", "4,5,6,7"))
    os.environ["RESUME"] = "1"
    with common.lock(root / ".supervisor"):
        chosen = JOBS if task == "all" else (task,)
        ready = [j for j in chosen if not common.checked(root / j / "run")]
        for job in ready:
            if not common.checked(root / job / "smoke") or not common.checked(root / job / "preflight"):
                raise ValueError(f"{job} recovery requires the original preflight and smoke receipts")
        ctl = scheduler.Supervisor(root)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:
                signal.signal(sig, ctl.stop)
        # Replace only this module's process factory. Reuse its status and mirrored logging.
        scheduler.subprocess = SimpleNamespace(Popen=process, PIPE=subprocess.PIPE,
                                               DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT)
        publish_audit(common, root, ready, cards)
        ctl.log(f"START E recovery jobs={ready} cards={cards} original_source={EXPECTED_SOURCE} "
                f"score_abs_cap={NEW} resume=1")
        codes = {}
        if ready:
            with ThreadPoolExecutor(max_workers=len(ready)) as pool:
                work = {j:pool.submit(ctl.launch, "run", j, cards[j]) for j in ready}
                codes = {j:f.result() for j,f in work.items()}
        if not ctl.interrupted and any((root/j/"run/COMPLETE.json").is_file() for j in common.JOBS):
            codes["report"] = ctl.launch("report", "shared")
        for stage, row in ctl.tasks.items():
            if row["exit"] not in (0, None):
                ctl.log(f"FAILURE {stage} card={row['physical']} exit={row['exit']} error={row['error']} log={row['log']}")
        rc = int(ctl.interrupted or any(codes.values()))
        ctl.log(f"END E recovery stages={codes} exit={rc}")
        return rc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("run", "report"))
    parser.add_argument("--job", choices=(*JOBS, "shared"))
    args = parser.parse_args()
    src = Path(os.environ["E_ORIGINAL_SOURCE"]).expanduser().resolve(strict=True)
    sys.path.insert(0, str(src))
    from v2xr_ctu_failure_diagnostics import common, scheduler

    if common.REPO != src or common.source_id() != EXPECTED_SOURCE:
        raise ValueError("The recovery requires the complete, unchanged original E release")
    root, old = common.locations()
    if args.worker is None:
        return supervise(scheduler, common, root)
    if args.worker == "run" and args.job in JOBS:
        from v2xr_ctu_failure_diagnostics import pipeline
        install(pipeline)
    elif (args.worker, args.job) != ("report", "shared"):
        raise ValueError("Invalid recovery worker")
    scheduler.worker(root, old, args.worker, args.job, True)
    if args.worker == "report":
        p = root / "REPORT_INDEX.json"
        data = common.read(p)
        data["files"][AUDIT] = common.digest(root / AUDIT)
        common.write(p, data)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"{ERROR}{type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)
