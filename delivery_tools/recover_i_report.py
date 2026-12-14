"""Rebuild the I report and archive from an existing, sealed I run."""
import os
from pathlib import Path
import signal
import traceback

from v2xr_attribute_geometry_cooperation import historical, scheduler
from v2xr_attribute_geometry_cooperation.common import (
    checked,
    identity,
    locations,
    lock,
    read,
    source_id,
)


def run_stage(control, root, old, phase):
    task = f"{phase}-shared"
    log = str(root / "run_i_series.log")
    status = dict(physical=None, pid=os.getpid(), log=log)
    control.record(task, status="running", exit=None, **status)
    control.log(f"START {task} recovery log={log}")
    try:
        scheduler.worker(root, old, phase, "shared", resume=True)
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        control.record(task, status="failed", exit=1, error=error, **status)
        control.log(f"STOP {task} exit=1 error={error} log={log}")
        return task
    control.record(task, status="complete", exit=0, **status)
    control.log(f"COMPLETE {task} exit=0 log={log}")
    return None


def recover():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    requested = Path(os.environ["I_OUT"]).expanduser().resolve()
    if not checked(requested / "preflight"):
        raise ValueError(f"Missing sealed I preflight: {requested}")
    contract = read(requested / "preflight/RUN_CONTRACT.json")
    os.environ["I_G_ROOT"] = contract["g_root"]
    os.environ["I_D_ROOT"] = contract["historical_root"]
    root, old = locations()
    with lock(root):
        if source_id() != contract["source"]:
            raise ValueError("Recovery requires the exact source used for this I run")
        # Supply the missing import only in this process, preserving the sealed source on disk.
        historical.identity = identity
        control = scheduler.Supervisor(root)
        failure = run_stage(control, root, old, "report")
        if failure:
            control.blocked("pack-shared", None, f"{failure} failed", str(root / "run_i_series.log"))
        else:
            failure = run_stage(control, root, old, "pack")
        return scheduler.finish(control, "report-pack-recovery", [failure] if failure else [])


if __name__ == "__main__":
    try:
        code = recover()
    except (Exception, KeyboardInterrupt):
        traceback.print_exc()
        print("END mode=report-pack-recovery exit=1", flush=True)
        code = 1
    raise SystemExit(code)
