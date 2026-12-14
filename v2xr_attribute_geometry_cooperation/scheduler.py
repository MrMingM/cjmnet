"""Independent GPU workers with raw stderr mirrored to the consolidated run log."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import signal
import subprocess
import sys
import traceback

from v2xr_conditional_task_utility.scheduler import Supervisor as HistoricalSupervisor, gpu

from .common import JOBS, REPO, checked, d, locations, lock, original, read, setup, source_id

MODES = ("preflight", "smoke", "run", "eval", "report", "all", "status", "pack")
ERROR = "I_WORKER_ERROR "


def cards_for(raw):
    cards = tuple(map(int, raw.split(",")))
    if len(cards) != 4 or min(cards) < 0 or len(set(cards)) != 4:
        raise ValueError("GPU_LIST must contain four distinct nonnegative physical GPU IDs in I0-I3 order")
    return dict(zip(JOBS, cards, strict=True))


class Supervisor(HistoricalSupervisor):
    def launch(self, phase, job, card=None):
        task = f"{phase}-{job}"
        if self.interrupted:
            return self.blocked(task, card, "Supervisor interrupted before launch")
        log = self.root / "logs" / f"{task}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
            env.pop(key, None)
        env.update(PYTHONPATH=str(REPO), ROCR_VISIBLE_DEVICES="" if card is None else str(card),
                   PYTHONFAULTHANDLER="1")
        if card is None:
            env["CUDA_VISIBLE_DEVICES"] = ""
        args = [sys.executable, "-B", "-u", "-m", f"{__package__}.scheduler", "--worker", phase, "--job", job]
        child, reason, recent = None, None, deque(maxlen=25)
        try:
            with log.open("a", encoding="utf8", newline="\n") as stream:
                child = subprocess.Popen(args, cwd=REPO, env=env, start_new_session=True,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    encoding="utf8", errors="replace")
                self.children[task] = child
                self.record(task, status="running", resume=env["RESUME"] == "1", exit=None, physical=card, pid=child.pid, log=str(log))
                self.log(f"START {task} card={card} pid={child.pid} log={log}")
                if self.interrupted:
                    self.terminate(child)
                with child.stdout:
                    for line in child.stdout:
                        stream.write(line)
                        stream.flush()
                        line = line.rstrip("\r\n")
                        self.log(f"{task} {line}")
                        if line.startswith(ERROR):
                            reason = line[len(ERROR):]
                        recent.append(line)
                code = child.wait()
        except Exception as exc:
            if child is not None and child.poll() is None:
                self.terminate(child)
                child.wait()
            code, reason = 1, f"{type(exc).__name__}: {exc}"
            detail = traceback.format_exc()
            self.log(f"{task} {detail}")
            try:
                with log.open("a", encoding="utf8") as stream:
                    stream.write(detail)
            except OSError as error:
                self.log(f"{task} log write error {error}")
        finally:
            self.children.pop(task, None)
        pid = child.pid if child is not None else None
        if code:
            error = reason or (signal.Signals(-code).name if code < 0 else f"process exited with {code}")
            self.record(task, status="failed", resume=env["RESUME"] == "1", exit=code, physical=card, pid=pid,
                        error=error, log=str(log), tail=list(recent))
            self.log(f"STOP {task} card={card} pid={pid} exit={code} error={error} log={log}")
        else:
            self.record(task, status="complete", resume=env["RESUME"] == "1", exit=0, physical=card, pid=pid, log=str(log))
            self.log(f"COMPLETE {task} card={card} pid={pid} exit=0 log={log}")
        return code


def worker(root, old, phase, job, resume):
    if phase == "preflight":
        info, _ = original(old)
        d.boot(info["paths"]["runtime"])
        from .preflight import run
        return run(root, old, resume)
    if phase == "pack":
        from .archive import pack
        return pack(root)
    info, contract = setup(root, old)
    d.boot(info["paths"]["runtime"])
    if phase == "report":
        from .analyze import report
        return report(root, info, contract)
    gpu(root, phase, job)
    if phase == "initial":
        from .evaluate import evaluate
        ref = contract["checkpoint"]
        return evaluate(root, info, contract, job, 0, ref["path"], ref["sha256"], "initial", resume)
    if phase == "eval":
        from .evaluate import run
        return run(root, info, contract, job, resume)
    from .training import run
    if phase == "run" and not checked(root / "smoke" / job):
        raise ValueError(f"Formal updates require a completed batch=8 smoke for {job}")
    return run(root, info, contract, job, phase == "smoke", resume)


def parity(root, jobs):
    values = []
    for job in jobs:
        f = root / "smoke" / job / "SMOKE_TEST_REPORT.json"
        values.append(read(f)[0]["initial"]["native_outputs"])
    if any(r != values[0] for r in values[1:]):
        raise ValueError("Smoke initial official heads differ across matched groups")


def chain(control, card, job, phases):
    blocked = None
    for phase in phases:
        task = f"{phase}-{job}"
        if blocked:
            control.blocked(task, card, f"{blocked['stage']} failed: {blocked['error']}", blocked["log"])
        elif control.launch(phase, job, card):
            blocked = dict(control.tasks[task], stage=task)
    return int(blocked is not None)


def finish(control, mode, failures):
    for name, value in control.tasks.items():
        if value["exit"]:
            control.log(f"FAILURE {name} card={value['physical']} exit={value['exit']} error={value.get('error')} log={value.get('log')}")
    code = int(bool(failures) or control.interrupted)
    control.log(f"END mode={mode} failures={failures} exit={code}")
    return code


def supervise(root, mode, jobs, cards):
    control = Supervisor(root)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, control.stop)
    control.log(f"START mode={mode} jobs={jobs} cards={cards} SIGHUP=ignored")
    if mode == "report":
        code = control.launch("report", "shared")
        return finish(control, mode, ["report-shared"] if code else [])
    preflight = control.launch("preflight", "shared")
    if mode == "preflight":
        return finish(control, mode, ["preflight-shared"] if preflight else [])
    phases = {
        "smoke": (),
        "run": ("initial", "run"),
        "eval": ("eval",),
        "all": ("initial", "run", "eval"),
    }[mode]
    needs_smoke = mode in ("smoke", "all")
    if preflight:
        for job in jobs:
            for phase in (("smoke",) if needs_smoke else ()) + phases:
                control.blocked(f"{phase}-{job}", cards[job], "Common preflight failed",
                                control.tasks["preflight-shared"]["log"])
        if mode in ("all", "eval", "smoke"):
            control.blocked("report-shared", None, "Common preflight failed",
                            control.tasks["preflight-shared"]["log"])
        if mode == "all" and len(jobs) == len(JOBS):
            control.blocked("pack-shared", None, "Common preflight failed",
                            control.tasks["preflight-shared"]["log"])
        return finish(control, mode, ["preflight-shared", *jobs])
    healthy, run_failures = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {job: pool.submit(control.launch, "smoke", job, cards[job]) for job in jobs} if needs_smoke else {}
        for job in jobs:
            try:
                code = futures[job].result() if needs_smoke else 0
                if code:
                    prior = control.tasks[f"smoke-{job}"]
                    for phase in phases:
                        control.blocked(f"{phase}-{job}", cards[job],
                                        f"Smoke failed: {prior['error']}", prior["log"])
                    run_failures.append(job)
                    continue
                if "run" in phases:
                    parity(root, (job,))
                healthy.append(job)
            except Exception:
                control.log(traceback.format_exc())
                for phase in phases:
                    control.blocked(f"{phase}-{job}", cards[job], "Missing or invalid smoke receipt")
                run_failures.append(job)
        if phases and healthy:
            try:
                if "run" in phases:
                    parity(root, healthy)
            except Exception:
                control.log(traceback.format_exc())
                for job in healthy:
                    for phase in phases:
                        control.blocked(f"{phase}-{job}", cards[job], "Matched smoke parity failed")
                return finish(control, mode, ["shared-smoke-parity", *jobs])
            statuses = {job: pool.submit(chain, control, cards[job], job, phases) for job in healthy}
            run_failures.extend(job for job, future in statuses.items() if future.result())
    if mode in ("smoke", "eval", "all") and not control.interrupted:
        if control.launch("report", "shared"):
            run_failures.append("report-shared")
    if mode == "all" and len(jobs) == len(JOBS):
        if run_failures or control.interrupted:
            control.blocked("pack-shared", None, f"Required work failed or stopped: {run_failures}")
        elif control.launch("pack", "shared"):
            run_failures.append("pack-shared")
    return finish(control, mode, run_failures)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", choices=("preflight","smoke","initial","run","eval","report","pack"))
    cli.add_argument("--job", choices=(*JOBS, "shared"))
    args = cli.parse_args()
    root, old = locations()
    resume = os.environ.setdefault("RESUME", "0")
    if resume not in ("0", "1"):
        raise ValueError("RESUME must be 0 or 1")
    if args.worker:
        worker(root, old, args.worker, args.job, resume == "1")
        return 0
    mode = os.environ.get("MODE", "all")
    task = os.environ.get("TASK", "all")
    if mode not in MODES or task not in (*JOBS, "all"):
        raise ValueError(f"Unknown MODE={mode} or TASK={task}")
    if mode == "status":
        print((root / "RUN_STATUS.json").read_text(encoding="utf8"))
        return 0
    mappings = cards_for(os.environ.get("GPU_LIST", "4,5,6,7"))
    jobs = JOBS if task == "all" else (task,)
    with lock(root):
        source = source_id()
        if mode == "pack":
            from .archive import pack
            pack(root)
            return 0
        print(f"I source {source}  output {root}", flush=True)
        return supervise(root, mode, jobs, mappings)


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        print(f"{ERROR}{type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        code = 1
    sys.exit(code)
