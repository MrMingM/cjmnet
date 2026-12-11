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

MODES = ("preflight", "smoke", "run", "eval", "report", "all")
ERROR = "G_WORKER_ERROR "


def cards_for(raw):
    cards = tuple(map(int, raw.split(",")))
    if len(cards) != 4 or min(cards) < 0 or len(set(cards)) != 4:
        raise ValueError("GPU_LIST must contain four distinct nonnegative physical GPU IDs in G0–G3 order")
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
        env.update(PYTHONPATH=str(REPO), ROCR_VISIBLE_DEVICES="" if card is None else str(card))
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
                self.record(task, status="running", exit=None, physical=card, pid=child.pid, log=str(log))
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
            self.record(task, status="failed", exit=code, physical=card, pid=pid,
                        error=error, log=str(log), tail=list(recent))
            self.log(f"STOP {task} card={card} pid={pid} exit={code} error={error} log={log}")
        else:
            self.record(task, status="complete", exit=0, physical=card, pid=pid, log=str(log))
            self.log(f"COMPLETE {task} card={card} pid={pid} exit=0 log={log}")
        return code


def formal_options():
    formal = os.environ.get("G_TRAIN_PLAN", "short6")
    if formal not in ("short6", "formal20"):
        raise ValueError("G_TRAIN_PLAN must be short6 or formal20")
    if formal == "short6":
        return False, JOBS
    selected = os.environ.get("G_FORMAL_MODEL")
    if selected not in JOBS[1:]:
        raise ValueError("Formal20 requires explicit G_FORMAL_MODEL=G1, G2 or G3")
    return True, ("G0", selected)


def worker(base, old, phase, job, resume, formal):
    if phase == "preflight":
        info, _ = original(old)
        d.boot(info["paths"]["runtime"])
        from .preflight import run
        return run(base, old, resume)
    info, contract = setup(base, old)
    d.boot(info["paths"]["runtime"])
    root = base / "formal20" if formal else base
    if phase == "report":
        from .analyze import report
        return report(root, info, contract, formal)
    gpu(root, phase, job)
    if phase == "initial":
        from .evaluate import evaluate
        ref = contract["checkpoint"]
        return evaluate(root, info, contract, job, 0, ref["path"], ref["sha256"], "initial", resume)
    if phase == "eval":
        from .evaluate import run
        return run(root, info, contract, job, resume, formal)
    from .training import run
    if phase == "run" and not checked(root / "smoke" / job):
        raise ValueError(f"Formal updates require a completed batch=8 smoke for {job}")
    return run(root, info, contract, job, phase == "smoke", resume, formal)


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


def supervise(base, root, mode, jobs, cards, formal):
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
        "run": ("run",),
        "eval": ("eval",),
        "all": ("run", "eval"),
    }[mode]
    if preflight:
        for job in jobs:
            for phase in (("smoke",) if mode in ("smoke", "all") else ()) + phases:
                control.blocked(f"{phase}-{job}", cards[job], "Common preflight failed",
                                control.tasks["preflight-shared"]["log"])
            if not formal and job == "G0" and mode in ("run", "all"):
                control.blocked("initial-G0", cards[job], "Common preflight failed",
                                control.tasks["preflight-shared"]["log"])
        return finish(control, mode, ["preflight-shared", *jobs])
    healthy, run_failures = list(jobs), []
    with ThreadPoolExecutor(max_workers=4) as pool:
        if mode in ("smoke", "all"):
            status = {job:pool.submit(control.launch, "smoke", job, cards[job]) for job in jobs}
            healthy = [job for job, f in status.items() if f.result() == 0]
            run_failures.extend(job for job in jobs if job not in healthy)
            for job in run_failures:
                reason = control.tasks[f"smoke-{job}"]
                for phase in (("initial",) if job == "G0" and not formal and mode == "all" else ()) + phases:
                    control.blocked(f"{phase}-{job}", cards[job], f"Smoke failed: {reason['error']}", reason["log"])
        if phases:
            try:
                if mode in ("run", "all"):
                    parity(root, healthy)
            except Exception:
                control.log(traceback.format_exc())
                for job in healthy:
                    if job == "G0" and not formal:
                        control.blocked("initial-G0", cards[job], "Matched smoke parity failed")
                    for phase in phases:
                        control.blocked(f"{phase}-{job}", cards[job], "Matched smoke parity failed")
                return finish(control, mode, ["shared-smoke-parity", *jobs])
            status = {job:pool.submit(chain, control, cards[job], job,
                (("initial",) if not formal and job == "G0" and mode in ("run","all") else ()) + phases) for job in healthy}
            run_failures.extend(job for job, f in status.items() if f.result())
    if mode in ("smoke", "eval", "all") and not control.interrupted:
        if control.launch("report", "shared"):
            run_failures.append("report-shared")
    return finish(control, mode, run_failures)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", choices=("preflight","smoke","initial","run","eval","report"))
    cli.add_argument("--job", choices=(*JOBS, "shared"))
    args = cli.parse_args()
    base, old = locations()
    formal, candidates = formal_options()
    root = base / "formal20" if formal else base
    resume = os.environ.get("RESUME", "0")
    if resume not in ("0", "1"):
        raise ValueError("RESUME must be 0 or 1")
    if args.worker:
        # Workers inherit ignored SIGHUP from the supervisor across exec.
        worker(base, old, args.worker, args.job, resume == "1", formal)
        return 0
    mode = os.environ.get("MODE", "all")
    task = os.environ.get("TASK", "all")
    if mode not in MODES or task not in (*candidates, "all"):
        raise ValueError(f"Unknown MODE={mode} or TASK={task}")
    mappings = cards_for(os.environ.get("GPU_LIST", "2,3,4,5"))
    jobs = candidates if task == "all" else (task,)
    with lock(base):
        source = source_id()
        print(f"G source {source}  output {root}", flush=True)
        return supervise(base, root, mode, jobs, mappings, formal)


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        print(f"{ERROR}{type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        code = 1
    sys.exit(code)
