"""Run independent server workers and mirror their complete logs."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
import signal
import subprocess
import sys
from threading import Lock
import traceback

from .common import GROUPS, REPO, boot, checked, locations, lock, output_guard, read, setup, source_id, write

ERROR = "CTU_WORKER_ERROR "
MODES = ("all", "preflight", "smoke", "run", "eval", "report")


def now():
    return datetime.now(timezone.utc).isoformat()


def cards_for(raw):
    cards = [int(value) for value in raw.split(",")]
    if len(cards) != 4 or len(set(cards)) != 4 or min(cards) < 0:
        raise ValueError("GPU_LIST requires four distinct physical GPU numbers in D0,D1,D2,D3 order")
    return dict(zip(GROUPS, cards, strict=True))


class Supervisor:
    def __init__(self, root):
        self.root = root
        self.status = root / "RUN_STATUS.json"
        self.previous = read(self.status).get("tasks", {}) if self.status.is_file() else {}
        self.tasks = {}
        self.children = {}
        self.guard = Lock()
        self.interrupted = False

    def log(self, message):
        print(f"{now()} {message}", flush=True)

    def record(self, name, **row):
        with self.guard:
            self.tasks[name] = dict(time=now(), **row)
            write(self.status, dict(pid=os.getpid(), tasks=self.previous | self.tasks, current=list(self.tasks)))

    def stop(self, number, _):
        self.interrupted = True
        self.log(f"STOP supervisor signal={signal.Signals(number).name}")
        for child in self.children.copy().values():
            self.terminate(child)

    @staticmethod
    def terminate(child):
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def blocked(self, name, card, reason, related=None):
        self.record(name, status="blocked", exit=125, physical=card, error=reason, log=related)
        self.log(f"BLOCKED {name} card={card} exit=125 error={reason} prerequisite_log={related}")
        return 125

    def launch(self, phase, job, card=None):
        name = f"{phase}-{job}"
        if self.interrupted:
            return self.blocked(name, card, "Supervisor interrupted before launch")
        logfile = self.root / "logs" / f"{name}.log"
        logfile.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO)
        for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
            env.pop(key, None)
        if card is not None:
            env["ROCR_VISIBLE_DEVICES"] = str(card)
        else:
            env["ROCR_VISIBLE_DEVICES"] = ""
            env["CUDA_VISIBLE_DEVICES"] = ""
        args = [sys.executable, "-B", "-u", "-m", f"{__package__}.scheduler", "--worker", phase, "--job", job]
        error, child = None, None
        tail = deque(maxlen=30)
        try:
            with logfile.open("a", encoding="utf8", newline="\n") as stream:
                child = subprocess.Popen(args, cwd=REPO, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         encoding="utf8", errors="replace", bufsize=1)
                self.children[name] = child
                if self.interrupted:
                    self.terminate(child)
                self.record(name, status="running", exit=None, physical=card, pid=child.pid, log=str(logfile))
                self.log(f"START {name} card={card} pid={child.pid} log={logfile}")
                with child.stdout:
                    for line in child.stdout:
                        stream.write(line)
                        stream.flush()
                        message = line.rstrip()
                        self.log(f"{name} {message}")
                        tail.append(message)
                        if message.startswith(ERROR):
                            error = message[len(ERROR):]
                code = child.wait()
        except Exception as exc:
            if child is not None and child.poll() is None:
                self.terminate(child)
                child.wait()
            code, error = 1, f"{type(exc).__name__}: {exc}"
            detail = traceback.format_exc()
            self.log(f"{name}\n{detail}")
            try:
                with logfile.open("a", encoding="utf8") as stream:
                    stream.write(detail)
            except OSError as log_error:
                self.log(f"{name} could not write {logfile}: {log_error}")
        finally:
            self.children.pop(name, None)
        pid = child.pid if child else None
        if code:
            error = error or (signal.Signals(-code).name if code < 0 else f"subprocess exited {code}")
            self.record(name, status="failed", exit=code, physical=card, pid=pid, error=error, log=str(logfile), tail=list(tail))
            self.log(f"STOP {name} card={card} pid={pid} exit={code} error={error} log={logfile}")
        else:
            self.record(name, status="complete", exit=0, physical=card, pid=pid, log=str(logfile))
            self.log(f"COMPLETE {name} card={card} pid={pid} exit=0")
        return code

    def training_chain(self, job, card, train, evaluate):
        code = self.launch("run", job, card) if train else 0
        if not evaluate:
            return code
        if code:
            row = self.tasks[f"run-{job}"]
            return self.blocked(f"eval-{job}", card, row["error"], row["log"])
        return self.launch("eval", job, card)


def gpu(root, phase, job):
    import torch
    from gspr_center_reconstruction_mechanism_c.scheduler import resources
    from gspr_d1_observability_repair.runner import device_pci

    card = int(os.environ["ROCR_VISIBLE_DEVICES"])
    if not torch.version.hip or torch.cuda.device_count() != 1 or any(
            k in os.environ for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")):
        raise RuntimeError("Expected one ROCm logical device selected by ROCR_VISIBLE_DEVICES")
    torch.cuda.set_device(0)
    observed = resources(card)
    pci = device_pci()
    card_pci = observed.get("card", {}).get("PCI Bus", "")
    if card_pci and pci and card_pci.lower() != pci.lower():
        raise ValueError(f"ROCm logical GPU 0 PCI {pci} differs from physical GPU {card} ({card_pci})")
    free, total = torch.cuda.mem_get_info()
    write(root/"resources"/f"{phase}-{job}.json", dict(physical=card, logical=0, pci=pci,
          observed=observed, free_bytes=free, total_bytes=total, occupancy_gate=False))


def worker(paths, phase, job, resume):
    root = paths["output"]
    output_guard(paths)
    boot(paths["runtime"])
    if phase == "preflight":
        from .preflight import run
        run(paths, resume)
        return
    info = setup(root)
    if phase in ("fairness", "report"):
        from .analyze import fairness, report
        if phase == "fairness":
            fairness(root)
        else:
            report(root, info)
        return
    gpu(root, phase, job)
    from .training import execute, final_evaluation
    if phase == "eval":
        final_evaluation(root, info, job, resume)
        return
    if phase == "run" and not checked(root/"smoke"/job):
        raise ValueError(f"{job} requires a completed physical-batch-8 smoke")
    execute(root, info, job, smoke=phase == "smoke", resume=resume)


def supervise(paths, mode, task):
    output_guard(paths)
    root = paths["output"]
    jobs = GROUPS if task == "all" else (task,)
    cards = cards_for(os.environ.get("GPU_LIST", "2,3,4,5")) if mode in ("all","smoke","run","eval") else {}
    with lock(root/".supervisor"):
        ctl = Supervisor(root)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:
                signal.signal(sig, ctl.stop)
        ctl.log(f"START D0-D3 mode={mode} jobs={jobs} cards={cards} source={source_id()}")
        gate = 0
        if mode == "preflight" or (mode != "report" and not (root/"preflight/COMPLETE.json").is_file()):
            gate = ctl.launch("preflight", "shared")
        if mode not in ("preflight","report"):
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                ready = set(jobs)
                if mode in ("smoke","all") and not gate:
                    pending = {pool.submit(ctl.launch,"smoke",j,cards[j]):j for j in jobs}
                    for f in as_completed(pending):
                        if f.result():
                            ready.remove(pending[f])
                if ready and not gate and mode in ("run","smoke","all"):
                    gate = ctl.launch("fairness","shared")
                if mode in ("all","run","eval"):
                    scheduled = []
                    for job in jobs:
                        if gate or job not in ready:
                            parent = ("preflight-shared" if ctl.tasks.get("preflight-shared",{}).get("exit")
                                      else "fairness-shared" if gate else f"smoke-{job}")
                            row = ctl.tasks[parent]
                            phases=("run","eval") if mode=="all" else (mode,)
                            if mode=="all" and parent=="preflight-shared":
                                phases=("smoke",*phases)
                            for phase in phases:
                                ctl.blocked(f"{phase}-{job}",cards[job],f"{parent}: {row['error']}",row["log"])
                        else:
                            scheduled.append(pool.submit(ctl.training_chain, job, cards[job], mode != "eval", mode != "run"))
                    for f in as_completed(scheduled):
                        f.result()
                elif gate and not any(f"smoke-{j}" in ctl.tasks for j in jobs):
                    for job in jobs:
                        row = ctl.tasks["preflight-shared"]
                        ctl.blocked(f"smoke-{job}",cards[job],row["error"],row["log"])
        if not ctl.interrupted and (mode=="report" or (mode in ("all","eval") and (root/"preflight/COMPLETE.json").is_file())):
            ctl.launch("report","shared")
        failures = [(name,row) for name,row in ctl.tasks.items() if row["exit"] not in (0,None)]
        for name, row in failures:
            ctl.log(f"FAILURE {name} card={row['physical']} exit={row['exit']} error={row['error']} log={row['log']}")
        code = int(bool(failures or ctl.interrupted))
        ctl.log(f"END D0-D3 mode={mode} failures={len(failures)} exit={code}")
        return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("preflight","smoke","fairness","run","eval","report"))
    parser.add_argument("--job", choices=(*GROUPS,"shared"))
    args = parser.parse_args()
    paths = locations()
    resume = os.environ.get("RESUME","0")
    if resume not in ("0","1"):
        raise ValueError("RESUME must be 0 or 1")
    if args.worker:
        if (args.worker in ("preflight","fairness","report")) != (args.job == "shared"):
            raise ValueError("Worker phase and job do not match")
        worker(paths, args.worker, args.job, resume == "1")
        return 0
    mode, task = os.environ.get("MODE","all"), os.environ.get("TASK","all")
    if mode not in MODES or task not in ("all",*GROUPS):
        raise ValueError("Unknown MODE or TASK")
    return supervise(paths, mode, task)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"{ERROR}{type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)
