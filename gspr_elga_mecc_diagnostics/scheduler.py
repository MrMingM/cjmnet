"""Independent per-phase ROCm workers, failure reports and paired training gates."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
import signal
import subprocess
import sys
from threading import Lock
import traceback

from gspr_center_reconstruction_mechanism_c.scheduler import environment, resources
from .common import REPO, TASKS, lock, paths, read, setup_at, write

ERROR = "H123_WORKER_ERROR "
LOG_LOCK = Lock()


def log(message):
    with LOG_LOCK:
        print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)


def failure(exc):
    return dict(reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())


def exit_reason(code):
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = str(-code)
        return f"worker terminated by {name}"
    return f"worker exit {code}"


def gpu_worker(root, phase, variant, card, resume):
    import torch
    from gspr_d1_observability_repair.runner import device_pci

    if os.environ.get("ROCR_VISIBLE_DEVICES") != str(card) or any(
        n in os.environ for n in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
    ):
        raise ValueError("ROCm worker must see only its assigned physical card")
    setup_at(root)
    snap = resources(card)
    bus = device_pci()
    if snap.get("card", {}).get("PCI Bus", "").lower() not in ("", bus):
        raise ValueError(f"ROCm logical 0 PCI {bus} differs from physical {card}")
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    write(
        root / "resources" / f"{phase}-{variant}.json",
        snap
        | dict(physical=card, logical=0, pci=bus, free_bytes=free, total_bytes=total, occupancy_gate=False),
    )
    from .h2_frozen_evaluate import run

    run(root, variant, resume, smoke=phase == "smoke")


class Controller:
    def __init__(self, root, resume):
        self.root, self.resume = root, resume
        self.guard = Lock()
        self.live = {}
        self.failed = {}
        self.interrupted = False
        p = root / "RUN_STATUS.json"
        self.states = read(p)["tasks"] if p.is_file() else {}

    def update(self, job, **data):
        with self.guard:
            self.states[job] = dict(time=datetime.now(timezone.utc).isoformat(), **data)
            write(self.root / "RUN_STATUS.json", dict(pid=os.getpid(), tasks=self.states))

    def signal(self, number, _):
        self.interrupted = True
        log(f"STOP supervisor signal={signal.Signals(number).name}")
        for proc in list(self.live.values()):
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue

    def launch(self, phase, variant, card=None):
        name = f"{phase}-{variant}"
        path = self.root / "logs" / (name + ".log")
        recent = deque(maxlen=12)
        detail = {}
        proc = None
        try:
            cmd = [
                sys.executable,
                "-B",
                "-u",
                "-m",
                __package__ + ".scheduler",
                "--worker",
                phase,
                "--variant",
                variant,
                "--resume",
                str(int(self.resume)),
            ]
            env = environment()
            if card is not None:
                env["ROCR_VISIBLE_DEVICES"] = str(card)
                cmd += ["--card", str(card)]
            else:
                env["ROCR_VISIBLE_DEVICES"] = ""
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf8", buffering=1) as capture:
                with self.guard:
                    if self.interrupted:
                        raise InterruptedError("Supervisor interrupted before starting the next phase")
                    proc = subprocess.Popen(
                        cmd,
                        cwd=REPO,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf8",
                        errors="replace",
                        start_new_session=True,
                    )
                    self.live[name] = proc
                self.update(name, state="running", physical=card, pid=proc.pid, log=str(path))
                log(f"START {name} card={card} pid={proc.pid} log={path}")
                with proc.stdout as stream:
                    for line in stream:
                        if line.startswith(ERROR):
                            detail = json.loads(line[len(ERROR) :])
                            capture.write(detail["traceback"])
                            log(f"ERROR {name} card={card} {detail['reason']}\n{detail['traceback'].rstrip()}")
                        else:
                            capture.write(line)
                            recent.append(line.rstrip())
                            log(f"{name} {line.rstrip()}")
                result = proc.wait()
            if result:
                if not detail:
                    detail = dict(reason=exit_reason(result), traceback="\n".join(recent))
                raise RuntimeError(detail["reason"])
            self.update(name, state="complete", physical=card, pid=proc.pid, exit=0, log=str(path))
            log(f"COMPLETE {name} card={card} exit=0")
            return True
        except Exception as exc:
            if not detail:
                detail = failure(exc)
                log(detail["traceback"].rstrip())
            row = dict(
                state="stopped", physical=card, exit=proc.poll() if proc else None, log=str(path), **detail
            )
            self.update(name, **row)
            self.failed[name] = row
            log(f"STOP {name} card={card} exit={row['exit']} {row['reason']}")
            return False
        finally:
            with self.guard:
                self.live.pop(name, None)

    def blocked(self, variants, phase, requested, devices):
        for v in variants:
            for after in requested:
                name = f"{after}-{v}"
                if self.states.get(name, {}).get("state") == "complete":
                    continue
                previous = phase if phase.endswith("-shared") else f"{phase}-{v}"
                detail = f"{previous} failed; {name} was not started"
                self.update(name, state="blocked", physical=devices[v], exit=125, reason=detail)
                log(f"BLOCKED {name} card={devices[v]} exit=125 {detail}")

    def final(self):
        for name, row in sorted(self.failed.items()):
            log(
                f"FAILURE {name} card={row.get('physical')} exit={row.get('exit')} log={row.get('log')}\n"
                f"{row['reason']}\n{row.get('traceback','').rstrip()}"
            )
        log("运行结束，失败阶段数 " + str(len(self.failed)))
        for name, row in sorted(self.failed.items()):
            log(f"{name} card={row.get('physical')} exit={row.get('exit')} {row['reason'].splitlines()[0]}")


def plan():
    mode = os.environ.get("MODE", "all")
    resume = os.environ.get("RESUME", "0")
    task = os.environ.get("TASK", "all")
    selected = TASKS if task == "all" else (task,)
    cards = tuple(map(int, os.environ.get("GPU_LIST", "4,5,6,7").split(",")))
    if (
        mode not in ("preflight", "smoke", "run", "merge", "report", "all")
        or resume not in ("0", "1")
        or set(selected) - set(TASKS)
        or len(set(cards)) != len(cards)
        or any(x < 0 for x in cards)
        or len(cards) not in (len(selected), len(TASKS))
    ):
        raise ValueError("Invalid MODE, RESUME, TASK or GPU_LIST")
    d = dict(zip(TASKS if len(cards) == len(TASKS) else selected, cards, strict=True))
    return mode, resume == "1", {task: d[task] for task in selected}


def blocked(controller, phase, reason):
    controller.update(phase, state="blocked", exit=125, reason=reason)
    log(f"BLOCKED {phase} exit=125 {reason}")


def group(controller, task, card, mode):
    if mode != "run" or not (controller.root / "smoke" / task / "COMPLETE.json").is_file():
        if not controller.launch("smoke", task, card):
            if mode in ("all", "run"):
                steps = ("run", "analysis") if task in ("H1", "H3") else ("run",)
                controller.blocked((task,), "smoke", steps, {task: card})
            return False
    if mode == "smoke":
        return True
    if not controller.launch("run", task, card):
        if task in ("H1", "H3"):
            blocked(controller, "analysis-" + task, "Full evaluation failed")
        return False
    return controller.launch("analysis", task) if task in ("H1", "H3") else True


def supervisor(root):
    mode, resume, devices = plan()
    with lock(root / ".supervisor"):
        ctl = Controller(root, resume)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:
                signal.signal(sig, ctl.signal)
        log(f"START mode={mode} cards={devices} resume={int(resume)}")
        try:
            if mode in ("merge", "report"):
                if not ctl.launch("merge", "shared"):
                    if mode == "report":
                        blocked(ctl, "report-shared", "H2 merge failed")
                    return 1
                return int(mode == "report" and not ctl.launch("report", "shared"))
            check_phase = "verify" if (root / "preflight/COMPLETE.json").is_file() else "preflight"
            if not ctl.launch(check_phase, "shared"):
                if mode != "preflight":
                    for t in devices:
                        steps = (
                            ("smoke",)
                            if mode == "smoke"
                            else ("smoke", "run", "analysis")
                            if t in ("H1", "H3")
                            else ("smoke", "run")
                        )
                        ctl.blocked((t,), check_phase + "-shared", steps, devices)
                    for after in ("merge-shared", "report-shared"):
                        if mode in ("all", "run"):
                            blocked(ctl, after, "Historical preflight failed")
                return 1
            if mode == "preflight":
                return 0
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                work = {t: pool.submit(group, ctl, t, card, mode) for t, card in devices.items()}
                # Merge depends only on the two shards. It can start while H1/H3 are still processing.
                a, b = (work.get(t) for t in ("H2-A", "H2-B"))
                ready = {}
                if mode in ("all", "run") and (a is not None or b is not None):
                    for t, future in (("H2-A", a), ("H2-B", b)):
                        ready[t] = (
                            future.result()
                            if future is not None
                            else (root / "full" / t / "COMPLETE.json").is_file()
                        )
                    if all(ready.values()):
                        ctl.launch("merge", "shared")
                    else:
                        blocked(ctl, "merge-shared", f"Required H2 shards unavailable: {ready}")
                success = {t: f.result() for t, f in work.items()}
            ctl.launch("audit", "shared")
            if mode == "all":
                names = [t for t in ("H1", "H2", "H3") if not (root / f"{t}_INDEX.json").is_file()]
                if all(success.values()) and not names and not ctl.failed:
                    ctl.launch("report", "shared")
                else:
                    blocked(
                        ctl, "report-shared", f"Missing summaries {names} or failed phases {list(ctl.failed)}"
                    )
            return int(not all(success.values()) or bool(ctl.failed) or ctl.interrupted)
        finally:
            ctl.final()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--worker", choices=("preflight", "verify", "smoke", "run", "analysis", "audit", "merge", "report")
    )
    parser.add_argument("--variant", choices=(*TASKS, "shared"))
    parser.add_argument("--card", type=int)
    parser.add_argument("--resume", choices=("0", "1"))
    arg = parser.parse_args()
    if not arg.worker:
        return supervisor(paths()[0])
    try:
        root, m03, attr = paths()
        resume = arg.resume == "1"
        stage = arg.worker
        if stage in ("preflight", "verify"):
            from .preflight import run as preflight

            preflight(root, m03, attr, resume or stage == "verify")
        elif stage in ("smoke", "run"):
            gpu_worker(root, stage, arg.variant, arg.card, resume)
        else:
            from .analyze import common_audits, graph_summary, merge_h2, run_one

            if stage == "analysis":
                run_one(root, arg.variant)
            else:
                {"audit": common_audits, "merge": merge_h2, "report": graph_summary}[stage](root)
    except Exception as exc:
        print(ERROR + json.dumps(failure(exc), ensure_ascii=False), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"STOP supervisor {type(exc).__name__}: {exc}")
        traceback.print_exc()
        sys.exit(1)
