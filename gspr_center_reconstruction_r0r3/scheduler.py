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
from .common import GROUPS, REPO, checked, lock, paths, read, setup_at, write

ERROR = "R03_WORKER_ERROR "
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
    if phase == "accept":
        from .acceptance import run

        run(root, variant, resume)
    elif phase == "eval":
        from .evaluate import run

        run(root, variant, resume)
    else:
        from .training import run

        if phase == "train" and not checked(root / "smoke" / variant):
            raise ValueError("A sealed successful real smoke run is required")
        run(root, variant, phase == "smoke", resume)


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
                            log(
                                f"ERROR {name} card={card} {detail['reason']}\n{detail['traceback'].rstrip()}"
                            )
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

    def wave(self, phase, variants, devices):
        if not variants:
            return []
        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            futures = {v: pool.submit(self.launch, phase, v, devices[v]) for v in variants}
            return [v for v in variants if futures[v].result()]

    def blocked(self, variants, phase, requested):
        for v in variants:
            for after in requested:
                name = f"{after}-{v}"
                if self.states.get(name, {}).get("state") == "complete":
                    continue
                previous = phase if phase == "preflight" else f"{phase}-{v}"
                detail = f"{previous} failed; {name} was not started"
                self.update(name, state="blocked", exit=125, reason=detail)
                log(f"BLOCKED {name} {detail}")

    def final(self):
        for name, row in sorted(self.failed.items()):
            log(
                f"FAILURE {name} card={row.get('physical')} exit={row.get('exit')} log={row.get('log')}\n"
                f"{row['reason']}\n{row.get('traceback','').rstrip()}"
            )
        log("运行结束，失败阶段数 " + str(len(self.failed)))
        for name, row in sorted(self.failed.items()):
            log(f"{name} card={row.get('physical')} exit={row.get('exit')} {row['reason'].splitlines()[0]}")


def collect(root, names, scopes):
    for name in names:
        existing = {v: read(folder / name) for v, folder in scopes.items() if (folder / name).is_file()}
        if existing:
            write(root / name, existing)


def supervisor(root, old, c14):
    from .analyze import fairness
    from .preflight import run as preflight

    mode = os.environ.get("MODE", "all")
    resume = os.environ.get("RESUME", "0")
    choice = os.environ.get("VARIANT", "all")
    selected = list(GROUPS) if choice == "all" else [choice]
    cards = [int(x) for x in os.environ.get("GPU_LIST", "3,4,5,7").split(",")]
    if (
        mode not in ("preflight", "smoke", "train", "eval", "report", "all")
        or resume not in ("0", "1")
        or any(v not in GROUPS for v in selected)
        or any(c < 0 for c in cards)
        or len(set(cards)) != len(cards)
        or len(cards) not in (len(selected), 4)
    ):
        raise ValueError("Invalid MODE, RESUME, VARIANT or GPU_LIST")
    devices = (
        dict(zip(GROUPS, cards, strict=True)) if len(cards) == 4 else dict(zip(selected, cards, strict=True))
    )
    with lock(root / ".supervisor"):
        run = Controller(root, resume == "1")
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:
                signal.signal(sig, run.signal)
        log(f"START mode={mode} cards={devices} resume={resume}")
        try:
            if mode in ("preflight", "all"):
                run.update("preflight", state="running", pid=os.getpid())
                try:
                    preflight(root, old, c14, run.resume)
                except Exception as exc:
                    detail = failure(exc)
                    run.failed["preflight"] = dict(exit=1, **detail)
                    run.update("preflight", state="stopped", exit=1, **detail)
                    if mode == "all":
                        run.blocked(selected, "preflight", ("accept", "smoke", "train", "eval"))
                    raise
                run.update("preflight", state="complete", exit=0)
            else:
                setup_at(root)
            if mode == "report":
                return int(not run.launch("report", "shared"))
            if mode == "preflight":
                return 0
            healthy = selected
            workflow = {
                "all": ("accept", "smoke", "train", "eval"),
                "smoke": ("accept", "smoke"),
                "train": ("train",),
                "eval": ("eval",),
            }[mode]
            for i, phase in enumerate(workflow):
                if phase == "train" and healthy:
                    fairness(root, "smoke", healthy)
                if phase == "eval" and healthy:
                    fairness(root, "train", healthy)
                before = healthy
                healthy = run.wave(phase, before, devices)
                run.blocked([v for v in before if v not in healthy], phase, workflow[i + 1 :])
                if phase == "accept":
                    collect(
                        root,
                        (
                            "BASELINE_EQUIVALENCE_REPORT.json",
                            "C2_OPERATOR_PARITY_REPORT.json",
                            "R3_INITIAL_EQUIVALENCE_REPORT.json",
                            "VOTING_OPERATOR_TEST.json",
                        ),
                        {v: root / "accept" / v for v in GROUPS},
                    )
                if phase == "smoke" and healthy:
                    fair = fairness(root, "smoke", healthy)
                    write(root / "SHARED_INITIALIZATION_AUDIT.json", fair)
                    collect(root, ("SMOKE_TEST_REPORT.json",), {v: root / "smoke" / v for v in GROUPS})
                if phase == "train" and healthy:
                    fairness(root, "train", healthy)
            gpu = {p.stem: read(p) for p in sorted((root / "resources").glob("*.json"))}
            write(root / "GPU_RESOURCE_REPORT.json", gpu)
            if mode in ("all", "eval") and healthy == list(GROUPS):
                return int(not run.launch("report", "shared"))
            return int(run.interrupted or healthy != selected)
        except Exception as exc:
            if not run.failed:
                run.failed["supervisor"] = dict(exit=1, **failure(exc))
            raise
        finally:
            run.final()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("accept", "smoke", "train", "eval", "report"))
    parser.add_argument("--variant", choices=(*GROUPS, "shared"))
    parser.add_argument("--card", type=int)
    parser.add_argument("--resume", choices=("0", "1"))
    a = parser.parse_args()
    if not a.worker:
        return supervisor(*paths())
    try:
        root, _, _ = paths()
        if a.worker == "report":
            from .analyze import report

            report(root)
        else:
            gpu_worker(root, a.worker, a.variant, a.card, a.resume == "1")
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
