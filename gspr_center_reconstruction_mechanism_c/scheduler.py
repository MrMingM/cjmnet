"""One process per physical card with independent phases and shared logging."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
import signal
import subprocess
import sys
from threading import Lock
import traceback

from .common import HERE, REPO, TASKS, checked, digest, lock, paths, read, source_id, variants, write


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


FILTER = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def environment():
    return {k: v for k, v in os.environ.items() if k not in FILTER}


def resources(card):
    record = dict(physical=card)
    env = environment()
    for key, args in (
        ("devices", ["--showbus", "--showuse", "--showmeminfo", "vram", "--json"]),
        ("processes", ["--showpids"]),
    ):
        try:
            value = subprocess.check_output(
                ["rocm-smi", *args], env=env, text=True, stderr=subprocess.STDOUT, timeout=15
            )
            if key == "devices":
                record["card"] = json.loads(value)[f"card{card}"]
            else:
                record[key] = value
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            record[key + "_error"] = str(exc)
    return record


def worker(root, task, phase, card, resume):
    import torch
    from gspr_d1_observability_repair.runner import device_pci
    from .analyze import task_reports
    from .evaluate import Frozen

    if os.environ.get("ROCR_VISIBLE_DEVICES") != str(card) or any(k in os.environ for k in FILTER[1:]):
        raise ValueError("Incorrect ROCm isolation")
    reports = root / task
    resource = resources(card)
    bus = device_pci()
    if "card" in resource and resource["card"].get("PCI Bus", "").lower() not in ("", bus):
        raise ValueError(f"ROCm physical {card} does not match logical GPU 0 {bus}")
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    write(
        reports / f"GPU_RESOURCE_REPORT_{phase}.json",
        resource | dict(logical=0, pci=bus, free_bytes=free, total_bytes=total, usage_gate=False),
    )
    if not checked(root / "preflight"):
        raise ValueError("Missing verified historical preflight")
    contract = read(root / "preflight/RUN_CONTRACT.json")
    if source_id() != contract["diagnostic_source"]:
        raise ValueError("Deployment changed since preflight")
    for variant in variants(task):
        if phase == "run" and not (root / task / "smoke" / variant / "COMPLETE.json").is_file():
            raise ValueError(f"Missing actual smoke acceptance for {variant}")
        if phase == "run":
            from gspr_joint_degradation_diagnostics.common import checked_complete

            folder = root / task / "smoke" / variant
            checked_complete(folder)
            scope = read(folder / "CONTRACT.json")["request"]
            if (
                scope["code"] != contract["diagnostic_source"]
                or scope["weight"] != contract["checkpoint"][variant]
            ):
                raise ValueError(f"Stale smoke acceptance {variant}")
        target = reports / "smoke" / variant if phase == "smoke" else reports / variant
        model = Frozen(task, variant, contract)
        model.run(target, phase == "smoke", resume)
        del model
        torch.cuda.empty_cache()
    if phase == "run":
        task_reports(reports, task)
    else:
        write(
            reports / "SMOKE_TEST_REPORT.json",
            {v: read(reports / "smoke" / v / "SMOKE_TEST_REPORT.json") for v in variants(task)},
        )


class Supervisor:
    def __init__(self, root):
        self.root = root
        self.tasks = {}
        self.live = {}
        self.stopping = False
        self.lock = Lock()
        self.previous = (
            read(root / "RUN_STATUS.json").get("tasks", {}) if (root / "RUN_STATUS.json").is_file() else {}
        )
        self.tasks.update(self.previous)

    def record(self, key, **state):
        with self.lock:
            self.tasks[key] = state | dict(time=datetime.now(timezone.utc).isoformat())
            write(self.root / "RUN_STATUS.json", dict(pid=os.getpid(), tasks=self.tasks))

    def interrupted(self, number, frame):
        self.stopping = True
        log("STOP supervisor " + signal.Signals(number).name)
        for process in list(self.live.values()):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue

    def launch(self, phase, task, card, resume):
        name = f"{phase}-{task}"
        path = self.root / "logs" / (name + ".log")
        proc = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", buffering=1) as f:
                with self.lock:
                    if self.stopping:
                        raise InterruptedError("Stopped before launch")
                    env = environment() | dict(ROCR_VISIBLE_DEVICES=str(card))
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-B",
                            "-u",
                            "-m",
                            __package__ + ".scheduler",
                            "--worker",
                            phase,
                            "--task",
                            task,
                            "--card",
                            str(card),
                            "--resume",
                            str(int(resume)),
                        ],
                        cwd=REPO,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        encoding="utf-8",
                        errors="replace",
                        start_new_session=True,
                    )
                    self.live[name] = proc
                log(f"START {name} card={card} pid={proc.pid} log={path}")
                self.record(name, state="running", pid=proc.pid, physical_card=card, log=str(path))
                tail = []
                with proc.stdout as stream:
                    for line in stream:
                        f.write(line)
                        log(f"{name} {line.rstrip()}")
                        tail = (tail + [line.rstrip()])[-28:]
                result = proc.wait()
                if result:
                    raise RuntimeError(f"worker exit {result}\n" + "\n".join(tail))
            self.record(name, state="complete", pid=proc.pid, physical_card=card, exit=0)
            log(f"COMPLETE {name} card={card} pid={proc.pid} exit=0")
            return True
        except BaseException as exc:
            self.record(
                name,
                state="stopped",
                pid=proc.pid if proc else None,
                physical_card=card,
                reason=str(exc),
                traceback=traceback.format_exc(),
                exit=proc.returncode if proc else None,
                log=str(path),
            )
            log(f"STOP {name} card={card} reason={exc}")
            return False
        finally:
            with self.lock:
                self.live.pop(name, None)

    def chain(self, task, card, mode, resume):
        if mode in ("smoke", "all") and not self.launch("smoke", task, card, resume):
            log(f"STOP run-{task} card={card} reason=smoke failed or interrupted")
            if mode == "all":
                self.record(
                    "run-" + task,
                    state="stopped",
                    physical_card=card,
                    reason="Smoke prerequisite failed",
                    exit=125,
                )
            return False
        return self.launch("run", task, card, resume) if mode in ("all", "run") else True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("smoke", "run"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--card", type=int)
    parser.add_argument("--resume", choices=("0", "1"))
    cli = parser.parse_args()
    root, old = paths()
    if cli.worker:
        worker(root, cli.task, cli.worker, cli.card, cli.resume == "1")
        return 0
    mode = os.environ.get("MODE", "all")
    flag = os.environ.get("RESUME", "0")
    task = os.environ.get("TASK", "all")
    cards = [int(x) for x in os.environ.get("GPU_LIST", "3,4,5,7").split(",")]
    if (
        flag not in ("0", "1")
        or mode not in ("preflight", "smoke", "run", "report", "all")
        or task not in ("all", *TASKS)
    ):
        raise ValueError("Invalid MODE, TASK, or RESUME")
    selection = TASKS if task == "all" else (task,)
    if len(cards) == len(TASKS):
        devices = dict(zip(TASKS, cards, strict=True))
    elif len(cards) == 1 and task != "all":
        devices = {task: cards[0]}
    else:
        raise ValueError("Use four cards in C1–C4 order, or one card with TASK")
    if len(set(cards)) != len(cards) or any(c not in {3, 4, 5, 7} for c in cards):
        raise ValueError("Use distinct cards authorized for this experiment: 3, 4, 5, 7")
    if any(devices[t] != dict(zip(TASKS, (3, 4, 5, 7)))[t] for t in selection):
        raise ValueError("Physical card mapping is C1=3, C2=4, C3=5, C4=7")
    run = Supervisor(root)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        if signal.getsignal(s) != signal.SIG_IGN:
            signal.signal(s, run.interrupted)
    with lock(root / ".supervisor"):
        from .conclusions import summary
        from .preflight import run as authenticate

        log(f"START mode={mode} cards={devices} resume={flag}")
        if mode == "report":
            if not checked(root / "preflight"):
                raise ValueError("No verified preflight to report")
            cfg = read(root / "preflight/RUN_CONTRACT.json")
            if cfg["diagnostic_source"] != source_id():
                raise ValueError("Report source differs from the run contract")
            summary(root, cfg)
            return 0
        if mode in ("smoke", "run") and not checked(root / "preflight"):
            raise ValueError("Run the common preflight first")
        run.record("preflight", state="running", pid=os.getpid())
        try:
            cfg = authenticate(root, old, flag == "1" or mode in ("smoke", "run"))
        except Exception as exc:
            run.record("preflight", state="stopped", reason=str(exc), traceback=traceback.format_exc())
            raise
        run.record("preflight", state="complete", pid=os.getpid())
        write(root / "RUN_CONTRACT.json", cfg)
        write(root / "SOURCE_SHA256.json", read(HERE / "SOURCE_SHA256.json"))
        write(root / "CHECKPOINT_IDENTITY.json", read(root / "preflight/CHECKPOINT_IDENTITY.json"))
        write(root / "GPU_RESOURCE_REPORT.json", {t: resources(devices[t]) for t in selection})
        if mode == "preflight":
            return 0
        success = []
        with ThreadPoolExecutor(max_workers=len(selection)) as pool:
            submitted = {pool.submit(run.chain, t, devices[t], mode, flag == "1"): t for t in selection}
            for f in as_completed(submitted):
                if f.result():
                    success.append(submitted[f])
        if mode in ("all", "run"):
            summary(root, cfg)
        names = {
            name: {t: digest(root / t / name) for t in selection if (root / t / name).is_file()}
            for name in (
                "BASELINE_PARITY_REPORT.json",
                "SMOKE_TEST_REPORT.json",
                "INTERVENTION_EXECUTION_REPORT.json",
            )
        }
        for name, value in names.items():
            if value:
                write(root / name, value)
        return int(len(success) != len(selection) or run.stopping)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"STOP {exc}")
        raise
