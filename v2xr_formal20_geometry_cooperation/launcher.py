"""Preflight gating, independent GPU subprocesses and atomic shared epoch barriers."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Lock, Thread
import time
import traceback
from uuid import uuid4

from .contract import (BATCH1, BATCH2, PROTOCOL, REPO, digest, identity, load_data,
                       lock, read, root_path, source_id, write)
from .devices import card_list, environment, inventory, worker_device

CHECK_NAMES = ("a_shared_initialization", "b_input_stream", "c_space_and_eval_isolation",
               "d_gradients", "e_lr_and_resume", "f_native_evaluation")


def now():
    return datetime.now(timezone.utc).isoformat()


class Controller:
    def __init__(self, root, mode):
        self.root = root
        self.jobs = {}
        self.children = {}
        self.interrupted = None
        self.guard = Lock()
        self.status = root / {"d5": "D5_STATUS.json", "audit": "AUDIT_STATUS.json"}.get(mode, "RUN_STATUS.json")
        self.previous = read(self.status).get("tasks", {}) if self.status.is_file() else {}

    def log(self, message):
        print(f"{now()} {message}", flush=True)

    def record(self, task, status, **fields):
        with self.guard:
            self.jobs[task] = dict(status=status, time=now(), **fields)
            write(self.status, dict(pid=os.getpid(), current=list(self.jobs), tasks=self.previous | self.jobs))

    def launch(self, phase, task, card, batch=None, contract=None, attempt=None):
        name = f"{phase}-{task}"
        log = self.root / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-B", "-u", "-m", f"{__package__}.launcher", "--worker", phase,
                "--task", task]
        env = environment(card)
        if card is None:
            env["ROCR_VISIBLE_DEVICES"] = ""
        else:
            args += ["--card", str(card)]
        if batch:
            args += ["--batch-path", str(batch), "--contract", contract, "--attempt", attempt]
        output = log.open("a", encoding="utf-8")
        try:
            child = subprocess.Popen(args, cwd=REPO, env=env, start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace")
            self.children[name] = child
            self.record(name, "running", pid=child.pid, physical=card, log=str(log), exit=None)
            self.log(f"START {name} physical={card} pid={child.pid} log={log}")

            def watch():
                last_error = None
                try:
                    with child.stdout:
                        for line in child.stdout:
                            output.write(line)
                            output.flush()
                            self.log(f"{name} {line.rstrip()}")
                            if line.startswith("FORMAL20_ERROR "):
                                last_error = line.strip().removeprefix("FORMAL20_ERROR ")
                    code = child.wait()
                    error = (last_error or (f"signal {-code}" if code < 0 else f"exit {code}")) if code else None
                    self.record(name, "failed" if code else "complete", pid=child.pid, physical=card,
                                log=str(log), exit=code, error=error)
                    self.log(f"{'STOP' if code else 'COMPLETE'} {name} pid={child.pid} physical={card} "
                             f"exit={code} error={error} log={log}")
                finally:
                    output.close()
            thread = Thread(target=watch, name=name)
            thread.start()
        except BaseException:
            output.close()
            raise
        return thread

    def wait_for(self, phase, task, thread):
        while thread.is_alive():
            if self.interrupted:
                self.terminate()
            thread.join(.2)
        entry = self.jobs[f"{phase}-{task}"]
        if entry["exit"]:
            raise ValueError(f"{phase} failed. See {entry['log']}")

    def stop(self, signum, _frame):
        self.interrupted = signal.Signals(signum).name

    def terminate(self):
        for child in self.children.values():
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def ready(root, source):
    p = root / "preflight" / "READY.json"
    report = read(p)
    if report["status"] != "READY" or report["source"] != source:
        raise ValueError(f"Single-card preflight is not READY for this source: {p}")
    for name in CHECK_NAMES:
        check = report["checks"][name]
        if check["status"] != "PASS" or digest(p.with_name(f"{name}.json")) != check["sha256"]:
            raise ValueError(f"Preflight receipt changed: {name}")
    return report


def batch_tasks(root, number, source):
    if number == 1:
        return BATCH1
    first = root / "batch1"
    if not all((first / task / "COMPLETE.json").is_file() for task in BATCH1):
        raise ValueError("Batch 2 slot 3 selection requires all four Batch 1 completion receipts")
    final = read(first / "epochs" / "20.json")
    receipt = root / "preflight" / "D5_READY.json"
    if not receipt.is_file():
        return (*BATCH2, "G0_b")
    row = read(receipt)
    cutoff = read(first / "BATCH_COMPLETE.json")["completed_utc"]
    if (row.get("status") == "READY" and row.get("source") == source
            and row.get("verified") == list(range(1, 8)) and row.get("completed_utc", "~") <= cutoff
            and final["epoch"] == 20):
        return (*BATCH2, "D5_a")
    return (*BATCH2, "G0_b")


def commit_epochs(control, batch, tasks, contract, attempt):
    for epoch in range(1, 21):
        marker = batch / "epochs" / f"{epoch:02d}.json"
        if marker.is_file():
            previous = read(marker)
            if previous["epoch"] != epoch or previous["contract"] != contract:
                raise ValueError(f"Common receipt mismatch: {marker}")
            continue
        paths = {task: batch / task / "proposals" / f"{epoch:02d}.json" for task in tasks}
        while True:
            if control.interrupted:
                raise RuntimeError(f"Supervisor interrupted by {control.interrupted}")
            exits = {}
            for task in tasks:
                name = f"train-{task}"
                code = control.children[name].poll()
                if code is not None:
                    exits[name] = code
            if exits:
                raise RuntimeError(f"Worker exited before common epoch {epoch}: {exits}")
            rows = {task: read(path) for task, path in paths.items() if path.is_file()}
            if len(rows) == len(tasks) and all(r.get("attempt") == attempt for r in rows.values()):
                break
            time.sleep(2)
        streams = {}
        for task, row in rows.items():
            seed = task.split("_")[1]
            stream = row["common_input_sha"]
            if row["updates"] != 1010 or row["epoch"] != epoch or row["contract"] != identity([contract, task]):
                raise ValueError(f"Wrong epoch/update count/identity in proposal: {task}: {row}")
            if streams.setdefault(seed, stream) != stream:
                raise ValueError(f"Common input mismatch at epoch {epoch} seed {seed}: "
                                 f"{ {t:r['common_input_sha'] for t,r in rows.items()} }")
            if task == "D5_a":
                historical = read(batch.parent / "batch1" / "epochs" / f"{epoch:02d}.json")
                if historical["tasks"]["H0_a"]["common_input_sha"] != stream:
                    raise ValueError(f"D5_a input differs from H0_a at epoch {epoch}")
            if digest(batch / task / "pending_state.pth") != row["state_file_sha"]:
                raise ValueError(f"Uncommitted state differs for {task} epoch {epoch}")
        write(marker, dict(epoch=epoch, tasks=rows, contract=contract, common_input_sha=streams))
        control.log(f"COMMIT epoch={epoch} common_input_sha={streams}")


def start(root, number, source, cards, resume, control):
    accepted = ready(root, source)
    tasks = batch_tasks(root, number, source)
    batch = root / f"batch{number}"
    request_file = batch / "RUN_CONTRACT.json"
    if request_file.is_file() and not resume:
        raise ValueError("Existing batch contract requires RESUME=1")
    if not request_file.is_file() and resume:
        raise ValueError("RESUME=1 requires an existing batch")
    report = inventory(cards, observe_occupancy=True)
    request = dict(source=source, batch=number, tasks=list(tasks), protocol=PROTOCOL,
                   data=accepted["data"], runtime=accepted["runtime"], torch=accepted["torch"], hip=accepted["hip"],
                   mapping={task: {k: report[card][k] for k in ("physical", "logical", "pci", "uuid", "name")}
                            for task, card in zip(tasks, cards, strict=True)})
    stable = identity({k: v for k, v in request.items() if k != "mapping"})
    if request_file.is_file():
        baseline = read(request_file)
        if baseline["contract"] != stable:
            raise ValueError("Existing batch uses a different source/data/task set")
        request = baseline
    else:
        write(request_file, request | dict(contract=stable, preflight_sha256=digest(root / "preflight" / "READY.json")))
    attempt = uuid4().hex
    write(batch / f"launch-{attempt}.json", dict(time=now(), inventory=report, supervisor=os.getpid(),
                                                resume=resume, occupancy_policy="record_only"))
    (batch / "STOP.json").unlink(missing_ok=True)
    control.log(f"DEVICE_INVENTORY batch={number} occupancy_policy=record_only mapping={report}")
    threads = []
    failure = None
    try:
        for task, card in zip(tasks, cards, strict=True):
            threads.append(control.launch("train", task, card, batch, stable, attempt))
        commit_epochs(control, batch, tasks, stable, attempt)
        while any(thread.is_alive() for thread in threads):
            if control.interrupted:
                raise RuntimeError(f"Supervisor interrupted by {control.interrupted}")
            for thread in threads:
                thread.join(.2)
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        control.log(traceback.format_exc())
        write(batch / "STOP.json", dict(error=failure, time=now()))
        control.terminate()
    finally:
        for thread in threads:
            thread.join()
        for task in tasks:
            if f"train-{task}" not in control.jobs:
                control.record(f"train-{task}", "blocked", error=failure, exit=125)
                control.log(f"BLOCKED train-{task} error={failure}")
    failed = {k: row for k, row in control.jobs.items() if row["status"] != "complete"}
    complete = batch / "BATCH_COMPLETE.json"
    if not failure and not failed and not complete.is_file():
        write(complete, dict(tasks=list(tasks), completed_utc=now(), contract=stable))
    for name, row in failed.items():
        control.log(f"FAILURE {name} {row}")
    return int(bool(failure or failed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("preflight-cpu", "preflight", "train", "d5", "audit"))
    parser.add_argument("--task")
    parser.add_argument("--card", type=int)
    parser.add_argument("--batch-path", type=Path)
    parser.add_argument("--contract")
    parser.add_argument("--attempt")
    args = parser.parse_args()
    root = root_path()
    source = source_id()
    mode = os.environ.get("MODE", "preflight")
    resume = os.environ.get("RESUME", "0")
    if resume not in ("0", "1"):
        raise ValueError("RESUME must be 0 or 1")
    if args.worker == "preflight-cpu":
        from .test_core import run_tests
        from .preflight import learning_rate_check

        if not run_tests():
            raise ValueError("CPU protocol tests failed")
        learning_rate_check()
        return 0
    if args.worker:
        device = worker_device(args.card)
        write(root / "resources" / f"{args.worker}-{args.task}-{args.attempt or 'preflight'}.json", device)
        if args.worker == "preflight":
            from .preflight import run
            run(root, device)
        elif args.worker == "d5":
            from .d5 import accept
            info, _ = load_data(root)
            accept(root, info, source)
        elif args.worker == "audit":
            from v2xr_raygen_e0e3.stable_crop import configure
            from .mechanism import run
            import torch
            info, _ = load_data(root)
            configure(torch)
            run(root, info, args.task)
        else:
            from v2xr_raygen_e0e3.stable_crop import configure
            from .training import run
            info, runtime = load_data(root)
            import torch
            r = ready(root, source)
            if runtime != r["runtime"] or str(torch.__version__) != r["torch"] or torch.version.hip != r["hip"]:
                raise ValueError("Training runtime differs from single-card preflight")
            configure(torch)
            run(root, args.batch_path, args.task, info, args.contract, resume == "1", args.attempt)
        return 0
    if mode == "status":
        print((root / "RUN_STATUS.json").read_text(encoding="utf-8"))
        return 0
    if mode == "report":
        from .report import run
        with lock(root / "report-lock"):
            run(root)
        return 0
    cards = card_list(os.environ.get("GPU_LIST", "4,5,6,7"))
    if mode in ("d5", "audit"):
        ready(root, source)
    isolated = root / "preflight" / "d5-lock" if mode == "d5" else root / "audit-lock" if mode == "audit" else root
    with lock(isolated):
        control = Controller(root, mode)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, control.stop)
        if mode in ("preflight", "preflight-start", "d5", "audit"):
            card = int(os.environ.get("PREFLIGHT_CARD", cards[0]))
            phase = mode if mode in ("d5", "audit") else "preflight"
            task = os.environ.get("AUDIT_TASK", "G3_a") if phase == "audit" else "shared"
            if phase == "preflight":
                write(root / "preflight" / "READY.json", dict(status="NO-GO", source=source, reason="preflight not complete"))
            try:
                if phase == "preflight":
                    # ROCm may register a KFD process even for the CPU optimizer
                    # check. Reap the check process before inspecting live cards.
                    cpu = control.launch("preflight-cpu", "shared", None)
                    control.wait_for("preflight-cpu", "shared", cpu)
                report = inventory((card,), observe_occupancy=True)
                write(root / "resources" / f"{phase}-launch.json",
                      dict(inventory=report, occupancy_policy="record_only"))
                control.log(f"DEVICE_INVENTORY phase={phase} occupancy_policy=record_only mapping={report}")
                control.wait_for(phase, task, control.launch(phase, task, card))
                if mode != "preflight-start":
                    return 0
            except BaseException as exc:
                if phase == "preflight":
                    path = root / "preflight" / "READY.json"
                    current = read(path)
                    if "first_error" not in current:
                        write(path, current | dict(status="NO-GO", failed="cpu_or_device_launch",
                                                   first_error=f"{type(exc).__name__}: {exc}"))
                for task in BATCH1 if phase == "preflight" else ():
                    control.record(f"train-{task}", "blocked", error=str(exc), exit=125)
                    control.log(f"BLOCKED train-{task} prerequisite={phase} error={exc}")
                raise
        if mode not in ("preflight-start", "train"):
            raise ValueError(f"Unknown MODE={mode}")
        number = int(os.environ.get("BATCH", "1"))
        if number not in (1, 2) or (mode == "preflight-start" and number != 1):
            raise ValueError("Use BATCH=1 or BATCH=2. preflight-start is reserved for Batch 1")
        try:
            return start(root, number, source, cards, resume == "1", control)
        except BaseException as exc:
            control.log(f"NO-GO launch batch={number}: {exc}")
            for task in BATCH1 if os.environ.get("BATCH", "1") == "1" else BATCH2:
                control.record(f"train-{task}", "blocked", error=str(exc), exit=125)
                control.log(f"BLOCKED train-{task} before launch: {exc}")
            raise


if __name__ == "__main__":
    try:
        exit_code = main()
    except BaseException as error:
        print(f"FORMAL20_ERROR {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        exit_code = 1
    print(f"{now()} END mode={os.environ.get('MODE', 'preflight')} exit={exit_code}", flush=True)
    sys.exit(exit_code)
