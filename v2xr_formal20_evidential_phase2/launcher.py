"""Manual Phase 2 commands and independent whole-epoch supervisors."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
import signal
import subprocess
import sys
from threading import Lock, Thread
import time
import traceback
from uuid import uuid4

from v2xr_formal20_geometry_cooperation.devices import environment, inventory, worker_device
from .contract import (A1_A, A1_B, JOBS, MAIN, PROTOCOL, REPO, accept_inputs, digest, domain_for, identity,
                       lock, now, paths, read, require, safe, validate_output, verify_source, write)
from .evidence import verified, verify_history


class Supervisor:
    def __init__(self, root, state_name, run):
        self.root, self.state_name, self.run = root, state_name, run
        self.processes, self.threads, self.results = {}, {}, {}
        self.interrupted = False
        self.guard = Lock()

    def log(self, message):
        print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)

    def stop(self, _signal, _frame):
        self.interrupted = True

    def record(self, name, **receipt):
        with self.guard:
            self.results[name] = receipt
            write(safe(self.root, self.state_name), dict(pid=os.getpid(), run=self.run, tasks=self.results))

    def launch(self, name, card, argv):
        path = safe(self.root, "logs", self.run, f"{name}.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        env = environment(card)
        env.update(PYTHONFAULTHANDLER="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="20261017")
        cmd = [sys.executable, "-B", "-u", "-m", f"{__package__}.launcher", *argv]
        try:
            process = subprocess.Popen(cmd, cwd=REPO, env=env, start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace")
        except OSError as error:
            self.record(name, status="failed", exit=125, physical=card, log=str(path), error=str(error))
            self.log(f"STOP {name} GPU={card} exit=125 error={error} log={path}")
            return
        self.processes[name] = process
        self.record(name, pid=process.pid, status="running", exit=None, physical=card, log=str(path))
        self.log(f"START {name} physical={card} pid={process.pid} log={path}")

        def watch():
            last_error = None
            try:
                with process.stdout, path.open("a", encoding="utf-8", buffering=1) as log:
                    for line in process.stdout:
                        log.write(line)
                        self.log(f"{name} {line.rstrip()}")
                        if line.startswith("PHASE2_ERROR "):
                            last_error = line.strip().removeprefix("PHASE2_ERROR ")
            except BaseException as error:
                last_error = f"Log collection failed: {error}"
                self.log(traceback.format_exc())
                self.terminate(name)
            code = process.wait()
            success = code == 0 and last_error is None
            if not success and last_error is None:
                last_error = f"signal {-code}" if code < 0 else f"exit {code}"
            self.record(name, pid=process.pid, status="complete" if success else "failed",
                        exit=code, physical=card, log=str(path), error=last_error)
            self.log(f"{'COMPLETE' if success else 'STOP'} {name} GPU={card} exit={code} error={last_error} log={path}")

        thread = Thread(target=watch, name=name)
        self.threads[name] = thread
        thread.start()

    def terminate(self, name):
        process = self.processes.get(name)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def join(self, names):
        for name in names:
            if name in self.threads:
                self.threads[name].join()


def device_key(value):
    return {key: value[key] for key in ("physical", "logical", "pci", "uuid", "name")}


def inspect_cards(root, cards):
    import fcntl

    rows = inventory(cards, observe_occupancy=True)
    for card, row in rows.items():
        path = safe(root, "locks", f"card-{card}.lock")
        row["phase2_lock"] = "unheld"
        if path.is_file():
            with path.open("rb") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    row["phase2_lock"] = "held"
    return rows


def preflight_path(root, scope, tasks):
    name = ("A1_READY_b.json" if tasks == (A1_B,) else "A1_READY.json") if scope == "a1" else f"{scope}.json"
    return safe(root, "preflight", name)


def preflight_receipt(root, history, source, scope, tasks):
    path = preflight_path(root, scope, tasks)
    receipt = read(path)
    allowed = ("READY", "PARTIAL") if scope == "attfuse" else ("READY",)
    require(receipt["status"] in allowed and receipt["scope"] == scope and receipt["source"] == source
            and receipt["history"] == identity(history) and set(tasks) <= set(receipt["initial"])
            and set(tasks) <= set(receipt["yaml_sha"])
            and all(receipt["task_states"].get(t) == "READY" for t in tasks),
            f"Incomplete or expired preflight: {path}")
    for task in tasks:
        require(all(f"{stage}/{task}" in receipt["checks"] for stage in ("deploy_no_gt", "two_updates")),
                f"Missing task checks: {task}")
    require(set(receipt["request_plans"]) == {"a", "b"}, "Missing deterministic request plans")
    if scope == "a1":
        require(all(receipt["checks"]["engineering"][task]["passed"] for task in tasks)
                and receipt["checks"]["diagnostics"]["all_inputs_and_parameter_gradients_exact"],
                "Missing passing A1 engineering or mathematical checks")
    return receipt


def preflight_command(root, history, source, scope, card, a1_seed):
    require(card >= 0, "Invalid physical card")
    if scope == "a1":
        from .report import require_main, require_stage2
        require_main(root, history, source)
        if a1_seed == "b":
            require_stage2(root, history, source)
    tasks = ((A1_A if a1_seed == "a" else A1_B),) if scope == "a1" else tuple(
        t for t, cfg in JOBS.items() if cfg["scope"] == scope)
    attempt = f"preflight-{scope}-{uuid4().hex}"
    path = preflight_path(root, scope, tasks)
    supervisor = Supervisor(root, f"{attempt}.json", attempt)
    signal.signal(signal.SIGTERM, supervisor.stop)
    signal.signal(signal.SIGINT, supervisor.stop)
    with ExitStack() as stack:
        stack.enter_context(lock(safe(root, "locks", f"preflight-{scope}.lock")))
        stack.enter_context(lock(safe(root, "locks", f"card-{card}.lock")))
        validate_output(root)
        write(path, dict(status="BLOCKED", source=source, scope=scope, stage="inventory"))
        try:
            rows = inventory((card,), observe_occupancy=True)
        except (OSError, ValueError) as error:
            write(path, read(path) | dict(error=f"{type(error).__name__}: {error}"))
            supervisor.log(f"BLOCKED {scope} inventory physical={card}: {error}")
            raise
        write(safe(root, "preflight", f"{path.stem}-inventory.json"), rows)
        name = f"preflight-{scope}"
        supervisor.launch(name, card, ["_preflight", "--scope", scope, "--gpu", str(card), "--seed", a1_seed])
        while any(t.is_alive() for t in supervisor.threads.values()):
            if supervisor.interrupted:
                supervisor.terminate(name)
            time.sleep(.25)
        result = supervisor.results[name]
        if result["status"] != "complete":
            write(path, read(path) | dict(status="BLOCKED", worker=result))
            supervisor.log(f"BLOCKED scope={scope} training prerequisite={name} {result}")
            return 1
        final = read(path)
        if final["status"] != "READY":
            supervisor.log(f"BLOCKED preflight scope={scope} status={final['status']} tasks={final['task_states']}")
            return 1
        preflight_receipt(root, history, source, scope, tasks)
    return 0


def authorize_epoch(domain, contract, tasks, epoch, attempt, history, evidence):
    path = safe(domain, "epochs", f"{epoch:02d}.json")
    if path.is_file():
        marker = read(path)
        require(marker["contract"] == contract and marker["epoch"] == epoch, f"Changed epoch commit: {path}")
        rows = marker["tasks"]
        accept_inputs(tasks, rows, epoch, history, evidence)
        for task in tasks:
            require(rows[task]["contract"] == identity([contract, task]) and rows[task] ==
                    read(safe(domain, task, "proposals", f"{epoch:02d}.json")), f"Changed proposal: {task}/{epoch}")
        return True
    locations = {t: safe(domain, t, "proposals", f"{epoch:02d}.json") for t in tasks}
    if not all(p.is_file() for p in locations.values()):
        return False
    rows = {key: read(file) for key, file in locations.items()}
    if any(row.get("attempt") != attempt for row in rows.values()):
        return False
    accept_inputs(tasks, rows, epoch, history, evidence)
    for task, row in rows.items():
        require(row["contract"] == identity([contract, task]) and
                digest(safe(domain, task, "pending_state.pth")) == row["state_file_sha"],
                f"Pending full state changed: {task}/{epoch}")
        if epoch in PROTOCOL["keep"]:
            require(digest(safe(domain, task, f"weights_{epoch:02d}.pth")) == row["weight_file_sha"],
                    f"Pending model weights changed: {task}/{epoch}")
    write(path, dict(contract=contract, epoch=epoch, tasks=rows))
    return True


def plan(root, scope, task, gpu, resume):
    if scope in ("a1_a", "a1_b"):
        key = A1_A if scope == "a1_a" else A1_B
        require(gpu is not None and gpu >= 0, "A1 requires an explicitly authorized GPU")
        selected = {key: gpu}
    else:
        roster = [t for t in MAIN if scope == "all" or JOBS[t]["scope"] == scope]
        if task:
            require(task in roster and JOBS[task]["scope"] == "attfuse", "Only AttFuse can run as a single task")
            roster = [task]
        selected = {t: JOBS[t]["gpu"] for t in roster}
    domains = {}
    for task, card in selected.items():
        domain = domain_for(root, task)
        domains.setdefault(domain, {})[task] = card
    return domains


def domain_gate(root, domain, mapping, history, source, resume):
    from .report import require_main, require_stage2

    tasks = tuple(mapping)
    scope = JOBS[tasks[0]]["scope"]
    base = safe(domain, "RUN_CONTRACT.json")
    if base.is_file():
        contract = read(base)
        require(contract["source"] == source and contract["protocol"] == PROTOCOL and
                contract["history"] == identity(history) and contract["tasks"] == list(tasks),
                "Saved domain identity differs")
        receipt = read(safe(domain, "PREFLIGHT.json"))
        require(identity(receipt) == contract["preflight"], "Saved preflight copy differs")
        if not safe(domain, "COMPLETE.json").is_file():
            require(resume, f"Use --resume for this unfinished domain: {domain.name}")
    else:
        receipt = preflight_receipt(root, history, source, scope, tasks)
        contract = dict(source=source, protocol=PROTOCOL, history=identity(history), tasks=list(tasks),
                        preflight=identity(receipt))
    if scope == "a1" and not safe(domain, "COMPLETE.json").is_file():
        require_main(root, history, source)
        if tasks == (A1_B,):
            require_stage2(root, history, source)
    return contract, receipt


def watch_locked_domain(root, domain, mapping, history, source, resume, supervisor, stack):
    from .report import verify_new_task

    tasks = tuple(mapping)
    jobs = [f"train-{task}" for task in tasks]
    try:
        stack.enter_context(lock(safe(root, "locks", f"{domain.name}.lock")))
        validate_output(root)
        contract, evidence = domain_gate(root, domain, mapping, history, source, resume)
        key = identity(contract)
        done = safe(domain, "COMPLETE.json")
        if done.is_file():
            require(read(done) == dict(contract=key, tasks=list(tasks), epochs=20),
                    "Saved domain completion differs")
            for task in tasks:
                verify_new_task(root, task)
                supervisor.record(f"train-{task}", status="complete", reused=True)
            return
        active = {t: c for t, c in mapping.items() if not safe(domain, t, "COMPLETE.json").is_file()}
        for card in sorted(active.values()):
            stack.enter_context(lock(safe(root, "locks", f"card-{card}.lock")))
        rows = inventory(tuple(active.values()), observe_occupancy=True) if active else {}
        devices = {task: device_key(rows[card]) for task, card in active.items()}
        if JOBS[tasks[0]]["scope"] == "a1" and active:
            require(device_key(evidence["device"]) == devices[tasks[0]],
                    "A1 formal training requires the profiled physical card and PCI/UUID")
        if not safe(domain, "RUN_CONTRACT.json").is_file():
            write(safe(domain, "PREFLIGHT.json"), evidence)
            write(safe(domain, "RUN_CONTRACT.json"), contract)
        attempt = uuid4().hex
        write(safe(domain, f"ATTEMPT-{attempt}.json"),
              dict(created=now(), source=source, attempt=attempt, contract=key, cards=devices,
                   inventory=rows, resume=resume, occupancy_policy="record_only"))
        safe(domain, "STOP.json").unlink(missing_ok=True)
        for task, card in mapping.items():
            job = f"train-{task}"
            if safe(domain, task, "COMPLETE.json").is_file():
                verify_new_task(root, task)
                supervisor.record(job, status="complete", reused=True)
                continue
            supervisor.launch(job, card, ["_train", "--task", task, "--gpu", str(card), "--attempt", attempt])
        for epoch in range(1, 21):
            while not authorize_epoch(domain, key, tasks, epoch, attempt, history, evidence):
                stopped = [job for job in jobs if job not in supervisor.processes
                           or supervisor.processes[job].poll() is not None]
                require(not supervisor.interrupted and not stopped, f"Interrupted or exited workers: {stopped}")
                time.sleep(.5)
            supervisor.log(f"COMMIT domain={domain.name} epoch={epoch}")
        while any(supervisor.threads.get(job) and supervisor.threads[job].is_alive() for job in jobs):
            require(not supervisor.interrupted, "Supervisor interrupted")
            time.sleep(.5)
        require(all(supervisor.results[job]["status"] == "complete" for job in jobs), "Worker failed after e20")
        for task in tasks:
            verify_new_task(root, task)
        write(done, dict(contract=key, tasks=list(tasks), epochs=20))
    except BaseException as error:
        supervisor.log(traceback.format_exc())
        # Write failure evidence outside the domain, including failures to obtain its lock.
        write(safe(root, "failures", supervisor.run, f"{domain.name}.json"),
              dict(domain=domain.name, error=f"{type(error).__name__}: {error}", at=now(), tasks=list(tasks)))
        for job in jobs:
            if job not in supervisor.results:
                supervisor.record(job, status="blocked", exit=125, error=str(error))
                supervisor.log(f"BLOCKED {job} domain={domain.name} error={error}")
            elif job in supervisor.processes:
                supervisor.terminate(job)
        supervisor.join(jobs)
        supervisor.record(f"domain-{domain.name}", status="failed", exit=1, error=str(error))


def run_domain(root, domain, mapping, history, source, resume, supervisor):
    with ExitStack() as stack:
        watch_locked_domain(root, domain, mapping, history, source, resume, supervisor, stack)


def train(root, history, source, maps, resume, dry_run):
    if dry_run:
        failures = 0
        for domain, mapping in maps.items():
            try:
                domain_gate(root, domain, mapping, history, source, resume)
                print(f"READY {domain.name} {json.dumps(mapping)}", flush=True)
            except (OSError, ValueError, KeyError) as error:
                failures += 1
                print(f"BLOCKED {domain.name}: {error}", flush=True)
        return int(bool(failures))
    run_id = f"train-{uuid4().hex}"
    supervisor = Supervisor(root, f"{run_id}.json", run_id)
    if len(maps) == 3:
        for domain, mapping in maps.items():
            try:
                domain_gate(root, domain, mapping, history, source, resume)
            except (OSError, ValueError, KeyError) as error:
                supervisor.record(f"domain-{domain.name}", status="blocked", exit=125, error=str(error))
                supervisor.log(f"BLOCKED --scope all: {domain.name} {error}; select a ready scope explicitly")
                return 1
    signal.signal(signal.SIGTERM, supervisor.stop)
    signal.signal(signal.SIGINT, supervisor.stop)
    threads = [Thread(target=run_domain, args=(root, domain, mapping, history, source, resume, supervisor))
               for domain, mapping in maps.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failed = {key: row for key, row in supervisor.results.items() if row["status"] != "complete"}
    for job, row in failed.items():
        supervisor.log(f"FAILURE phase=train {job} {row}")
    return int(bool(failed))


def worker(root, history, source, args):
    device = worker_device(args.gpu)
    if args.command == "_preflight":
        from .preflight import run
        run(root, history, source, args.scope, device, args.seed)
        return 0
    from .preflight import data_info
    from .training import run_task
    domain = domain_for(root, args.task)
    receipt = read(safe(domain, "PREFLIGHT.json"))
    contract = read(safe(domain, "RUN_CONTRACT.json"))
    key = identity(contract)
    launch = read(safe(domain, f"ATTEMPT-{args.attempt}.json"))
    require(launch["contract"] == key and launch["attempt"] == args.attempt
            and contract["history"] == identity(history) and contract["source"] == source
            and identity(receipt) == contract["preflight"] and device_key(device) == launch["cards"][args.task],
            "Worker identity differs from the authorized launch")
    info = data_info(history)
    complete = run_task(domain, args.task, info, key, args.attempt, device, receipt)
    if JOBS[args.task]["scope"] == "a1":
        import torch
        from .profile_a1 import profile
        torch.cuda.empty_cache()
        report = profile(root, info, history, args.task, trained=True)
        write(safe(domain, args.task, "FORMAL_PROFILE.json"), report | dict(source=source, contract=key,
              device=device_key(device), metrics_sha=digest(safe(domain, args.task, "evaluation", "20", "METRICS.json"))))
        write(safe(domain, args.task, "COMPLETE.json"), complete)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    names = ("self-test", "verify-source", "verify-phase1", "inventory", "preflight-main", "train-main",
             "check-main", "report", "pack-audit", "preflight-a1", "train-a1-a", "check-a1-stage2", "train-a1-b",
             "_preflight", "_train")
    for name in names:
        cmd = commands.add_parser(name)
        if name == "self-test":
            cmd.add_argument("--cpu", action="store_true", required=True)
        if name == "inventory":
            cmd.add_argument("--gpus", required=True)
        if name in ("preflight-main", "preflight-a1", "train-a1-a", "train-a1-b", "_preflight", "_train"):
            cmd.add_argument("--gpu", type=int, required=True)
        if name in ("preflight-a1", "_preflight"):
            cmd.add_argument("--seed", choices=("a", "b"), default="a")
        if name in ("preflight-main", "_preflight", "train-main"):
            scopes = ("attfuse", "l4dr")
            cmd.add_argument("--scope", choices=scopes + (("all",) if name == "train-main" else
                                                         ("a1",) if name == "_preflight" else ()), required=True)
        if name in ("train-main", "train-a1-a", "train-a1-b"):
            cmd.add_argument("--dry-run", action="store_true")
            cmd.add_argument("--resume", action="store_true")
        if name == "train-main":
            cmd.add_argument("--task")
        if name == "_train":
            cmd.add_argument("--task", required=True, choices=JOBS)
            cmd.add_argument("--attempt", required=True)
    args = parser.parse_args()
    if args.command == "self-test":
        import unittest
        suite = unittest.defaultTestLoader.loadTestsFromName(f"{__package__}.test_core")
        return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    source = verify_source()
    if args.command == "verify-source":
        print(f"Verified Phase 2 source: {source}")
        return 0
    root, phase1, old = paths()
    validate_output(root)
    if args.command == "inventory":
        from v2xr_formal20_geometry_cooperation.devices import card_list
        print(json.dumps(inspect_cards(root, card_list(args.gpus)), indent=2))
        return 0
    if args.command == "verify-phase1":
        with lock(safe(root, "locks", "history.lock")):
            result = verify_history(root, phase1, old, source)
            print(f"{result['status']}: {safe(root, 'PHASE1_VERIFIED.json')}")
        return 0
    try:
        history = verified(root, phase1, old, source)
    except (OSError, ValueError, KeyError) as error:
        if args.command not in ("report", "pack-audit", "check-main", "check-a1-stage2"):
            raise
        from .report import pack
        with lock(safe(root, "locks", "report.lock")):
            blocked = dict(status="BLOCKED", source=source, reason=f"{type(error).__name__}: {error}",
                           at=now(), phase1=str(phase1), batch1=str(old))
            target = {"check-main": "MAIN_READY.json", "check-a1-stage2": "A1_STAGE2.json"}.get(
                args.command, "SUMMARY.json")
            write(safe(root, target), blocked)
            if args.command == "pack-audit":
                pack(root)
            print(f"BLOCKED: {error}", flush=True)
        return 1
    if args.command in ("_preflight", "_train"):
        return worker(root, history, source, args)
    if args.command in ("preflight-main", "preflight-a1"):
        return preflight_command(root, history, source, getattr(args, "scope", "a1"), args.gpu,
                                 getattr(args, "seed", "a"))
    if args.command.startswith("train-"):
        scope = args.scope if args.command == "train-main" else args.command.removeprefix("train-").replace("-", "_")
        maps = plan(root, scope, getattr(args, "task", None), getattr(args, "gpu", None), args.resume)
        return train(root, history, source, maps, args.resume, args.dry_run)
    from .report import publish
    with lock(safe(root, "locks", "report.lock")):
        return publish(root, history, source, args.command)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"PHASE2_ERROR {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        sys.exit(1)


