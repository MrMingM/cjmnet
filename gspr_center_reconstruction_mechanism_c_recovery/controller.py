"""Resume sealed C1–C4 scopes with one OpenCOOD initialization per model process."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

from gspr_center_reconstruction_mechanism_c.common import (
    REPO, TASKS, checked, identity, lock, paths, read, require, source_id, variants, write,
)
from gspr_center_reconstruction_mechanism_c.scheduler import Supervisor, environment, log as timestamped, resources
from gspr_joint_degradation_diagnostics.common import checked_complete
from threading import Lock

HERE = Path(__file__).resolve().parent
CARDS = dict(zip(TASKS, (3, 4, 5, 7), strict=True))
ERROR_MARKER = "C14_WORKER_ERROR "
LOG_LOCK = Lock()


def log(message):
    with LOG_LOCK:
        timestamped(message)


def exit_reason(code):
    if code is not None and code < 0:
        try:
            sig = signal.Signals(-code).name
        except ValueError:
            sig = str(-code)
        return f"进程收到信号 {sig}"
    return f"进程退出码 {code}"


def controller_id():
    manifest = read(HERE / "SOURCE_SHA256.json")
    for name, sha in manifest.items():
        p = HERE / name
        require(p, sha)
    return identity(manifest)


def original_contract(root, old):
    if not checked(root / "preflight"):
        raise ValueError("Missing original completed C1–C4 preflight")
    cfg = read(root / "preflight/RUN_CONTRACT.json")
    if cfg["diagnostic_source"] != source_id() or Path(cfg["historical_root"]).resolve() != old:
        raise ValueError("Original deployment or M0–M3 root differs from the preflight contract")
    return cfg


def scope_folder(root, phase, task, variant):
    target = root / task
    if phase == "smoke":
        target /= "smoke"
    return target / variant


def verified_scope(root, cfg, phase, task, variant):
    path = scope_folder(root, phase, task, variant)
    if not (path / "COMPLETE.json").is_file():
        return False
    checked_complete(path)
    request = read(path / "CONTRACT.json")["request"]
    expected = dict(
        code=cfg["diagnostic_source"], historical=cfg["historical_source"], contract=identity(cfg),
        variant=variant, task=task, weight=cfg["checkpoint"][variant],
        protocol="historical_pilot6_F", smoke=phase == "smoke",
    )
    if any(request[k] != v for k, v in expected.items()):
        raise ValueError(f"Completed scope identity differs: {path}")
    if phase == "run" and identity(request["frames"]) != cfg["frame_sha256"]:
        raise ValueError(f"Completed scope frame cohort differs: {path}")
    index = read(path / "RESULT_INDEX.json")
    names = [f"{i:04}.json" for i in range(1, len(request["frames"]) + 1)]
    if sorted(index) != names:
        raise ValueError(f"Completed scope receipt inventory differs: {path}")
    for name in names:
        require(path / "frames" / name, index[name])
    return True


def run_worker(root, old, task, phase, variant):
    import torch
    from gspr_d1_observability_repair.runner import device_pci
    from gspr_center_reconstruction_mechanism_c.evaluate import Frozen

    card = CARDS[task]
    if os.environ.get("ROCR_VISIBLE_DEVICES") != str(card):
        raise ValueError(f"{task} is bound to the wrong physical device")
    cfg = original_contract(root, old)
    if phase == "run" and not verified_scope(root, cfg, "smoke", task, variant):
        raise ValueError(f"Missing verified smoke acceptance for {task}/{variant}")
    resource = resources(card)
    bus = device_pci()
    if resource.get("card", {}).get("PCI Bus", "").lower() not in ("", bus):
        raise ValueError(f"ROCm card {card} does not match logical card 0 {bus}")
    torch.cuda.set_device(0)
    free, capacity = torch.cuda.mem_get_info()
    write(root / task / f"GPU_RESOURCE_REPORT_{phase}_{variant}.json",
          resource | dict(logical=0, pci=bus, free_bytes=free, total_bytes=capacity, usage_gate=False))
    model = Frozen(task, variant, cfg)
    model.run(scope_folder(root, phase, task, variant), phase == "smoke", resume=True)


def worker_error(exc):
    return dict(reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())


class Recovery(Supervisor):
    def __init__(self, root, contract):
        super().__init__(root)
        self.contract = contract
        self.failures = {}

    def process(self, phase, task, variant):
        name, card = f"{phase}-{task}-{variant}", CARDS[task]
        path = self.root / "logs" / (name + ".log")
        proc = None
        detail = {}
        status = None
        recent = deque(maxlen=12)
        try:
            if verified_scope(self.root, self.contract, phase, task, variant):
                self.record(name, state="complete", physical_card=card, exit=0, reused=True)
                log(f"REUSE {name} card={card} 已核验原回执")
                return True
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", buffering=1) as output:
                with self.lock:
                    if self.stopping:
                        raise InterruptedError("恢复控制器收到终止信号")
                    env = environment() | dict(ROCR_VISIBLE_DEVICES=str(card))
                    proc = subprocess.Popen(
                        [sys.executable, "-B", "-u", "-m", __package__ + ".controller",
                         "--worker", phase, "--task", task, "--variant", variant],
                        cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        encoding="utf-8", errors="replace", start_new_session=True,
                    )
                    self.live[name] = proc
                self.record(name, state="running", physical_card=card, pid=proc.pid, log=str(path))
                log(f"START {name} card={card} pid={proc.pid} log={path}")
                with proc.stdout as stream:
                    for line in stream:
                        if line.startswith(ERROR_MARKER):
                            detail = json.loads(line[len(ERROR_MARKER):])
                            body = detail["traceback"].rstrip()
                            output.write(body + "\n")
                            log(f"ERROR {name} card={card} {detail['reason']}\n{body}")
                        else:
                            output.write(line)
                            recent.append(line.rstrip())
                            log(f"{name} {line.rstrip()}")
                status = proc.wait()
            if status:
                if not detail:
                    detail = dict(
                        reason=exit_reason(status),
                        traceback="\n".join(recent),
                    )
                raise RuntimeError(detail["reason"])
            self.record(name, state="complete", physical_card=card, pid=proc.pid, exit=0)
            log(f"COMPLETE {name} card={card} pid={proc.pid} exit=0")
            return True
        except Exception as exc:
            code = status if status is not None else (proc.poll() if proc else None)
            if not detail:
                detail = worker_error(exc)
            row = dict(state="stopped", physical_card=card, pid=proc.pid if proc else None, exit=code,
                       log=str(path), **detail)
            self.record(name, **row)
            self.failures[name] = row
            log(f"STOP {name} card={card} exit={code} reason={detail['reason']}")
            if not proc:
                log(detail["traceback"].rstrip())
            return False
        finally:
            with self.lock:
                self.live.pop(name, None)

    def task(self, task):
        from gspr_center_reconstruction_mechanism_c.analyze import task_reports

        card = CARDS[task]
        for phase in ("smoke", "run"):
            key = f"{phase}-{task}"
            self.record(key, state="running", physical_card=card)
            for variant in variants(task):
                if not self.process(phase, task, variant):
                    failure = self.failures[f"{phase}-{task}-{variant}"]
                    self.record(key, state="stopped", physical_card=card, exit=failure["exit"],
                                reason=f"{variant} {failure['reason']}")
                    if phase == "smoke":
                        self.record(f"run-{task}", state="stopped", physical_card=card, exit=125,
                                    reason=f"短流程 {variant} 失败，{failure['reason']}")
                    return False
            self.record(key, state="complete", physical_card=card, exit=0)
        try:
            task_reports(self.root / task, task)
        except Exception as exc:
            detail = worker_error(exc)
            self.failures[f"report-{task}"] = dict(physical_card=card, exit=1, **detail)
            self.record(f"run-{task}", state="stopped", physical_card=card, exit=1, **detail)
            log(f"ERROR report-{task} card={card} {detail['reason']}\n{detail['traceback'].rstrip()}")
            return False
        return True

    def print_result(self, done, requested):
        done_text = ", ".join(t for t in TASKS if t in done) or "无"
        todo_text = ", ".join(t for t in requested if t not in done) or "无"
        for name, fail in sorted(self.failures.items()):
            log(f"失败详情 {name} card={fail.get('physical_card')} exit={fail.get('exit')} {fail['reason']}")
            if fail.get("log"):
                log(f"单项日志 {fail['log']}")
            if fail.get("traceback"):
                log(fail["traceback"].rstrip())
        log(f"本轮结束  已完成 {done_text}  未完成 {todo_text}")
        for name, fail in sorted(self.failures.items()):
            reason = fail["reason"].splitlines()[0]
            log(f"失败 {name} card={fail.get('physical_card')} exit={fail.get('exit')} {reason}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("smoke", "run"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--variant", choices=("M2", "M3"))
    args = parser.parse_args()
    if args.worker:
        try:
            root, old = paths()
            run_worker(root, old, args.task, args.worker, args.variant)
        except Exception as exc:
            print(ERROR_MARKER + json.dumps(worker_error(exc), ensure_ascii=False), flush=True)
            return 1
        return 0
    root, old = paths()
    selection = tuple(os.environ.get("C_RECOVER_TASKS", "C1,C2,C3").split(","))
    if len(set(selection)) != len(selection) or any(t not in CARDS for t in selection):
        raise ValueError("C_RECOVER_TASKS must be a comma-separated selection of C1,C2,C3,C4")
    code = controller_id()
    with lock(root / ".supervisor"):
        from gspr_center_reconstruction_mechanism_c.conclusions import summary

        cfg = original_contract(root, old)
        current = Recovery(root, cfg)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:
                signal.signal(sig, current.interrupted)
        log(f"START recovery tasks={selection} cards={CARDS} control_sha256={code} "
            f"original_source={cfg['diagnostic_source']}")
        done = set()
        try:
            for task in TASKS:
                if task not in selection and (root / task / "REPORT_INDEX.json").is_file():
                    if not all(verified_scope(root, cfg, "run", task, v) for v in variants(task)):
                        raise ValueError(f"Prior report exists without a completed scope: {task}")
                    done.add(task)
                    log(f"REUSE {task} 已核验原正式回执，结果将进入汇总")
            with ThreadPoolExecutor(max_workers=len(selection)) as pool:
                submitted = {pool.submit(current.task, t): t for t in selection}
                for result in submitted:
                    t = submitted[result]
                    try:
                        passed = result.result()
                    except Exception as exc:
                        detail = worker_error(exc)
                        current.failures[t] = dict(physical_card=CARDS[t], exit=1, **detail)
                        current.record(f"run-{t}", state="stopped", physical_card=CARDS[t], exit=1, **detail)
                        log(f"ERROR {t} {detail['reason']}\n{detail['traceback'].rstrip()}")
                    else:
                        if passed:
                            done.add(t)
            summary(root, cfg)
        except Exception as exc:
            detail = worker_error(exc)
            current.failures["controller"] = dict(exit=1, **detail)
            raise
        finally:
            current.print_result(done, selection)
        return int(any(t not in done for t in selection) or current.stopping)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"STOP 恢复控制器 {type(exc).__name__}: {exc}")
        traceback.print_exc()
        sys.exit(1)
