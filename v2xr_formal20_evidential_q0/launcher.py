"""Run isolated Q0 verification, pilot, full capture, CPU replay and archive."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import subprocess
import sys
import traceback

from v2xr_formal20_evidential_pipeline.contract import lock
from v2xr_formal20_geometry_cooperation.devices import environment, inventory

from .contract import PROTOCOL, REPO, SEEDS, paths, read, require, safe, source_id, write

CPU_RUNTIME = None


def gpu_capture(gpu, seeds, pilot_count, full, resume):
    env = environment(gpu)
    env.update(PYTHONFAULTHANDLER="1", PYTHONHASHSEED="20261017", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO))
    args = [sys.executable, "-Bu", "-m", f"{__package__}.launcher",
            "_capture", "--gpu", str(gpu), "--seeds", ",".join(seeds), "--pilot-per-weather", str(pilot_count)]
    if full:
        args.append("--full")
    if resume:
        args.append("--resume")
    process = subprocess.Popen(args, env=env, cwd=REPO, stdin=subprocess.DEVNULL)
    try:
        status = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            process.wait()
        raise
    require(status == 0, f"Capture GPU {gpu} exited with status {status}")


def cpu_replay(root, input_receipt, full):
    from v2xr_conditional_task_utility.common import boot
    from .replay import run

    global CPU_RUNTIME
    runtime = Path(input_receipt["runtime"])
    if CPU_RUNTIME is None:
        boot(runtime)
        CPU_RUNTIME = runtime
    require(CPU_RUNTIME == runtime, "CPU replay cannot switch its native runtime mid-process")
    run(root, input_receipt, full)


def overnight(root, phase2, source, gpu):
    from .contract import identity, inputs
    from .report import pack, publish

    stage = "verify-input"
    prior = safe(root, "OVERNIGHT_STATUS.json")
    try:
        initial = safe(root, "INPUT.json")
        if initial.is_file() and read(initial).get("status") == "VERIFIED":
            receipt, _ = inputs(root, phase2, source)
        else:
            receipt, _ = inputs(root, phase2, source, thorough=True)
        pilot = PROTOCOL["pilot_per_weather"]
        stage = "capture-pilot"
        print(f"START {stage} gpu={gpu}", flush=True)
        gpu_capture(gpu, SEEDS, pilot, full=False, resume=True)
        stage = "replay-pilot"
        print(f"START {stage}", flush=True)
        cpu_replay(root, receipt, full=False)
        parity = read(safe(root, "PARITY_PILOT.json"))
        require(parity["status"] == "PASS" and parity["input"] == identity(receipt)
                and parity["frames"] == 2*3*pilot, "Pilot coverage or input binding failed")
        stage = "capture-full"
        print(f"START {stage} gpu={gpu}, reusing validated pilot frames", flush=True)
        gpu_capture(gpu, SEEDS, pilot, full=True, resume=True)
        stage = "replay-full"
        print(f"START {stage}", flush=True)
        cpu_replay(root, receipt, full=True)
        stage = "report"
        verdicts = publish(root, receipt)
        stage = "pack-audit"
        write(prior, dict(status="COMPLETE", verdicts=verdicts, gpu=gpu, at=datetime.now(timezone.utc).isoformat()))
        pack(root)
    except BaseException as error:
        detail = dict(status="BLOCKED", stage=stage, gpu=gpu, error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc(), at=datetime.now(timezone.utc).isoformat())
        print(f"STOP stage={stage} gpu={gpu} {detail['error']}", flush=True)
        traceback.print_exc()
        write(prior, detail)
        if stage == "verify-input" and (not initial.is_file() or read(initial).get("status") != "VERIFIED"):
            write(initial, {"status": "BLOCKED", "error": detail["error"]})
        if not safe(root, "Q0_VERDICT.md").is_file():
            safe(root, "Q0_VERDICT.md").write_text(
                f"# Q0 裁决\n\n**INCOMPLETE**\n\n流程停止于 `{stage}`。见 OVERNIGHT_STATUS.json。\n",
                encoding="utf-8")
        raise
    return 0


def main():
    from .contract import inputs
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("self-test", "verify-source", "verify-input", "inventory", "capture", "_capture",
                 "replay", "report", "pack-audit", "overnight"):
        sub = commands.add_parser(name)
        if name in ("self-test", "replay"):
            sub.add_argument("--cpu", action="store_true", required=True)
        if name == "inventory":
            sub.add_argument("--gpus", required=True)
        if name in ("capture", "_capture", "overnight"):
            sub.add_argument("--gpu", type=int, default=PROTOCOL["gpu"])
        if name in ("capture", "_capture"):
            sub.add_argument("--seeds", default="a,b")
            sub.add_argument("--pilot-per-weather", type=int, default=PROTOCOL["pilot_per_weather"])
            sub.add_argument("--resume", action="store_true")
        if name in ("capture", "_capture", "replay"):
            sub.add_argument("--full", action="store_true")
        if name == "replay":
            sub.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.command == "self-test":
        import unittest
        suite = unittest.defaultTestLoader.loadTestsFromName(f"{__package__}.test_core")
        return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    source = source_id()
    if args.command == "verify-source":
        print(f"Q0 source {source}", flush=True)
        return 0
    root, phase2 = paths()
    if args.command == "_capture":
        from .capture import run
        receipt, history = inputs(root, phase2, source)
        run(root, receipt, history, args.gpu, args.full, args.pilot_per_weather, tuple(args.seeds.split(",")), args.resume)
        return 0
    if args.command == "inventory":
        cards = tuple(map(int, args.gpus.split(",")))
        require(cards and len(set(cards)) == len(cards) and min(cards) >= 0, "Invalid physical cards")
        print(json.dumps(inventory(cards, observe_occupancy=True), indent=2))
        return 0
    with lock(safe(root, "locks", "q0.lock")):
        if args.command == "overnight":
            return overnight(root, phase2, source, args.gpu)
        if args.command == "verify-input":
            try:
                inputs(root, phase2, source, thorough=True)
            except (ValueError, OSError, KeyError) as error:
                write(safe(root, "INPUT.json"), dict(status="BLOCKED", error=f"{type(error).__name__}: {error}"))
                raise
            return 0
        if args.command == "pack-audit":
            from .report import pack
            pack(root)
            return 0
        receipt, _ = inputs(root, phase2, source)
        if args.command == "capture":
            seeds = tuple(args.seeds.split(","))
            require(seeds == SEEDS and args.pilot_per_weather >= PROTOCOL["pilot_per_weather"] and args.gpu >= 0,
                    "Use both frozen seeds, at least 12 pilot frames per weather, and one physical GPU")
            gpu_capture(args.gpu, seeds, args.pilot_per_weather, args.full, args.resume)
        elif args.command == "replay":
            require(args.pilot != args.full, "Specify exactly one of --pilot or --full")
            cpu_replay(root, receipt, args.full)
        elif args.command == "report":
            from .report import publish
            print(publish(root, receipt))
    return 0


def stop(_signum, _frame):
    raise KeyboardInterrupt("Q0 supervisor received SIGTERM")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as error:
        print(f"Q0_ERROR {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        sys.exit(1)
