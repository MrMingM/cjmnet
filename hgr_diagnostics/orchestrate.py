"""One cache process followed by three independent CPU workers."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys

from hgr_diagnostics.common import REPO, checked, lock, read_json, write_json
from hgr_diagnostics.inputs import gpu_idle

STAGES = {"D1": "diagnose_d1", "D2": "diagnose_d2", "D3": "diagnose_d3"}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def run_children(commands, env, run):
    children = {}
    try:
        for name, cmd in commands.items():
            folder = run / name
            folder.mkdir(exist_ok=True)
            with (folder / "run.log").open("a", encoding="utf-8") as log:
                log.write(f"\n[{timestamp()}] starting {name}\n")
                log.flush()
                children[name] = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL, start_new_session=True)
            write_json(folder / "PROCESS.json", dict(status="running", pid=children[name].pid, started=timestamp()))
        verdict = {}
        for name, child in children.items():
            rc = child.wait()
            verdict[name] = rc
            write_json(run / name / "PROCESS.json", dict(status="exited", pid=child.pid, returncode=rc, finished=timestamp()))
            print(f"{name} exit={rc} log={run / name / 'run.log'}", flush=True)
        return verdict
    finally:
        running = [child for child in children.values() if child.poll() is None]
        for child in running:
            if os.name == "posix":
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                child.terminate()
        for child in running:
            child.wait()


def command(module, run, *extra):
    return [sys.executable, "-B", "-u", "-m", f"hgr_diagnostics.{module}", str(run), *extra]


def select_gpu():
    explicit = os.environ.get("HGR_GPU")
    if explicit is not None:
        if not explicit.isdigit():
            raise ValueError("HGR_GPU must be a physical numeric device index")
        return int(explicit)
    raise ValueError("Set HGR_GPU to a currently idle physical card. Check rocm-smi before launching.")


def supervise(run, mode):
    if sys.platform != "linux":
        raise ValueError("Research runner requires the remote Linux server")
    run = run.resolve()
    if run == REPO or run in REPO.parents or REPO in run.parents:
        raise ValueError("Choose a new output directory outside the repository")
    run.mkdir(parents=True, exist_ok=True)
    marker = run / "HGR_RUN.json"
    if not marker.exists():
        if any(run.iterdir()):
            raise ValueError("Choose an empty run directory for a new HGR experiment")
        write_json(marker, dict(project="HGR-stage1", created=timestamp()))
    if read_json(marker).get("project") != "HGR-stage1":
        raise ValueError("Output directory belongs to a different project")
    with lock(run / ".run.lock"):
        env = os.environ.copy()
        for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID"):
            env.pop(key, None)
        env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="20261016")
        (run / "tmp").mkdir(exist_ok=True)
        env["TMPDIR"] = str(run / "tmp")
        if mode in ("all", "smoke", "cache") and not (run / "cache/COMPLETE.json").exists():
            card = select_gpu()
            env["ROCR_VISIBLE_DEVICES"] = str(card)
            with lock(Path("/tmp") / f"hgr-stage1-{os.getuid()}-gpu{card}.lock"):
                device = gpu_idle(card)
                env.update(HGR_EXPECTED_GPU_BUS=device["bus"], HGR_EXPECTED_GPU_ID=device["unique_id"])
                print(f"GPU {card} at {device['bus']} verified idle ({device['used_mib']} MiB).", flush=True)
                extra = ("--smoke-only",) if mode == "smoke" else ()
                status = run_children({"CACHE": command("extract_cache", run, *extra)}, env, run)
                if status["CACHE"] != 0:
                    return status["CACHE"] if status["CACHE"] > 0 else 1
        if mode in ("cache", "smoke"):
            done = run / ("cache/COMPLETE.json" if mode == "cache" else "cache/SMOKE.json")
            checked(done)
            return 0
        from hgr_diagnostics.common import cache_manifest
        _, cache_id, _ = cache_manifest(run)
        env["ROCR_VISIBLE_DEVICES"] = ""
        stages = STAGES if mode == "all" else {mode: STAGES[mode]} if mode in STAGES else {}
        if stages:
            status = run_children({name: command(module, run) for name, module in stages.items()}, env, run)
            if any(status.values()):
                print(f"Analysis failed. Completed stages preserved: {status}", flush=True)
                return 1
            for name in stages:
                checked(run / name / "COMPLETE.json", cache_id)
        if mode in ("all", "report"):
            from hgr_diagnostics.summarize import run as report
            report(run)
        return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("mode", choices=("all", "smoke", "cache", "D1", "D2", "D3", "report"))
    args = parser.parse_args()
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    return supervise(args.run, args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
