"""Independent physical-card workers, one shared log, explicit dependency and process exits."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
import signal
import subprocess
import sys
from threading import Lock
import time
import traceback

from .common import GROUPS, HERE, REPO, checked, lock, paths, read, source_id, write

MODULE = __package__ + ".scheduler"


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def task(root, p4, phase, variant, resume):
    if phase == "unit":
        os.environ["M03_TEST_UPSTREAM"] = read(root / "historical/PREFLIGHT.json")["paths"]["runtime"]
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", str(HERE / "tests"), "-v"],
            cwd=REPO,
            check=True,
        )
        write(
            root / "UNIT_TEST_REPORT.json",
            dict(status="passed", source=source_id(), native_runtime=os.environ["M03_TEST_UPSTREAM"]),
        )
        return
    if phase == "report":
        from .analyze import report
        from .common import digest

        report(root)
        artifacts = sorted(
            p
            for p in root.iterdir()
            if p.suffix in (".md", ".csv", ".json") and p.name not in ("RUN_STATUS.json", "REPORT_INDEX.json")
        )
        write(
            root / "REPORT_INDEX.json",
            dict(status="complete", source=source_id(), outputs={p.name: digest(p) for p in artifacts}),
        )
        return
    from gspr_d1_observability_repair.runner import device_pci

    if device_pci() != os.environ["M03_PCI"]:
        raise ValueError("Physical-to-logical GPU mapping differs")
    if phase == "preflight":
        # Reuse the actual paths from the accepted P4 run when the historical data tree moved.
        settings = read(p4 / "pilot/preflight/PREFLIGHT.json")
        mapping = dict(
            audit="A7_GT_AUDIT",
            selected="A7_SELECTED",
            checkpoint="A7_CHECKPOINT",
            yaml="A7_MODEL_CONFIG",
            model="A7_MODEL_DIR",
            runtime="A7_RUNTIME",
            overlay="A7_DATASET",
        )
        for key, value in settings["fixed_a7_inputs"].items():
            if key in mapping:
                os.environ.setdefault(mapping[key], value)
        from .preflight import run

        return run(root, p4, resume)
    if not checked(root / "preflight") or read(root / "preflight/RUN_CONTRACT.json")["source"] != source_id():
        raise ValueError("Calibrated training settings missing or stale")
    unit = read(root / "UNIT_TEST_REPORT.json")
    if unit.get("status") != "passed" or unit.get("source") != source_id():
        raise ValueError("Missing successful unit acceptance for this source version")
    if phase == "eval":
        from .evaluate import run

        return run(root, variant, resume)
    from .training import run

    return run(root, variant, phase == "smoke", resume)


class Runner:
    def __init__(self, root, resume):
        self.root, self.resume = root, resume
        self.live, self.status = {}, {}
        self.guard = Lock()
        self.stopping = False

    def update(self, key, **row):
        with self.guard:
            self.status[key] = dict(time=datetime.now(timezone.utc).isoformat(), **row)
            write(self.root / "RUN_STATUS.json", dict(supervisor=os.getpid(), tasks=self.status))

    def launch(self, phase, variant, card=None):
        job = f"{phase}-{variant}"
        env = dict(os.environ)
        for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            env.pop(name, None)
        proc = None
        path = self.root / "logs" / (job + ".log")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if card is not None:
                from gspr_d1_observability_repair.runner import gpu_idle

                while not self.stopping:
                    try:
                        pci = gpu_idle(int(card), read(HERE / "config.json")["gpu_idle_vram_mib"])
                        break
                    except RuntimeError as error:
                        if "is occupied" not in str(error):
                            raise
                        log(f"WAIT {job} {error}")
                        time.sleep(30)
                if self.stopping:
                    raise InterruptedError("Supervisor interrupted while waiting for GPU")
                env.update(ROCR_VISIBLE_DEVICES=str(card), M03_PCI=pci)
            else:
                env["ROCR_VISIBLE_DEVICES"] = ""
            with path.open("a", encoding="utf-8", buffering=1) as stream:
                with self.guard:
                    if self.stopping:
                        raise InterruptedError("Supervisor interrupted before launch")
                    proc = subprocess.Popen(
                        [sys.executable, "-B", "-u", "-m", MODULE, "--worker", phase, "--variant", variant],
                        cwd=REPO,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1,
                    )
                    self.live[job] = proc
                log(f"START {job} pid={proc.pid} card={card} log={path}")
                self.update(job, state="running", pid=proc.pid, card=card, log=str(path))
                with proc.stdout as output:
                    for line in output:
                        stream.write(line)
                        print(job, line.rstrip(), flush=True)
                status = proc.wait()
            if status:
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 8192))
                    tail = stream.read().decode("utf-8", "replace").splitlines()[-16:]
                raise RuntimeError(f"worker exit={status}\n" + "\n".join(tail))
            self.update(job, state="complete", pid=proc.pid, card=card, exit_code=0)
            log(f"COMPLETE {job} pid={proc.pid} card={card} exit=0")
            return True
        except BaseException as exc:
            self.update(
                job,
                state="stopped",
                pid=proc.pid if proc else None,
                card=card,
                reason=str(exc),
                traceback=traceback.format_exc(),
            )
            log(f"STOP {job} card={card} reason={exc}")
            return False
        finally:
            with self.guard:
                self.live.pop(job, None)

    def wave(self, phase, variants, devices):
        with ThreadPoolExecutor(max_workers=len(variants)) as pool:
            workers = {pool.submit(self.launch, phase, v, devices[v]): v for v in variants}
            complete = {workers[f]: f.result() for f in as_completed(workers)}
        return [v for v in variants if complete[v]]

    def interrupted(self, number, _):
        self.stopping = True
        log(f"STOP supervisor signal={signal.Signals(number).name}")
        # Signal only process groups created by this launcher; include DataLoader grandchildren.
        for child in list(self.live.values()):
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--variant", default="shared")
    args = parser.parse_args()
    root, p4 = paths()
    resume = os.environ.get("RESUME", "0") == "1"
    if args.worker:
        task(root, p4, args.worker, args.variant, resume)
        return 0
    source = source_id()
    mode = os.environ.get("MODE", "all")
    choice = os.environ.get("VARIANT", "all")
    variants = list(GROUPS) if choice == "all" else [choice]
    cards = os.environ.get("GPU_LIST", "4,5,6,7").split(",")
    if (
        (choice != "all" and choice not in GROUPS)
        or not all(v.isdecimal() for v in cards)
        or len(set(cards)) != len(cards)
    ):
        raise ValueError("Invalid variant or physical GPU list")
    if len(cards) == 4:
        devices = dict(zip(GROUPS, cards))
    elif len(cards) == len(variants):
        devices = dict(zip(variants, cards))
    else:
        raise ValueError("Supply four cards for all groups or one card for one selected group")
    run = Runner(root, resume)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if sig != signal.SIGHUP or signal.getsignal(sig) != signal.SIG_IGN:
            signal.signal(sig, run.interrupted)
    with lock(root / ".supervisor"):
        log(f"START mode={mode} variants={variants} cards={devices} source={source} resume={resume}")
        write(root / "SOURCE_SHA256.json", read(HERE / "SOURCE_SHA256.json"))
        if mode in ("preflight", "all"):
            from gspr_d1_observability_repair.runner import gpu_idle

            audit = {}
            for v in variants:
                try:
                    audit[v] = dict(
                        card=devices[v],
                        idle=True,
                        pci=gpu_idle(int(devices[v]), read(HERE / "config.json")["gpu_idle_vram_mib"]),
                    )
                except RuntimeError as exc:
                    if "is occupied" not in str(exc):
                        raise
                    audit[v] = dict(card=devices[v], idle=False, observed=str(exc))
                    log(f"WAIT physical GPU for {v}: {exc}")
            write(root / "DEVICE_AUDIT.json", audit)
        if mode == "report":
            return int(not run.launch("report", "shared"))
        if mode in ("preflight", "all"):
            if not run.launch("preflight", "shared", devices[variants[0]]) or not run.launch(
                "unit", "shared"
            ):
                return 1
            if mode == "preflight":
                return 0
        from .analyze import fairness

        healthy = variants
        if mode in ("smoke", "all"):
            healthy = run.wave("smoke", variants, devices)
        if mode in ("smoke", "train", "all") and healthy:
            fairness(root, "smoke", healthy)
        if mode in ("train", "all") and healthy:
            healthy = run.wave("train", healthy, devices)
            if healthy:
                fairness(root, "train", healthy)
        if mode in ("eval", "all") and healthy:
            if mode == "eval":
                fairness(root, "train", healthy)
            healthy = run.wave("eval", healthy, devices)
        if mode == "all" and healthy == list(GROUPS):
            return int(not run.launch("report", "shared"))
        return int(run.stopping or healthy != variants)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        detail = traceback.format_exc()
        if "--worker" in sys.argv:
            phase = sys.argv[sys.argv.index("--worker") + 1]
            variant = sys.argv[sys.argv.index("--variant") + 1]
            root, _ = paths()
            location = {}
            tb = exc.__traceback__
            while tb is not None:
                if tb.tb_frame.f_globals.get("__name__") == __package__ + ".training":
                    location.update(
                        {k: tb.tb_frame.f_locals[k] for k in ("epoch", "step") if k in tb.tb_frame.f_locals}
                    )
                tb = tb.tb_next
            write(
                root / "logs" / f"{phase}-{variant}-failure.json",
                dict(
                    pid=os.getpid(),
                    reason=str(exc),
                    traceback=detail,
                    card=os.environ.get("ROCR_VISIBLE_DEVICES"),
                    **location,
                ),
            )
        log(f"STOP {exc}")
        raise
