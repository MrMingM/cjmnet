"""Replay only the final report against a verified original D0–D3 run."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import traceback


HERE = Path(__file__).resolve().parent


class Mirror:
    def __init__(self, original, log):
        self.original, self.log = original, log

    def write(self, value):
        self.log.write(value)
        return self.original.write(value)

    def flush(self):
        self.log.flush()
        self.original.flush()


def signal_error(number, _):
    raise InterruptedError(signal.Signals(number).name)


def report_only(common, root, info, pins):
    from v2xr_conditional_task_utility.common import digest, require, write

    patch = HERE/"analyze_fixed.py"
    require(patch, pins["report_sha256"])
    report_name = "v2xr_conditional_task_utility._recovered_report"
    spec = importlib.util.spec_from_file_location(report_name, patch)
    module = importlib.util.module_from_spec(spec)
    common.boot(info["paths"]["runtime"])
    spec.loader.exec_module(module)
    module.report(root, info)
    index = root/"REPORT_INDEX.json"
    write(root/"REPORT_RECOVERY.json", dict(original_source=info["source"],
            original_analyze_sha256=pins["original_analyze_sha256"], report_sha256=pins["report_sha256"],
            report_index_sha256=digest(index)))


def main(source):
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(source))
    from v2xr_conditional_task_utility import common
    from v2xr_conditional_task_utility.scheduler import Supervisor

    if common.REPO != source:
        raise ValueError(f"Expected the original source tree at {source}")
    paths = common.locations()
    common.output_guard(paths)
    root = paths["output"]
    pins = json.loads((HERE/"pins.json").read_text(encoding="utf8"))
    with common.lock(root/".supervisor"):
        ctl = Supervisor(root)
        logfile = root/"logs/report-shared.log"
        logfile.parent.mkdir(parents=True, exist_ok=True)
        status = dict(physical=None, pid=os.getpid(), log=str(logfile), recovery=True)
        with logfile.open("a", encoding="utf8", newline="\n") as log, \
                redirect_stdout(Mirror(sys.stdout, log)), redirect_stderr(Mirror(sys.stderr, log)):
            ctl.record("report-shared", status="running", exit=None, **status)
            ctl.log(f"START report-shared CPU recovery pid={os.getpid()} log={logfile}")
            signal.signal(signal.SIGTERM, signal_error)
            try:
                info = common.setup(root)
                if info["source"] != pins["original_source"]:
                    raise ValueError("This recovery does not match the sealed original source")
                if common.identity_file(common.HERE/"analyze.py") != pins["original_analyze_sha256"]:
                    raise ValueError("The original report module has changed")
                report_only(common, root, info, pins)
            except (Exception, KeyboardInterrupt) as exc:
                error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
                sys.stderr.flush()
                ctl.record("report-shared", status="failed", exit=1, error=error, **status)
                ctl.log(f"STOP report-shared CPU recovery exit=1 error={error} log={logfile}")
                ctl.log(f"FAILURE report-shared card=None exit=1 error={error} log={logfile}")
                return 1
            ctl.record("report-shared", status="complete", exit=0, **status)
            ctl.log(f"COMPLETE report-shared CPU recovery exit=0 log={logfile}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).expanduser().resolve(strict=True)))
