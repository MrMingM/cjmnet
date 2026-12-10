"""Run independent frozen task chains with complete, mirrored failure diagnostics."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

from v2xr_conditional_task_utility import common as d
from v2xr_conditional_task_utility.scheduler import Supervisor as FrozenSupervisor, gpu

from .common import JOBS, REPO, HERE, checked, locations, lock, original, preflight, read, source_id, write

MODES=("preflight","smoke","run","report","all")
ERROR="E_WORKER_ERROR "


def cards_for(value):
    ids=tuple(int(n) for n in value.split(","))
    if len(ids)!=4 or min(ids)<0 or len(set(ids))!=4:
        raise ValueError("GPU_LIST must supply four distinct physical GPU IDs in E1,E2,E3,E4 order")
    return dict(zip(JOBS,ids,strict=True))


class Supervisor(FrozenSupervisor):
    def launch(self,phase,job,card=None):
        name=f"{phase}-{job}"
        if self.interrupted:
            return self.blocked(name,card,"Supervisor interrupted before launch")
        log=self.root/"logs"/f"{name}.log"
        log.parent.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy()
        for key in ("HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","GPU_DEVICE_ORDINAL"):
            env.pop(key,None)
        env.update(PYTHONPATH=str(REPO),ROCR_VISIBLE_DEVICES="" if card is None else str(card))
        if card is None:
            env["CUDA_VISIBLE_DEVICES"]=""
        args=[sys.executable,"-B","-u","-m",__name__.replace("__main__",f"{__package__}.scheduler"),
              "--worker",phase,"--job",job]
        child,reason=None,None
        recent=deque(maxlen=25)
        try:
            with log.open("a",encoding="utf8",newline="\n") as stream:
                child=subprocess.Popen(args,cwd=REPO,env=env,start_new_session=True,stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf8",errors="replace")
                self.children[name]=child
                if self.interrupted:
                    self.terminate(child)
                self.record(name,status="running",exit=None,physical=card,pid=child.pid,log=str(log))
                self.log(f"START {name} card={card} pid={child.pid} log={log}")
                with child.stdout:
                    for line in child.stdout:
                        stream.write(line)
                        stream.flush()
                        s=line.rstrip()
                        self.log(f"{name} {s}")
                        recent.append(s)
                        if s.startswith(ERROR):
                            reason=s[len(ERROR):]
                code=child.wait()
        except Exception as exc:
            if child is not None and child.poll() is None:
                self.terminate(child)
                child.wait()
            code,reason=1,f"{type(exc).__name__}: {exc}"
            detail=traceback.format_exc()
            self.log(detail)
            try:
                with log.open("a",encoding="utf8") as stream:
                    stream.write(detail)
            except OSError as e:
                self.log(f"{name} log write error: {e}")
        finally:
            self.children.pop(name,None)
        pid=child.pid if child else None
        if code:
            error=reason or (signal.Signals(-code).name if code<0 else f"process exit={code}")
            self.record(name,status="failed",exit=code,physical=card,pid=pid,log=str(log),error=error,tail=list(recent))
            self.log(f"STOP {name} card={card} pid={pid} exit={code} error={error} log={log}")
        else:
            self.record(name,status="complete",exit=0,physical=card,pid=pid,log=str(log))
            self.log(f"COMPLETE {name} card={card} pid={pid} exit=0 log={log}")
        return code


def chain(ctl,mode,job,card):
    order={"preflight":["preflight"],"smoke":["preflight","smoke"],
           "run":["preflight","run"],"all":["preflight","smoke","run"]}[mode]
    failure=None
    for phase in order:
        gpu_card=None if phase=="preflight" else card
        if failure:
            code=ctl.blocked(f"{phase}-{job}",gpu_card,f"{failure[0]} failed: {failure[1]['error']}",failure[1]["log"])
        elif phase=="preflight" and mode!="preflight" and (ctl.root/job/"preflight/COMPLETE.json").is_file():
            code=0
        else:
            code=ctl.launch(phase,job,gpu_card)
        if code and failure is None:
            failure=(phase,ctl.tasks[f"{phase}-{job}"])
    return code


def worker(root,old,phase,job,resume):
    if phase=="preflight":
        preflight(root,old,job,resume)
        return
    info,_=original(old)
    d.boot(Path(info["paths"]["runtime"]))
    if phase=="report":
        from .report import report
        report(root,old,info)
        return
    if phase=="run" and not checked(root/job/"smoke"):
        raise ValueError(f"{job} requires a completed real-data smoke")
    gpu(root,phase,job)
    from .pipeline import execute
    execute(root,old,job,phase,resume)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",choices=("preflight","smoke","run","report"))
    parser.add_argument("--job",choices=(*JOBS,"shared"))
    args=parser.parse_args()
    root,old=locations()
    resume=os.environ.get("RESUME","0")
    if resume not in ("0","1"):
        raise ValueError("RESUME must be 0 or 1")
    if args.worker:
        if args.job is None or (args.worker=="report")!=(args.job=="shared"):
            raise ValueError("Worker phase/task mismatch")
        worker(root,old,args.worker,args.job,resume=="1")
        return 0
    mode,task=os.environ.get("MODE","all"),os.environ.get("TASK","all")
    if mode not in MODES or task not in (*JOBS,"all"):
        raise ValueError("Unknown MODE or TASK")
    jobs=JOBS if task=="all" else (task,)
    cards=cards_for(os.environ.get("GPU_LIST","2,3,4,5")) if mode not in ("report","preflight") else dict.fromkeys(JOBS)
    with lock(root/".supervisor"):
        ctl=Supervisor(root)
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            if signal.getsignal(sig)!=signal.SIG_IGN:
                signal.signal(sig,ctl.stop)
        ctl.log(f"START E mode={mode} jobs={jobs} cards={cards} source={source_id()}")
        write(root/"SOURCE_SHA256.json",read(HERE/"SOURCE_SHA256.json"))
        status={}
        if mode!="report":
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                pending={j:pool.submit(chain,ctl,mode,j,cards[j]) for j in jobs}
                status={j:f.result() for j,f in pending.items()}
        if not ctl.interrupted and mode in ("report","all","run") and (
                mode=="report" or any((root/j/"run/COMPLETE.json").is_file() for j in JOBS)):
            status["report"]=ctl.launch("report","shared")
        failures=[(n,v) for n,v in ctl.tasks.items() if v["exit"] not in (0,None)]
        for n,v in failures:
            ctl.log(f"FAILURE {n} card={v['physical']} exit={v['exit']} error={v['error']} log={v['log']}")
        code=int(bool(failures or ctl.interrupted or any(status.values())))
        ctl.log(f"END E mode={mode} failures={len(failures)} exit={code}")
        return code


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"{ERROR}{type(exc).__name__}: {exc}",flush=True)
        traceback.print_exc()
        sys.exit(1)
