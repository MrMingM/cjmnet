"""Independent ROCm job chains with a live combined log and durable status."""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Lock
import traceback

from .common import REPO, TASKS, checked, locations, lock, read, source_id, write


def now():
    return datetime.now(timezone.utc).isoformat()


def parse_cards(value):
    cards = tuple(int(x) for x in value.split(","))
    if len(cards)!=4 or len(set(cards))!=4 or min(cards)<0:
        raise ValueError("GPU_LIST must list four distinct physical cards in J2,J3,J4,J0 order")
    return dict(zip(TASKS,cards,strict=True))


class Supervisor:
    def __init__(self,root,resume):
        self.root,self.resume=root,resume
        self.states_file=root/"RUN_STATUS.json"
        self.states=read(self.states_file).get("tasks",{}) if self.states_file.is_file() else {}
        self.active={}
        self.guard=Lock()
        self.out_lock=Lock()
        self.failures={}
        self.stopped=False

    def log(self,message):
        with self.out_lock:
            print(f"{now()} {message}",flush=True)

    def update(self,name,**data):
        with self.guard:
            self.states[name]=dict(time=now(),**data)
            if data["exit"] not in (0,None):
                self.failures[name]=self.states[name]
            write(self.states_file,dict(pid=os.getpid(),tasks=self.states))

    def stop(self,number,_):
        self.stopped=True
        # Only our own newly-created process groups can receive this signal.
        print(f"{now()} STOP supervisor signal={signal.Signals(number).name}",flush=True)
        for child in list(self.active.values()):
            try:
                os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass

    def blocked(self,phase,job,card,reason):
        name=phase+"-"+job
        self.update(name,status="blocked",exit=125,physical=card,reason=reason,log=None)
        self.log(f"BLOCKED {name} card={card} exit=125 {reason}")

    def launch(self,phase,job,card=None):
        name=phase+"-"+job
        if self.stopped:
            self.blocked(phase,job,card,"supervisor interrupted before start")
            return 125
        path=self.root/"logs"/f"{name}.log"
        path.parent.mkdir(parents=True,exist_ok=True)
        args=[sys.executable,"-B","-u","-m",__package__+".scheduler","--worker",phase,"--job",job]
        env=dict(os.environ, PYTHONPATH=str(REPO)+os.pathsep+os.environ.get("PYTHONPATH",""))
        for k in ("CUDA_VISIBLE_DEVICES","HIP_VISIBLE_DEVICES","GPU_DEVICE_ORDINAL","ROCR_VISIBLE_DEVICES"):
            env.pop(k,None)
        if card is not None:
            env["ROCR_VISIBLE_DEVICES"]=str(card)
        recent=deque(maxlen=35)
        reason=None
        proc=None
        try:
            with path.open("a",encoding="utf8",newline="\n") as stream:
                proc=subprocess.Popen(args,cwd=REPO,env=env,start_new_session=True,stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                      encoding="utf8",errors="replace",bufsize=1)
                self.active[name]=proc
                if self.stopped:
                    try:
                        os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                self.update(name,status="running",exit=None,physical=card,pid=proc.pid,log=str(path))
                self.log(f"START {name} card={card} pid={proc.pid} log={path}")
                for line in proc.stdout:
                    msg=line.rstrip("\r\n")
                    stream.write(line)
                    stream.flush()
                    self.log(f"{name} {msg}")
                    recent.append(msg)
                    if msg.startswith("J_WORKER_ERROR "):
                        reason=msg.removeprefix("J_WORKER_ERROR ")
                code=proc.wait()
        except Exception as e:
            code=1
            reason=f"{type(e).__name__}: {e}"
            detail=traceback.format_exc()
            with path.open("a",encoding="utf8") as stream:
                stream.write(detail)
            self.log(f"{name} {detail}")
        finally:
            self.active.pop(name,None)
        pid=proc.pid if proc else None
        if code==0:
            self.update(name,status="complete",exit=0,physical=card,pid=pid,log=str(path))
            self.log(f"COMPLETE {name} card={card} pid={pid} exit=0")
        else:
            reason=reason or (f"signal {signal.Signals(-code).name}" if code<0 else f"process exit={code}")
            self.update(name,status="failed",exit=code,physical=card,pid=pid,log=str(path),
                        reason=reason,tail=list(recent))
            self.log(f"STOP {name} card={card} pid={pid} exit={code} error={reason} log={path}")
        return code

    def chain(self,job,card,mode,preflight=0):
        phases = {"preflight":(), "smoke":("smoke","smoke-eval"),"run":("run",),
                  "eval":("eval",),"all":("smoke","smoke-eval","run","eval")}[mode]
        if job=="J2" and mode in ("all","eval"):
            phases += ("R4-geometry",)
        if job=="J0" and (mode in ("preflight","all") or not (self.root/"preflight/J0/COMPLETE.json").is_file()):
            preflight=self.launch("preflight",job)
        code=preflight
        cause="preflight" if code else None
        for phase in phases:
            if code:
                self.blocked(phase,job,card,f"{cause} failed; prerequisite exit={code}")
                continue
            code=self.launch(phase,job,card)
            if code:
                cause=phase
        return code


def gpu(root,phase,job):
    import torch
    from gspr_center_reconstruction_mechanism_c.scheduler import resources
    from gspr_d1_observability_repair.runner import device_pci

    card=int(os.environ["ROCR_VISIBLE_DEVICES"])
    if not torch.version.hip or torch.cuda.device_count()!=1 or any(
        k in os.environ for k in ("HIP_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","GPU_DEVICE_ORDINAL")
    ):
        raise ValueError("Expected one ROCm device with only ROCR_VISIBLE_DEVICES set")
    torch.cuda.set_device(0)
    snap=resources(card)
    pci=device_pci()
    if snap.get("card",{}).get("PCI Bus","").lower() not in ("",pci.lower()):
        raise ValueError(f"ROCm logical device 0 PCI {pci} differs from physical card {card}")
    free,total=torch.cuda.mem_get_info()
    write(root/"resources"/f"{phase}-{job}.json",dict(physical=card,logical=0,pci=pci,observed=snap,
                                                     free_bytes=free,total_bytes=total,occupancy_gate=False))


def worker(args,root,m03,attr,resume):
    phase,job=args.worker,args.job
    if phase=="preflight":
        from .preflight import matched, official
        if job=="J0":
            official(root,m03,resume)
        else:
            matched(root,m03,attr,resume)
        return
    if phase in ("matched-report","j0-report","report"):
        from .analyze import baseline_report, final, matched_report
        {"matched-report":matched_report,"j0-report":baseline_report,"report":final}[phase](root)
        return
    if phase=="j0-clean":
        from .evaluate import official
        official(root,args.smoke,True,args.epoch,True,args.weight)
        return
    gpu(root,phase,job)
    if phase in ("smoke","run"):
        if phase=="run":
            if not checked(root/"smoke"/job):
                raise ValueError(f"{job} must pass training smoke before formal training")
            stage="smoke_all" if job=="J0" else "smoke"
            if job=="J0":
                if not checked(root/"evaluation"/job/stage):
                    raise ValueError("J0 must pass official evaluation smoke before formal training")
            else:
                from gspr_joint_degradation_diagnostics.common import checked_complete
                checked_complete(root/"evaluation"/job/stage)
        if job=="J0":
            from .official_baseline_train import run

            run(root, smoke=phase=="smoke", resume=resume)
        else:
            from .finetune import run

            run(root, job, smoke=phase=="smoke", resume=resume)
        return
    from .evaluate import matched, official
    if job=="J0":
        official(root,phase=="smoke-eval",resume)
    else:
        matched(root,"R4" if phase=="R4-geometry" else job,phase=="smoke-eval",resume)


def can_report(root,group):
    if group=="J0":
        return all((root/"evaluation"/"J0"/n/"COMPLETE.json").is_file() for n in ("epoch20","best_clean"))
    return all((root/"evaluation"/v/"full6"/"COMPLETE.json").is_file() for v in ("R4","J2","J3","J4"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--job")
    parser.add_argument("--epoch",type=int)
    parser.add_argument("--weight")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    root,m03,attr=locations()
    resume_value=os.environ.get("RESUME","0")
    if resume_value not in ("0","1"):
        raise ValueError("RESUME must be 0 or 1")
    resume=resume_value=="1"
    if args.worker:
        try:
            worker(args,root,m03,attr,resume)
            return 0
        except Exception as e:
            print(f"J_WORKER_ERROR {type(e).__name__}: {e}",flush=True)
            traceback.print_exc()
            return 1
    mode,task=os.environ.get("MODE","all"),os.environ.get("TASK","all")
    if mode not in ("all","preflight","smoke","run","eval","report") or task not in ("all","matched",*TASKS):
        raise ValueError("Unknown MODE or TASK")
    cards=parse_cards(os.environ.get("GPU_LIST","4,5,6,7"))
    want=TASKS if task=="all" else tuple(j for j in TASKS if j!="J0") if task=="matched" else (task,)
    with lock(root/".supervisor"):
        ctl=Supervisor(root,resume)
        signal.signal(signal.SIGTERM,ctl.stop)
        signal.signal(signal.SIGINT,ctl.stop)
        if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP)!=signal.SIG_IGN:
            signal.signal(signal.SIGHUP,ctl.stop)
        ctl.log(f"START J supervisor mode={mode} jobs={','.join(want)} GPUs={cards} resume={int(resume)}")
        write(root/"SOURCE_SHA256.json",read(Path(__file__).parent/"SOURCE_SHA256.json"))
        ctl.log(f"source_manifest={source_id()}")
        status={}
        if mode=="report":
            for g in ("matched","J0"):
                if can_report(root,g) and (task=="all" or (task=="J0")== (g=="J0")):
                    status[g]=ctl.launch("j0-report" if g=="J0" else "matched-report",g)
            if not status:
                raise ValueError("No complete requested evaluation is available for reporting")
            status["summary"]=ctl.launch("report","shared")
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                pending={}
                if "J0" in want:
                    pending[pool.submit(ctl.chain,"J0",cards["J0"],mode)]="J0"
                other=[j for j in want if j!="J0"]
                gate=0
                if other:
                    if mode=="preflight" or not (root/"preflight/matched/COMPLETE.json").is_file() or mode=="all":
                        gate=ctl.launch("preflight","matched")
                    for j in other:
                        pending[pool.submit(ctl.chain,j,cards[j],mode,gate)]=j
                for_report=set()
                while pending:
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    for f in done:
                        j=pending.pop(f)
                        status[j]=f.result()
                    if mode in ("all","eval"):
                        groups=[]
                        if "J0" in status and status["J0"]==0:
                            groups.append("J0")
                        if other and all(j in status and status[j]==0 for j in other):
                            groups.append("matched")
                        for g in groups:
                            if g not in for_report and can_report(root,g) and not ctl.stopped:
                                status[g+"-report"]=ctl.launch("j0-report" if g=="J0" else "matched-report",g)
                                status["summary"]=ctl.launch("report","shared")
                                for_report.add(g)
        for name,row in ctl.failures.items():
            ctl.log(f"FAILURE {name} card={row['physical']} exit={row['exit']} error={row['reason']} log={row['log']}")
        failed=ctl.stopped or any(status.values())
        ctl.log(f"END mode={mode} failed={int(failed)} stages={status}")
        return int(failed)


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"J_WORKER_ERROR {type(exc).__name__}: {exc}",flush=True)
        traceback.print_exc()
        sys.exit(1)
