"""Run and resume dependency-ordered diagnosis, scheduling weather passes in parallel."""
import argparse
import fcntl
import os
import re
import subprocess
import sys
import time

from v2xr_radar_gspr_complement_audit.common import HERE,OUT,WEATHERS,check,read,root,save,sha


def free(card):
    output=subprocess.check_output(['rocm-smi','--showmeminfo','vram'],text=True)
    m=re.search(rf'HCU\[{card}\].*?Total Used Memory \(MiB\):\s*(\d+)',output)
    return bool(m and int(m[1])<=256)


def start(name,module,args,card=''):
    logs=OUT/'logs'
    logs.mkdir(exist_ok=True)
    with (logs/f'{name}.log').open('ab') as log:
        env=dict(os.environ,ROCR_VISIBLE_DEVICES=card)
        p=subprocess.Popen([sys.executable,'-uB','-m',f'v2xr_radar_gspr_complement_audit.{module}',*args],
                            stdout=log,stderr=subprocess.STDOUT,env=env)
    save(logs/f'{name}.pid.json',dict(pid=p.pid,device=card or 'CPU'))
    print('START',name,p.pid,card or 'CPU',flush=True)
    return name,p


def finish(name,p):
    v=p.wait()
    save(OUT/'logs'/f'{name}.exit.json',dict(pid=p.pid,exit_code=v))
    print('EXIT',name,v,flush=True)
    if v:
        raise RuntimeError(f'{name} exited {v}')


def gpu_jobs(items,cards):
    active={}
    printed=False
    while items or active:
        for c in list(active):
            if active[c][1].poll() is not None:
                finish(*active.pop(c))
        for c in cards:
            if items and c not in active and free(c):
                active[c]=start(*items.pop(0),card=c)
                printed=False
        if items and not active and not printed:
            print('WAITING FOR ALLOWED GPU',cards,flush=True)
            printed=True
        if items or active:
            time.sleep(3)


def stage(out,tag,args,cards,kind,split,weather):
    jobs=[]
    for w in weather:
        marker=(f'OBS_{split}_{w}.json' if kind=='obs' else
                f'D2_{w}.json' if kind=='d2' else f'D3_{split}_{w}.json')
        path=out/marker
        if path.exists():
            if read(path)['contract']!=sha(OUT/'CONTRACT.json'):
                raise ValueError(f'{marker} provenance differs')
            continue
        jobs.append((f'{tag}{kind}_{split}_{w}','collect',[kind,w,'--split',split,*args]))
    gpu_jobs(jobs,cards)


def run(smoke,only_obs):
    cards=os.environ['COMPLEMENT_CARDS'].split(',')
    if len(set(cards))!=len(cards) or not set(cards)<=set('356'):
        raise ValueError('Use authorized physical cards 3, 5, or 6')
    check()
    if b'\r' in (HERE/'run_all.sh').read_bytes():
        raise ValueError('Shell file must be LF')
    subprocess.run(['sh','-n',str(HERE/'run_all.sh')],check=True)
    finish(*start('tests','tests',[]))
    for test in (True,False):
        args=['--smoke'] if test else []
        tag='smoke_' if test else ''
        out=root(test)
        out.mkdir(exist_ok=True)
        mark=out/'COMPLETE.json'
        if mark.exists():
            row=read(mark)
            if row['contract']!=sha(OUT/'CONTRACT.json') or any(sha(out/n)!=h for n,h in row['artifacts'].items()):
                raise ValueError('Previously completed report differs')
        else:
            stage(out,tag,args,cards,'obs','validate',('clean',))
            stage(out,tag,args,cards,'obs','train',('clean',))
            stage(out,tag,args,cards,'obs','validate',('fog','snow'))
            stage(out,tag,args,cards,'obs','train',('fog',))
            finish(*start(tag+'D0_D1','evidence',args))
            if only_obs:
                return
            stage(out,tag,args,cards,'d2','validate',WEATHERS)
            finish(*start(tag+'D2_summary','usage',args))
            stage(out,tag,args,cards,'d3','train',('clean','fog'))
            stage(out,tag,args,cards,'d3','validate',WEATHERS)
            finish(*start(tag+'D3_summary','stage_report',args))
            finish(*start(tag+'report','report',args))
        if smoke:
            return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--observation-smoke',action='store_true')
    a=p.parse_args()
    with (OUT/'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.smoke,a.observation_smoke)
