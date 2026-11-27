"""Shared frozen scores, then concurrently run three independently recorded arms."""
import argparse
import fcntl
import os
import re
import subprocess
import sys

import torch

from v2xr_griq_candidate_protection.data import HERE, OUT, preflight, prepare, save, work_root
from v2xr_griq_candidate_protection.worker import MAPPING


def start(name,mod,args,card=''):
    folder=OUT/'logs'
    folder.mkdir(exist_ok=True)
    with (folder/f'{name}.log').open('ab') as f:
        proc=subprocess.Popen([sys.executable,'-uB','-m','v2xr_griq_candidate_protection.'+mod,*args],
                         stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,ROCR_VISIBLE_DEVICES=card))
    save(folder/f'{name}.pid.json',dict(pid=proc.pid,physical_gpu=card or None))
    print('START',name,proc.pid,card or 'CPU',flush=True)
    return name,proc


def join(tasks):
    bad={}
    for name,p in tasks:
        code=p.wait()
        save(OUT/'logs'/f'{name}.exit.json',dict(pid=p.pid,exit_code=code))
        print('EXIT',name,code,flush=True)
        if code:
            bad[name]=code
    if bad:
        raise RuntimeError(f'Inspect job logs {bad}')


def audit_gpus(cards):
    status=subprocess.check_output(['rocm-smi','--showmeminfo','vram'],text=True)
    for c in cards:
        m=re.search(rf'HCU\[{c}\].*?Total Used Memory \(MiB\):\s*(\d+)',status)
        if not m or int(m[1])>256:
            raise RuntimeError(f'Physical GPU {c} unavailable or occupied')


def main(args):
    if b'\r' in (HERE/'run_all.sh').read_bytes():
        raise ValueError('Shell file must use LF')
    subprocess.run(['sh','-n',str(HERE/'run_all.sh')],check=True)
    torch.set_num_threads(1)
    preflight()
    for smoke in (True,False):
        root=work_root(smoke)
        root.mkdir(exist_ok=True)
        flags=['--smoke'] if smoke else []
        tag='smoke_' if smoke else ''
        join([start(tag+'shared','launch',['--prepare',*flags])])
        join([start(tag+'budget','worker',['budget',*flags])])
        audit_gpus([c for n,c in MAPPING.items() if not (root/n/'COMPLETE.json').exists()])
        join([start(tag+n,'worker',[n,*flags],c) for n,c in MAPPING.items()])
        join([start(tag+'compare','compare',flags)])
        if args.smoke:
            return


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    if args.prepare:
        torch.set_num_threads(1)
        prepare(args.smoke)
    else:
        with (OUT/'.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            main(args)
