"""CPU acceptance followed by isolated card-4 frozen inference workers."""
import argparse
import ast
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from gspr_stage2_supervision_validation.preflight import boot_cpu

from .common import Archive, HERE, REPO, checked, digest, lock, read, require, roots, source_identity, write
from .preflight import run as preflight

MODULE = 'gspr_d1_observability_repair.runner'


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def pid_devices(text):
    if re.search(r'unable|failed|permission|error',text,re.I):
        raise RuntimeError('ROCm could not determine GPU process ownership')
    if re.search(r'No KFD PIDs currently running|No (?:running )?process(?:es)?(?: currently running| found| detected)',text,re.I):
        return {}
    hy = list(re.finditer(r'^\s*PID:\s*(\d+)\s*$',text,re.M|re.I))
    if hy:
        result = {}
        for i, match in enumerate(hy):
            end = hy[i+1].start() if i+1 < len(hy) else len(text)
            indices = re.search(r'\b(?:HCU|GPU)\s+Index:\s*(\[[^\n]+\])',text[match.end():end],re.I)
            if indices is None:
                raise RuntimeError('Incomplete HaiGuang PID/device mapping')
            result[int(match[1])] = {int(n) for n in ast.literal_eval(indices[1])}
        return result
    headers = list(re.finditer(r'\bPID\s+(\d+)\s+is using\s+(\d+)\s+DRM device\(s\):?',text,re.I))
    if not headers:
        raise RuntimeError('Unknown rocm-smi PID/device output')
    result = {}
    for i, match in enumerate(headers):
        end = headers[i+1].start() if i+1 < len(headers) else len(text)
        raw = text[match.end():end].split('===',1)[0]
        cards = {int(n) for n in re.findall(r'\b\d+\b',raw)}
        if len(cards) != int(match[2]):
            raise RuntimeError('Incomplete rocm-smi PID/device mapping')
        result[int(match[1])] = cards
    return result


def gpu_idle(card, maximum):
    env = {k:v for k,v in os.environ.items() if k not in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    def smi(*args):
        return subprocess.check_output(['rocm-smi',*args],env=env,text=True,timeout=20,stderr=subprocess.STDOUT)
    row = json.loads(smi('--showbus','--showuse','--showmeminfo','vram','--json'))[f'card{card}']
    memory = {k.lower():v for k,v in row.items()}
    used = memory.get('vram total used memory (mib)')
    if used is None:
        used = int(memory['vram total used memory (b)'])/2**20
    load = row.get('HCU use (%)', row.get('GPU use (%)'))
    bus = row['PCI Bus'].lower()
    if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]',bus):
        raise ValueError('ROCm did not report a physical PCI device')
    processes = smi('--showpids')
    if not re.search(r'^\s*PID:\s*\d+\s*$|No (?:KFD PIDs|(?:running )?process)',processes,re.M|re.I):
        processes = smi('--showpidgpus')
    holders = [pid for pid,cards in pid_devices(processes).items() if card in cards]
    # A GEC worker may be reading inputs before joining KFD. Read only our own assignments.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            cmd = (proc/'cmdline').read_bytes().split(b'\0')
            if b'gspr_evidential_geometry_cooperation.scheduler' not in cmd or b'--worker' not in cmd:
                continue
            if f'ROCR_VISIBLE_DEVICES={card}'.encode() in (proc/'environ').read_bytes().split(b'\0'):
                holders.append(int(proc.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    if holders or float(load) != 0 or float(used) > maximum:
        raise RuntimeError(f'Physical card {card} is occupied: pids={sorted(set(holders))}, utilization={load}%, vram_mib={used}')
    log(f'PASS physical card {card} idle at PCI {bus}, vram_mib={used}')
    return bus


def device_pci():
    import torch

    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one visible HIP device')
    runtime = next((line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                    if '/libamdhip64.so' in line), 'libamdhip64.so')
    library = ctypes.CDLL(runtime)
    bus = ctypes.create_string_buffer(32)
    if library.hipDeviceGetPCIBusId(bus,len(bus),0):
        raise RuntimeError('Unable to verify logical GPU 0 physical PCI address')
    return bus.value.decode().lower()


def report(root, config, code):
    from .analyze import publish

    pilot = Archive(root/'pilot')
    if pilot.request['code'] != code or not checked(root/'preflight'):
        raise ValueError('Completed Pilot or preflight differs from the current program')
    context = read(root/'preflight/PREFLIGHT.json')
    require(root/'OLD_D1_FAILURE_AUDIT.json',context['old_audit_sha256'])
    legacy = read(root/'OLD_D1_FAILURE_AUDIT.json')
    boot_cpu(context['paths']['runtime'])
    rows = [pilot.frame(i,key) for i,key in enumerate(pilot.frames)]
    target = root/'report'
    names = publish(target,rows,config,legacy)
    write(target/'REPORT_INDEX.json',dict(pilot=pilot.sha,files={name:digest(target/name) for name in names}))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--output',action='store_true')
    cli.add_argument('--worker',choices=('smoke','pilot'))
    args = cli.parse_args()
    old, root = roots()
    if args.output:
        print(root)
        return
    if sys.platform != 'linux':
        raise RuntimeError('Use the registered Linux ROCm server for experiment runs')
    cfg, code = read(HERE/'config.json'), source_identity()
    mode = os.environ.get('MODE','all')
    setting = os.environ.get('RESUME','0')
    if mode not in ('all','preflight','smoke','pilot','report') or setting not in ('0','1'):
        raise ValueError('Unsupported MODE or RESUME')
    resume = setting == '1'
    if args.worker:
        from .evaluate import run

        frozen = root/'preflight'
        if not checked(frozen):
            raise ValueError('Sealed preflight required')
        inputs = read(frozen/'PREFLIGHT.json')
        pci = device_pci()
        if pci != os.environ.get('D1R_VERIFIED_PCI') or inputs['code'] != code:
            raise ValueError('Physical card or preflight source hash changed')
        run(root,cfg,inputs,code,args.worker,resume or (args.worker == 'smoke' and mode in ('pilot','all') and (root/'smoke/COMPLETE.json').is_file()))
        return
    def terminate(*_):
        raise InterruptedError('SIGTERM')

    signal.signal(signal.SIGTERM,terminate)
    with lock(root/'.run'):
        if mode == 'report':
            report(root,cfg,code)
            return
        preflight(old,root,code,resume)
        if mode == 'preflight':
            return
        card = os.environ.get('ROCR_VISIBLE_DEVICES','4')
        if card != '4':
            raise ValueError('This run is registered for physical card 4')
        env = os.environ.copy()
        for key in ('HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL'):
            env.pop(key,None)
        env['ROCR_VISIBLE_DEVICES'] = card
        for phase in (('smoke',) if mode == 'smoke' else ('smoke','pilot')):
            env['D1R_VERIFIED_PCI'] = gpu_idle(int(card),cfg['gpu_idle_vram_mib'])
            log(f'START {phase} card={card}')
            result = subprocess.run([sys.executable,'-B','-u','-m',MODULE,'--worker',phase],cwd=REPO,env=env).returncode
            if result:
                raise RuntimeError(f'{phase} stopped with exit={result}')
            log(f'COMPLETE {phase} card={card}')


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        log(f'STOP {type(error).__name__}: {error}')
        raise
