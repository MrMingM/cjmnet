"""Take over a running GEC diagnosis without stopping its detached GPU worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import signal
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gspr_evidential_geometry_cooperation.common import checked, code_identity, locations, lock, read, write
from gspr_evidential_geometry_cooperation.scheduler import DEPS, MODULE, Supervisor, devices, install_signal_handlers, log
from gspr_evidential_geometry_cooperation.summaries import paired_training


def process_state(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return fields[0], fields[19]  # state and start time, independent of PID reuse
    except (FileNotFoundError, ProcessLookupError):
        return None


def process_alive(pid, started):
    state = process_state(pid)
    return bool(state and state[0] not in ('Z', 'X') and state[1] == started)


def matching_processes(root):
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc/'cmdline').read_bytes().split(b'\0')[:-1]
            module = MODULE.encode()
            if module not in args:
                continue
            index = args.index(module)
            if index < 2 or args[index-1] != b'-m':
                continue
            settings = (proc/'environ').read_bytes().split(b'\0')
            if os.fsencode(f'GEC_OUT={root}') not in settings:
                continue
            pid = int(proc.name)
            state = process_state(pid)
            if state and state[0] not in ('Z', 'X'):
                yield pid, state[1], args[index+1:], settings
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def retained_workers(root, diagnostic_card):
    retained = {}
    for pid, started, args, env in matching_processes(root):
        if not args:
            continue
        if args not in ([b'--worker', b'D1', b'--phase', b'pilot'],
                        [b'--worker', b'D1_scorw', b'--phase', b'pilot']):
            raise RuntimeError(f'Unexpected active experiment worker pid={pid} args={args!r}')
        job = args[1].decode()
        if job in retained or os.fsencode(f'ROCR_VISIBLE_DEVICES={diagnostic_card}') not in env:
            raise RuntimeError(f'Unexpected duplicate or GPU for active {job} pid={pid}')
        retained[job] = (pid, started)
    return retained


def take_over(root, diagnostic_card):
    supervisors = [p for p in matching_processes(root) if not p[2]]
    if len(supervisors) > 1:
        raise RuntimeError('More than one existing scheduler matches this output directory')
    if not supervisors:
        return retained_workers(root, diagnostic_card)
    pid, started, _, env = supervisors[0]
    if b'MODE=all' not in env:
        raise RuntimeError(f'Expected an existing MODE=all scheduler, got pid={pid}')
    retired = False
    try:
        os.kill(pid, signal.SIGSTOP)
        for _ in range(50):
            state = process_state(pid)
            if not state or state[1] != started or state[0] == 'Z':
                return retained_workers(root, diagnostic_card)
            if state[0] == 'T':
                break
            time.sleep(.1)
        else:
            raise RuntimeError(f'Could not pause old scheduler pid={pid}')
        retained = retained_workers(root, diagnostic_card)
        log(f'HANDOFF old_scheduler={pid} retained_workers={retained}')
        # TERM runs the old supervisor's shutdown handler, which kills its GPU workers.
        # End the paused coordinator alone. Its workers were started in separate sessions.
        os.kill(pid, signal.SIGKILL)
        retired = True
        for _ in range(50):
            if not process_alive(pid, started):
                return retained_workers(root, diagnostic_card)
            time.sleep(.1)
        raise RuntimeError(f'Old scheduler pid={pid} has not exited')
    finally:
        if not retired and process_alive(pid, started):
            os.kill(pid, signal.SIGCONT)


def diagnostics(supervisor, root, card, retained):
    order = ('D1_scorw', 'D1') if 'D1_scorw' in retained else ('D1', 'D1_scorw')
    for job in order:
        active = retained.get(job)
        if active:
            log(f'WAIT task=pilot/{job} retained_pid={active[0]} card={card}')
            while process_alive(*active):
                if supervisor.stop.wait(1):
                    log(f'STOP tracking task=pilot/{job}; retained worker was left running')
                    return
        if supervisor.stop.is_set():
            return
        if checked(root/'pilot'/job):
            supervisor.mark(f'pilot/{job}', 0, 'verified committed report')
        else:
            supervisor.worker('pilot', job, card)


def training(supervisor, root, cards):
    jobs = list(DEPS)
    smoke = supervisor.wave('smoke', jobs, cards)
    fairness, _ = paired_training(root, 'smoke')
    if fairness['status'] == 'different_training_inputs':
        supervisor.mark('pilot/training_pair', 125, 'identical Train trajectory audit failed')
        return
    supervisor.wave('pilot', [job for job in jobs if smoke[job] == 0], cards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-card', type=int, required=True)
    args = parser.parse_args()
    if sys.platform != 'linux':
        raise RuntimeError('Use the validated Linux ROCm server')
    root = locations()['root']
    cards = devices(os.environ.get('GPU_LIST'))
    if len(cards) != len(DEPS) or args.diagnostic_card < 0 or args.diagnostic_card in cards:
        raise ValueError('Specify four distinct training cards and a separate diagnostic card')
    code = code_identity()
    if not checked(root/'preflight') or read(root/'preflight'/'PREFLIGHT.json')['code'] != code:
        raise ValueError('Current sources must match the committed preflight')
    for phase in ('smoke', 'pilot'):
        for job in ('D2', 'D3', 'D4'):
            if not checked(root/phase/job):
                raise ValueError(f'Missing committed diagnostic {phase}/{job}')

    os.environ['RESUME'] = '1'
    supervisor = Supervisor()

    def interrupted(number, _):
        raise InterruptedError(signal.Signals(number).name)

    install_signal_handlers(interrupted)
    with lock(root/'.parallel_handoff'):
        retained = take_over(root, args.diagnostic_card)
        with lock(root/'.supervisor'), ThreadPoolExecutor(max_workers=2) as pool:
            log(f'START parallel diagnosis={args.diagnostic_card} training={cards}')
            try:
                for phase in ('smoke', 'pilot'):
                    for job in ('D2', 'D3', 'D4'):
                        supervisor.mark(f'{phase}/{job}', 0, 'verified committed report')
                work = [pool.submit(training, supervisor, root, cards),
                        pool.submit(diagnostics, supervisor, root, args.diagnostic_card, retained)]
                for future in as_completed(work):
                    future.result()
                supervisor.worker('shared', 'report', None)
            except BaseException:
                supervisor.halt()
                raise
            finally:
                write(root/'SCHEDULER_STATUS.json', dict(mode='parallel_handoff', jobs=supervisor.results))
    return int(any(supervisor.results.values()))


if __name__ == '__main__':
    try:
        status = main()
    except BaseException as error:
        log(f'STOP parallel type={type(error).__name__}: {error}')
        raise
    log(f'{"STOP" if status else "COMPLETE"} parallel exit={status}')
    sys.exit(status)
