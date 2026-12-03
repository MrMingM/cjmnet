"""Four independent devices, fatal engineering gates and resumable artifacts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
import signal
import subprocess
import sys
from threading import Event, Lock

from .common import D, HERE, REPO, T, checked, code_identity, digest, locations, lock, read, write

MODULE = 'gspr_evidential_geometry_cooperation.scheduler'
DEPS = dict(T0=(), T1=('D2','D3'), T2=('D4',), T3=('D2','D3','D4'))


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def install_signal_handlers(handler):
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, handler)
    # nohup starts us with SIGHUP ignored. Replacing that disposition defeats nohup.
    if signal.getsignal(signal.SIGHUP) == signal.SIG_IGN:
        return 'ignored (inherited)'
    signal.signal(signal.SIGHUP, handler)
    return 'controlled stop'


def devices(raw):
    values = raw.split(',') if raw else []
    if any(not v.isascii() or not v.isdecimal() for v in values):
        raise ValueError('GPU_LIST must be comma-separated physical card numbers')
    cards = list(map(int, values))
    if len(cards) != len(set(cards)):
        raise ValueError('A physical card was specified more than once')
    return cards


def jobs_for(mode, target):
    if target and target not in (*D, *T):
        raise ValueError(f'Unknown TASK {target}')
    if mode in ('preflight', 'report'):
        return []
    if target and ((mode == 'diagnostics' and target in T) or (mode == 'train' and target in D)):
        raise ValueError(f'{mode} does not apply to {target}')
    diagnostics, train = list(D), list(T)
    if target in D:
        diagnostics, train = [target], []
    elif target in T:
        diagnostics, train = list(DEPS[target]), [target]
    if mode == 'diagnostics':
        train = []
    if mode == 'train':
        diagnostics = sorted({d for t in train for d in DEPS[t]})
    return diagnostics, train


class Supervisor:
    def __init__(self):
        self.active = {}
        self.mutex = Lock()
        self.stop = Event()
        self.results = {}

    def worker(self, phase, job, card):
        tag = f'{phase}/{job}'
        with self.mutex:
            if self.stop.is_set():
                self.mark(tag, 125, 'supervisor interrupted before start')
                return 125
            env = os.environ.copy()
            for key in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'):
                env.pop(key, None)
            if card is not None:
                env['ROCR_VISIBLE_DEVICES'] = str(card)
            try:
                p = subprocess.Popen([sys.executable, '-B', '-u', '-m', MODULE, '--worker', job, '--phase', phase],
                                     cwd=REPO, env=env, start_new_session=True)
            except OSError as exc:
                self.mark(tag, 126, str(exc))
                return 126
            self.active[tag] = p
        log(f'START task={tag} pid={p.pid} card={card}')
        exit_code = p.wait()
        with self.mutex:
            self.active.pop(tag, None)
            self.mark(tag, exit_code, f'pid={p.pid} card={card}')
        return exit_code

    def mark(self, tag, code, detail):
        self.results[tag] = code
        log(f'{"STOP" if code else "COMPLETE"} task={tag} exit={code} {detail}')

    def wave(self, phase, jobs, cards):
        if not jobs:
            return {}
        if not cards:
            raise ValueError('Set GPU_LIST for diagnostic or training tasks')
        queues = [[] for _ in cards]
        if len(cards) >= 4:
            lookup = {j: i for i,j in enumerate(D)} | {j: i for i,j in enumerate(T)}
            for j in jobs:
                queues[lookup[j]].append(j)
        else:
            for i,j in enumerate(jobs):
                queues[i % len(cards)].append(j)

        def assigned(queue, card):
            results = {}
            for job in queue:
                results[job] = self.worker(phase, job, card)
                if job == 'D1':
                    # The native A6 and V2X-R runtimes are isolated in two processes.
                    results['D1_scorw'] = self.worker(phase, 'D1_scorw', card)
            return results

        pool = ThreadPoolExecutor(max_workers=len(cards))
        try:
            futures = [pool.submit(assigned, q, card) for q,card in zip(queues,cards,strict=True) if q]
            return {job: code for f in as_completed(futures) for job,code in f.result().items()}
        except BaseException:
            self.halt()
            raise
        finally:
            pool.shutdown(wait=True)

    def halt(self):
        self.stop.set()
        with self.mutex:
            processes = list(self.active.items())
        for tag,p in processes:
            log(f'STOP task={tag} signal=TERM supervisor interrupted')
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for _,p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def dispatch(job, phase, loc, cfg, code, resume):
    from .preflight import run as preflight, runtime, train_data

    root = loc['root']
    folder = root / phase / job
    if job == 'preflight':
        preflight(loc, root/'preflight', cfg, code, resume or checked(root/'preflight') is not None)
        parent = read(root/'preflight/PREFLIGHT.json')
        write(root/'D1_P3_GATE_AUDIT.json', parent['p3'].get('audit', parent['p3']))
        return
    if job == 'report':
        from gspr_stage2_supervision_validation.preflight import boot_cpu
        from .summaries import final

        parent = root/'preflight/PREFLIGHT.json'
        if parent.is_file():
            boot_cpu(read(parent)['paths']['runtime'])
        final(root)
        return
    if not checked(root/'preflight'):
        raise ValueError('This job requires a committed preflight')
    parent = read(root/'preflight/PREFLIGHT.json')
    if parent['code'] != code:
        raise ValueError('Preflight belongs to other experiment sources')
    if job == 'D1_scorw':
        from .diagnostics.scorw import run

        if parent['p3']['status'] != 'verified':
            raise ValueError(parent['p3']['reason'])
        run(loc, folder, phase, code, resume)
        return
    rt, native = runtime(parent)
    from .evaluate import run
    if job in T:
        from .training import run as train

        result = train(rt, parent, cfg, folder/'training', job, phase, code, resume)
        # Keep inference's model construction separate from installed training hooks.
        for name in ('gec_degradation','gec_assembly'):
            if hasattr(rt.model, name):
                delattr(rt.model, name)
        run(rt, native, parent, cfg, folder/'detection', job, phase, code, resume, checkpoint=result['checkpoint'])
    else:
        moment = calibration = None
        if job == 'D3':
            import numpy as np
            from gspr_stage2_supervision_validation.checkpoint_audit import set_weights
            from .models.backbone_adapter import Adapter
            from .diagnostics.d3_pillar_encoding import calibrate

            set_weights(rt, parent['s1'], parent['s1_sha256'])
            data, _ = train_data(rt, parent)
            moment, calibration = calibrate(rt, data, cfg['valid_bn_train_frames'], Adapter(rt.model, origins=np.empty((0,3))))
        run(rt, native, parent, cfg, folder, job, phase, code, resume, moment=moment, calibration=calibration)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-path', action='store_true')
    p.add_argument('--worker')
    p.add_argument('--phase', choices=('smoke','pilot','shared'), default='shared')
    args = p.parse_args()
    loc = locations()
    root = loc['root']
    if args.output_path:
        print(root)
        return 0
    if sys.platform != 'linux':
        raise RuntimeError('Use the validated Linux ROCm server')
    cfg, code = read(HERE/'config.json'), code_identity()
    resume = os.environ.get('RESUME', '0') == '1'
    if args.worker:
        dispatch(args.worker, args.phase, loc, cfg, code, resume)
        return 0
    supervisor = Supervisor()

    def interrupted(number, _):
        raise InterruptedError(signal.Signals(number).name)

    hup = install_signal_handlers(interrupted)
    log(f'Supervisor SIGHUP={hup} source_manifest_sha256={digest(HERE / "SOURCE_SHA256.json")} result_contract_code={code}')
    mode = os.environ.get('MODE', 'all')
    target = os.environ.get('TASK','')
    cards = devices(os.environ.get('GPU_LIST') or os.environ.get('GPU'))
    selected = jobs_for(mode, target)
    with lock(root/'.supervisor'):
        try:
            if mode != 'report' and supervisor.worker('shared','preflight',None):
                return 1
            if mode not in ('preflight','report'):
                d, t = selected
                approved = supervisor.wave('smoke', d, cards)
                if mode in ('all','diagnostics'):
                    approved.update(supervisor.wave('pilot',[j for j in d if approved[j] == 0],cards))
                add = [j for j in t if all(approved.get(parent,1) == 0 for parent in DEPS[j])]
                for job in set(t)-set(add):
                    supervisor.mark(f'smoke/{job}',125,'dependent engineering checks did not pass')
                passed = supervisor.wave('smoke',add,cards)
                if mode in ('all','train'):
                    from .summaries import paired_training

                    fairness, _ = paired_training(root,'smoke')
                    if fairness['status'] == 'different_training_inputs':
                        supervisor.mark('pilot/training_pair',125,'identical Train trajectory audit failed')
                    else:
                        supervisor.wave('pilot',[j for j in add if passed[j] == 0],cards)
        except BaseException:
            supervisor.halt()
            raise
        finally:
            if mode != 'preflight' and not supervisor.stop.is_set():
                supervisor.worker('shared','report',None)
            write(root/'SCHEDULER_STATUS.json',dict(mode=mode,target=target,jobs=supervisor.results))
        return int(any(supervisor.results.values()))


if __name__ == '__main__':
    sys.exit(main())
