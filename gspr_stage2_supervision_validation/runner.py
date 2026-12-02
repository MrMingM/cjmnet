"""Start all ready jobs, enforce the dependency graph and share one append-only log."""
import argparse
from datetime import datetime, timezone
import os
import signal
import subprocess
import sys
import time
import traceback

from gspr_context_propagation_a7.common import HERE as A7

from .common import REPO, bound, checked, identity, lock, output, read, seal, settings, sources, write

MODELS = ('M0', 'M1', 'M2')
TRAINING = ('S0', 'S1', 'F0', 'F1', 'F2', 'F3')
GRAPH = {'preflight': (False, ()), 'source': (False, ('preflight',)),
         'p5_prepare': (False, ()), **{f'p4a_{k}': (True, ('preflight',)) for k in MODELS},
         **{f'p4b_{k}': (True, ('source',)) for k in TRAINING},
         'pair': (False, ('p4b_S0', 'p4b_S1')),
         **{f'p4c_{k}': (True, ('pair',)) for k in ('S0', 'S1')}}


def emit(message):
    print(f'{datetime.now(timezone.utc).isoformat()} {message}', flush=True)


def plan(task, variant=''):
    targets = {'preflight': ('preflight',), 'source': ('source',), 'p5_prepare': ('p5_prepare',),
               'p4c': ('p4c_S0', 'p4c_S1'), 'all_ready': ('p4c_S0', 'p4c_S1', 'p5_prepare', *(f'p4a_{k}' for k in MODELS)),
               'report': ()}
    if task == 'p4a' and (not variant or variant in MODELS):
        targets[task] = tuple(f'p4a_{k}' for k in (variant,) if k) or tuple(f'p4a_{k}' for k in MODELS)
    if task == 'p4b' and variant in (*TRAINING, 'both'):
        targets[task] = ('pair',) if variant == 'both' else (f'p4b_{variant}',)
    if task not in targets:
        raise ValueError(f'Unknown TASK/VARIANT: {task}/{variant}')
    selected = set()

    def include(name):
        if name not in selected:
            selected.add(name)
            for dep in GRAPH[name][1]:
                include(dep)

    for name in targets[task]:
        include(name)
    return [name for name in GRAPH if name in selected]


def cards_from_env():
    value = os.environ.get('GPU_LIST') or os.environ.get('GPU') or os.environ.get('ROCR_VISIBLE_DEVICES') or ''
    parts = [n.strip() for n in value.split(',')] if value else []
    if any(not n.isascii() or not n.isdigit() for n in parts) or len({int(n) for n in parts}) != len(parts):
        raise ValueError('GPU_LIST must contain distinct physical card numbers')
    return [str(int(n)) for n in parts]


def schedule(names, cards, launch, notify=emit, pause=time.sleep):
    if not cards and any(GRAPH[n][0] for n in names):
        raise ValueError('Set GPU_LIST or GPU for the selected inference/training jobs')
    pending = list(names)
    active, done = {}, {}
    available = list(cards)
    try:
        while pending or active:
            for name, (process, card) in list(active.items()):
                code = process.poll()
                if code is not None:
                    done[name] = code
                    del active[name]
                    if card is not None:
                        available.append(card)
                    notify(f'{"COMPLETE" if code == 0 else "STOP"} job={name} worker={process.pid} card={card or "CPU"} exit={code}')
            # Train variants take the next available cards when the source audit completes.
            for name in sorted(pending, key=lambda n: 0 if n.startswith('p4b_') else 1):
                gpu, deps = GRAPH[name]
                if any(d in done and done[d] != 0 for d in deps):
                    pending.remove(name)
                    done[name] = 125
                    notify(f'STOP job={name} missing successful prerequisites {[(d, done.get(d)) for d in deps]} exit=125')
                elif all(d in done for d in deps) and (not gpu or available):
                    pending.remove(name)
                    card = available.pop(0) if gpu else None
                    try:
                        process = launch(name, card)
                    except OSError as exc:
                        done[name] = 126
                        if card is not None:
                            available.append(card)
                        notify(f'STOP job={name} spawn failed: {exc} exit=126')
                        continue
                    active[name] = (process, card)
                    notify(f'START job={name} worker={process.pid} card={card or "CPU"}')
            if active:
                pause(1)
            elif pending:
                if not any(all(dep in done for dep in GRAPH[name][1]) for name in pending):
                    raise RuntimeError(f'Unresolvable Stage 2 dependencies: {pending}')
    except BaseException:
        for name, (process, _) in active.items():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            notify(f'STOP job={name} supervisor interrupted worker={process.pid}')
        for name, (process, _) in active.items():
            try:
                code = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                code = process.wait()
            notify(f'STOP job={name} worker={process.pid} exit={code}')
        for name in pending:
            notify(f'STOP job={name} supervisor interrupted before start')
        raise
    return done


def consume(folder, name):
    if not checked(folder):
        raise ValueError(f'Uncommitted prerequisite: {folder}')
    return read(folder / name)


def worker(root, mode, job, resume):
    from . import preflight

    code, cfg = sources(), settings()
    scope, folder = root / mode, root / mode / job
    if job == 'preflight':
        preflight.run(root, folder, cfg, code, resume)
        return
    if job == 'p5_prepare':
        from .cross_dataset_adapter.readiness import run

        run(root, folder, code, mode, resume)
        return
    historic = consume(scope / 'preflight', 'PREFLIGHT.json')
    if job == 'source':
        from .source_label_audit import run

        run(folder, historic, cfg, code, mode, resume)
        return
    if job == 'pair':
        from .training import verify_training_pair

        parents = [scope / f'p4b_{tag}' for tag in ('S0', 'S1')]
        summaries = [consume(f, 'TRAINING_LOSS_REPORT.json') for f in parents]
        record = bound(folder, dict(code=code, source=identity(summaries), mode=mode), resume)
        if checked(folder):
            return
        left, right = verify_training_pair(*parents)
        write(folder / 'TRAIN_PAIR.json', dict(status='verified', epochs=left['selected_epoch'], init=left['shared']['init_model'],
              inputs=[x['paired_loader_sha256'] for x in left['epochs']], weights={'S0': left['weight_sha256'], 'S1': right['weight_sha256']}))
        seal(folder, record, ('TRAIN_PAIR.json',))
        return
    role, tag = job.split('_', 1)
    from .checkpoint_audit import check_config
    from .frozen_diagnostics import run as freeze

    native = read(A7 / 'config.json')
    if role == 'p4a' and historic['models'][tag]['status'] in preflight.UNAVAILABLE:
        freeze(None, folder, native, None, None, cfg, code, tag, mode, resume, role, historic['models'][tag])
        return
    from gspr_context_propagation_a7.model_adapter import Runtime

    paths, _, _ = preflight.locations(root, cfg)
    if {k: str(v) for k, v in paths.items() if k != 'output'} != historic['fixed_a7_inputs']:
        raise ValueError('The frozen validation paths changed since preflight')
    runtime = Runtime(paths, native)
    if role == 'p4a':
        model = historic['models'][tag]
        if model['status'] != 'present':
            raise ValueError(f'Historical {tag} failed checkpoint audit: {model}')
        check_config(runtime, model)
        freeze(runtime, folder, native, model['checkpoint'], model['weight'], cfg, code, tag, mode, resume, role, model)
    elif role == 'p4b':
        from .training import run

        audit = consume(scope / 'source', 'TRAIN_SOURCE_LABEL_AUDIT.json')
        run(runtime, folder, historic, audit, cfg, code, tag, mode, resume)
    elif role == 'p4c':
        paired = consume(scope / 'pair', 'TRAIN_PAIR.json')
        training = consume(scope / f'p4b_{tag}', 'TRAINING_LOSS_REPORT.json')
        if training['weight_sha256'] != paired['weights'][tag] or paired['status'] != 'verified':
            raise ValueError('Frozen checkpoint is not the paired final training epoch')
        freeze(runtime, folder, native, scope / f'p4b_{tag}' / training['weight'], training['weight_sha256'],
               cfg, code, tag, mode, resume, role, dict(status='present', paired_training=identity(paired)))
    else:
        raise ValueError(f'Unexpected job: {job}')


def run_worker(root, mode, job, resume):
    folder = root / mode
    status = folder / 'jobs' / (job+'.json')
    with lock(root / '.locks' / mode / job):
        record = dict(job=job, mode=mode, pid=os.getpid(), card=os.environ.get('ROCR_VISIBLE_DEVICES'),
                      started=datetime.now(timezone.utc).isoformat(), status='running')
        write(status, record)
        try:
            worker(root, mode, job, resume)
        except BaseException as exc:
            record.update(status='stopped', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
            emit(f'STOP job={job} {record["error"]}')
            raise
        else:
            record['status'] = 'passed'
        finally:
            write(status, dict(record, finished=datetime.now(timezone.utc).isoformat()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-path', action='store_true')
    parser.add_argument('--job', choices=list(GRAPH))
    args = parser.parse_args()
    root = output()
    if args.output_path:
        print(root)
        return 0
    if sys.platform != 'linux':
        raise RuntimeError('Real experiment workers run only on the Linux server')
    mode, resume = os.environ['MODE'], os.environ['RESUME'] == '1'

    def stop(number, _frame):
        raise InterruptedError(signal.Signals(number).name)

    for n in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(n, stop)
    if args.job:
        run_worker(root, mode, args.job, resume)
        return 0

    def launch(job, card):
        env = dict(os.environ)
        for name in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES'):
            env.pop(name, None)
        if card is not None:
            env['ROCR_VISIBLE_DEVICES'] = card
        return subprocess.Popen([sys.executable, '-B', '-u', '-m', 'gspr_stage2_supervision_validation.runner',
                                 '--job', job], cwd=REPO, env=env, start_new_session=True)

    from .analyze import publish

    with lock(root / '.locks' / mode / 'supervisor'):
        sources()
        task = os.environ['TASK']
        if task == 'all_ready' and settings()['pilot_epochs'] != 3:
            raise ValueError('all_ready only permits the registered three-epoch short training')
        names = plan(task, os.environ.get('VARIANT', ''))
        scope = root / mode
        status_path = scope / 'SCHEDULER_STATUS.json'
        try:
            status = schedule(names, cards_from_env(), launch)
        except BaseException:
            publish(root, mode)
            raise
        write(status_path, dict(task=task, mode=mode, jobs=status))
        publish(root, mode)
        return int(any(status.values()))


if __name__ == '__main__':
    sys.exit(main())
