"""A1–A5 server entry point with a signed-by-content stage and frame inventory."""
import argparse
from datetime import datetime, timezone
import os
import signal
import sys
import unittest

from .common import ARMS, HERE, config, paths, require_digest, verify_sources
from scorw_diagnostics.core import digest, identity, lock, read, write


REPORTS = set(('FINAL_REPORT.md FINAL_RESULTS.json AP_COMPARISON.csv OBSERVATION_STATE_AUDIT.json '
              'SOURCE_LABEL_AUDIT.json INTERVENTION_COVERAGE.json RANDOM_CONTROL_MATCHING.json '
              'ATTENTION_DIAGNOSTICS.json SCALE_DIAGNOSTICS.json FAILURE_STAGE_REPORT.json '
              'SCENE_COMPARISON.csv FAILURE_CASES.md RESEARCH_DECISION.json RESULT_INDEX.json '
              'OBSERVATION_OPPORTUNITIES_BEFORE_INTERVENTIONS.json').split())


def utc():
    return datetime.now(timezone.utc).isoformat()


def check_complete(root, identifier):
    row = read(root / 'COMPLETE.json')
    if row['status'] != 'PASSED' or row['contract'] != identifier or set(row['outputs']) != REPORTS:
        raise ValueError(f'Completed scope inventory is invalid: {root}')
    for name, sha in row['outputs'].items():
        require_digest(root / name, sha)
    return row


def pilot_gate(output, base):
    folder = output / 'pilot'
    if not (folder / 'COMPLETE.json').is_file():
        raise ValueError('Full requires a completed Pilot in the same A15_OUT')
    contract = read(folder / 'CONTRACT.json')
    request = contract['request']
    if (identity(request) != contract['id'] or request['base'] != base or request['mode'] != 'pilot'
            or request['experiment'] != 'A1-A5'):
        raise ValueError('Completed Pilot has a different frozen source/data/model/engine identity')
    complete = check_complete(folder, contract['id'])
    gate = read(folder / 'RESEARCH_DECISION.json')
    if gate['contract'] != contract['id'] or gate['mode'] != 'pilot':
        raise ValueError('Pilot research decision does not bind the completed run')
    allowed = {w: [k for k in ARMS if gate['weather'][w][k]['passes_full_gate']] for w in ('fog', 'snow')}
    if gate['eligible'] != allowed:
        raise ValueError('Pilot admission list and research decision disagree')
    plan = {w: k for w, k in allowed.items() if k}
    if not plan:
        raise ValueError('Neither Fog nor Snow passed the Pilot research threshold')
    return plan, complete['outputs']['RESEARCH_DECISION.json']


def verify_fixed(runtime, dataset, bound, info):
    runtime.check_state()
    for k, v in (('selected', 'selected_sha256'), ('checkpoint', 'weight_sha256'), ('yaml', 'config_sha256')):
        require_digest(bound[k], runtime.artifacts[v])
    for k, sha in dataset.pins.items():
        require_digest(bound['audit'] / k, sha)
    live = runtime.module_audit()
    if verify_sources() != info['source'] or any(live.get(k) != v for k, v in info['official_modules'].items()):
        raise ValueError('Experiment code or official runtime changed during inference')


def run_scope(runtime, dataset, cfg, bound, info, mode, resume, indices, probes, plan, pilot_sha=None):
    from .analyze import generate
    from .pipeline import execute

    root = bound['output'] / mode
    request = dict(experiment='A1-A5', base=identity(info), mode=mode, indices=indices,
                   scale_probe_indices=sorted(probes), plan=plan, prerequisite_pilot_decision_sha256=pilot_sha)
    contract = dict(request=request, id=identity(request))
    path = root / 'CONTRACT.json'
    if path.exists():
        if not resume or read(path) != contract:
            raise ValueError(f'Existing {mode} requires RESUME=1 and exactly matching input and code')
    elif root.exists() and any(p.name != 'CONTRACT.json.partial' for p in root.iterdir()):
        raise ValueError(f'Nonempty unowned output scope: {root}')
    else:
        write(path, contract)
    old = check_complete(root, contract['id']) if (root / 'COMPLETE.json').exists() else None
    if old:
        index = read(root / 'RESULT_INDEX.json')
        valid_index = {f'{folder}/{i:04d}.json' for folder in ('a0_frames', 'intervention_frames') for i in indices}
        if set(index) != valid_index:
            raise ValueError('Completed per-frame results are incomplete')
        for file, sha in index.items():
            require_digest(root / file, sha)
        for i in indices:
            dataset.frame_input(i)
        verify_fixed(runtime, dataset, bound, info)
        print(f'REUSE {mode}; completed reports and frame receipts verified', flush=True)
        return
    labels = dataset.audit_source(indices, tuple(sorted(plan)))
    label_path = root / 'INPUT_SOURCE_LABELS.json'
    if label_path.exists() and read(label_path) != labels:
        raise ValueError('The source label audit changed on resume')
    write(label_path, labels)
    bind = identity([contract['id'], labels])
    observed, interventions, early, verified = execute(runtime, dataset, cfg, root, bind, indices, probes, plan, labels, mode)
    verify_fixed(runtime, dataset, bound, info)
    decisions = generate(root, mode, cfg, labels, observed, interventions, early, verified)
    decisions['contract'] = contract['id']
    write(root / 'RESEARCH_DECISION.json', decisions)
    index = {f'{folder}/{i:04d}.json': digest(root / folder / f'{i:04d}.json')
             for folder in ('a0_frames', 'intervention_frames') for i in indices}
    write(root / 'RESULT_INDEX.json', index)
    write(root / 'COMPLETE.json', dict(status='PASSED', contract=contract['id'], outputs={n: digest(root / n) for n in sorted(REPORTS)}))
    print(f'PASS {mode} complete {root}', flush=True)


def execute_mode(mode, resume, bound):
    from .dataset_adapter import Dataset, verify_pair
    from .model_adapter import Runtime

    cfg, source = config(), verify_sources()
    tests = unittest.defaultTestLoader.discover(str(HERE / 'tests'))
    run = unittest.TextTestRunner(verbosity=2).run(tests)
    if not run.wasSuccessful() or run.skipped:
        raise ValueError('Frozen server entry requires all synthetic engineering checks to pass')
    runtime = Runtime(bound, cfg)
    dataset = Dataset(bound, cfg, runtime.hypes)
    # AP is imported lazily by scoring. Bind its official implementation before
    # forming an identity shared by preflight, smoke, pilot and full.
    __import__('opencood.utils.eval_utils_opv2v')
    pilot, probes, smoke = dataset.choose()
    if len(pilot) != cfg['scenes'] * cfg['pilot_per_scene'] or len(set(probes)) != cfg['scenes']:
        raise ValueError('Prespecified A7 validation selection differs from expected scope')
    failed_frame = dataset.keys.index(tuple(cfg['trace_regression_frame']))
    smoke = sorted({*smoke, failed_frame})
    dataset.frame_input(smoke[0])
    labels = dataset.audit_source(smoke[:1], ('fog', 'snow'))
    example = {w: dataset.read_labelled(smoke[0], w, labels[w]['verified']) for w in labels}
    for weather in ('fog', 'snow'):
        verify_pair(example['clean'], example[weather])
    info = dict(source=source, data=dataset.pins, cfg=cfg, model=runtime.artifacts, state=runtime.state,
                official_modules=runtime.module_audit(), environment=runtime.env, protocol='F / frame-order AP, fixed Clean GT',
                input_paths={k: str(v) for k, v in bound.items() if k != 'output'})
    output = bound['output']
    write(output / f'PREFLIGHT_{mode}.json', dict(status='PASSED', identity=identity(info), evidence=info,
          physical_device=os.environ['ROCR_VISIBLE_DEVICES'], paired_frame=list(dataset.keys[smoke[0]]),
          pilot_frame_keys=[list(dataset.keys[i]) for i in pilot], probes=[list(dataset.keys[i]) for i in sorted(probes)],
          trace_regression_frame=cfg['trace_regression_frame'],
          real_inference=False, source_label_sample=labels))
    print('PASS official V2X-R environment, frozen B0 and paired validation input', flush=True)
    if mode == 'preflight':
        verify_fixed(runtime, dataset, bound, info)
        return
    plan = {w: list(ARMS) for w in ('fog', 'snow')}
    full = pilot_gate(output, identity(info)) if mode == 'full' else None
    smoke_resume = resume or (mode in ('pilot', 'full') and (output / 'smoke' / 'COMPLETE.json').is_file())
    run_scope(runtime, dataset, cfg, bound, info, 'smoke', smoke_resume, smoke, set(smoke), plan)
    if mode == 'pilot':
        run_scope(runtime, dataset, cfg, bound, info, mode, resume, pilot, probes, plan)
    elif mode == 'full':
        run_scope(runtime, dataset, cfg, bound, info, mode, resume, list(range(len(dataset.keys))), set(), *full)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-path', action='store_true')
    args = parser.parse_args()
    bound = paths()
    if args.output_path:
        print(bound['output'])
        return
    if sys.platform != 'linux':
        raise RuntimeError('Real A1–A5 experiments run on the Linux ROCm server')
    mode, root = os.environ['MODE'], bound['output']

    def interrupted(sig, _):
        raise InterruptedError(signal.Signals(sig).name)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    with lock(root):
        path = root / f'STATUS_{mode}.json'
        if path.exists() and read(path)['status'] == 'RUNNING':
            print(f'STOP previous {mode}: worker exited before writing final status', flush=True)
        status = dict(status='RUNNING', pid=os.getpid(), mode=mode, start_utc=utc())
        write(path, status)
        try:
            execute_mode(mode, os.environ['RESUME'] == '1', bound)
        except BaseException as exc:
            status.update(status='STOPPED', error_type=type(exc).__name__, error=str(exc))
            print(f'STOP {mode}: {type(exc).__name__}: {exc}', flush=True)
            raise
        else:
            status['status'] = 'PASSED'
        finally:
            write(path, dict(status, end_utc=utc()))


if __name__ == '__main__':
    main()
