"""Server launcher. All model/data execution is kept out of the local test suite."""
import argparse
from datetime import datetime, timezone
import os
import signal
import subprocess
import sys

from scorw_diagnostics.core import write

from .common import (EXTRA, HERE, MAIN, REPO, check_digest, config, digest, env_path,
                     identity, read, verify_sources)


def paths(cfg):
    data = env_path('A6_DATASET')
    clean = env_path('A6_CLEAN_ROOT', str(data / 'clean'))
    model = env_path('A6_MODEL_DIR', cfg['model_dir_history'])
    weights = env_path('A6_CHECKPOINT', str(model / 'net_best_validation.pth'))
    model_config = env_path('A6_MODEL_CONFIG', str(model / 'config.yaml'))
    out = env_path('A6_OUT', '/data/new_disk/cjm_logs/gspr_physical_degradation_a6_v2')
    for frozen in (data, clean, REPO):
        if out == frozen or out in frozen.parents or frozen in out.parents:
            raise ValueError(f'A6_OUT must be separate from source, data and weights: {frozen}')
    if any(out == p or out in p.parents for p in (weights, model_config)):
        raise ValueError('A6_OUT cannot contain the frozen model config or checkpoint')
    return data, clean, out


def dataset_protocol(root, cfg):
    path = root / 'DATASET_PROTOCOL.json'
    if not path.exists():
        return dict(historical_dataset_protocol=None, historical_gates=None)
    actual = read(path)['config']['evaluation']
    expected = dict(communication_xy_m=cfg['communication_m'], max_object_range_m=cfg['object_range_m'],
                    gt_pair_tolerance_m=cfg['gt_merge_tolerance_m'], GT_RANGE=cfg['gt_range'])
    if any(actual[key] != v for key, v in expected.items()):
        raise ValueError('Historical D6 fixed-GT protocol differs from the frozen A6 F protocol')
    gates = root / 'VALIDATION_GATES.json'
    if gates.exists() and read(gates)['status'] != 'DATASET_COMPLETE':
        raise ValueError('SCOR-W dataset was not published as complete')
    return dict(historical_dataset_protocol=digest(path), historical_gates=digest(gates) if gates.exists() else None)


def full_variants(root, base_identity):
    from .analyze import REPORTS

    pilot = root / 'pilot'
    if not (pilot / 'COMPLETION.json').is_file():
        raise ValueError('Full requires a completed Pilot with a qualifying result')
    receipt = read(pilot / 'COMPLETION.json')
    contract = read(pilot / 'CONTRACT.json')
    if receipt['contract'] != contract['identity'] or identity(contract['request']) != contract['identity'] or \
            contract['request']['base_identity'] != base_identity or contract['request']['mode'] != 'pilot':
        raise ValueError('Pilot was produced with a different source/data/model/calibration/runtime contract')
    if receipt['status'] != 'PASSED' or not set(REPORTS).issubset(receipt['outputs']):
        raise ValueError('Pilot report set is incomplete')
    for name in REPORTS:
        check_digest(pilot / name, receipt['outputs'][name])
    decision = read(pilot / 'RESEARCH_DECISION.json')
    names = decision['full_variants']
    if decision['contract'] != contract['identity'] or decision['mode'] != 'pilot' or not names or \
            decision['next_action'] != 'RUN_SELECTED_FULL_EXPLICITLY':
        raise ValueError('Pilot did not qualify any condition for full development validation')
    if names != [name for name in MAIN if name in names] or not {'A0', 'Clean'} <= set(names):
        raise ValueError('Invalid selection in pilot decision')
    return names, digest(pilot / 'RESEARCH_DECISION.json')


def verify_unchanged(base, runtime, dataset, train):
    runtime.assert_frozen()
    check_digest(runtime.paths[0], runtime.model_files['model_config_sha256'])
    check_digest(runtime.paths[1], runtime.model_files['checkpoint_sha256'])
    check_digest(dataset.manifest_path, dataset.manifest_sha256)
    check_digest(train.manifest_path, train.manifest_sha256)
    if verify_sources() != base['sources'] or dataset_protocol(dataset.root, dataset.cfg) != base['dataset_protocol']:
        raise ValueError('Source or historical dataset protocol changed during execution')


def scope(root, mode, names, base, runtime, dataset, train, calibration, resume, pilot_hash=None):
    from .analyze import REPORTS, Summary
    from .pipeline import frame_work

    out = root / mode
    frames = dataset.selection(mode)
    feature_keys = dataset.feature_keys(mode)
    extras = []
    for name, needed in zip(EXTRA, ('A6a', 'A6d', 'A6b')):
        if needed in names:
            extras.append(name)
    request = dict(base_identity=identity(base), mode=mode, frames=[list(x) for x in frames],
                   feature_frames=[list(x) for x in sorted(feature_keys)], observations=list(names) + extras,
                   main_experiments=list(names), pilot_decision_sha256=pilot_hash)
    contract_id = identity(request)
    contract = dict(identity=contract_id, request=request)
    contract_path = out / 'CONTRACT.json'
    if contract_path.exists():
        if not resume or read(contract_path) != contract:
            raise ValueError(f'Existing {mode} requires RESUME=1 and identical run contract')
    else:
        if out.exists() and any(p.name != 'CONTRACT.json.partial' for p in out.iterdir()):
            raise ValueError(f'Output scope is nonempty with no A6 contract: {out}')
        write(contract_path, contract)
    completion = out / 'COMPLETION.json'
    previous = read(completion) if completion.exists() else None
    if previous:
        expected = {'RESULT_INDEX.json', 'SMOKE_REPORT.json'} if mode == 'smoke' else set(REPORTS) | {'RESULT_INDEX.json'} | {
            f'{name}/FAILURE_CASES.json' for name in request['observations'] if name != 'A0'}
        if previous['status'] != 'PASSED' or previous['contract'] != contract_id or expected != previous['outputs'].keys():
            raise ValueError(f'Invalid completed scope receipt: {out}')
        for name, sha in previous['outputs'].items():
            check_digest(out / name, sha)
    summary = None if previous or mode == 'smoke' else Summary(dataset.cfg, list(names) + extras)
    index, smoke_rows = [], []
    gt_count = 0
    for i, frame in enumerate(frames, 1):
        scene, stamp = frame
        has_features = frame in feature_keys
        print(f'START {mode} frame {i}/{len(frames)} {scene}/{stamp}', flush=True)
        use = list(names) + (extras if has_features else [])
        shared, results, reused = frame_work(dataset, frame, runtime, out, contract_id, use, has_features,
                                             calibration['uniform_gain'], mode == 'smoke')
        gt_count += len(shared['targets']['ids'])
        index.append(dict(scene=scene, timestamp=stamp, shared_sha256=digest(out / 'frames' / scene / (stamp + '.json')),
                          experiments={name: digest(out / name / 'frames' / scene / (stamp + '.json')) for name in use}))
        if summary is not None:
            summary.add(shared, results)
        if mode == 'smoke':
            smoke_rows.append(dict(scene=scene, timestamp=stamp, active=shared['active'], gt=len(shared['targets']['ids']),
                                   historical_gt_audit=shared['historical_gt_audit'], repeat=results['A0']['smoke_repeat'],
                                   experiments=use))
        print(f'{"REUSE" if reused else "PASS"} {mode} frame {i}/{len(frames)} {scene}/{stamp}', flush=True)
    if not gt_count or (mode == 'full' and gt_count != dataset.cfg['expected_full_gt']):
        raise ValueError(f'Unexpected number of fixed Clean targets in {mode}: {gt_count}')
    verify_unchanged(base, runtime, dataset, train)
    if previous:
        if read(out / 'RESULT_INDEX.json') != index:
            raise ValueError('A previously completed frame receipt changed')
        print(f'PASS {mode} existing completion, all {len(index)} frame receipts verified', flush=True)
        return
    write(out / 'RESULT_INDEX.json', index)
    outputs = ['RESULT_INDEX.json']
    if mode == 'smoke':
        write(out / 'SMOKE_REPORT.json', dict(status='PASSED', scientific_evidence=False, frozen_model_sha256=runtime.initial,
              frame_checks=smoke_rows, checks=['checkpoint strict load', 'point provenance/voxel IDs', 'bounded finite outputs',
                                             'deletion/refill and equal-identity controls', 'exact repeated A0 and hook parity']))
        outputs.append('SMOKE_REPORT.json')
    else:
        print(f'START {mode} summaries and paired scene resampling', flush=True)
        summary.publish(out, mode, calibration, contract_id)
        outputs += list(REPORTS) + [f'{name}/FAILURE_CASES.json' for name in request['observations'] if name != 'A0']
        verify_unchanged(base, runtime, dataset, train)
    write(completion, dict(status='PASSED', contract=contract_id, frames=len(frames), fixed_gt=gt_count,
                           outputs={name: digest(out / name) for name in outputs}))
    print(f'PASS {mode} complete {out}', flush=True)


def execute(mode, resume, cfg, data, clean, out):
    from .dataset_adapter import Dataset, load_cloud
    from .model_adapter import Runtime
    from .pipeline import calibrate

    print('START environment, source and frozen checkpoint checks', flush=True)
    sources = verify_sources()
    protocol = dataset_protocol(data, cfg)
    dataset = Dataset(data, clean, 'validate', cfg)
    train = Dataset(data, clean, 'train', cfg)
    if set(dataset.layouts) & set(train.layouts):
        raise ValueError('Calibration and validation scenes overlap')
    runtime = Runtime(cfg)
    sample = dataset.selection('preflight')[0]
    files, active, ego = dataset.frame_files(sample)
    gt, ids = dataset.fixed_gt(files, active, ego)
    historical_audit = dataset.audit_historical_gt(sample, gt, ids, active)
    load_cloud(files[active[0]])
    calibration = calibrate(train, cfg)
    base = dict(config=cfg, sources=sources, dataset_protocol=protocol, runtime=runtime.environment,
                frozen_model=dict(initial_state_sha256=runtime.initial, **runtime.model_files),
                validate_selection_sha256=dataset.manifest_sha256, calibration=calibration)
    env = dict(status='PASSED', mode=mode, environment=runtime.environment, source_manifest_identity=identity(sources),
               base_identity=identity(base), physical_card=os.environ['ROCR_VISIBLE_DEVICES'], dataset=str(data),
               clean=str(clean), model_config=str(runtime.paths[0]), checkpoint=str(runtime.paths[1]),
               model=base['frozen_model'], sample_frame=list(sample), historical_gt_audit=historical_audit,
               calibration=calibration)
    write(out / f'PREFLIGHT_{mode}.json', env)
    print('PASS environment and data checks', flush=True)
    print('START CPU unit tests', flush=True)
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-v', '-s',
                    str(HERE / 'tests')], check=True, cwd=REPO)
    print('PASS CPU unit tests', flush=True)
    if mode == 'preflight':
        verify_unchanged(base, runtime, dataset, train)
        return
    names, gate = full_variants(out, identity(base)) if mode == 'full' else (list(MAIN), None)
    # Reuse only an exact, verified real-frame Smoke from the same input and model contract.
    smoke_resume = resume or (mode in {'pilot', 'full'} and (out / 'smoke' / 'COMPLETION.json').is_file())
    scope(out, 'smoke', list(MAIN), base, runtime, dataset, train, calibration, smoke_resume)
    if mode != 'smoke':
        scope(out, mode, names, base, runtime, dataset, train, calibration, resume, gate)


def main():
    from scorw_diagnostics.core import lock

    parser = argparse.ArgumentParser()
    parser.add_argument('--check-paths', action='store_true')
    args = parser.parse_args()
    cfg = config()
    data, clean, out = paths(cfg)
    if args.check_paths:
        print(out)
        return
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Real A6 inference is run on the Linux ROCm server')
    mode = os.environ['MODE']
    resume = os.environ['RESUME'] == '1'

    def interrupted(number, _):
        raise InterruptedError(f'Received {signal.Signals(number).name}')

    for name in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(name, interrupted)
    with lock(out):
        status = out / f'STATUS_{mode}.json'
        if status.exists() and read(status)['status'] == 'RUNNING':
            print(f'STOP previous {mode}: process disappeared before writing a final status', flush=True)
        state = dict(mode=mode, status='RUNNING', pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat())
        write(status, state)
        try:
            execute(mode, resume, cfg, data, clean, out)
        except BaseException as error:
            state.update(status='STOPPED', error_type=type(error).__name__, error=str(error))
            print(f'STOP {mode}: {type(error).__name__}: {error}', flush=True)
            raise
        else:
            state['status'] = 'PASSED'
        finally:
            state['finished_utc'] = datetime.now(timezone.utc).isoformat()
            write(status, state)


if __name__ == '__main__':
    main()
