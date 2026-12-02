"""A7 server entry point and verified, frame-atomic resume."""
import argparse
from datetime import datetime, timezone
import os
import signal
import subprocess
import sys

from .common import (HERE, MAIN, REPO, digest, identity, lock, paths, read, receipt,
                     require_sha, source_identity, write)

TRACE_FRAME = ('2024_06_28_18_48_16', '000198')


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def pilot_gate(root, base, cfg):
    from .analyze import REPORTS

    pilot = root / 'pilot'
    contract, completed = read(pilot / 'CONTRACT.json'), read(pilot / 'COMPLETE.json')
    if (identity(contract['request']) != contract['id'] or contract['request']['base'] != base
            or contract['request']['mode'] != 'pilot' or completed['contract'] != contract['id']
            or completed['status'] != 'PASSED'):
        raise ValueError('Full requires the completed Pilot with this exact source/data/model contract')
    name = 'RESEARCH_DECISION.json'
    if set(completed['outputs']) != {'RESULT_INDEX.json', *REPORTS}:
        raise ValueError('Pilot output inventory is incomplete')
    for file, sha in completed['outputs'].items():
        require_sha(pilot / file, sha)
    gate = read(pilot / name)
    if gate['contract'] != contract['id'] or gate['mode'] != 'pilot':
        raise ValueError('Pilot decision identity differs')
    plan = {}
    controls = [f'A7d_{x}' for x in cfg['random_seeds']]
    allowed = list(MAIN) + controls
    for weather in ('fog', 'snow'):
        row = gate['by_weather'][weather]
        if row['eligible']:
            group = row['full_experiments']
            if group != [x for x in allowed if x in group] or not set(['A0', 'A7c', *controls]) <= set(group):
                raise ValueError('Invalid admitted Pilot conditions')
            plan[weather] = group
    if not plan:
        raise ValueError('Neither Fog nor Snow passed the Pilot research threshold')
    return plan, completed['outputs'][name]


def run_frame(output, dataset, runtime, index, contract_id, plan, probe, smoke):
    from .pipeline import clean_check, frame_data, frame_key, weather_frame

    key = frame_key(dataset, index, contract_id)
    name = f'{index:06d}.json'
    path = output / 'frames' / name
    packed = {weather: {} for weather in ('clean', *plan)}
    if path.exists():
        stored = receipt(path, key)
        if stored['result_hashes'].keys() != packed.keys() or set(stored['result_hashes']['clean']) != {'Clean'}:
            raise ValueError(f'Committed weather scope differs: {name}')
        for weather, variants in stored['result_hashes'].items():
            for variant, sha in variants.items():
                target = output / weather / variant / 'frames' / name
                require_sha(target, sha)
                packed[weather][variant] = receipt(target, dict(**key, weather=weather, experiment=variant))
        for w, group in plan.items():
            if not set(group + ['Single_Ego']) <= packed[w].keys():
                raise ValueError(f'Missing committed conditions in {w}/{name}')
        return stored['meta'], packed, digest(path), True

    clean, geo, metadata = frame_data(dataset, index)
    packed['clean']['Clean'], reference = clean_check(dataset, runtime, index, clean, geo, probe, smoke)
    for weather, variants in plan.items():
        packed[weather] = weather_frame(dataset, runtime, index, weather, clean, reference, geo, variants, probe, smoke)
    indices = {}
    for weather, group in packed.items():
        indices[weather] = {}
        for variant, payload in group.items():
            target = output / weather / variant / 'frames' / name
            receipt(target, dict(**key, weather=weather, experiment=variant), payload)
            indices[weather][variant] = digest(target)
    receipt(path, key, dict(meta=metadata, result_hashes=indices))
    return metadata, packed, digest(path), False


def verify_fixed(runtime, dataset, base, bound):
    runtime.check_state()
    for key, sha in (('selected', runtime.artifacts['selected_sha256']), ('checkpoint', runtime.artifacts['weight_sha256']),
                     ('yaml', runtime.artifacts['config_sha256'])):
        require_sha(bound[key], sha)
    for name, sha in dataset.pins.items():
        require_sha(bound['audit'] / name, sha)
    module = runtime.module_audit()
    if source_identity() != base['source'] or any(module[name] != sha for name, sha in base['official_modules'].items()):
        raise ValueError('Frozen source or official native runtime changed during experiment')


def check_failed_trace(runtime, dataset, base, bound, selected, probes):
    from .background_interventions import prepare
    from .pipeline import assert_equal, clean_check, frame_data, frame_key, verify_pair, weather_frame

    index = dataset.keys.index(TRACE_FRAME)
    if index not in selected:
        raise ValueError('Trace check frame is outside the frozen Pilot selection')
    key = frame_key(dataset, index, identity(base))
    probe = index in probes
    print(f'START tracecheck fog/A7a frame={index} {TRACE_FRAME}', flush=True)
    clean, geo, _ = frame_data(dataset, index)
    _, reference = clean_check(dataset, runtime, index, clean, geo, probe, False)
    rows = weather_frame(dataset, runtime, index, 'fog', clean, reference, geo, ('A0', 'A7a'), probe, False)
    fog = dataset.read_frame(index, 'fog')
    verify_pair(clean, fog)
    slots, _, _, _ = prepare(dataset, fog, clean, geo, geo.region(0, dataset.cfg['radius_m']), (0,))
    plain, _ = runtime.infer(dataset, fog, slots, geo, candidate_trace=False)
    assert_equal(rows['A7a'], plain, 'fog/A7a with and without candidate diagnostics')
    verify_fixed(runtime, dataset, base, bound)
    write(bound['output'] / 'TRACECHECK_REPORT.json', dict(status='PASSED', frame=list(TRACE_FRAME), index=index,
          validation=key, unchanged_detections_and_matches=True, detections=len(plain['boxes']),
          traced_targets=len(rows['A7a']['targets'])))
    print(f'PASS tracecheck fog/A7a frame={index}: unchanged detections and matches', flush=True)


def scope(mode, base, bound, cfg, runtime, dataset, plan, indices, probes, resume, pilot_sha=None):
    from .analyze import REPORTS, publish

    output = bound['output'] / mode
    request = dict(base=identity(base), mode=mode, plan=plan, frames=indices, probes=sorted(probes), pilot_sha=pilot_sha)
    contract = dict(id=identity(request), request=request)
    path = output / 'CONTRACT.json'
    if path.exists():
        if not resume or read(path) != contract:
            raise ValueError(f'Existing {mode} requires RESUME=1 and identical source/data/model/frame contract')
    else:
        if output.exists() and any(p.name != 'CONTRACT.json.partial' for p in output.iterdir()):
            raise ValueError(f'Unexpected nonempty result scope: {output}')
        write(path, contract)
    complete = output / 'COMPLETE.json'
    expected = {'RESULT_INDEX.json', 'SMOKE_REPORT.json'} if mode == 'smoke' else {'RESULT_INDEX.json', *REPORTS}
    if complete.exists():
        old = read(complete)
        if old['status'] != 'PASSED' or old['contract'] != contract['id'] or set(old['outputs']) != expected:
            raise ValueError(f'Completed {mode} receipt is incompatible')
        for name, sha in old['outputs'].items():
            require_sha(output / name, sha)
    else:
        old = None
    clean, weather, evidence = [], {w: [] for w in plan}, []
    smokes = []
    for pos, index in enumerate(indices, 1):
        frame = list(dataset.keys[index])
        print(f'START {mode} {pos}/{len(indices)} {frame}', flush=True)
        meta, results, checksum, reused = run_frame(output, dataset, runtime, index, contract['id'], plan,
                                                     index in probes, mode == 'smoke')
        evidence.append(dict(frame=frame, index=index, sha256=checksum))
        if mode == 'smoke':
            smokes.append(dict(frame=frame, meta=meta, clean_identity=results['clean']['Clean']['clean_same_condition_exact'],
                  clean_baseline=results['clean']['Clean']['smoke'],
                  baseline={w: dict(results[w]['A0']['smoke'],
                                    evaluated_variants=[k for k in results[w] if k != 'A0']) for w in plan}))
        elif not old:
            clean.append(dict(frame=frame, result=results['clean'], meta=meta))
            for w in plan:
                weather[w].append(dict(frame=frame, result=results[w]))
        print(f'{"REUSE" if reused else "PASS"} {mode} {pos}/{len(indices)} {frame}', flush=True)
    verify_fixed(runtime, dataset, base, bound)
    if old:
        if read(output / 'RESULT_INDEX.json') != evidence:
            raise ValueError('Completed scope frame receipt changed')
        print(f'PASS verified {mode} completion', flush=True)
        return
    write(output / 'RESULT_INDEX.json', evidence)
    if mode == 'smoke':
        write(output / 'SMOKE_REPORT.json', dict(status='PASSED', scientific_result=False, fixed_model=runtime.artifacts,
              detector_state=runtime.state, frames=smokes))
    else:
        print(f'START {mode} scored report publication', flush=True)
        publish(output, clean, weather, cfg, contract['id'], mode)
        verify_fixed(runtime, dataset, base, bound)
    write(complete, dict(status='PASSED', contract=contract['id'], outputs={n: digest(output / n) for n in sorted(expected)}))
    print(f'PASS {mode} reports committed: {output}', flush=True)


def execute(mode, resume, bound):
    from .dataset_adapter import Dataset
    from .model_adapter import Runtime
    from .pipeline import frame_data, verify_pair

    cfg = read(HERE / 'config.json')
    source = source_identity()
    runtime = Runtime(bound, cfg)
    dataset = Dataset(bound, cfg, runtime.hypes)
    selected, test, smoke = dataset.choose()
    dataset.frame_input(smoke[0])
    clean, _, _ = frame_data(dataset, smoke[0])
    for w in ('fog', 'snow'):
        verify_pair(clean, dataset.read_frame(smoke[0], w))
    base = dict(source=source, data=dataset.pins, config=cfg, model=runtime.artifacts, model_state=runtime.state,
                environment=runtime.env, official_modules=runtime.module_audit(), plan='official F frame-order AP')
    output = bound['output']
    write(output / f'PREFLIGHT_{mode}.json', dict(status='PASSED', base_id=identity(base), evidence=base,
          physical_device=os.environ['ROCR_VISIBLE_DEVICES'], paths={k: str(v) for k, v in bound.items()},
          paired_sample=list(dataset.keys[smoke[0]]), planned_pilot=[list(dataset.keys[i]) for i in selected],
          mechanism_examples=[list(dataset.keys[i]) for i in sorted(test)]))
    print('PASS official environment, model, paired data and fixed GT', flush=True)
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-v', '-s', str(HERE / 'tests')], cwd=REPO, check=True)
    print('PASS synthetic CPU unit tests', flush=True)
    if mode == 'preflight':
        verify_fixed(runtime, dataset, base, bound)
        return
    if mode == 'tracecheck':
        check_failed_trace(runtime, dataset, base, bound, selected, test)
        return
    setup = list(MAIN) + [f'A7d_{seed}' for seed in cfg['random_seeds']]
    plan = {w: setup for w in ('fog', 'snow')}
    full = pilot_gate(output, identity(base), cfg) if mode == 'full' else None
    smoke_resume = resume or (mode in ('pilot', 'full') and (output / 'smoke' / 'COMPLETE.json').is_file())
    scope('smoke', base, bound, cfg, runtime, dataset, plan, smoke, set(smoke), smoke_resume)
    if mode == 'pilot':
        scope(mode, base, bound, cfg, runtime, dataset, plan, selected, test, resume)
    elif mode == 'full':
        scope(mode, base, bound, cfg, runtime, dataset, full[0], list(range(len(dataset.keys))), set(), resume, full[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-path', action='store_true')
    args = parser.parse_args()
    bound = paths()
    if args.output_path:
        print(bound['output'])
        return
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Real A7 inputs and inference are verified on the Linux ROCm server')
    mode = os.environ['MODE']
    root = bound['output']
    def interrupted(sig, _):
        raise InterruptedError(signal.Signals(sig).name)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    with lock(root):
        status_path = root / f'STATUS_{mode}.json'
        if status_path.exists() and read(status_path)['status'] == 'RUNNING':
            print(f'STOP previous {mode}: worker exited before writing final status', flush=True)
        status = dict(status='RUNNING', pid=os.getpid(), mode=mode, start_utc=timestamp())
        write(status_path, status)
        try:
            execute(mode, os.environ['RESUME'] == '1', bound)
        except BaseException as error:
            status.update(status='STOPPED', error_type=type(error).__name__, error=str(error))
            print(f'STOP {mode}: {type(error).__name__}: {error}', flush=True)
            raise
        else:
            status['status'] = 'PASSED'
        finally:
            write(status_path, dict(status, end_utc=timestamp()))


if __name__ == '__main__':
    main()
