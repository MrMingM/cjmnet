"""Run independently locked Stage 1 tasks on the server."""
import argparse
from datetime import datetime, timezone
import os
import signal
import sys

from .common import (a7_pilot, check_digest, checked_complete, code_identity, config,
                     frame_scope, identity, lock, output_path, path, read, separate, write)
from .integrated import update


def p0_run(root, code, resume):
    from .p0_report_audit import contract_for, run

    pilot, folder = a7_pilot(), root / 'p0'
    bound = contract_for(pilot, code)
    contract = folder / 'CONTRACT.json'
    if contract.exists() and (not resume or read(contract) != bound):
        raise ValueError('Existing P0 requires RESUME=1 and an identical A7 report contract')
    if (folder / 'COMPLETE.json').exists():
        checked_complete(folder, bound['id'])
        print(f'REUSE verified P0 audit {folder}', flush=True)
        return
    if not contract.exists() and folder.exists() and any(p.name != 'CONTRACT.json.partial' for p in folder.iterdir()):
        raise ValueError(f'Unowned P0 result folder: {folder}')
    write(contract, bound)
    hashes = run(pilot, folder)
    if contract_for(pilot, code_identity()) != bound:
        raise ValueError('A7 reports or Stage 1 code changed while P0 was reading')
    write(folder / 'COMPLETE.json', dict(status='PASSED', contract=bound['id'], outputs=hashes))


def v2xr_run(root, cfg, code, mode, resume, task):
    from gspr_context_propagation_a7.common import HERE as A7, paths, source_identity
    from gspr_context_propagation_a7.model_adapter import Runtime
    from gspr_context_propagation_a7.run import TRACE_FRAME, verify_fixed

    from .v2xr_joint.analyze import publish
    from .v2xr_joint.dataset_adapter import Dataset
    from .v2xr_joint.pipeline import frame
    from .v2xr_joint.shared_frames import wait_for_p1

    bound, native = paths(), read(A7 / 'config.json')
    separate(root, [value for key, value in bound.items() if key != 'output'])
    runtime = Runtime(bound, native)
    dataset = Dataset(bound, native, runtime.hypes)
    __import__('opencood.utils.eval_utils_opv2v')
    pilot, _, smoke = dataset.choose()
    smoke = sorted({*smoke, dataset.keys.index(TRACE_FRAME)})
    if len(pilot) != 180 or len(dataset.scenes) != 6:
        raise ValueError('A7 validation frame selection differs')
    probes = dataset.probes(pilot, cfg['v2xr_probes_per_scene'])
    if len(probes) != 30:
        raise ValueError('Expected exactly five frozen V2X-R probes per scene')
    lookup = {key: index for index, key in enumerate(dataset.keys)}
    original = dict(source=source_identity(), official_modules=runtime.module_audit())
    base = dict(code=code, config=cfg, native_config=native, native=original, model=runtime.artifacts,
                runtime=runtime.env, state=runtime.state, fixed_gt=dataset.pins,
                paths={k: str(v) for k, v in bound.items() if k != 'output'},
                training='B0 Clean 4/7, Fog 3/7, per-vehicle; no Snow or point weather-label supervision')
    home = root / 'v2xr'
    task_home = home if task == 'v2xr' else home / task

    def verify():
        verify_fixed(runtime, dataset, original, bound)
        if code_identity() != code:
            raise ValueError('Stage 1 code changed during V2X-R evaluation')

    def scope(phase, indices, samples, weathers, reuse, parent=None):
        labels = dataset.audit_source(indices, weathers)
        stage = task_home / phase
        frames = [dataset.keys[i] for i in indices]
        positions = {key: position for position, key in enumerate(frames, 1)}
        request = dict(task=task, mode=phase, base=base, frames=[list(key) for key in frames],
                       probes=[list(dataset.keys[i]) for i in sorted(samples)], weather=list(weathers),
                       source_labels=labels, prerequisite=parent)
        signed = identity(request)
        owner_request = dict(request, task='p1')
        write(task_home / f'PREFLIGHT_{phase}.json', dict(contract=signed, request=request))

        def infer(key, assets):
            def shared():
                return wait_for_p1(root, home / 'p1' / phase, owner_request, positions[key], key, assets)

            return frame(runtime, dataset, lookup[key], labels, cfg, weathers, lookup[key] in samples,
                         phase == 'smoke', phase == 'peer', task=task, shared=shared if task == 'p2' else None)

        def reports(rows):
            names = publish(stage, rows, labels, cfg, phase, signed, task)
            if task == 'p2':
                index = {f'{i:04d}.json': row['shared_p1_frame_sha256'] for i, row in enumerate(rows, 1)}
                name = 'P2_SHARED_BASELINE.json'
                write(stage / name, dict(p1_contract=identity(owner_request), frames=index))
                return (*names, name)
            return names

        frame_scope(stage, request, frames, lambda key: dataset.frame_input(lookup[key]), infer, reports, verify, reuse)

    weathers = ('fog', 'snow')
    if mode == 'peer':
        folder = task_home / 'pilot'
        results = checked_complete(folder)
        if read(folder / 'CONTRACT.json')['request']['base'] != base:
            raise ValueError('Peer extension requires the same signed V2X-R Pilot')
        research = read(folder / 'RESEARCH_DECISION.json')
        eligible = tuple(w for w in weathers if research['weather'][w]['peer_extension_eligible'])
        if not eligible:
            raise ValueError('No weather passed the predeclared 30-frame V7 peer gate')
        scope(mode, pilot, set(), eligible, resume, results['outputs']['RESEARCH_DECISION.json'])
        return
    scope('smoke', smoke, set(smoke), weathers, resume or (mode == 'pilot' and (task_home / 'smoke/COMPLETE.json').exists()))
    if mode == 'pilot':
        scope('pilot', pilot, probes, weathers, resume)


def a6_history(home, native_frames):
    from gspr_physical_degradation_a6.common import load_receipt

    pilot = home / 'pilot'
    if not (pilot / 'COMPLETION.json').exists():
        return dict(status='unavailable', note='The fixed 30-frame probe is still specified')
    contract, stop = (read(pilot / x) for x in ('CONTRACT.json', 'COMPLETION.json'))
    if (stop['status'] != 'PASSED' or stop['contract'] != contract['identity'] or
            identity(contract['request']) != stop['contract'] or contract['request']['mode'] != 'pilot'):
        raise ValueError('Historical A6 diagnostic report is not bound to its original Pilot')
    if contract['request']['frames'] != [list(x) for x in native_frames]:
        raise ValueError('Historical A6 Pilot frame selection differs from P3')
    name = 'FEATURE_DIAGNOSTICS.json'
    expected = stop['outputs'][name]
    check_digest(pilot / name, expected)
    report = read(pilot / name)
    index_name = 'RESULT_INDEX.json'
    check_digest(pilot / index_name, stop['outputs'][index_name])
    index = {(r['scene'], r['timestamp']): r for r in read(pilot / index_name)}
    if list(index) != list(native_frames):
        raise ValueError('A6 result index is missing or out of order')
    previous_probe = []
    for scene, stamp in contract['request']['feature_frames']:
        measures = {}
        stored = index[scene, stamp]
        for arm in ('A0', 'A6a', 'A6d', 'A6b', 'A6a_frozen_gspr', 'A6d_frozen_gspr', 'A6b_fixed_slots'):
            if arm not in stored['experiments']:
                continue
            folder = pilot / arm / 'frames' / scene / f'{stamp}.json'
            check_digest(folder, stored['experiments'][arm])
            row_key = read(folder)['key']
            if row_key['frame'] != [scene, stamp] or row_key['contract'] != stop['contract'] or row_key['experiment'] != arm:
                raise ValueError('Original A6 probe receipt frame or experimental condition differs')
            row = load_receipt(folder, row_key)
            measures[arm] = {k: row['matches']['0.7'][k] for k in ('TP', 'FP', 'FN')}
        previous_probe.append(dict(frame=[scene, stamp], arms=measures))
    return dict(status='verified_report', source=stop['contract'], probe_AP=report.get('feature_frame_ap70', {}),
                attribution=report.get('feature_frame_attribution', {}), report_sha256=expected, probe_frames=previous_probe,
                inference_cache_reused=False)


def scorw_run(root, cfg, code, mode, resume):
    from gspr_physical_degradation_a6.common import config as a6_config, evenly, verify_sources
    from gspr_physical_degradation_a6.dataset_adapter import Dataset
    from gspr_physical_degradation_a6.model_adapter import Runtime
    from gspr_physical_degradation_a6.run import dataset_protocol

    from .scorw_geometry.analyze import publish
    from .scorw_geometry.intensity_controls import calibrate
    from .scorw_geometry.pipeline import frame

    native = a6_config()
    home = path('P3_A6_ROOT', '/home/cjm/cjm_logs/gspr_physical_degradation_a6_v2')
    prior = home / 'PREFLIGHT_pilot.json'
    evidence = read(prior) if prior.exists() else {}
    data = path('P3_SCORW_DATASET', os.environ.get('A6_DATASET') or evidence.get('dataset') or '/data/cjm/datasets/scorw-fog-v1-coveragefix')
    if not (data / 'manifests/VALIDATE_SELECTION.json').is_file():
        raise ValueError('Set P3_SCORW_DATASET to the same SCOR-W-Fog root used by A6')
    clean = path('P3_SCORW_CLEAN', os.environ.get('A6_CLEAN_ROOT') or evidence.get('clean') or data / 'clean')
    model = path('P3_MODEL_DIR', os.environ.get('A6_MODEL_DIR', native['model_dir_history']))
    checkpoint = path('P3_CHECKPOINT', os.environ.get('A6_CHECKPOINT') or evidence.get('checkpoint') or model / 'net_best_validation.pth')
    model_config = path('P3_MODEL_CONFIG', os.environ.get('A6_MODEL_CONFIG') or evidence.get('model_config') or model / 'config.yaml')
    separate(root, [data, clean, model, checkpoint, model_config, home])
    os.environ.update(A6_MODEL_DIR=str(model), A6_CHECKPOINT=str(checkpoint), A6_MODEL_CONFIG=str(model_config))
    sources = verify_sources()
    runtime = Runtime(native)
    if evidence.get('model') and any(runtime.model_files[k] != evidence['model'][k] for k in runtime.model_files):
        raise ValueError('SCOR-W checkpoint or model config differs from A6 Pilot')
    protocol = dataset_protocol(data, native)
    val, train = (Dataset(data, clean, split, native) for split in ('validate', 'train'))
    if set(val.layouts) & set(train.layouts):
        raise ValueError('SCOR-W validation and optical calibration scenes overlap')
    pilot = val.selection('pilot')
    if len(pilot) != 270 or len(val.layouts) != 9:
        raise ValueError('P3 requires the fixed 270 A6 Pilot frames')
    probe_total = cfg['scorw_probes']
    by_scene = dict.fromkeys(val.layouts)
    for i, scene in enumerate(by_scene):
        by_scene[scene] = evenly([key for key in pilot if key[0] == scene], probe_total//len(by_scene) + (i < probe_total%len(by_scene)))
    probes = {key for items in by_scene.values() for key in items}
    if len(probes) != probe_total:
        raise ValueError('Wrong fixed SCOR-W probe count')
    history = a6_history(home, pilot)
    calibration = calibrate(train, runtime, native, cfg)
    base = dict(code=code, config=cfg, source=identity(sources), a6_config=native, model=runtime.model_files,
        model_state=runtime.initial, environment=runtime.environment, dataset_protocol=protocol, data=str(data), clean=str(clean),
        val_manifest=val.manifest_sha256, train_manifest=train.manifest_sha256, calibration=identity(calibration), history=history)

    def verify():
        runtime.assert_frozen()
        if code_identity() != code or verify_sources() != sources or dataset_protocol(data, native) != protocol:
            raise ValueError('Frozen SCOR-W source or protocol changed')
        for obj in (val, train):
            check_digest(obj.manifest_path, obj.manifest_sha256)
        check_digest(runtime.paths[0], runtime.model_files['model_config_sha256'])
        check_digest(runtime.paths[1], runtime.model_files['checkpoint_sha256'])
        for record in calibration['calibration_assets']:
            live = train.files(tuple(record['frame']), record['cav'], metadata=False, clouds=True)
            if live.hashes != record['hashes']:
                raise ValueError('Frozen Train calibration input changed')

    def scope(phase, frames, samples, reuse):
        stage = root / 'scorw' / phase
        request = dict(task='scorw', mode=phase, base=base, frames=[list(x) for x in frames], probes=[list(x) for x in sorted(samples)])
        write(root / 'scorw' / f'PREFLIGHT_{phase}.json', dict(contract=identity(request), request=request))
        active_input = {}

        def assets(key):
            active_input.clear()
            files, active, ego = val.frame_files(key)
            active_input[key] = (files, active, ego)
            return dict(files={cav: f.hashes for cav, f in files.items()}, active=active, ego_pose=ego)

        frame_scope(stage, request, frames, assets,
                    lambda key, _: frame(runtime, val, key, active_input.pop(key), calibration, cfg, key in samples, phase == 'smoke'),
                    lambda rows: publish(stage, rows, calibration, history, cfg, phase, identity(request)), verify, reuse)

    smoke = val.selection('smoke')
    scope('smoke', smoke, set(smoke), resume or (mode == 'pilot' and (root / 'scorw/smoke/COMPLETE.json').exists()))
    if mode == 'pilot':
        scope('pilot', pilot, probes, resume)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-path', action='store_true')
    args = parser.parse_args()
    root = output_path()
    if args.output_path:
        print(root)
        return
    if sys.platform != 'linux':
        raise RuntimeError('Run actual audit and inference on the Linux server')
    task, mode, resume = os.environ['TASK'], os.environ['MODE'], os.environ['RESUME'] == '1'

    def interrupted(number, _):
        raise InterruptedError(signal.Signals(number).name)

    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, interrupted)
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / '.task_locks' / task):
        status_path = root / f'STATUS_{task}_{mode}.json'
        if status_path.exists() and read(status_path)['status'] == 'RUNNING':
            print(f'STOP previous {task}/{mode}: interrupted before final status', flush=True)
        state = dict(task=task, mode=mode, pid=os.getpid(), status='RUNNING', start=datetime.now(timezone.utc).isoformat())
        write(status_path, state)
        try:
            cfg, code = config(), code_identity()
            update(root)
            if task == 'p0':
                p0_run(root, code, resume)
            elif task in ('v2xr', 'p1', 'p2'):
                v2xr_run(root, cfg, code, mode, resume, task)
            elif task == 'scorw':
                scorw_run(root, cfg, code, mode, resume)
            elif task != 'report':
                raise ValueError(f'Unknown task: {task}')
            update(root)
        except BaseException as exc:
            state.update(status='STOPPED', error=f'{type(exc).__name__}: {exc}')
            print(f'STOP {task}/{mode}: {state["error"]}', flush=True)
            raise
        else:
            state['status'] = 'PASSED'
        finally:
            write(status_path, dict(state, finished=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
