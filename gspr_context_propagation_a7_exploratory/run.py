"""Explicit exploratory full validation for both A7 weather conditions."""
import argparse
import os
from pathlib import Path
import signal
import sys

from gspr_context_propagation_a7.analyze import REPORTS
from gspr_context_propagation_a7.common import (HERE as A7_SOURCE, MAIN, REPO, identity, lock, read,
                                              require_sha, source_hash, source_identity, write)
from gspr_context_propagation_a7.run import scope, timestamp, verify_fixed


MODE = 'exploratory_full'
HERE = Path(__file__).resolve().parent
LOG_ROOT = Path('/data/new_disk/cjm_logs')
DEFAULT_PILOT = LOG_ROOT / 'gspr_context_propagation_a7_tracefix'
DEFAULT_OUTPUT = LOG_ROOT / 'gspr_context_propagation_a7_exploratory_full'
INPUTS = {'audit', 'model', 'selected', 'checkpoint', 'yaml', 'runtime', 'overlay'}


def separate(out, immutable):
    for root in immutable:
        if out == root or out in root.parents or root in out.parents:
            raise ValueError(f'Exploratory output overlaps an existing experiment or input: {root}')


def locations():
    pilot = Path(os.environ.get('A7_PILOT_ROOT', DEFAULT_PILOT)).expanduser().resolve()
    out = Path(os.environ.get('A7_EXPLORATORY_OUT', DEFAULT_OUTPUT)).expanduser().resolve()
    frozen = [REPO, pilot, LOG_ROOT / 'gspr_context_propagation_a7', DEFAULT_PILOT,
              LOG_ROOT / 'gspr_physical_degradation_a6', LOG_ROOT / 'gspr_physical_degradation_a6_v2']
    for var in ('A6_OUT', 'A7_OUT'):
        if os.environ.get(var):
            frozen.append(Path(os.environ[var]).expanduser())
    separate(out, [p.resolve() for p in frozen])
    return pilot, out


def both_weather_plan(cfg):
    arms = list(MAIN) + [f'A7d_{seed}' for seed in cfg['random_seeds']]
    return {weather: arms.copy() for weather in ('fog', 'snow')}


def verified_pilot(root):
    pilot = root / 'pilot'
    contract = read(pilot / 'CONTRACT.json')
    complete = read(pilot / 'COMPLETE.json')
    request = contract['request']
    if (identity(request) != contract['id'] or request['mode'] != 'pilot'
            or complete['contract'] != contract['id'] or complete['status'] != 'PASSED'):
        raise ValueError('Exploratory full requires the completed A7 Pilot contract')
    hashes = complete['outputs']
    if set(hashes) != {'RESULT_INDEX.json', *REPORTS}:
        raise ValueError('Completed Pilot has an unexpected report inventory')
    for name, expected in hashes.items():
        require_sha(pilot / name, expected)
    decision = read(pilot / 'RESEARCH_DECISION.json')
    if (decision['contract'] != contract['id'] or decision['mode'] != 'pilot'
            or set(decision['by_weather']) != {'fog', 'snow'}):
        raise ValueError('Saved Pilot decision does not match the completed two-weather Pilot')
    preflight = read(root / 'PREFLIGHT_pilot.json')
    if (preflight['status'] != 'PASSED' or preflight['base_id'] != request['base']
            or identity(preflight['evidence']) != request['base']):
        raise ValueError('Saved Pilot environment evidence disagrees with the completed Pilot contract')
    return contract, complete, decision, preflight


def run(pilot_root, out, resume):
    from gspr_context_propagation_a7.dataset_adapter import Dataset
    from gspr_context_propagation_a7.model_adapter import Runtime

    pilot, receipt, decision, preflight = verified_pilot(pilot_root)
    cfg = read(A7_SOURCE / 'config.json')
    source = source_identity()
    if source != preflight['evidence']['source'] or cfg != preflight['evidence']['config']:
        raise ValueError('A7 source or configuration differs from the completed Pilot')
    recorded = preflight['paths']
    bound = {name: Path(recorded[name]).resolve() for name in INPUTS}
    separate(out, bound.values())
    bound['output'] = out
    runtime = Runtime(bound, cfg)
    dataset = Dataset(bound, cfg, runtime.hypes)
    selected, probes, _ = dataset.choose()
    plan = both_weather_plan(cfg)
    request = pilot['request']
    if request['frames'] != selected or request['probes'] != sorted(probes) or request['plan'] != plan:
        raise ValueError('Current inputs do not reproduce the original Pilot frame/condition selection')
    original = dict(source=source, data=dataset.pins, config=cfg, model=runtime.artifacts, model_state=runtime.state,
                    environment=runtime.env, official_modules=runtime.module_audit(), plan='official F frame-order AP')
    if identity(original) != request['base']:
        raise ValueError('Current data, weights or official runtime differ from those verified in the completed Pilot')
    verify_fixed(runtime, dataset, original, bound)

    index = list(range(len(dataset.keys)))
    pilot_decision_sha = receipt['outputs']['RESEARCH_DECISION.json']
    entry_sources = {name: source_hash(HERE / name) for name in ('run.py', 'run_all.sh')}
    protocol = dict(mode=MODE, exploratory=True, weather=list(plan), conditions=plan, frames=len(index),
                    fixed_ground_truth_targets=cfg['fixed_targets'], pilot_frames=len(selected),
                    pilot_root=str(pilot_root), pilot_contract=pilot['id'], pilot_base=request['base'],
                    pilot_decision_sha256=pilot_decision_sha, pilot_decision=decision,
                    entry_sources=entry_sources, input_paths={name: str(bound[name]) for name in sorted(INPUTS)})
    path = out / 'EXPLORATORY_PROTOCOL.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Existing exploratory protocol differs from this request')
    if not path.exists():
        write(path, protocol)
    base = dict(original, exploratory_protocol=identity(protocol))
    print(f'PASS original Pilot and frozen runtime verified; exploratory fog and snow, {len(index)} paired frames', flush=True)
    scope(MODE, base, bound, cfg, runtime, dataset, plan, index,
          probes=set(), resume=resume, pilot_sha=pilot_decision_sha)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-path', action='store_true')
    args = parser.parse_args()
    pilot, out = locations()
    if args.output_path:
        print(out)
        return
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Real A7 inputs and inference must run on the Linux ROCm server')

    def interrupted(sig, _):
        raise InterruptedError(signal.Signals(sig).name)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    with lock(out):
        path = out / 'STATUS_exploratory_full.json'
        if path.exists() and read(path)['status'] == 'RUNNING':
            print('STOP previous exploratory_full: worker exited before writing final status', flush=True)
        status = dict(status='RUNNING', pid=os.getpid(), mode=MODE, start_utc=timestamp())
        write(path, status)
        try:
            run(pilot, out, os.environ['RESUME'] == '1')
        except BaseException as error:
            status.update(status='STOPPED', error_type=type(error).__name__, error=str(error))
            print(f'STOP A7 exploratory_full: {type(error).__name__}: {error}', flush=True)
            raise
        else:
            status['status'] = 'PASSED'
        finally:
            write(path, dict(status, end_utc=timestamp()))


if __name__ == '__main__':
    main()
