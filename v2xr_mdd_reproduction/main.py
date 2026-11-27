"""R1-Fair only. Launch smoke explicitly and require its evidence for training."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / p) for p in ('v2xr_lidar_radar_baseline', 'v2xr_official_repro',
                                       'v2xr_protocol_audit', 'v2xr_weather_l012')]
sys.path.append(str(REPO))

from common import atomic_json, identity, lock, server_only, sha256
from runtime import EMPTY_POLICY, RUNTIME

sys.path.insert(0, str(RUNTIME))

from v2xr_mdd_reproduction.acceptance import audit_sources, bind, configure, device_preflight, map_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'formal'))
    args = parser.parse_args()
    server_only()
    root = Path(os.environ['R1_OUTPUT'])
    with lock(root / '.lock'):
        stage = 'preflight'
        try:
            finished = root / 'COMPLETE.json'
            if args.mode == 'formal' and finished.is_file():
                from common import read_json

                record = read_json(finished)
                if any(sha256(root / key) != value for key, value in record['artifacts'].items()):
                    raise ValueError('Completed formal report artifacts were changed')
                print(f'Already complete: {root}', flush=True)
                return
            if EMPTY_POLICY != 'zero':
                raise ValueError('R1 requires the LR0 real empty-slot policy')
            if args.mode == 'formal' and not (root / 'SMOKE.json').is_file():
                raise ValueError('Run the smoke mode successfully before formal training')
            device_preflight(root)
            pinned, data, inherited = audit_sources(root)
            cfg, recipe = configure(root)
            import opencood
            if not Path(opencood.__file__).is_relative_to(RUNTIME):
                raise RuntimeError('Imported a different OpenCOOD tree')
            device = map_device()
            atomic_json(root / 'DEVICE_LATEST.json', device)
            print('GPU MAPPING', device, flush=True)
            for name in ('OFFICIAL_SOURCE_AUDIT.md', 'CONFIG_COMPARISON.md'):
                dest = root / name
                if dest.exists() and sha256(dest) != sha256(HERE / name):
                    raise ValueError(f'Changed report reference: {name}')
                if not dest.exists():
                    shutil.copyfile(HERE / name, dest)
            sources = ('acceptance.py', 'main.py', 'data.py', 'model.py', 'evaluation.py',
                       'smoke.py', 'training.py', 'run_all.sh')
            contract = dict(official=pinned, baseline=inherited, recipe=recipe,
                            config_sha256=sha256(cfg), runtime_device={k: v for k, v in device.items()
                                                                      if k != 'process_pid'},
                            source={p: sha256(HERE / p) for p in sources}, from_scratch=True,
                            python_hash_seed=os.environ['PYTHONHASHSEED'],
                            sampling='LR0 nonpersistent workers; epoch boundary global CPU RNG',
                            inference_seed_policy='sha256 of noise seed plus scene/timestamp; fixed worker seed; '
                                                  'same across weather')
            bind(root / 'CONTRACT.json', contract)
            identifier = identity(contract)
            from v2xr_mdd_reproduction.smoke import smoke, verify_smoke

            stage = args.mode
            if args.mode == 'smoke':
                smoke(root, cfg, identifier, data)
                print(f'SMOKE COMPLETE {root}', flush=True)
            else:
                evidence = verify_smoke(root, identifier)
                from v2xr_mdd_reproduction.formal import formal

                formal(root, cfg, identifier, evidence)
                print(f'COMPLETE R1-Fair {root}', flush=True)
            previous_failure = root / 'FAILURE.json'
            if previous_failure.is_file():
                previous_failure.rename(root / f'FAILURE.resolved.{os.getpid()}.json')
        except Exception:
            atomic_json(root / 'FAILURE.json', dict(status='failed', stage=stage, trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
