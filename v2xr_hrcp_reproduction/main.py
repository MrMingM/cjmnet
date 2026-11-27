"""Source-bound entry point for the HaiGuang card 4 experiment."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / p) for p in ('v2xr_lidar_radar_baseline', 'v2xr_official_repro',
                                       'v2xr_protocol_audit', 'v2xr_weather_l012')]
sys.path.append(str(REPO))

from common import atomic_json, identity, lock, read_json, server_only, sha256
from runtime import EMPTY_POLICY, RUNTIME

sys.path.insert(0, str(RUNTIME))

from v2xr_fusion_pot.device import PHYSICAL_PCI, map_device, pre_device
from v2xr_mdd_reproduction.acceptance import audit_sources, bind


def device(root):
    observed = pre_device()
    if shutil.disk_usage(root).free < 16 * 2**30:
        raise RuntimeError('Need at least 16 GiB of free output disk space')
    identified = map_device()
    records = subprocess.check_output(['rocm-smi', '--showpids'], text=True).lower()
    match = re.search(rf'(?m)^pid: {os.getpid()}\s*\n(.*?)(?=\npid:|\Z)', records, re.S)
    if match is None or PHYSICAL_PCI not in match.group(1):
        raise RuntimeError('The HRCP process was not confirmed on physical card 4')
    atomic_json(root / 'DEVICE_LATEST.json', dict(identified, pid=os.getpid(), startup_card=observed))
    return identified


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'all'))
    mode = parser.parse_args().mode
    server_only()
    root = Path(os.environ['HRCP_OUTPUT'])
    with lock(root / '.lock'):
        stage = 'preflight'
        try:
            complete = root / 'COMPLETE.json'
            if complete.is_file():
                if any(sha256(root / p) != digest for p, digest in read_json(complete)['artifacts'].items()):
                    raise ValueError('Completed HRCP artifacts changed')
                print(f'HRCP already complete: {root}', flush=True)
                return
            if EMPTY_POLICY != 'zero':
                raise ValueError('HRCP requires authentic empty sensor inputs')
            hardware = device(root)
            print(f'HRCP GPU {hardware}', flush=True)
            from v2xr_hrcp_reproduction.experiment import R0, finish, reference, run_training

            _, _, frozen = audit_sources(root)
            references = reference()
            config = root / 'config.yaml'
            if not config.exists():
                shutil.copyfile(R0 / 'config.yaml', config)
            if sha256(config) != frozen['lr0']['config.yaml']:
                raise ValueError('Effective HRCP training options differ from LR0')
            sources = [p for p in HERE.iterdir() if p.suffix in ('.py', '.sh')]
            sources.extend([HERE / 'INDEPENDENT_PROTOCOL.md', HERE / 'PAPER_IMPLEMENTATION_SPEC.md',
                            REPO / 'v2xr_mdd_reproduction/acceptance.py', REPO / 'v2xr_mdd_reproduction/data.py',
                            REPO / 'v2xr_mdd_reproduction/model.py', REPO / 'v2xr_mdd_reproduction/evaluation.py',
                            REPO / 'v2xr_fusion_interaction/compare_paired.py', REPO / 'v2xr_fusion_pot/device.py'])
            contract = dict(experiment='HRCP-Independent v1', baseline=frozen,
                            source={p.relative_to(REPO).as_posix(): sha256(p) for p in sorted(sources)},
                            r1_final_sha256=references['R1']['final_sha256'], physical_device=hardware,
                            config_sha256=sha256(config), hash_seed=os.environ['PYTHONHASHSEED'])
            bind(root / 'CONTRACT.json', contract)
            protocol = root / 'INDEPENDENT_PROTOCOL.md'
            if not protocol.exists():
                shutil.copyfile(HERE / protocol.name, protocol)
            if sha256(protocol) != sha256(HERE / protocol.name):
                raise ValueError('Frozen experiment protocol was changed')
            identifier = identity(contract)
            stage = 'training_and_acceptance'
            rows = run_training(root, config, identifier, mode == 'smoke')
            if rows is not None:
                stage = 'formal_comparison'
                finish(root, config, identifier, rows, references)
                print(f'HRCP COMPLETE {root}', flush=True)
            failure = root / 'FAILURE.json'
            if failure.is_file():
                failure.rename(root / f'FAILURE.resolved.{os.getpid()}.json')
        except Exception:
            atomic_json(root / 'FAILURE.json', dict(status='failed', stage=stage, trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
