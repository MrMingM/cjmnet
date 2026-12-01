"""A separate output namespace and a content-bound run contract."""
import os
from pathlib import Path

from .reference.common import FROZEN_BASE, REPO, source_hash
from scorw_diagnostics.core import digest, identity, read

HERE = Path(__file__).resolve().parent
ARMS = {'A1': 'V', 'A2': 'KV', 'A3': 'Q'}


def config():
    return read(HERE / 'config.json')


def paths():
    def path(key, default):
        return Path(os.environ.get(key, default)).expanduser().resolve()
    audit = path('A15_GT_AUDIT', '/data/cjm/datasets/logs/v2xr-official-gt-audit-v1')
    model = path('A15_MODEL_DIR', FROZEN_BASE)
    cfg = config()
    result = dict(audit=audit, model=model, overlay=path('A15_DATASET', audit / 'data_view/validate'),
        runtime=path('A15_RUNTIME', '/data/cjm/datasets/v2xr-official-runtime-v1'),
        selected=path('A15_SELECTED', model / 'selected.json'),
        checkpoint=path('A15_CHECKPOINT', model / 'epochs/19' / f"checkpoint_{cfg['weight_sha256']}.pth"),
        yaml=path('A15_MODEL_CONFIG', '/data/cjm/datasets/logs/v2xr-official-attfuse-model-v1/config.yaml'),
        output=path('A15_OUT', '/data/new_disk/cjm_logs/gspr_fusion_interference_a1a5_v3'))
    out = result['output']
    others = [path(f'A{i}_OUT', f'/data/new_disk/cjm_logs/{name}') for i, name in (
        (6, 'gspr_physical_degradation_a6_v2'), (7, 'gspr_context_propagation_a7'))]
    others.extend(root / name for root in (Path('/home/cjm/cjm_logs'), Path('/data/new_disk/cjm_logs'))
                  for name in ('gspr_physical_degradation_a6', 'gspr_physical_degradation_a6_v2', 'gspr_context_propagation_a7'))
    for frozen in [REPO, audit, model, result['overlay'], result['runtime'], *others]:
        frozen = frozen.resolve()
        if out == frozen or out in frozen.parents or frozen in out.parents:
            raise ValueError(f'A15_OUT overlaps a frozen input or another experiment: {frozen}')
    if any(out in result[k].parents or out == result[k] for k in ('selected', 'checkpoint', 'yaml')):
        raise ValueError('A15_OUT contains a frozen model artifact')
    for mode in ('smoke', 'pilot', 'full'):
        record = out / mode / 'CONTRACT.json'
        if record.is_file() and read(record).get('request', {}).get('experiment') != 'A1-A5':
            raise ValueError(f'Output is already used by a different experiment: {record}')
    return result


def verify_sources():
    pins = read(HERE / 'SOURCE_SHA256.json')
    names = {p.relative_to(REPO).as_posix() for p in HERE.rglob('*') if p.is_file()
             and p.suffix in {'.py', '.json', '.md', '.sh'} and p.name != 'SOURCE_SHA256.json'}
    if names != pins['files'].keys():
        raise ValueError('Incomplete or unexpected A1–A5 delivery source inventory')
    for rel, expected in pins['files'].items():
        require_digest(REPO / rel, expected)
    for rel, expected in pins['dependencies'].items():
        if source_hash(REPO / rel) != expected:
            raise ValueError(f'Shared source SHA-256 differs: {rel}')
    return identity(pins)


def require_digest(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Artifact SHA-256 differs: {path}')


def names_for(operator, cfg):
    return [operator, *(f'A4_{operator}_{seed}' for seed in cfg['random_seeds']),
            f'A5_{operator}_matched', f'A5_{operator}_full']
