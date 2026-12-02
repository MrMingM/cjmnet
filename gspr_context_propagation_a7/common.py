"""Content contracts and atomic frame receipts; replay needs no Git metadata."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

from scorw_diagnostics.core import digest, identity, lock, read, text, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEATHER = {'clean': '', 'fog': '_fog_0.060', 'snow': '_snow_2.5_2.0'}
MAIN = ('A0', 'A7a', 'A7b', 'A7c')
FROZEN_BASE = '/data/cjm/datasets/logs/gspr-repe-rocm-20261025-v4/B0'


def paths():
    def path(key, default):
        return Path(os.environ.get(key, default)).expanduser().resolve()
    audit = path('A7_GT_AUDIT', '/data/cjm/datasets/logs/v2xr-official-gt-audit-v1')
    model = path('A7_MODEL_DIR', FROZEN_BASE)
    cfg = read(HERE / 'config.json')
    values = dict(audit=audit, model=model,
        selected=path('A7_SELECTED', model / 'selected.json'),
        checkpoint=path('A7_CHECKPOINT', model / 'epochs/19' / f"checkpoint_{cfg['weight_sha256']}.pth"),
        yaml=path('A7_MODEL_CONFIG', '/data/cjm/datasets/logs/v2xr-official-attfuse-model-v1/config.yaml'),
        runtime=path('A7_RUNTIME', '/data/cjm/datasets/v2xr-official-runtime-v1'),
        overlay=path('A7_DATASET', audit / 'data_view/validate'),
        output=path('A7_OUT', '/data/new_disk/cjm_logs/gspr_context_propagation_a7'))
    out = values['output']
    for frozen in (REPO, values['audit'], values['runtime'], values['overlay'], values['model']):
        if out == frozen or out in frozen.parents or frozen in out.parents:
            raise ValueError(f'Output overlaps a read-only input: {frozen}')
    for f in ('selected', 'checkpoint', 'yaml'):
        if out == values[f] or out in values[f].parents:
            raise ValueError(f'Output contains a read-only input: {values[f]}')
    previous = [Path('/data/new_disk/cjm_logs') / f'gspr_physical_degradation_a6{suffix}' for suffix in ('', '_v2')]
    if os.environ.get('A6_OUT'):
        previous.append(Path(os.environ['A6_OUT']).expanduser())
    if any(out == p.resolve() or p.resolve() in out.parents or out in p.resolve().parents for p in previous):
        raise ValueError(f'A7_OUT must be independent of the A6 experiment root: {out}')
    for scope in ('smoke', 'pilot', 'full'):
        contract = out / scope / 'CONTRACT.json'
        if contract.is_file() and 'id' not in read(contract):
            raise ValueError(f'Output already contains a different experiment contract: {contract}')
    return values


def require_sha(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 differs: {path}')
    return expected


def source_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def source_identity():
    pins = read(HERE / 'SOURCE_SHA256.json')
    sources = {p.relative_to(REPO).as_posix() for p in HERE.rglob('*') if p.is_file()
               and p.suffix in {'.py', '.md', '.sh', '.json'} and p.name != 'SOURCE_SHA256.json'}
    if sources != pins['files'].keys():
        raise ValueError('Unexpected A7 source inventory')
    for rel, sha in (pins['files'] | pins['dependencies']).items():
        if source_hash(REPO / rel) != sha:
            raise ValueError(f'A7 source identity differs: {rel}')
    return identity(pins)


def array_sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(repr((a.shape, str(a.dtype))).encode('ascii'))
        h.update(a.tobytes(order='C'))
    return h.hexdigest()


def select_even(values, count):
    count = min(len(values), count)
    return [values[(2*i+1)*len(values)//(2*count)] for i in range(count)]


def receipt(path, key, payload=None):
    if payload is not None:
        text(path, json.dumps(dict(key=key, sha=identity(payload), payload=payload),
                              ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
        return payload
    row = read(path)
    if row['key'] != key or row['sha'] != identity(row['payload']):
        raise ValueError(f'Frame receipt is incompatible or corrupt: {path}')
    return row['payload']


@contextmanager
def patched(obj, name, func):
    old = getattr(obj, name)
    setattr(obj, name, func)
    try:
        yield
    finally:
        setattr(obj, name, old)


__all__ = ['lock', 'write']
