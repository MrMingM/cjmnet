"""Content contracts and atomic frame receipts; replay needs no Git metadata."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

from scorw_diagnostics.core import digest, identity, read, text

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WEATHER = {'clean': '', 'fog': '_fog_0.060', 'snow': '_snow_2.5_2.0'}
FROZEN_BASE = '/data/cjm/datasets/logs/gspr-repe-rocm-20261025-v4/B0'


def require_sha(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 differs: {path}')
    return expected


def source_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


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

