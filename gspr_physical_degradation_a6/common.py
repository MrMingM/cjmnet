"""Local result receipts and source identities. No Git metadata is used."""
import hashlib
import json
import os
from pathlib import Path

from scorw_diagnostics.core import digest, identity, read, text

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MAIN = ('A0', 'Clean', 'A6a', 'A6b', 'A6c', 'A6d', 'C1', 'C2')
EXTRA = ('A6a_frozen_gspr', 'A6d_frozen_gspr', 'A6b_fixed_slots')


def config():
    return read(HERE / 'config.json')


def code_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify_sources():
    pins = read(HERE / 'SOURCE_SHA256.json')
    actual = {p.relative_to(REPO).as_posix() for p in HERE.rglob('*')
              if p.is_file() and p.suffix in {'.py', '.json', '.sh', '.md'}
              and p.name != 'SOURCE_SHA256.json'}
    if actual != set(pins['a6']):
        raise ValueError('A6 source file set differs from the delivery manifest')
    for name, expected in (pins['a6'] | pins['dependencies']).items():
        path = REPO / name
        if not path.is_file() or code_hash(path) != expected:
            raise ValueError(f'Source differs from the reviewed delivery: {name}')
    return pins


def check_digest(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f'File SHA-256 mismatch: {path} (actual {actual}, expected {expected})')
    return actual


def save_receipt(path, key, payload):
    # One atomic replacement commits both the result and its checksum.
    text(path, json.dumps(dict(key=key, sha256=identity(payload), payload=payload),
                          ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')


def load_receipt(path, key):
    record = read(path)
    if record['key'] != key or record['sha256'] != identity(record['payload']):
        raise ValueError(f'Result receipt is incompatible or corrupt: {path}')
    return record['payload']


def env_path(name, default=None):
    value = os.environ.get(name, default)
    if not value:
        raise ValueError(f'Set {name}')
    return Path(value).expanduser().resolve()


def evenly(items, count):
    """The centre of each equal-size time/scene bin, preserving chronology."""
    count = min(len(items), count)
    return [items[(2 * i + 1) * len(items) // (2 * count)] for i in range(count)]
