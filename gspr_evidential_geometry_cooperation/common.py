"""Use the prior atomic result contracts and keep all new outputs isolated."""
import hashlib
import os
from pathlib import Path

from gspr_stage2_supervision_validation.common import checked, digest, identity, lock, protect, read, require, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
D = ('D1', 'D2', 'D3', 'D4')
T = ('T0', 'T1', 'T2', 'T3')


def location(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


def locations():
    logs = Path.home() / 'cjm_logs'
    result = dict(p4=location('GEC_P4_ROOT', os.environ.get('S2_OUT', logs / 'gspr_stage2_supervision_validation')),
                  p3=location('GEC_P3_PILOT', logs / 'gspr_joint_degradation_diagnostics/scorw/pilot'),
                  root=location('GEC_OUT', logs / HERE.name))
    protect(result['root'], [REPO, result['p4'], result['p3'].parent.parent,
                            Path('/data/new_disk/cjm_logs/gspr_joint_degradation_diagnostics')])
    return result


def code_identity():
    pins = read(HERE / 'SOURCE_SHA256.json')
    active = {p.relative_to(REPO).as_posix() for p in HERE.rglob('*') if p.is_file()
              and p.suffix in ('.py', '.md', '.sh', '.json') and p.name != 'SOURCE_SHA256.json'}
    if active != set(pins['files']):
        raise ValueError('Unexpected experiment source inventory')
    for path, checksum in pins['files'].items():
        require(REPO / path, checksum)
    changed = [n for n, expected in pins['dependencies'].items() if not (REPO / n).is_file() or
               hashlib.sha256((REPO / n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected]
    if changed:
        raise ValueError(f'Missing or changed frozen dependencies: {changed}')
    return identity(pins)


def diagnostic_identity(code, job):
    """Keep the original D receipts valid for this exact training-only update."""
    if job not in (*D, 'D1_scorw'):
        return code
    pins = read(HERE / 'SOURCE_SHA256.json')
    compatible = pins.get('diagnostic_compatibility')
    if not compatible or identity(pins) != code:
        return code
    replacements = compatible['files']
    if not all(pins['files'].get(path) == pair['after'] for path, pair in replacements.items()):
        return code
    previous = {k: v for k, v in pins.items() if k != 'diagnostic_compatibility'}
    previous['files'] = pins['files'] | {path: pair['before'] for path, pair in replacements.items()}
    legacy = identity(previous)
    return legacy if legacy == compatible['previous_id'] else code


__all__ = ['checked', 'digest', 'identity', 'lock', 'protect', 'read', 'require', 'write']
