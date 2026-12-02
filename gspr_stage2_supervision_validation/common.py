"""Content identities, independent output paths and sealed job results."""
import os
from pathlib import Path

from scorw_diagnostics.core import digest, identity, lock, read, text, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEATHERS = ('clean', 'fog', 'snow')


def env_path(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


def output():
    root = env_path('S2_OUT', Path.home() / 'cjm_logs/gspr_stage2_supervision_validation')
    names = ('gspr_joint_degradation_diagnostics', 'gspr_physical_degradation_a6_v2',
             'gspr_context_propagation_a7_tracefix', 'gspr_context_propagation_a7_exploratory_full',
             'gspr_fusion_interference_a1a5_v3')
    forbidden = [base / n for base in (Path.home() / 'cjm_logs', Path('/data/new_disk/cjm_logs')) for n in names]
    forbidden += [Path(os.environ[n]) for n in ('P03_OUT', 'A6_OUT', 'A7_OUT', 'A15_OUT', 'P0_A7_PILOT', 'P3_A6_ROOT') if os.environ.get(n)]
    protect(root, [REPO, *forbidden])
    return root


def protect(root, inputs):
    for path in inputs:
        frozen = Path(path).resolve()
        if root == frozen or root in frozen.parents or frozen in root.parents:
            raise ValueError(f'Stage 2 output overlaps a frozen input or previous experiment: {frozen}')


def settings():
    cfg = read(HERE / 'config.json')
    cfg['point_weight'] = float(os.environ.get('S2_LAMBDA', cfg['point_weight']))
    cfg['seed'] = int(os.environ.get('S2_TRAIN_SEED', cfg['seed']))
    cfg['pilot_epochs'] = int(os.environ.get('S2_TRAIN_EPOCHS', cfg['pilot_epochs']))
    if not 0 < cfg['point_weight'] <= 10:
        raise ValueError('S2_LAMBDA must be finite and positive')
    if cfg['pilot_epochs'] not in (3, 20) or not 0 <= cfg['seed'] < 2**32-10000:
        raise ValueError('Use 3 or 20 epochs and a valid Train RNG seed')
    return cfg


def sources():
    manifest = read(HERE / 'SOURCE_SHA256.json')
    own = {p.relative_to(REPO).as_posix() for p in HERE.rglob('*')
           if p.suffix in ('.py', '.sh', '.md', '.json') and p.name != 'SOURCE_SHA256.json'}
    if own != set(manifest['files']):
        raise ValueError('Stage 2 source inventory differs')
    changed = [name for name, expected in manifest['files'].items() if not (REPO / name).is_file() or digest(REPO / name) != expected]
    changed += [name for name, expected in manifest['dependencies'].items() if not (REPO / name).is_file()
                or identity_file(REPO / name) != expected]
    if changed:
        raise ValueError('Missing or changed frozen source: ' + ', '.join(changed))
    return identity(manifest)


def identity_file(path):
    from hashlib import sha256

    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def require(path, sha):
    if digest(path) != sha:
        raise ValueError(f'SHA-256 differs: {path}')


def bound(folder, request, resume):
    path = folder / 'CONTRACT.json'
    record = dict(request=request, id=identity(request))
    if path.exists():
        if not resume or read(path) != record:
            raise ValueError(f'Use RESUME=1 with the original settings and input identity: {folder}')
    elif folder.exists() and any(p.name != 'CONTRACT.json.partial' for p in folder.iterdir()):
        raise ValueError(f'Output folder without a committed contract: {folder}')
    else:
        write(path, record)
    return record['id']


def seal(folder, contract, names, **metadata):
    if read(folder / 'CONTRACT.json')['id'] != contract:
        raise ValueError(f'Job contract changed: {folder}')
    write(folder / 'COMPLETE.json', dict(contract=contract, outputs={name: digest(folder / name) for name in names}, **metadata))


def checked(folder):
    if not (folder / 'COMPLETE.json').is_file():
        return None
    seal_row, contract = [read(folder / n) for n in ('COMPLETE.json', 'CONTRACT.json')]
    if seal_row['contract'] != contract['id'] or identity(contract['request']) != contract['id'] or not seal_row['outputs']:
        raise ValueError(f'Invalid sealed contract: {folder}')
    for name, sha in seal_row['outputs'].items():
        path = (folder / name).resolve()
        if folder.resolve() not in path.parents:
            raise ValueError(f'Invalid sealed artifact: {name}')
        require(path, sha)
    return seal_row


__all__ = ['lock', 'text']
