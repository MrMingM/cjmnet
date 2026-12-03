"""Independent input paths, immutable source identity and authenticated frame receipts."""
import hashlib
import os
from pathlib import Path

from gspr_context_propagation_a7.common import receipt
from gspr_joint_degradation_diagnostics.common import checked_complete
from gspr_stage2_supervision_validation.common import checked, digest, identity, lock, protect, read, require, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEATHERS = ('fog','snow')
R_ARMS = ('R0','Rall','Rzero','Rpositive','R3','Rsparse','Rdense')
S_ARMS = ('S0','S1','S2','S3')


def location(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


def roots():
    home = Path.home()/'cjm_logs'
    old = location('D1R_OLD_ROOT', home/'gspr_evidential_geometry_cooperation_v2')
    out = location('D1R_OUT', home/HERE.name)
    frozen = [REPO, old, home/'gspr_evidential_geometry_cooperation', home/'gspr_evidential_geometry_cooperation_v2']
    if os.environ.get('D1R_P4_ROOT'):
        frozen.append(Path(os.environ['D1R_P4_ROOT']).expanduser())
    if (old/'preflight/PREFLIGHT.json').is_file():
        before = read(old/'preflight/PREFLIGHT.json')
        frozen.extend([Path(before['eval_folder']).parents[1], *(Path(x) for x in before['paths'].values()), Path(before['s1'])])
    protect(out, frozen)
    if out.is_dir() and set(p.name for p in out.iterdir())-{'run_all.log','OLD_D1_FAILURE_AUDIT.json','OLD_D1_FAILURE_AUDIT.json.partial','.run','preflight','smoke','pilot','report'}:
        raise ValueError(f'Output contains entries outside the D1 repair inventory: {out}')
    return old, out


def source_identity():
    manifest = HERE/'SOURCE_SHA256.json'
    pins = read(manifest)
    files = {p.relative_to(REPO).as_posix() for p in HERE.rglob('*') if p.is_file() and p != manifest
             and p.suffix in ('.py','.json','.sh','.md')}
    if files != set(pins['files']):
        raise ValueError('D1 repair source inventory differs')
    for name, want in (pins['files'] | pins['dependencies']).items():
        path = REPO/name
        if not path.is_file() or hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != want:
            raise ValueError(f'Missing or changed frozen source: {name}')
    return identity(pins)


class Archive:
    def __init__(self, folder):
        self.folder = folder
        complete = checked_complete(folder)
        self.sha = digest(folder/'COMPLETE.json')
        self.index = read(folder/'RESULT_INDEX.json')
        contract = read(folder/'CONTRACT.json')
        self.code, self.request = contract['id'], contract['request']
        self.frames = self.request['frames']
        if len(self.frames) != complete['frames'] or set(self.index) != {f'{i:04d}.json' for i in range(1,len(self.frames)+1)}:
            raise ValueError(f'Invalid receipt inventory: {folder}')

    def frame(self, i, key, assets=None):
        filename = f'{i+1:04d}.json'
        path = self.folder/'frames'/filename
        require(path, self.index[filename])
        row = read(path)
        inputs = row['key']['assets'] if assets is None else assets
        if row['key'] != dict(contract=self.code, frame=list(key), assets=inputs) or row['sha'] != identity(row['payload']):
            raise ValueError(f'Historical frame/asset receipt damaged: {path}')
        return row['payload']


__all__ = ['checked','digest','identity','lock','protect','read','receipt','require','write']
