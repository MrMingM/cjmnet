"""Source, output and frame contracts shared by the Stage 1 jobs."""
import csv
import io
import os
from pathlib import Path

from gspr_context_propagation_a7.common import receipt, source_hash
from scorw_diagnostics.core import digest, identity, lock, read, text, write

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PREFIX = '/data/new_disk/cjm_logs'


def path(name, default):
    return Path(os.environ.get(name, default)).expanduser().resolve()


def separate(out, roots):
    for root in roots:
        root = Path(root).resolve()
        if out == root or out in root.parents or root in out.parents:
            raise ValueError(f'Joint output overlaps a frozen or prior location: {root}')


def a7_pilot():
    return path('P0_A7_PILOT', f'{PREFIX}/gspr_context_propagation_a7_tracefix/pilot')


def output_path():
    out = path('P03_OUT', f'{PREFIX}/gspr_joint_degradation_diagnostics')
    names = ('gspr_context_propagation_a7', 'gspr_context_propagation_a7_tracefix',
             'gspr_context_propagation_a7_exploratory_full', 'gspr_physical_degradation_a6',
             'gspr_physical_degradation_a6_v2', 'gspr_fusion_interference_a1a5',
             'gspr_fusion_interference_a1a5_v2', 'gspr_fusion_interference_a1a5_v3')
    old = [Path(root) / name for root in (PREFIX, '/home/cjm/cjm_logs') for name in names]
    old += [Path(os.environ[k]) for k in ('A6_OUT', 'A7_OUT', 'A15_OUT', 'A7_EXPLORATORY_OUT') if os.environ.get(k)]
    separate(out, [REPO, a7_pilot().parent, *old])
    return out


def config():
    return read(HERE / 'config.json')


def code_identity():
    pins = read(HERE / 'SOURCE_SHA256.json')
    own = {p.relative_to(REPO).as_posix() for p in HERE.rglob('*') if p.is_file() and
           p.suffix in {'.py', '.md', '.json', '.sh'} and p.name != 'SOURCE_SHA256.json'}
    if own != set(pins['files']):
        raise ValueError('Unexpected Stage 1 source inventory')
    for name, sha in pins['files'].items():
        if digest(REPO / name) != sha:
            raise ValueError(f'Stage 1 source hash differs: {name}')
    for name, sha in pins['dependencies'].items():
        if source_hash(REPO / name) != sha:
            raise ValueError(f'Frozen experiment dependency differs: {name}')
    return identity(pins)


def check_digest(file, expected):
    if digest(file) != expected:
        raise ValueError(f'Report or input SHA-256 differs: {file}')


def checked_complete(folder, contract_id=None):
    row = read(folder / 'COMPLETE.json')
    contract = read(folder / 'CONTRACT.json')
    if (row['status'] != 'PASSED' or row['contract'] != contract['id'] or
            identity(contract['request']) != contract['id'] or (contract_id is not None and contract['id'] != contract_id)):
        raise ValueError(f'Invalid completion contract: {folder}')
    if not row['outputs']:
        raise ValueError(f'Empty report inventory: {folder}')
    for name, sha in row['outputs'].items():
        if Path(name).name != name or name in {'COMPLETE.json', 'CONTRACT.json'}:
            raise ValueError(f'Invalid archived report filename: {name}')
        check_digest(folder / name, sha)
    return row


def tabulate(target, rows):
    stream = io.StringIO()
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    text(target, stream.getvalue())


def frame_scope(folder, request, frames, inputs, run, publish, verify, resume):
    """Publish aligned frame receipts before sealing the reports."""
    start = dict(request=request, id=identity(request))
    contract_path = folder / 'CONTRACT.json'
    if contract_path.exists():
        if not resume or read(contract_path) != start:
            raise ValueError(f'Existing scope requires RESUME=1 with its original contract: {folder}')
    elif folder.exists() and any(p.name != 'CONTRACT.json.partial' for p in folder.iterdir()):
        raise ValueError(f'Refusing an unowned result directory: {folder}')
    else:
        write(contract_path, start)
    complete = folder / 'COMPLETE.json'
    sealed = checked_complete(folder, start['id']) if complete.exists() else None
    index_rows, records = {}, []
    for count, frame in enumerate(frames, 1):
        key = dict(contract=start['id'], frame=list(frame), assets=inputs(frame))
        name = f'{count:04d}.json'
        target = folder / 'frames' / name
        if target.is_file():
            result = receipt(target, key)
            progress = 'REUSE'
        elif sealed:
            raise ValueError(f'Completed scope has a missing frame: {target}')
        else:
            print(f'START frame {count}/{len(frames)} {frame}', flush=True)
            result = run(frame, key['assets'])
            receipt(target, key, result)
            progress = 'PASS'
        if not sealed:
            records.append(result)
        index_rows[name] = digest(target)
        print(f'{progress} frame {count}/{len(frames)} {frame}', flush=True)
    verify()
    index = folder / 'RESULT_INDEX.json'
    if sealed:
        if read(index) != index_rows:
            raise ValueError('Completed frame receipts differ from index')
        print(f'REUSE verified completed reports {folder}', flush=True)
        return
    write(index, index_rows)
    reports = publish(records)
    names = sorted({*reports, index.name})
    write(complete, dict(status='PASSED', contract=start['id'], frames=len(frames),
                         outputs={name: digest(folder / name) for name in names}))
    print(f'PASS reports committed {folder}', flush=True)


__all__ = ['lock']
