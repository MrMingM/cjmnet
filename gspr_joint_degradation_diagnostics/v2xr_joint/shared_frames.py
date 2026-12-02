"""Read the signed Clean, V0 and V2 reference frame produced by P1."""
import os
import time

from ..common import digest, identity, read, receipt


def owner_alive(root):
    for mode in ('smoke', 'pilot'):
        status = root / f'STATUS_p1_{mode}.json'
        if status.is_file():
            row = read(status)
            if row['status'] == 'RUNNING':
                try:
                    os.kill(row['pid'], 0)
                except ProcessLookupError:
                    continue
                return True
    return False


def wait_for_p1(root, folder, request, position, frame, assets, grace_seconds=300):
    contract = dict(request=request, id=identity(request))
    contract_path = folder / 'CONTRACT.json'
    target = folder / 'frames' / f'{position:04d}.json'
    key = dict(contract=contract['id'], frame=list(frame), assets=assets)
    deadline = time.monotonic() + grace_seconds
    announced = False
    while True:
        if contract_path.is_file():
            if identity(read(contract_path)) != identity(contract):
                raise ValueError(f'P1 and P2 {request["mode"]} use different data, code, GPU model or inference settings: {contract_path}')
            if target.is_file():
                return receipt(target, key), digest(target)
            if (folder / 'COMPLETE.json').exists() and not target.is_file():
                raise ValueError(f'P1 completed with a missing reference frame: {target}')
        if not announced:
            print(f'WAIT p2/{request["mode"]} for p1 reference {position:04d} {frame}', flush=True)
            announced = True
        if owner_alive(root):
            deadline = time.monotonic() + grace_seconds
        elif time.monotonic() >= deadline:
            raise TimeoutError(f'No active P1 and no matching reference frame: {target}. Resume P1 and P2 with RESUME=1.')
        time.sleep(1)
