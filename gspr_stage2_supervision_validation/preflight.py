"""Verify archived models, runtime and active input locations."""
import sys
from pathlib import Path
from types import SimpleNamespace

from gspr_context_propagation_a7.common import HERE as A7, paths as a7_paths
from v2xr_official_repro.common import identity as archive_identity

from .common import REPO, bound, checked, digest, env_path, protect, read, require, seal, write

UNAVAILABLE = ('missing', 'unreadable')


def locations(root, cfg):
    paths = a7_paths()
    train = env_path('S2_TRAIN_ROOT', cfg['train_root'])
    history = env_path('S2_E01_ROOT', cfg['historical_root'])
    protect(root, [train, history, *(value for key, value in paths.items() if key != 'output')])
    return paths, train, history


def historical(tag, cfg, paths, history):
    spec = cfg['models'][tag]
    if tag == 'M0':
        selected, checkpoint, config = (paths[name] for name in ('selected', 'checkpoint', 'yaml'))
        if not all(p.is_file() for p in (selected, checkpoint, config)):
            return dict(status='missing', file=str(next(p for p in (selected, checkpoint, config) if not p.is_file())))
        require(config, read(A7 / 'config.json')['yaml_sha256'])
    else:
        recipe = spec['recipe']
        folder = history / recipe / 'D'
        selected, config, contract = (folder / n for n in ('selected.json', 'config.yaml', 'contract.json'))
        if not all(p.is_file() for p in (selected, config, contract)):
            return dict(status='missing', file=str(next(p for p in (selected, config, contract) if not p.is_file())))
        finish, saved = read(selected), read(contract)
        observed = saved['settings']['e01']
        reviewed = read(REPO / 'gspr_e01/settings.json')
        if (saved['identity'] != archive_identity({k: v for k, v in saved.items() if k != 'identity'}) or
                saved['variant'] != 'D' or saved['smoke_only'] or saved['epochs'] != 20 or
                observed['recipe'] != recipe or observed['fractions'] != spec['weather_counts'] or
                observed['draw_order'] != reviewed['draw_order'][recipe] or
                saved['gspr_frozen_settings'] != read(REPO / 'v2xr_gspr_clean/settings.json') or
                finish['training_contract_sha256'] != digest(contract)):
            raise ValueError(f'{tag} archived training contract differs from the registered GSPR-D recipe')
        require(config, saved['config_sha256'])
        checkpoint = Path(finish['checkpoint'])
        if not checkpoint.is_file():
            checkpoint = folder / 'epochs/19' / f'checkpoint_{spec["weight"]}.pth'
        if not checkpoint.is_file():
            return dict(status='missing', file=str(checkpoint))
    saved = read(selected)
    if (saved['identity'] != archive_identity({k: v for k, v in saved.items() if k != 'identity'}) or
            saved['status'] != 'complete' or saved['epoch'] != 19 or saved['candidate_count'] != 20 or
            saved['weather_used'] is not False or saved['checkpoint_sha256'] != spec['weight']):
        raise ValueError(f'{tag} does not match the archived Clean-selected epoch 19')
    require(checkpoint, spec['weight'])
    row = dict(status='present', **spec, checkpoint=str(checkpoint.resolve()), config=str(config.resolve()),
               selected=str(selected.resolve()), selected_sha256=digest(selected), config_sha256=digest(config))
    if tag != 'M0':
        row.update(training_contract=str(contract.resolve()), training_contract_sha256=digest(contract))
    return row


def audit_historical(tag, cfg, paths, history):
    try:
        return historical(tag, cfg, paths, history)
    except (FileNotFoundError, PermissionError) as exc:
        status = 'unreadable' if isinstance(exc, PermissionError) else 'missing'
        return dict(status=status, file=exc.filename, reason=str(exc))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return dict(status='invalid', reason=str(exc))


def run(root, folder, cfg, code, resume):
    paths, train, history = locations(root, cfg)
    upstream = read(REPO / 'v2xr_official_repro/UPSTREAM.json')['files']
    required = ('opencood/data_utils/datasets/opv2v/basedataset.py',
                'opencood/data_utils/datasets/opv2v/intermediate_fusion_dataset.py',
                'opencood/utils/pcd_utils.py')
    for name in required:
        require(paths['runtime'] / name, upstream[name])
    models = {tag: audit_historical(tag, cfg, paths, history) for tag in cfg['models']}
    data = dict(models=models, train_root=str(train), runtime=str(paths['runtime']),
                fixed_a7_inputs={k: str(v) for k, v in paths.items() if k not in ('output',)})
    contract = bound(folder, dict(code=code, data=data), resume)
    if checked(folder):
        return
    write(folder / 'PREFLIGHT.json', data)
    seal(folder, contract, ('PREFLIGHT.json',))


def boot_cpu(path):
    sys.path.insert(0, str(REPO / 'v2xr_official_repro'))
    from observe import bootstrap

    bootstrap(path)
    sys.path.append(str(REPO))


def train_manifest(root, full_verification):
    if full_verification:
        # This verifier uses the accepted 8,083-frame inventory, source archives and per-file hashes.
        sys.path.append(str(REPO / 'v2xr_train_attfuse'))
        sys.path.append(str(REPO / 'gspr_repe'))
        from auditlib import verify_train

        return verify_train(SimpleNamespace(train_root=str(root)))
    manifest = read(root / 'manifest.json')
    if (not manifest['full_train'] or manifest['counts']['cooperative_frames'] != 8083 or
            archive_identity({k: v for k, v in manifest.items() if k != 'identity'}) != manifest['identity']):
        raise ValueError('The accepted Train manifest differs')
    return manifest
