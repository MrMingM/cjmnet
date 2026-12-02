"""Matched 3-epoch adaptation with identical native samples and a fixed final epoch."""
from collections import Counter
from hashlib import sha256
import math
import os
from pathlib import Path

import numpy as np

from .checkpoint_audit import check_config, set_weights
from .common import bound, checked, digest, identity, read, require, seal, write
from .labelled_training_dataset import build
from .preflight import UNAVAILABLE, train_manifest
from .supervision_loss import compare_gradients, point_loss


def initialization(preflight):
    models = preflight['models']
    candidate = models['M1']
    if candidate['status'] == 'present':
        return 'M1', candidate
    if candidate['status'] in UNAVAILABLE and models['M0']['status'] == 'present':
        return 'M0', models['M0']
    raise ValueError('No valid matched initialization: ' + repr(candidate))


def original_regularizer(output):
    from auditlib import SETTINGS

    valid = output['point_valid_mask']
    cfg = SETTINGS['loss']
    keep = (output['point_reliability'][valid].mean() - cfg['target_keep_rate']).square()
    evidence = output['point_evidence'][valid].square().mean()
    return cfg['keep_weight']*keep + cfg['evidence_weight']*evidence


def cpu_epoch_sampler(torch, dataset, cfg, epoch, smoke):
    from torch.utils.data import DataLoader, Subset

    generator = torch.Generator().manual_seed(cfg['seed'] + epoch)
    selected = Subset(dataset, range(cfg['smoke_frames'])) if smoke else dataset
    workers = min(2, cfg['workers']) if smoke else cfg['workers']
    options = dict(num_workers=workers, prefetch_factor=4) if workers else dict(num_workers=0)
    return DataLoader(selected, collate_fn=dataset.collate, batch_size=cfg['batch_size'], shuffle=True,
                      pin_memory=True, drop_last=True, generator=generator, **options)


def measure_gradients(runtime, dataset, cfg, criterion):
    from checkpoint import rng, restore_rng, seed
    from opencood.tools import train_utils

    model = runtime.model
    saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    random_states = rng()
    try:
        seed(cfg['seed'] + 7001)
        picks = np.linspace(0, len(dataset)-1, cfg['batch_size'], dtype=int)
        inputs, labels, sample = dataset.collate([dataset[int(i)] for i in picks])
        ego = train_utils.to_device(inputs, runtime.device)['ego']
        model.train()
        out = model(ego)
        loss = criterion(out, ego['label_dict'], epoch=0)
        point, metrics = point_loss(out, labels.to(runtime.device))
        regularizer = original_regularizer(out)
        grades = compare_gradients(loss, point, regularizer, model, cfg['point_weight'])
        if any(v is not None and not math.isfinite(v) for v in grades.values()):
            raise ValueError('Nonfinite point-supervision gradient audit')
        ratio = grades['weighted_point_to_original_gradient_ratio']
        accepted = bool(metrics['supervised_points'] and sample['added'] and sample['retained'] and ratio is not None and
                        cfg['supervised_gradient_ratio_min'] <= ratio <= cfg['supervised_gradient_ratio_max'])
        return dict(status='passed' if accepted else 'failed', sample=sample, indices=picks.tolist(),
                    original_loss=float(loss.detach()), point_loss=float(point.detach()), gradients=grades,
                    accepted_ratio=[cfg['supervised_gradient_ratio_min'], cfg['supervised_gradient_ratio_max']])
    finally:
        model.load_state_dict(saved, strict=True)
        restore_rng(random_states)


def epochs_on_disk(folder, contract, epochs):
    rows = []
    for epoch in range(1, epochs+1):
        directory = folder / 'epochs' / f'{epoch:02d}'
        if not (directory / 'EPOCH.json').is_file():
            if any((folder / 'epochs' / f'{later:02d}' / 'EPOCH.json').exists() for later in range(epoch+1, epochs+1)):
                raise ValueError('Noncontiguous committed training epochs')
            break
        row = read(directory / 'EPOCH.json')
        if row['contract'] != contract or row['epoch'] != epoch:
            raise ValueError('Committed epoch belongs to another training job')
        for name, expected in row['hashes'].items():
            require(directory / name, expected)
        rows.append(row)
    return rows


def run(runtime, folder, preflight, audit, cfg, code, variant, mode, resume):
    from auditlib import SETTINGS
    from checkpoint import restore, save, seed, state
    from models import integration
    from opencood.tools import train_utils

    tag, parent = initialization(preflight)
    check_config(runtime, parent)
    set_weights(runtime, parent['checkpoint'], parent['weight'])
    fallback = preflight['models']['M1'] if tag == 'M0' else None
    if fallback:
        print(f'{variant} shared initialization=M0 (B0) sha256={parent["weight"]}; T1 unavailable: {fallback}', flush=True)
    train_root = Path(preflight['train_root'])
    require(train_root / 'manifest.json', audit['manifest_sha256'])
    if audit['status'] != 'verified' or audit['mode'] != mode:
        raise ValueError('Exact Train provenance audit required in this mode')
    manifest = train_manifest(train_root, False)
    dataset, sampling = build(runtime, train_root, manifest, audit, 'T0' if variant in ('F0', 'F1') else 'T1')
    epochs = 1 if mode == 'smoke' else cfg['pilot_epochs']
    # Allow a resumed worker to use another card only within the same device and backend contract.
    runtime.module_audit()
    shared = dict(code=code, mode=mode, epochs=epochs, init=parent, init_model=tag, init_fallback=fallback, source_audit=identity(audit),
                  native_environment=runtime.env, train_manifest=audit['manifest_sha256'], sampling=sampling,
                  threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                  gpu_arch=getattr(runtime.torch.cuda.get_device_properties(0), 'gcnArchName', None),
                  point_weight=cfg['point_weight'], lr=cfg['learning_rate'], batch=cfg['batch_size'],
                  seed=cfg['seed'], workers=cfg['workers'], fixed_final_epoch=True, architecture='official LiDAR GSPR+AttFuse')
    contract = bound(folder, dict(shared=shared, variant=variant), resume)
    if checked(folder):
        return
    torch, model = runtime.torch, runtime.model
    seed(cfg['seed'])
    model.requires_grad_(True).train()
    criterion = integration.GsprOfficialLoss(runtime.hypes['loss']['args']).to(runtime.device)
    options = runtime.hypes['optimizer']
    if options['core_method'] != 'Adam':
        raise ValueError('Historical optimizer is not Adam')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], **options['args'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    grade_path = folder / 'GRADIENT_CHECK.json'
    if not grade_path.is_file():
        gradient = measure_gradients(runtime, dataset, cfg, integration.GsprOfficialLoss(runtime.hypes['loss']['args']).to(runtime.device))
        write(grade_path, dict(contract=contract, **gradient))
    grade = read(grade_path)
    if grade['contract'] != contract or grade['status'] != 'passed':
        raise ValueError(f'Train-only gradient check failed: {grade_path}')
    written = epochs_on_disk(folder, contract, epochs)
    if written:
        restore(folder / 'epochs' / f'{len(written):02d}' / 'state.pth', model, optimizer, scheduler, criterion, contract, len(written))
    factor = cfg['point_weight'] if variant in ('S1', 'F1', 'F3') else 0.
    for epoch in range(len(written)+1, epochs+1):
        stream = sha256()
        counts = Counter()
        sums = Counter()
        loader = cpu_epoch_sampler(torch, dataset, cfg, epoch, mode == 'smoke')
        for step, (inputs, labels, audit_row) in enumerate(loader, 1):
            ego = train_utils.to_device(inputs, runtime.device)['ego']
            ego['epoch'] = epoch-1
            optimizer.zero_grad(set_to_none=True)
            output = model(ego)
            loss = criterion(output, ego['label_dict'], epoch=epoch-1)
            supervise, metrics = point_loss(output, labels.to(runtime.device))
            total = loss + factor*supervise if factor else loss
            if not torch.isfinite(total) or not torch.isfinite(supervise):
                raise ValueError(f'Nonfinite {variant} loss at {epoch}/{step}')
            total.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not torch.stack([g.isfinite().all() for g in gradients]).all():
                raise ValueError(f'Invalid {variant} gradient at {epoch}/{step}')
            optimizer.step()
            stream.update(bytes.fromhex(audit_row['batch']))
            counts.update({key: audit_row[key] for key in ('retained', 'added', 'unknown', 'fallback')})
            counts.update(steps=1, no_labels=int(not metrics['supervised_points']))
            regularizer = original_regularizer(output).detach()
            sums.update(original=float(loss.detach()), detection=float(loss.detach()-regularizer), regularizer=float(regularizer),
                        point=float(supervise.detach()), weighted_point=float(factor*supervise.detach()), total=float(total.detach()))
            for k in ('balanced_bce', 'edm', 'wrong_evidence'):
                sums[k] += float(metrics.get(k, 0.))
            if step == len(loader) or step % 25 == 0:
                print(f'{variant} epoch {epoch}/{epochs} step {step}/{len(loader)} total={float(total.detach()):.6f}', flush=True)
        if counts['steps'] != len(loader) or counts['steps'] != (cfg['smoke_frames']//cfg['batch_size'] if mode == 'smoke' else 1010):
            raise ValueError('Native Train update count differs from the registered batch/drop_last contract')
        if counts['retained'] == 0 or counts['added'] == 0:
            raise ValueError('Completed epoch did not contain both accepted source classes')
        scheduler.step()
        directory = folder / 'epochs' / f'{epoch:02d}'
        save(directory / 'weights.pth', model.state_dict())
        save(directory / 'state.pth', state(model, optimizer, scheduler, criterion, epoch, contract))
        row = dict(contract=contract, epoch=epoch, paired_loader_sha256=stream.hexdigest(), counts=counts,
                   physical_card=os.environ['ROCR_VISIBLE_DEVICES'],
                   no_labels_fraction=counts['no_labels']/counts['steps'],
                   loss_mean={k: v/counts['steps'] for k, v in sums.items()},
                   hashes={n: digest(directory / n) for n in ('weights.pth', 'state.pth')})
        write(directory / 'EPOCH.json', row)
        written.append(row)
        print(f'PASS {variant} committed epoch {epoch} {row["paired_loader_sha256"]}', flush=True)
    require(train_root / 'manifest.json', audit['manifest_sha256'])
    require(Path(parent['checkpoint']), parent['weight'])
    runtime.module_audit()
    if SETTINGS['loss']['target_keep_rate'] != .9:
        raise ValueError('Historical GSPR regularizer differs')
    summary = dict(variant=variant, mode=mode, shared=shared, lambda_used=factor,
                   selected_epoch=epochs, weight=f'epochs/{epochs:02d}/weights.pth', weight_sha256=written[-1]['hashes']['weights.pth'],
                   gradient_check=grade, epochs=written)
    write(folder / 'TRAINING_LOSS_REPORT.json', summary)
    names = ['TRAINING_LOSS_REPORT.json', 'GRADIENT_CHECK.json']
    names += [f'epochs/{e:02d}/{n}' for e in range(1, epochs+1) for n in ('EPOCH.json', 'weights.pth', 'state.pth')]
    seal(folder, contract, names)


def verify_training_pair(first, second):
    a, b = [read(folder / 'TRAINING_LOSS_REPORT.json') for folder in (first, second)]
    if not (a['shared'] == b['shared'] and a['selected_epoch'] == b['selected_epoch'] and a['lambda_used'] == 0 < b['lambda_used']):
        raise ValueError('S0/S1 training conditions or fixed epoch differ')
    for x, y in zip(a['epochs'], b['epochs'], strict=True):
        if x['paired_loader_sha256'] != y['paired_loader_sha256'] or x['counts'] != y['counts']:
            raise ValueError(f'S0/S1 data sampling, labels, native inputs or targets differ in epoch {x["epoch"]}')
    return a, b
