"""Four matched supervised jobs using the accepted P4 Train pipeline."""
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from gspr_stage2_supervision_validation.checkpoint_audit import check_config, set_weights
from gspr_stage2_supervision_validation.common import bound, seal
from gspr_stage2_supervision_validation.supervision_loss import point_loss
from gspr_stage2_supervision_validation.training import cpu_epoch_sampler, epochs_on_disk, measure_gradients, original_regularizer

from .common import checked, code_identity, digest, identity, read, require, write
from .models.backbone_adapter import Adapter, add_modules
from .preflight import train_data


def initial_acceptance(runtime, dataset, variant):
    from checkpoint import rng, restore_rng, seed
    from opencood.tools import train_utils

    torch, model = runtime.torch, runtime.model
    previous = rng()
    switches = ('center','uncertainty','calibration','assembly')
    model.eval()
    try:
        seed(20261017)
        selection = np.linspace(0, len(dataset)-1, 8, dtype=int)
        native, _, audit = dataset.collate([dataset[int(i)] for i in selection])
        ego = train_utils.to_device(native, runtime.device)['ego']
        with torch.inference_mode():
            original = model(ego)
            with Adapter(model, train_variant=variant, switches=switches):
                disabled = model(ego)
            with Adapter(model, train_variant=variant):
                new = model(ego)
        if any(not torch.equal(x, disabled[k]) for k,x in original.items()):
            raise ValueError('Disabled module paths changed the original M1 output on the same Train batch')
        heads = {}
        for key in ('psm','rm'):
            delta = (new[key]-original[key]).detach()
            if not torch.isfinite(delta).all():
                raise ValueError('Invalid initialization shift')
            heads[key] = dict(max_absolute=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()))
        return dict(status='passed', same_input=audit['batch'], disabled_exact=True, shift=heads)
    finally:
        restore_rng(previous)
        model.train()


def run(runtime, data, cfg, folder, variant, mode, code, resume):
    from checkpoint import restore, save, seed, state
    from models import integration
    from opencood.tools import train_utils

    init = data['m1']
    check_config(runtime, init)
    set_weights(runtime, init['checkpoint'], init['weight'])
    dataset, sampler = train_data(runtime, data)
    torch, model = runtime.torch, runtime.model
    native_modules = runtime.module_audit()
    cfg = dict(cfg, point_weight=data['point_weight'], workers=16,
               supervised_gradient_ratio_min=1e-5, supervised_gradient_ratio_max=10.)
    audit = Path(data['train_audit'])
    epochs = 1 if mode == 'smoke' else cfg['epochs']
    shared = dict(m1=init['weight'], train_manifest=read(audit)['manifest_sha256'], audit=data['train_audit_sha256'],
                  sampler=sampler, cfg=cfg, epochs=epochs, mode=mode, runtime=runtime.env,
                  gpu_arch=getattr(torch.cuda.get_device_properties(0), 'gcnArchName', None),
                  optimizer=runtime.hypes['optimizer'], threads=os.environ.get('OMP_NUM_THREADS'))
    contract = bound(folder, dict(code=code, variant=variant, shared=shared), resume)
    if checked(folder):
        return read(folder/'TRAINING_LOSS_REPORT.json')
    seed(cfg['seed'])
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    add_modules(model, variant)
    if not torch.equal(rng, torch.get_rng_state()) or any(not torch.equal(v, model.state_dict()[k].detach().cpu()) for k,v in original.items()):
        raise ValueError('New modules changed original M1 state or the shared RNG during initialization')
    del original
    model.to(runtime.device).requires_grad_(True).train()
    initial = folder/'INITIAL_CHECK.json'
    if not initial.exists():
        write(initial, dict(contract=contract, **initial_acceptance(runtime, dataset, variant)))
    acceptance = read(initial)
    if acceptance['contract'] != contract or acceptance['status'] != 'passed':
        raise ValueError('Initial restoration check failed')
    criterion = integration.GsprOfficialLoss(runtime.hypes['loss']['args']).to(runtime.device)
    options = runtime.hypes['optimizer']
    if options['core_method'] != 'Adam':
        raise ValueError('Expected the original Adam optimizer')
    base_parameters, params = [], {}
    for name, parameter in model.named_parameters():
        if name.startswith('gec_'):
            params[name] = parameter
        else:
            base_parameters.append(parameter)
    groups = [dict(params=base_parameters)]
    if params:
        groups.append(dict(params=list(params.values()), lr=cfg['module_learning_rate']))
    optimizer = torch.optim.Adam(groups, lr=cfg['learning_rate'], **options['args'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    gradient_file = folder/'GRADIENT_CHECK.json'
    if not gradient_file.exists():
        grade = measure_gradients(runtime, dataset, cfg, integration.GsprOfficialLoss(runtime.hypes['loss']['args']).to(runtime.device))
        write(gradient_file, dict(contract=contract, **grade))
    grade = read(gradient_file)
    if grade['contract'] != contract or grade['status'] != 'passed':
        raise ValueError('Train-only point supervision gradient audit failed')
    rows = epochs_on_disk(folder, contract, epochs)
    if rows:
        restore(folder/'epochs'/f'{len(rows):02d}'/'state.pth', model, optimizer, scheduler, criterion, contract, len(rows))
    with Adapter(model, train_variant=variant) as adapter:
        for epoch in range(len(rows)+1, epochs+1):
            base = {k: v.detach().clone() for k, v in params.items()}
            grads, logs, counts = Counter(), Counter(), Counter()
            stream = sha256()
            loader = cpu_epoch_sampler(torch, dataset, cfg, epoch, mode == 'smoke')
            torch.cuda.reset_peak_memory_stats(runtime.device)
            for step, (native, labels, audit_row) in enumerate(loader, 1):
                ego = train_utils.to_device(native, runtime.device)['ego']
                ego['epoch'] = epoch-1
                optimizer.zero_grad(set_to_none=True)
                result = model(ego)
                loss = criterion(result, ego['label_dict'], epoch=epoch-1)
                point, point_info = point_loss(result, labels.to(runtime.device))
                objective = loss + cfg['point_weight']*point
                if not torch.isfinite(objective):
                    raise ValueError(f'Nonfinite training objective {variant}/{epoch}/{step}')
                objective.backward()
                if not torch.stack([v.grad.isfinite().all() for v in model.parameters() if v.grad is not None]).all():
                    raise ValueError(f'Nonfinite gradients {variant}/{epoch}/{step}')
                for name, p in params.items():
                    grads[name] = max(grads[name], float(p.grad.detach().abs().max()) if p.grad is not None else 0.)
                optimizer.step()
                stream.update(bytes.fromhex(audit_row['batch']))
                count = {k: audit_row[k] for k in ('retained', 'added', 'unknown', 'fallback')}
                counts.update(steps=1, no_labels=int(not point_info['supervised_points']), **count)
                reg = original_regularizer(result).detach()
                logs.update(detection=float(loss.detach()-reg), regularizer=float(reg), point=float(point.detach()), total=float(objective.detach()))
                for key in ('balanced_bce', 'edm', 'wrong_evidence'):
                    logs[key] += float(point_info.get(key, 0.))
                if step == len(loader) or step % 25 == 0:
                    print(f'{variant} {epoch}/{epochs} update={step}/{len(loader)} loss={float(objective.detach()):.6f}', flush=True)
            expected = cfg['smoke_frames']//cfg['batch_size'] if mode == 'smoke' else 1010
            if counts['steps'] != expected or not counts['retained'] or not counts['added']:
                raise ValueError('Native batch count or source classes differ from the registered training plan')
            updates = {k: float((v.detach()-base[k]).abs().max()) for k,v in params.items()}
            families = {'.'.join(k.split('.')[:2]) if k.startswith('gec_degradation.') else k.split('.')[0] for k in params}
            if any(not any(grads[k] > 0 and updates[k] > 0 for k in params if k == f or k.startswith(f+'.')) for f in families):
                raise ValueError(f'At least one enabled module received no gradient and update: {variant}')
            scheduler.step()
            directory = folder/'epochs'/f'{epoch:02d}'
            save(directory/'weights.pth', model.state_dict())
            save(directory/'state.pth', state(model, optimizer, scheduler, criterion, epoch, contract))
            row = dict(contract=contract, epoch=epoch, paired_loader_sha256=stream.hexdigest(), counts=counts,
                      loss_mean={k: v/expected for k,v in logs.items()}, max_module_grad=grads, max_module_update=updates,
                      memory_peak_bytes=torch.cuda.max_memory_allocated(runtime.device), last_forward=adapter.snapshot,
                      gpu=os.environ['ROCR_VISIBLE_DEVICES'], hashes={n: digest(directory/n) for n in ('weights.pth','state.pth')})
            write(directory/'EPOCH.json', row)
            rows.append(row)
    require(Path(init['checkpoint']), init['weight'])
    require(audit, data['train_audit_sha256'])
    live = runtime.module_audit()
    if any(live.get(k) != v for k,v in native_modules.items()) or code_identity() != code:
        raise ValueError('Frozen implementation or OpenCOOD runtime changed')
    result = dict(variant=variant, mode=mode, shared=shared, epochs=rows, initial_acceptance=acceptance,
                  common_input=[r['paired_loader_sha256'] for r in rows],
                  checkpoint=dict(path=str(folder/'epochs'/f'{epochs:02d}'/'weights.pth'), sha=rows[-1]['hashes']['weights.pth']),
                  new_parameters=sum(p.numel() for p in params.values()), train_manifest_identity=identity(shared))
    write(folder/'TRAINING_LOSS_REPORT.json', result)
    files = ['TRAINING_LOSS_REPORT.json', 'GRADIENT_CHECK.json', 'INITIAL_CHECK.json']
    files += [f'epochs/{r["epoch"]:02d}/{name}' for r in rows for name in ('EPOCH.json','weights.pth','state.pth')]
    seal(folder, contract, files)
    return result
