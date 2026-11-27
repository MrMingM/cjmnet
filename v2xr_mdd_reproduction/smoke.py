"""Exercise the real batch-8 workflow, then check weather inference and resume."""
import gc
from functools import partial
import time

import torch

from checkpoint import restore, rng, save, seed, state
from common import atomic_json, read_json, sha256
from runtime import BATCH, SEED, loader
from v2xr_weather_l012.data import tensor_digest

from v2xr_mdd_reproduction.data import audit_samples, dataset_for
from v2xr_mdd_reproduction.evaluation import EVAL_SEEDS, WEATHERS, evaluate
from v2xr_mdd_reproduction.model import components, step
from v2xr_mdd_reproduction.training import empty_slots


def data_digest(batch):
    ego = batch['ego']
    return tensor_digest({key: ego[key] for key in (
        'processed_lidar', 'processed_radar', 'processed_de_lidar', 'record_len', 'label_dict')})


def full_state(model, criterion, optimizer, scheduler):
    return tensor_digest([model.state_dict(), criterion.state_dict(), criterion.loss_dict,
                          optimizer.state_dict(), scheduler.state_dict(), rng()])


def try_batch(attempts, root, batches, cfg, contract, recompute):
    strategy = 'unet_recompute' if recompute else 'eager'
    print(f'SMOKE real batch 8: {strategy}', flush=True)
    seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    stage = 'first_batch'
    try:
        model, criterion, optimizer, scheduler = components(cfg, len(batches), recompute)
        batch = next(iter(batches))
        if len(batch['ego']['record_len']) != BATCH:
            raise ValueError('Smoke received an incomplete training batch')
        first_empty = empty_slots(batch['ego'])
        first_digest = data_digest(batch)
        first, shapes = step(model, criterion, optimizer, batch, 0, inspect=True)
        del batch
        scheduler.step(0)
        stage = 'checkpoint_roundtrip'
        resume = root / 'smoke_state.pth'
        save(resume, state(model, optimizer, scheduler, criterion, 1, contract))
        expected = full_state(model, criterion, optimizer, scheduler)
        expected_next = data_digest(next(iter(batches)))
        model, criterion, optimizer, scheduler = components(cfg, len(batches), recompute)
        restore(resume, model, optimizer, scheduler, criterion, contract, 1)
        if full_state(model, criterion, optimizer, scheduler) != expected:
            raise ValueError('Full checkpoint state did not restore exactly')
        batch = next(iter(batches))
        if data_digest(batch) != expected_next:
            raise ValueError('First batch of the resumed epoch did not reproduce')
        stage = 'resumed_batch'
        second, _ = step(model, criterion, optimizer, batch, 1)
        del batch
        report = dict(strategy=strategy, status='complete', batch_size=BATCH,
                      losses=[first, second], first_batch_sha256=first_digest,
                      resumed_batch_sha256=expected_next, next_epoch_index=1,
                      resume_sha256=sha256(resume), shapes=shapes,
                      first_empty_slots=first_empty, parameters=sum(p.numel() for p in model.parameters()),
                      mdd_parameters=sum(p.numel() for p in model.mdd.parameters()))
        return model, criterion, report
    except torch.OutOfMemoryError as err:
        report = dict(strategy=strategy, status='out_of_memory', batch_size=BATCH,
                      stage=stage, error=str(err), optimizer_step_completed=stage != 'first_batch')
        return None, None, report
    finally:
        report_memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                             free_total_bytes=list(torch.cuda.mem_get_info()),
                             seconds=time.monotonic() - started)
        if 'report' in locals():
            report.update(report_memory)
            attempts.append(report)
            atomic_json(root / 'BATCH8_ATTEMPTS.json', attempts)


def verify_smoke(root, contract):
    result = read_json(root / 'SMOKE.json')
    if (result['status'] != 'complete' or result['contract'] != contract
            or any(sha256(root / p) != digest for p, digest in result['artifacts'].items())):
        raise ValueError('Smoke evidence does not match this execution')
    return result


def smoke(root, config, contract, data_receipt):
    marker = root / 'SMOKE.json'
    if marker.is_file():
        return verify_smoke(root, contract)
    seed(SEED)
    data, cfg = dataset_for(config, split='train')
    report = audit_samples(data)
    audit = root / 'DATA_AUDIT.json'
    atomic_json(audit, dict(status='complete', lr0_receipt=data_receipt, **report))

    # Start with a true 8-frame batch containing frames from the largest vehicle group.
    from torch.utils.data import Subset
    from inputs import TRAIN_MANIFEST

    scenes = [s for s in read_json(TRAIN_MANIFEST)['scenes'] if s['timestamps']]
    largest = max(scenes, key=lambda s: len(s['agents']))
    indices = [i for i, (scene, _) in enumerate(data.keys) if scene == largest['scene']][:16]
    if len(indices) != 16:
        raise ValueError('Cannot draw two real smoke batches from the largest scene group')
    batches = loader_subset(data, indices, Subset)
    attempts = []
    for recompute in (False, True):
        model, criterion, accepted = try_batch(attempts, root, batches, cfg, contract, recompute)
        if model is not None:
            break
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError('Both true batch-8 strategies ran out of memory. See BATCH8_ATTEMPTS.json.')
    optimizer_parameters = [p for p in model.parameters()]
    for p in optimizer_parameters:
        p.grad = None
    torch.cuda.empty_cache()
    weights = root / 'smoke_weights.pth'
    save(weights, model.state_dict())
    digest = sha256(weights)
    main = evaluate(model, criterion, config, root / 'smoke', WEATHERS, 12, contract, digest,
                    fast_smoke=True)
    if any(set(main['results'][w]['AP']) != {'O', 'O*', 'F'} for w in WEATHERS):
        raise ValueError('Smoke is missing an evaluation protocol')
    if any(p['rejected_geometry'].get('invalid_nms_candidates', 0) for p in main['performance'].values()):
        raise ValueError('Smoke produced invalid pre-NMS geometry')
    repeat = evaluate(model, None, config, root / 'smoke_repeat', WEATHERS, 1, contract, digest,
                      fast_smoke=True)
    alternate = evaluate(model, None, config, root / 'smoke_alt_seed', WEATHERS, 1, contract, digest,
                         seed=EVAL_SEEDS[1], fast_smoke=True)
    evaluate(model, None, config, root / 'smoke_native', ('clean',), 1, contract, digest)
    full_native = read_json(root / 'smoke_native/predictions/clean/000000.json')
    shortcut = read_json(root / 'smoke/predictions/clean/000000.json')
    if any(full_native[k] != shortcut[k] for k in ('prediction_state', 'prediction_boxes', 'scores', 'official_gt')):
        raise ValueError('Smoke envelope shortcut changed the completely native post-process result')
    maximum = {}
    for weather in WEATHERS:
        def prediction(directory):
            return read_json(root / directory / 'predictions' / weather / '000000.json')
        a, b = prediction('smoke'), prediction('smoke_repeat')
        if any(a[k] != b[k] for k in ('prediction_state', 'prediction_boxes', 'scores')):
            raise ValueError(f'Same-seed smoke prediction changed: {weather}')
        maximum[weather] = dict(same_seed_exact=True,
                                alternative_seed_prediction_changed=any(
                                    a[k] != prediction('smoke_alt_seed')[k] for k in
                                    ('prediction_state', 'prediction_boxes', 'scores')))
    files = ('DATA_AUDIT.json', 'BATCH8_ATTEMPTS.json', 'smoke_state.pth', 'smoke_weights.pth',
             'smoke/summary.json', 'smoke_repeat/summary.json', 'smoke_alt_seed/summary.json',
             'smoke_native/summary.json')
    result = dict(status='complete', contract=contract, batch8=accepted, recompute_unet=recompute,
                  inference_seed=EVAL_SEEDS[0], alternate_seed=EVAL_SEEDS[1], inference=main['performance'],
                  repeated_inference=maximum, smoke_scene=largest['scene'],
                  native_clean_frame_equal=True, evaluation_worker_seed=EVAL_SEEDS[0],
                  artifacts={p: sha256(root / p) for p in files})
    atomic_json(marker, result)
    return result


def loader_subset(data, indices, subset):
    """Use the unchanged LR0 loader options with an explicit real-frame cohort."""
    sample = subset(data, indices)
    sample.native = data.native
    return loader(sample, training=True)
