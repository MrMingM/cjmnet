"""Bind LR0's native scorer to the R1 inference path and frozen Clean truth."""
from contextlib import ExitStack
from functools import partial

from common import identity, read_json
import metrics
from runtime import DATA, loader
from support import patched

from v2xr_mdd_reproduction.data import dataset_for
from v2xr_mdd_reproduction.model import detection_loss

WEATHERS = ('clean', 'fog', 'snow')
REFERENCE = DATA / 'logs/v2xr-lr0-v3/final_evaluation'
EVAL_SEEDS = (20261016, 20261018, 20261019)


def frame_seed(seed, key):
    return int(identity([seed, key])[:15], 16)


def seeded_loader(dataset, *, evaluation, limit, seed):
    import torch

    batches = loader(dataset, evaluation=evaluation, limit=limit)
    # The native loader shuffles raw points before limiting points per pillar.
    # Fix worker seeding independently of the diffusion noise seed.
    batches.generator = torch.Generator().manual_seed(EVAL_SEEDS[0])
    for key, batch in zip(dataset.keys[:limit], batches, strict=True):
        ego = batch['ego']
        if ego.pop('processed_de_lidar') is not None or ego['train']:
            raise ValueError('Evaluation data produced a denoising target')
        ego['r1_frame_seed'] = frame_seed(seed, key)
        yield batch


def check_fixed_truth(rows, expected, conditions, limit):
    for condition in conditions:
        actual = [r for r in rows if r['condition'] == condition]
        reference = expected[condition][:limit]
        if (len(actual) != limit
                or any(any(row[k] != old[k] for k in (
                    'condition', 'index', 'frame_key', 'fixed_ids', 'fixed_gt_identity', 'fixed_count'))
                       for row, old in zip(actual, reference, strict=True))
                or (limit == 829 and sum(row['fixed_count'] for row in actual) != 6235)):
            raise ValueError(f'Fixed Clean IDs, box geometry or counts changed: {condition}')


def disjoint_bounds_fast_path(original):
    """Exact zero intersection for disjoint, finite envelopes of valid boxes."""
    import numpy as np
    import shapely

    def iou(box, boxes):
        if not len(boxes):
            return original(box, boxes)
        lo_x, lo_y, hi_x, hi_y = box.bounds
        bounds = shapely.bounds(boxes)
        disjoint = ((hi_x < bounds[:, 0]) | (hi_y < bounds[:, 1]) |
                    (lo_x > bounds[:, 2]) | (lo_y > bounds[:, 3]))
        output = np.zeros(len(boxes), dtype=np.float32)
        if not disjoint.all():
            output[~disjoint] = original(box, np.asarray(boxes)[~disjoint])
        return output

    return iou


def evaluate(model, criterion, config, destination, conditions, limit, contract, weight_hash,
             seed=EVAL_SEEDS[0], fast_smoke=False):
    expected = {condition: [] for condition in WEATHERS}
    for row in read_json(REFERENCE / 'gt_manifest.json')['frames']:
        expected[row['condition']].append(row)

    native_replay = metrics.replay

    def verified_replay(out, evidence, eval_contract, manifests):
        # LR0 obtains F from Clean. Validate it before passing the cache to its scorer.
        clean = [dict(condition='clean', index=index, frame_key=key,
                      fixed_gt_identity=identity(frame['conditions']['clean']['final_gt']),
                      fixed_ids=[r['object_id'] for r in frame['conditions']['clean']['final_gt']],
                      fixed_count=len(frame['conditions']['clean']['final_gt']))
                 for index, (key, frame) in enumerate(zip(eval_contract['frame_keys'], evidence['frames'], strict=True))]
        for condition in conditions:
            check_fixed_truth([dict(r, condition=condition) for r in clean], expected, (condition,), limit)
        return native_replay(out, evidence, eval_contract, manifests)

    with ExitStack() as stack:
        stack.enter_context(patched(metrics, 'build', dataset_for))
        stack.enter_context(patched(metrics, 'loader', partial(seeded_loader, seed=seed)))
        stack.enter_context(patched(metrics, 'replay', verified_replay))
        if fast_smoke:
            from opencood.utils import common_utils

            if limit >= 829:
                raise ValueError('Smoke overlap shortcut is limited to the acceptance subset')
            stack.enter_context(patched(common_utils, 'compute_iou',
                                        disjoint_bounds_fast_path(common_utils.compute_iou)))
        score = metrics.evaluate(model, detection_loss(criterion) if criterion is not None else None,
                                 config, destination, conditions, limit, identity([contract, seed, fast_smoke]),
                                 weight_hash, loss=criterion is not None)
    check_fixed_truth(read_json(destination / 'gt_manifest.json')['frames'], expected, conditions, limit)
    return score
