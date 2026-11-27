"""Keep LR0's epoch commits, full-state resume and update budget."""
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch

from checkpoint import restore_rng, rng, seed
from common import atomic_json
from support import patched
import engine

from v2xr_mdd_reproduction.data import dataset_for
from v2xr_mdd_reproduction.evaluation import EVAL_SEEDS, evaluate
from v2xr_mdd_reproduction.model import components, step


def clean_validation(model, criterion, config, output, contract, weight_hash):
    training_rng = rng()
    try:
        seed(EVAL_SEEDS[0])
        return evaluate(model, criterion, config, output, ('clean',), 829, contract, weight_hash)
    finally:
        restore_rng(training_rng)


def empty_slots(ego):
    from empty_input import empty_slots as baseline

    out = baseline(ego)
    out['de_lidar'] = int(ego['record_len'].sum()) - len(ego['processed_de_lidar']['voxel_coords'][:, 0].unique())
    return out


def train(root, config, contract, recompute):
    with ExitStack() as stack:
        replacements = dict(build=dataset_for, components=partial(components, recompute=recompute),
                            train_step=step, clean_validation=clean_validation, empty_slots=empty_slots)
        for key, value in replacements.items():
            stack.enter_context(patched(engine, key, value))
        rows = engine.train(root, config, contract)
    if len(rows) != 20 or any(row['train_updates'] != 1010 for row in rows):
        raise ValueError('R1 must complete exactly twenty full epochs')
    atomic_json(Path(root) / 'history.json', rows)
    return rows
