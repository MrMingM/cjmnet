"""Use the archived LR0 predictions for the paired and per-target comparisons."""
from collections import Counter, defaultdict
import json

import numpy as np
import torch

from common import atomic_json, identity, read_json, sha256

from v2xr_mdd_reproduction.data import dataset_for
from v2xr_mdd_reproduction.evaluation import EVAL_SEEDS, REFERENCE, WEATHERS, frame_seed, seeded_loader


def paired(root, baseline, current):
    from v2xr_fusion_interaction.compare_paired import DRAWS, BLOCK_SIZE, block_slices, frames, scores

    out = root / 'final_evaluation'
    reference, candidate = frames(REFERENCE), frames(out)
    results = {}
    for weather in WEATHERS:
        old, new = reference[weather], candidate[weather]
        if (len(old) != 829 or sum(x[2] for x in old) != 6235
                or [x[:3] for x in old] != [x[:3] for x in new]):
            raise ValueError(f'Paired frame/target denominators differ: {weather}')
        strata = block_slices(old)
        blocks = [block for scene in strata for block in scene]
        boundaries = np.cumsum([0] + [len(scene) for scene in strata])
        generator = np.random.default_rng(20261112)
        draws = np.concatenate([np.sort(generator.integers(a, b, size=(DRAWS, b - a)), axis=1)
                                for a, b in zip(boundaries[:-1], boundaries[1:])], axis=1)
        a, a_samples = scores(old, blocks, draws)
        b, b_samples = scores(new, blocks, draws)
        for expected, replayed in ((baseline, a), (current, b)):
            if not np.isclose(expected['results'][weather]['AP']['F']['ap70'], replayed,
                              atol=1e-12, rtol=0):
                raise ValueError(f'Paired AP did not reconstruct the official result: {weather}')
        results[weather] = dict(delta_pp=100 * (b - a),
                                interval95_pp=np.quantile(100 * (b_samples - a_samples), [.025, .975]).tolist(),
                                scenes=len(strata), blocks=len(blocks))
    report = dict(results=results, block_frames=BLOCK_SIZE, draws=DRAWS, seed=20261112,
                  reference_sha256=sha256(REFERENCE / 'per_frame_metrics.jsonl'),
                  candidate_sha256=sha256(out / 'per_frame_metrics.jsonl'))
    atomic_json(root / 'PAIRED_RESULTS.json', report)
    return report


def matches(frame, record, target):
    found = {str(row['object_id']): row for row in frame['matched_pairs']['0.7']}
    if not found.keys() <= target.keys():
        raise ValueError('A matched target does not occur in fixed Clean truth')
    result = {}
    for key, row in found.items():
        center = np.asarray(record['prediction_boxes'][row['prediction_index']]).mean(axis=0)
        box_center = np.asarray(target[key]['corners']).mean(axis=0)
        result[key] = dict(iou=row['iou'], center_error_m=float(np.linalg.norm(center - box_center)))
    return result


def target_analysis(root, config):
    from v2xr_fusion_pot.diagnostics import added_false_boxes, fixed_metrics, object_support

    destination = root / 'final_evaluation'
    marker = root / 'TARGET_SUMMARY.json'
    path = root / 'TARGET_COMPARISONS.jsonl'
    run_id = identity([sha256(destination / 'summary.json'), sha256(REFERENCE / 'per_frame_metrics.jsonl')])
    if marker.is_file():
        previous = read_json(marker)
        if previous['identity'] != run_id or previous['traces_sha256'] != sha256(path):
            raise ValueError('Completed target analysis changed')
        return previous
    before, after = fixed_metrics(REFERENCE), fixed_metrics(destination)
    if before.keys() != after.keys():
        raise ValueError('Target traces have different frames')
    manifest = read_json(REFERENCE / 'prediction_manifest.json')
    hashes = {row['path']: row['sha256'] for row in manifest['files']}
    counts = {w: defaultdict(Counter) for w in WEATHERS}
    temp = path.with_suffix('.jsonl.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        for weather in WEATHERS:
            dataset, _ = dataset_for(config, condition=weather, visualize=True)
            batches = seeded_loader(dataset, evaluation=True, limit=829, seed=EVAL_SEEDS[0])
            for i, batch in enumerate(batches):
                frame = f'{weather}/{i}'
                relative = f'predictions/{weather}/{i:06d}.json'
                archived = REFERENCE / relative
                if sha256(archived) != hashes[str(archived)]:
                    raise ValueError(f'Archived LR0 prediction changed: {frame}')
                a, b = read_json(archived), read_json(destination / relative)
                fixed_record = read_json(destination / f'predictions/clean/{i:06d}.json')
                if any(row['frame_key'] != list(dataset.keys[i]) for row in (a, b, fixed_record)):
                    raise ValueError(f'Target analysis frame order differs: {frame}')
                fixed = fixed_record['official_gt']
                targets = {str(row['object_id']): row for row in fixed}
                support = object_support(batch['ego'], fixed, None, (-140.8, -40, .4, .4, 200, 704),
                                         dict(distance_edges_m=(30, 60)))
                old, new = matches(before[frame], a, targets), matches(after[frame], b, targets)
                fa, fb = false_boxes(a, before[frame]), false_boxes(b, after[frame])
                added = added_false_boxes(fa, fb)
                counts[weather]['all'].update(old_fp=len(fa), new_fp=len(fb), added_fp=added,
                                              removed_fp=len(fa) - len(fb) + added)
                for oid, observed in support.items():
                    previous, current = old.get(oid), new.get(oid)
                    event = ('kept' if previous and current else 'lost' if previous
                             else 'recovered' if current else 'missed_both')
                    points = observed['ego_lidar'] + observed['neighbor_lidar']
                    sparse = ('0' if not points else '1-5' if points <= 5 else '6-20' if points <= 20 else '21+')
                    labels = ('all', 'source/' + observed['source'],
                              'distance/' + observed['distance'], 'lidar_points/' + sparse)
                    for label in labels:
                        row = counts[weather][label]
                        row[event] += 1
                        if event == 'kept':
                            row['iou_delta_sum'] += current['iou'] - previous['iou']
                            row['center_error_delta_sum_m'] += current['center_error_m'] - previous['center_error_m']
                    stream.write(json.dumps(dict(weather=weather, frame_key=dataset.keys[i], object_id=oid,
                                                 event=event, r0=previous, r1=current, **observed),
                                            ensure_ascii=False, allow_nan=False) + '\n')
                if (i + 1) % 100 == 0 or i == 828:
                    print(f'TARGET {weather} {i + 1}/829', flush=True)
            if sum(counts[weather]['all'][k] for k in ('kept', 'lost', 'recovered', 'missed_both')) != 6235:
                raise ValueError(f'Did not analyze all fixed targets: {weather}')
    temp.replace(path)
    for strata in counts.values():
        for row in strata.values():
            if row['kept']:
                row['mean_iou_delta'] = row['iou_delta_sum'] / row['kept']
                row['mean_center_error_delta_m'] = row['center_error_delta_sum_m'] / row['kept']
    report = dict(identity=run_id, weather=counts, traces_sha256=sha256(path),
                  fp_alignment='greedy one-to-one BEV IoU >= 0.7',
                  distance_m=[30, 60], lidar_points=[0, 5, 20])
    atomic_json(marker, report)
    return report


def false_boxes(prediction, trace):
    matched = {row['prediction_index'] for row in trace['matched_pairs']['0.7']}
    return [box for i, box in enumerate(prediction['prediction_boxes'] or ()) if i not in matched]


def feature_readout(root, model, config, seed_value, weight_hash):
    """Measure feature repair on labeled training frames, after detection inference."""
    from checkpoint import seed
    from opencood.tools.train_utils import to_device

    marker = root / 'FEATURE_REPAIR.json'
    if marker.is_file():
        previous = read_json(marker)
        if previous['seed'] != seed_value or previous['checkpoint_sha256'] != weight_hash:
            raise ValueError('Completed feature diagnostic uses different weights or seed')
        return previous
    seed(20261017)
    data, _ = dataset_for(config, split='train')
    data.native.label_audit = {}
    model.eval()
    rows = []
    for index in range(12):
        data.native.label_audit.clear()
        item = data[index]
        batch = data.native.collate_batch_train([item])
        ego = to_device(batch['ego'], torch.device('cuda:0'))
        supervision = ego.pop('processed_de_lidar')
        key = data.keys[index]
        ego.update(train=False, r1_frame_seed=frame_seed(seed_value, key))
        captured = {}

        def hook(_, __, out):
            captured['raw'] = out['bf_spatial_features']

        with torch.no_grad():
            handle = model.mdd.register_forward_hook(hook)
            try:
                estimate = model(ego)['pred_feature']
            finally:
                handle.remove()
            target = model.scatter(model.lidar_pillar_vfe(
                dict(supervision, record_len=ego['record_len'])))['spatial_features']
            raw = captured['raw']
            active = (raw != 0) | (target != 0)
            count = int(active.sum())
            before, after = (float((x - target).square()[active].mean()) if count else None
                             for x in (raw, estimate))
        rows.append(dict(requested_frame=key, active_values=count, mse_input=before, mse_output=after,
                         label_inventory=data.native.label_audit.copy()))
    report = dict(training_frame_diagnostic=rows, seed=seed_value, checkpoint_sha256=weight_hash)
    atomic_json(marker, report)
    return report
