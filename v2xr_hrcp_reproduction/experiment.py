"""Run LR0's training and evaluation protocol for the independent HRCP detector."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

import engine
import metrics
from checkpoint import seed
from common import atomic_json, identity, read_json, sha256
from runtime import SEED
from support import patched
from v2xr_mdd_reproduction import evaluation as scorer

from v2xr_hrcp_reproduction.data import build, empty_slots, local_lidar
from v2xr_hrcp_reproduction.model import Detector, components, step, warp

WEATHERS = scorer.WEATHERS
R0 = Path('/data/cjm/datasets/logs/v2xr-lr0-v3')
R1 = Path('/data/cjm/datasets/logs/v2xr-mdd-r1-v1')
R1_COMPLETE = 'e61e6c3918fe5e2a9e4e4aa77c04fa6e4f2ff79e2a4409bb3c8d3a42a4ec22e9'


def reference():
    if sha256(R1 / 'COMPLETE.json') != R1_COMPLETE:
        raise ValueError('Completed R1 reference changed')
    r1 = read_json(R1 / 'COMPLETE.json')
    for name in ('FINAL_RESULTS.json', 'selected.json', 'history.json', 'final_evaluation/summary.json'):
        if sha256(R1 / name) != r1['artifacts'][name]:
            raise ValueError(f'R1 final artifact changed: {name}')
    references = {}
    truth = {w: [] for w in WEATHERS}
    for r in read_json(R0 / 'final_evaluation/gt_manifest.json')['frames']:
        truth[r['condition']].append(r)
    for name, root in (('R0', R0), ('R1', R1)):
        result = read_json(root / 'FINAL_RESULTS.json')
        evaluation = result['evaluation']
        selected = result['selected']
        if sha256(selected['checkpoint']) != selected['sha256'] or evaluation['checkpoint_sha256'] != selected['sha256']:
            raise ValueError(f'Selected {name} checkpoint differs')
        directory = root / 'final_evaluation'
        for filename in ('gt_manifest.json', 'per_frame_metrics.jsonl'):
            if sha256(directory / filename) != evaluation['artifacts'][filename]:
                raise ValueError(f'{name} frozen evaluator artifact differs: {filename}')
        scorer.check_fixed_truth(read_json(directory / 'gt_manifest.json')['frames'], truth, WEATHERS, 829)
        references[name] = dict(root=str(root), evaluation=evaluation, selected=selected,
                                 final_sha256=sha256(root / 'FINAL_RESULTS.json'))
    return references


def evaluate(model, criterion, config, out, conditions, limit, contract, weight_hash, loss=False):
    with patched(scorer, 'dataset_for', build), patched(metrics, 'empty_slots', empty_slots):
        result = scorer.evaluate(model, criterion if loss else None, config, out, conditions, limit,
                                 contract, weight_hash, fast_smoke=limit < 829)
    return result


def alignment_smoke(root, config, contract):
    marker = root / 'ALIGNMENT_SMOKE.json'
    if marker.is_file():
        if read_json(marker)['contract'] != contract:
            raise ValueError('Alignment smoke contract changed')
        return
    seed(SEED)
    image = torch.zeros((1, 1, 9, 13), device='cuda:0')
    image[0, 0, 4, 7] = 1
    transform = torch.eye(4, device='cuda:0').unsqueeze(0)
    transform[0, 0, 3] = 1.6
    result = warp(image, transform, (-4.8, -3.2), .8)
    torch.testing.assert_close(result[0, 0, 4, 9], image.new_tensor(1.), atol=1e-5, rtol=0)
    transform[0, :2, :2] = image.new_tensor([[0, -1], [1, 0]])
    transform[0, 0, 3] = 0
    result = warp(image, transform, (-4.8, -3.2), .8)
    torch.testing.assert_close(result[0, 0, 5, 6], image.new_tensor(1.), atol=1e-5, rtol=0)
    data, cfg = build(config, condition='fog')
    candidates = []
    # Empty vehicle pillars are rare in some contiguous validation clips.
    probe_indices = list(range(12)) + list(range(12, len(data), 9))
    for index in probe_indices:
        sample = data[index]
        ego = sample['ego']
        for pts, matrix in zip(ego['projected_lidar'], ego['hrcp_to_ego'], strict=True):
            local = local_lidar(pts, matrix)
            np.testing.assert_allclose(local[:, :3] @ matrix[:3, :3].T + matrix[:3, 3],
                                       pts[:, :3], atol=3e-5, rtol=0)
        combined = np.concatenate(ego['projected_radar'], axis=0)
        expected = data.native.pre_processor.preprocess(combined)
        for key, values in ego['processed_radar'].items():
            np.testing.assert_array_equal(values[0], expected[key])
        empty_cars = sum(not len(data.native.pre_processor.preprocess(pts)['voxel_coords'])
                         for pts in ego['projected_radar'])
        candidates.append(dict(frame=data.keys[index], vehicles=ego['cav_num'], radar_points=len(combined),
                               retained_points=ego['hrcp_radar_counts'][1], empty_radar_cars=empty_cars))
        if ego['cav_num'] > 1 and empty_cars:
            break
    if not any(c['vehicles'] > 1 and c['empty_radar_cars'] for c in candidates):
        raise ValueError('No real fusion case with empty agent radar')
    model = Detector(cfg['model']['args']).to('cuda:0').eval()
    batch = data.native.collate_batch_test([sample])['ego']
    from opencood.tools.train_utils import to_device

    device = torch.device('cuda:0')
    batch = to_device({k: batch[k] for k in ('processed_lidar', 'processed_radar', 'record_len', 'hrcp_to_ego')}, device)
    batch['processed_radar'] = {key: value[:0] for key, value in batch['processed_radar'].items()}
    seen = []
    hook = model.fusion.register_forward_pre_hook(lambda _, args: seen.append(int(args[1].count_nonzero())))
    try:
        with torch.no_grad():
            prediction = model(batch)
    finally:
        hook.remove()
    if seen != [0] or not all(torch.isfinite(t).all() for t in prediction.values()):
        raise ValueError('Empty merged radar produced invalid input or detections')
    atomic_json(marker, dict(status='complete', contract=contract, translation=True, rotation=True,
                            real_fog_frames=candidates, empty_merged_radar_control=True))


def smoke_loader(dataset, training=False, evaluation=False, limit=None):
    from runtime import loader
    from inputs import TRAIN_MANIFEST
    from torch.utils.data import Subset

    if training and limit == 16:
        largest = max((s for s in read_json(TRAIN_MANIFEST)['scenes'] if s['timestamps']),
                      key=lambda scene: len(scene['agents']))
        indices = [i for i, (scene, _) in enumerate(dataset.keys) if scene == largest['scene']][:16]
        dataset = Subset(dataset, indices)
        dataset.native = dataset.dataset.native
        limit = None
    return loader(dataset, training=training, evaluation=evaluation, limit=limit)


def run_training(root, config, contract, smoke_only):
    alignment_smoke(root, config, contract)
    replacements = dict(build=build, components=components, train_step=step, empty_slots=empty_slots,
                        evaluate=evaluate)
    with ExitStack() as stack:
        for key, value in replacements.items():
            stack.enter_context(patched(engine, key, value))
        with patched(engine, 'loader', smoke_loader):
            engine.smoke(root, config, contract)
        print(f'HRCP SMOKE COMPLETE {root}', flush=True)
        if smoke_only:
            return None
        print('HRCP FORMAL START', flush=True)
        rows = engine.train(root, config, contract)
    if len(rows) != 20 or any(row['train_updates'] != 1010 for row in rows):
        raise ValueError('HRCP must complete exactly 20 LR0-budget epochs')
    atomic_json(root / 'history.json', rows)
    return rows


def comparison(root, references, evaluation):
    from v2xr_fusion_interaction.compare_paired import BLOCK_SIZE, DRAWS, block_slices, frames, scores

    directories = {name: Path(row['root']) / 'final_evaluation' for name, row in references.items()}
    directories['HRCP'] = root / 'final_evaluation'
    data = {name: frames(path) for name, path in directories.items()}
    all_scores = {name: row['evaluation'] for name, row in references.items()} | {'HRCP': evaluation}
    paired = {}
    for weather in WEATHERS:
        old = data['R0'][weather]
        if len(old) != 829 or sum(r[2] for r in old) != 6235:
            raise ValueError('Frozen paired sample size changed')
        strata = block_slices(old)
        blocks = [block for scene in strata for block in scene]
        end = np.cumsum([0] + [len(s) for s in strata])
        rng = np.random.default_rng(20261112)
        draws = np.concatenate([np.sort(rng.integers(a, b, size=(DRAWS, b - a)), axis=1)
                                for a, b in zip(end[:-1], end[1:])], axis=1)
        estimates = {}
        for name, rows in data.items():
            candidate = rows[weather]
            if [r[:3] for r in old] != [r[:3] for r in candidate]:
                raise ValueError(f'Paired frame keys or truth counts differ: {name}/{weather}')
            point, samples = scores(candidate, blocks, draws)
            if not np.isclose(point, all_scores[name]['results'][weather]['AP']['F']['ap70'], atol=1e-12, rtol=0):
                raise ValueError(f'Failed to reconstruct archived F AP70: {name}/{weather}')
            estimates[name] = point, samples
        point, sampled = estimates['HRCP']
        paired[weather] = {name: dict(delta_pp=100 * (point - p),
                                     interval95_pp=np.quantile(100 * (sampled - s), [.025, .975]).tolist())
                           for name, (p, s) in estimates.items() if name != 'HRCP'}
    paired_report = dict(weather=paired, draws=DRAWS, block_frames=BLOCK_SIZE,
                         inputs={name: sha256(path / 'per_frame_metrics.jsonl') for name, path in directories.items()})
    atomic_json(root / 'PAIRED_RESULTS.json', paired_report)
    return paired_report, all_scores


def finish(root, config, contract, rows, references):
    from opencood.hypes_yaml import yaml_utils
    from v2xr_mdd_reproduction.acceptance import bind

    best = min(rows, key=lambda r: (-r['clean_AP']['O']['ap70'], r['epoch']))
    selected = dict(epoch=best['epoch'], checkpoint=best['checkpoint'], sha256=best['checkpoint_sha256'],
                    clean_o_ap70=best['clean_AP']['O']['ap70'])
    bind(root / 'selected.json', selected)
    digest = sha256(selected['checkpoint'])
    if digest != selected['sha256']:
        raise ValueError('Selected HRCP weight changed')
    model = Detector(yaml_utils.load_yaml(str(config))['model']['args']).to('cuda:0')
    model.load_state_dict(torch.load(selected['checkpoint'], map_location='cpu', weights_only=True), strict=True)
    evaluation = evaluate(model, None, config, root / 'final_evaluation', WEATHERS, 829, contract, digest)
    paired, all_scores = comparison(root, references, evaluation)
    result = dict(status='complete', experiment='HRCP-Independent', contract=contract, selected=selected,
                  eval_sha256=sha256(root / 'final_evaluation/summary.json'),
                  references={k: v['final_sha256'] for k, v in references.items()}, evaluation=evaluation,
                  paired=paired, updates=sum(r['train_updates'] for r in rows), training_epochs=len(rows),
                  peak_train_gpu_allocated_bytes=max(r['peak_train_gpu_allocated_bytes'] for r in rows))
    lines = ['# HRCP-Independent 与 R0、R1', '',
             f"第 {selected['epoch']} 轮按 Clean O AP70 选中，权重 SHA256 `{digest}`。",
             '同一 V2X-R 验证集，三种天气每种 829 帧。固定真值每种 6235 个。', '',
             '| 天气 | 协议 | 方法 | AP30 | AP50 | AP70 |', '|---|---|---|---:|---:|---:|']
    for weather in WEATHERS:
        for protocol in ('O', 'O*', 'F'):
            for name, score in all_scores.items():
                row = score['results'][weather]['AP'][protocol]
                lines.append(f'| {weather} | {protocol} | {name} | '
                             + ' | '.join(f'{row[k]:.3%}' for k in ('ap30', 'ap50', 'ap70')) + ' |')
    lines += ['', 'F 协议 AP70 差值（百分点），区间按场景内连续 16 帧配对重采样。',
              '训练只有一个种子，区间反映本验证样本的波动。', '',
              '| 天气 | 对照 | 差值 | 95% 区间 |', '|---|---|---:|---:|']
    for weather, controls in paired['weather'].items():
        for control, row in controls.items():
            lo, hi = row['interval95_pp']
            lines.append(f"| {weather} | {control} | {row['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    report = root / 'COMPARISON.md'
    text = '\n'.join(lines) + '\n'
    if report.is_file():
        if report.read_text(encoding='utf-8') != text:
            raise ValueError('Existing HRCP comparison report differs')
    else:
        temporary = report.with_suffix('.tmp')
        temporary.write_text(text, encoding='utf-8', newline='\n')
        temporary.replace(report)
    bind(root / 'FINAL_RESULTS.json', result)
    artifacts = ('FINAL_RESULTS.json', 'COMPARISON.md', 'PAIRED_RESULTS.json',
                 'history.json', 'selected.json', 'final_evaluation/summary.json')
    bind(root / 'COMPLETE.json', dict(status='complete', artifacts={p: sha256(root / p) for p in artifacts}))
