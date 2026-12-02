"""Track raw LiDAR IDs through the unchanged native Train loader and collation."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

from gspr_context_propagation_a7.common import array_sha, patched
from gspr_context_propagation_a7.target_protection import native_slots
from hgr_diagnostics.data import slot_source

from .common import REPO, identity, require
from .source_label_audit import colour_tags


def build(runtime, train_root, manifest, audit, recipe):
    from opencood.data_utils.datasets import build_dataset

    sys.path.append(str(REPO / 'gspr_e01'))
    from gspr_e01.adapters import install_sampler, pair_key

    hypes = deepcopy(runtime.hypes)
    hypes.update(root_dir=str(train_root / 'train'), train_sim=True, eval_sim=False, sim_weather='_fog_0.060')
    native = build_dataset(hypes, visualize=False, train=True)
    source = runtime.paths['runtime'] / 'opencood/data_utils/datasets/opv2v/basedataset.py'
    sampling = (dict(method='frozen native T0', draw_order=['fog']*3 + ['clean']*4)
                if recipe == 'T0' else install_sampler(native, recipe, source))
    return LabelledTrainingDataset(native, train_root, manifest, audit, pair_key), sampling


def labels_for_slots(colour, points, ids, slots):
    valid = slots.ids >= 0
    labels = np.full(slots.ids.shape, -1, np.int8)
    if valid.any():
        safe = slot_source(points, colour[ids], points)
        local = np.full(len(colour), -1, dtype=np.int64)
        local[ids] = np.arange(len(ids))
        rows = local[slots.ids[valid]]
        if (rows < 0).any() or not np.array_equal(points[rows], slots.features['voxel_features'][valid]):
            raise ValueError('A supervised slot is not its registered original LiDAR row')
        labels[valid] = safe[rows]
    return labels


class LabelledTrainingDataset:
    def __init__(self, native, train_root, manifest, audit, pair_key):
        from scorw_diagnostics.voxel_trace import Tracer

        self.native, self.tracer, self.pair_key = native, Tracer(native.pre_processor), pair_key
        self.root = (Path(train_root) / 'train').resolve()
        self.levels = audit['green_levels']
        self.hashes = {r['relative']: r['sha256'] for r in manifest['files']}
        self.keys = []
        for i, scene in enumerate(manifest['scenes']):
            db = native.scenario_database[i]
            if list(db) != scene['agents'][:7] or not db[scene['ego']]['ego']:
                raise ValueError('Native Train scene, ego or CAV order differs from the accepted extraction')
            if any([stamp for stamp in v if stamp != 'ego'] != scene['timestamps'] for v in db.values()):
                raise ValueError('Native Train timestamps differ from the accepted extraction')
            self.keys.extend((scene['scene'], stamp) for stamp in scene['timestamps'])
        if len(self.keys) != 8083 or len(native) != len(self.keys) or not (native.train and native.train_sim and native.fov and native.proj_first) or native.use_DeLidar:
            raise ValueError('Unsupported native Train geometry, modality or sampling configuration')

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        from opencood.data_utils.datasets.opv2v import intermediate_fusion_dataset as module
        from opencood.utils import pcd_utils

        native = self.native
        original_read, original_car = pcd_utils.pcd_to_np, native.get_item_single_car
        original_retrieve, original_fov = native.retrieve_base_data, native.mask_ego_fov_flag
        original_shuffle = module.shuffle_points
        reads, retained, retries, current, captured = [], [], [], {}, {}

        def read_points(path, *args, **kwargs):
            resolved = Path(path).resolve(strict=True)
            rel = resolved.relative_to(self.root).as_posix()
            if 'test' in resolved.parts:
                raise ValueError(f'Train loader reached a test input: {resolved}')
            require(resolved, self.hashes[rel])
            result = original_read(path, *args, **kwargs)
            if kwargs.get('get_weather', False):
                points, green = result
                pair, weather = self.pair_key(resolved)
                labels, _ = colour_tags(points, green, weather, self.levels[weather])
                if len(points) >= 2**24:
                    raise ValueError('LiDAR raw ID cannot be carried exactly as float32')
                captured[id(points)] = (points, labels, rel)
                reads.append((pair, weather, self.hashes[rel]))
            return result

        def retrieve(i, *args, **kwargs):
            # The native loader re-enters __getitem__ after an empty Train target set.
            retained.clear()
            captured.clear()
            retries.append(int(i))
            result = original_retrieve(i, *args, **kwargs)
            for row in result[0].values():
                points, labels, _ = captured[id(row['lidar_np'])]
                if row['time_delay'] or not np.array_equal(row['de_lidar_np'], points[labels == 1]):
                    raise ValueError('Live source semantics or synchronous Train geometry changed')
            return result

        def shuffle(points):
            if points is not current.get('raw') or current['stage'] != 'shuffle':
                return original_shuffle(points)
            replay = np.random.RandomState(0)
            replay.set_state(np.random.get_state())
            ids = replay.permutation(len(points))
            result = original_shuffle(points)
            if not np.array_equal(points[ids], result):
                raise ValueError('Native LiDAR shuffle disagrees with original row IDs')
            current.update(ids=ids, stage='range')
            return result

        def filter_tracker(native_filter, stage, following):
            def wrapped(points, *args):
                result = native_filter(points, *args)
                if current.get('stage') == stage:
                    tagged = np.column_stack((points, current['ids'].astype(points.dtype)))
                    after = native_filter(tagged, *args)
                    if not np.array_equal(after[:, :4], result):
                        raise ValueError(f'Native LiDAR row audit failed at {stage}')
                    current.update(ids=after[:, 4].astype(np.int64), stage=following)
                return result
            return wrapped

        def fov(selected, points, ego):
            result = original_fov(selected, points, ego)
            if current.get('stage') == 'fov':
                ids = current['ids']
                xyz = module.box_utils.project_points_by_matrix_torch(current['raw'][ids, :3], selected['params']['transformation_matrix'])
                if not np.allclose(xyz, points[:, :3], rtol=0, atol=3e-5) or not np.array_equal(current['raw'][ids, 3], points[:, 3]):
                    raise ValueError('Native projection disagrees with original LiDAR IDs')
                checked = original_fov(selected, np.column_stack((points, ids.astype(points.dtype))), ego)
                if not np.array_equal(checked[:, :4], result):
                    raise ValueError('Native field-of-view LiDAR row audit failed')
                current.update(ids=checked[:, 4].astype(np.int64), stage='done', physical=result)
            return result

        def car(selected, *args):
            raw, source, path = captured[id(selected['lidar_np'])]
            current.update(raw=raw, stage='shuffle')
            result = original_car(selected, *args)
            if current['stage'] != 'done':
                raise ValueError('Native LiDAR callbacks changed')
            points, ids = current['physical'], current['ids']
            features = result['processed_lidar_features']
            fallback = result['projected_lidar'] is not points
            if fallback:
                labels = np.full(features['voxel_features'].shape[:2], -1, dtype=np.int8)
            else:
                slots = native_slots(native.pre_processor, self.tracer, points, ids)
                if any(not np.array_equal(features[k], v) for k, v in slots.features.items()):
                    raise ValueError('Supervision tracer disagrees with live native Train voxels')
                labels = labels_for_slots(source, points, ids, slots)
            retained.append((str(selected['id']), path, features, labels, fallback))
            current.clear()
            return result

        def unexpected_aug(*_args, **_kwargs):
            raise ValueError('Official Train invoked an unregistered world augmentation')

        with ExitStack() as stack:
            for obj, field, method in ((pcd_utils, 'pcd_to_np', read_points), (native, 'retrieve_base_data', retrieve),
                    (native, 'get_item_single_car', car), (native, 'mask_ego_fov_flag', fov), (module, 'shuffle_points', shuffle),
                    (module, 'mask_points_by_range', filter_tracker(module.mask_points_by_range, 'range', 'self')),
                    (module, 'mask_ego_points', filter_tracker(module.mask_ego_points, 'self', 'fov')),
                    (native.data_augmentor, 'forward', unexpected_aug)):
                stack.enter_context(patched(obj, field, method))
            batch = native[index]
        if not reads or len(retained) != batch['ego']['cav_num']:
            raise ValueError('Native Train CAV records and supervision slots disagree')
        evidence = dict(requested=int(index), actual=retries, reads=reads,
                        vehicles=[(c, p, fallback) for c, p, _, _, fallback in retained],
                        gt=list(map(str, batch['ego']['object_ids'])))
        batch['_stage2'] = (retained, identity(evidence))
        return batch

    def collate(self, samples):
        import torch

        tracked = [entry.pop('_stage2') for entry in samples]
        native = self.native.collate_batch_train(samples)
        if native is None:
            raise ValueError('Official Train collate returned no batch')
        ego = native['ego']
        if ego['record_len'].tolist() != [len(rows) for rows, _ in tracked]:
            raise ValueError('Native collate reordered CAVs')
        rows = [r for group, _ in tracked for r in group]
        features = ego['processed_lidar']
        coordinates = np.concatenate([np.pad(r[2]['voxel_coords'], ((0, 0), (1, 0)), constant_values=i) for i, r in enumerate(rows)])
        expected = dict(voxel_coords=coordinates, **{k: np.concatenate([r[2][k] for r in rows]) for k in ('voxel_features', 'voxel_num_points')})
        if any(not np.array_equal(features[k].numpy(), v) for k, v in expected.items()):
            raise ValueError('Native Train collate changed ordered LiDAR point slots')
        labels = np.concatenate([r[3] for r in rows])
        valid = np.arange(labels.shape[1])[None, :] < expected['voxel_num_points'][:, None]
        if np.any(labels[~valid] != -1):
            raise ValueError('Padding entered point supervision')
        values = [*expected.values(), ego['record_len'].numpy(), ego['object_bbx_center'].numpy(), ego['object_bbx_mask'].numpy(),
                  *[v.numpy() for _, v in sorted(ego['label_dict'].items())], labels]
        audit = dict(batch=identity(dict(traces=[trace for _, trace in tracked], xyzi_gt_and_labels=array_sha(*values))),
                     retained=int((labels == 1).sum()), added=int((labels == 0).sum()),
                     unknown=int((valid & (labels < 0)).sum()), fallback=sum(r[4] for r in rows))
        return native, torch.from_numpy(labels), audit
