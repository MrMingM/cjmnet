"""Observe official preprocessing and bind it to the complete paired validation inventory."""
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random

import numpy as np

from .common import REPO, WEATHER, array_sha, patched, read, require_sha, select_even
from .target_protection import native_slots


@dataclass
class Scan:
    cav: str
    pose: tuple
    matrix: np.ndarray
    raw: np.ndarray
    points: np.ndarray
    ids: np.ndarray
    fallback: bool
    raw_local: np.ndarray = None


class Dataset:
    def __init__(self, paths, cfg, hypes):
        from common import jsonable
        from opencood.data_utils.datasets import build_dataset
        from scorw_diagnostics.voxel_trace import Tracer

        self.cfg, self.overlay = cfg, paths['overlay']
        audit = paths['audit']
        evidence = read(REPO / 'v2xr_protocol_audit/EVIDENCE.json')
        self.pins = {name: require_sha(audit / name, value) for name, value in evidence['d1b_artifacts'].items()}
        self.pins['per_frame.jsonl'] = require_sha(audit / 'per_frame.jsonl', cfg['gt_frame_sha256'])
        manifest = read(audit / 'input_manifest.json')
        protocol = read(audit / 'protocol.json')
        self.frames = [json.loads(line) for line in (audit / 'per_frame.jsonl').read_text('utf-8').splitlines()]
        self.keys = [tuple(row['frame_key']) for row in self.frames]
        if (len(self.keys) != cfg['frames'] or len(set(self.keys)) != len(self.keys)
                or [list(key) for key in self.keys] != manifest['frame_keys']
                or [row['index'] for row in self.frames] != list(range(len(self.keys)))
                or sum(len(row['conditions']['clean']['final_gt']) for row in self.frames) != cfg['fixed_targets']):
            raise ValueError('Paired validation identity or fixed Clean GT count differs')
        self.scenes, self.files = defaultdict(list), defaultdict(list)
        for i, key in enumerate(self.keys):
            self.scenes[key[0]].append(i)
        if len(self.scenes) != cfg['scenes']:
            raise ValueError('Expected six validation scenes')
        names = set()
        for row in manifest['files']:
            path = Path(row['relative'])
            if path.is_absolute() or '..' in path.parts or len(path.parts) != 3 or path in names:
                raise ValueError(f'Invalid input manifest path: {path}')
            names.add(path)
            key = (path.parts[0], path.name.split('_')[0].split('.')[0])
            self.files[key].append(row)
        if set(self.files) != set(self.keys):
            raise ValueError('Validation asset scope differs from frozen frame keys')
        self.models = {}
        for weather, suffix in WEATHER.items():
            h = deepcopy(hypes)
            h['validate_dir'], h['eval_sim'] = str(self.overlay), weather != 'clean'
            if suffix:
                h['sim_weather'] = suffix
            ref = deepcopy(protocol['evaluated_configs'][weather])
            ref['validate_dir'] = h['validate_dir']
            if jsonable(h) != ref:
                raise ValueError(f'Official evaluation configuration differs: {weather}')
            native = build_dataset(h, visualize=True, train=False)
            if (len(native) != cfg['frames'] or native.max_cav != 7 or not native.fov or not native.proj_first
                    or not native.use_Lidar or native.use_Radar or native.use_DeLidar or native.training or native.train):
                raise ValueError(f'Not the audited official LiDAR-only loader: {weather}')
            if len(native.scenario_database) != len(manifest['scenes']):
                raise ValueError('Official scenario roster differs from manifest')
            for i, scene in enumerate(manifest['scenes']):
                db = native.scenario_database[i]
                if list(db) != scene['agents'] or not db[scene['ego']]['ego']:
                    raise ValueError(f"Official vehicle roster differs: {scene['scene']}")
                for car, stamps in db.items():
                    if [key for key in stamps if key != 'ego'] != scene['timestamps']:
                        raise ValueError('Official vehicle timestamp inventory differs')
                    for stamp in scene['timestamps']:
                        expected = self.overlay / scene['scene'] / car / (stamp + suffix + '.pcd')
                        if Path(stamps[stamp]['lidar']) != expected:
                            raise ValueError(f'Official weather file pairing differs: {expected}')
            self.models[weather] = native
        self.pre = self.models['clean'].pre_processor
        self.tracer = Tracer(self.pre)

    def frame_input(self, index):
        hashes = {}
        for row in self.files[self.keys[index]]:
            name = row['relative']
            path = self.overlay / name
            if 'test' in path.resolve().parts or path.stat().st_size != row['size']:
                raise ValueError(f'Validation file identity differs: {path}')
            hashes[name] = require_sha(path, row['sha256'])
        return hashes

    def choose(self):
        pilot, probes = [], []
        for items in self.scenes.values():
            sample = select_even(items, self.cfg['pilot_per_scene'])
            pilot.extend(sample)
            probes.append(sample[len(sample)//2])
        smoke = select_even(probes, 2)
        single = next((i for i, row in enumerate(self.frames) if len(row['conditions']['clean']['context']['participating_cavs']) == 1), None)
        if single is not None and single not in smoke:
            smoke.append(single)
        return sorted(pilot), set(probes), sorted(smoke)

    def read_frame(self, index, weather, audited=True):
        """Keep raw IDs through the actual official shuffle, range, self and FOV filters."""
        import torch
        from opencood.data_utils.datasets.opv2v import intermediate_fusion_dataset as module
        from opencood.utils import box_utils
        from opencood.utils.transformation_utils import x1_to_x2
        from predict import live_gt_observer
        from support import compare_gt, corner_array

        native = self.models[weather]
        row, key = self.frames[index], self.keys[index]
        expected = row['conditions'][weather]['context']
        scans, voxels, boxes = [], [], []
        current = {}
        original_car, original_retrieve = native.get_item_single_car, native.retrieve_base_data
        original_fov, original_shuffle = native.mask_ego_fov_flag, module.shuffle_points

        def retrieve(*args, **kwargs):
            data, scene_index, stamp = original_retrieve(*args, **kwargs)
            db = native.scenario_database[scene_index]
            if (Path(next(iter(db.values()))[stamp]['yaml']).parent.parent.name, stamp) != key:
                raise ValueError(f'Official loader read a different scene or stamp: {key}')
            ego_pose = data[next(iter(data))]['params']['lidar_pose']
            if weather == 'clean':
                # Include every known annotation, including boxes dropped by the native point count or range gate.
                for item in data.values():
                    for obj in item['params']['vehicles'].values():
                        pose = [a+b for a, b in zip(obj['location'], obj['center'])] + list(obj['angle'])
                        tr = x1_to_x2(pose, ego_pose)
                        corners = box_utils.create_bbx(obj['extent']) @ tr[:3, :3].T + tr[:3, 3]
                        if not np.isfinite(corners).all() or min(obj['extent']) <= 0:
                            raise ValueError('Invalid raw official annotated box')
                        boxes.append(corners)
            if any(item['time_delay'] for item in data.values()):
                raise ValueError('Official paired validation is synchronous')
            return data, scene_index, stamp

        def shuffle(points):
            if current.get('stage') != 'shuffle':
                return original_shuffle(points)
            if points is not current['raw']:
                raise ValueError('Wrong sensor entered the official LiDAR shuffle')
            rng = np.random.RandomState(0)
            rng.set_state(np.random.get_state())
            current['ids'] = rng.permutation(len(points))
            result = original_shuffle(points)
            if not np.array_equal(points[current['ids']], result):
                raise ValueError('Official point identity disagrees with shuffle')
            current['stage'] = 'range'
            return result

        def filter_stage(func, stage, following):
            def wrapped(points, *args):
                value = func(points, *args)
                if current.get('stage') == stage:
                    tagged = np.column_stack((points, current['ids'].astype(np.float32)))
                    filtered = func(tagged, *args)
                    if not np.array_equal(filtered[:, :4], value):
                        raise ValueError(f'Official loader point identities changed at {stage}')
                    current.update(ids=filtered[:, 4].astype(np.int64), stage=following)
                return value
            return wrapped

        def fov(selected, points, ego_params):
            result = original_fov(selected, points, ego_params)
            if current.get('stage') == 'fov':
                tagged = np.column_stack((points, current['ids'].astype(np.float32)))
                checked = original_fov(selected, tagged, ego_params)
                if not np.array_equal(result, checked[:, :4]):
                    raise ValueError('Official LiDAR field-of-view identities changed')
                current.update(points=result.copy(), ids=checked[:, 4].astype(np.int64), stage='done')
            return result

        def car(selected, *args):
            raw = selected['lidar_np']
            if (raw.ndim != 2 or raw.shape[1] != 4 or raw.dtype != np.float32 or not np.isfinite(raw).all()
                    or len(raw) >= 2**24 or (raw[:, 3] < 0).any() or (raw[:, 3] > 1).any()):
                raise ValueError('Invalid official source XYZI')
            current.update(raw=raw, stage='shuffle')
            result = original_car(selected, *args)
            if current['stage'] != 'done':
                raise ValueError('Native LiDAR filters were not completely observed')
            matrix = np.asarray(selected['params']['transformation_matrix'])
            points, ids = current['points'], current['ids']
            raw_ego = raw.copy()
            if len(raw):
                raw_ego[:, :3] = box_utils.project_points_by_matrix_torch(raw[:, :3], matrix)
            if not np.allclose(raw_ego[ids, :3], points[:, :3], atol=3e-5, rtol=0) or \
                    not np.array_equal(raw_ego[ids, 3], points[:, 3]):
                raise ValueError('Projected LiDAR row identities differ')
            fallback = not np.array_equal(points, result['projected_lidar'])
            scans.append(Scan(str(selected['id']), tuple(selected['params']['lidar_pose']), matrix,
                              raw_ego, points, ids, fallback, raw.copy()))
            voxels.append({k: v.copy() for k, v in result['processed_lidar_features'].items()})
            current.clear()
            return result

        state, python = np.random.get_state(), random.getstate()
        np.random.seed(self.cfg['seed'] + index)
        random.seed(self.cfg['seed'] + index)
        try:
            with ExitStack() as stack:
                if audited:
                    for obj, name, hook in ((native, 'retrieve_base_data', retrieve), (native, 'get_item_single_car', car),
                            (module, 'shuffle_points', shuffle), (native, 'mask_ego_fov_flag', fov),
                            (module, 'mask_points_by_range', filter_stage(module.mask_points_by_range, 'range', 'self')),
                            (module, 'mask_ego_points', filter_stage(module.mask_ego_points, 'self', 'fov'))):
                        stack.enter_context(patched(obj, name, hook))
                raw_item = native[index]
        finally:
            np.random.set_state(state)
            random.setstate(python)
        batch = native.collate_batch_test([raw_item])
        ego = batch['ego']
        if not audited:
            return ego
        if ([s.cav for s in scans] != expected['participating_cavs'] or scans[0].cav != expected['ego']
                or int(ego['record_len'][0]) != len(scans) or not bool(ego['ego_flag'][0][0])):
            raise ValueError('Official active vehicle membership/order differs')
        for scan in scans:
            ref = next(v for v in expected['cavs'] if v['cav'] == scan.cav)
            if list(scan.pose) != ref['lidar_pose'] or not np.array_equal(scan.matrix, ref['transformation_matrix']):
                raise ValueError(f'Audited pose differs for {key}/{scan.cav}')
        _, native_gt = live_gt_observer(native.post_processor, batch, native.post_processor.generate_gt_bbx)
        compare_gt(native_gt, row['conditions'][weather]['final_gt'], f'{weather}/{key}')
        fixed = row['conditions']['clean']['final_gt']
        fixed_corners = corner_array(fixed)
        protected = np.unique(np.asarray(boxes, dtype=float).reshape(-1, 8, 3), axis=0)
        protected = np.concatenate((protected, fixed_corners))
        slots = [native_slots(self.pre, self.tracer, x.points, x.ids) for x in scans]
        for scan, before, after in zip(scans, voxels, slots):
            if not scan.fallback and any(not np.array_equal(x, after.features[k]) for k, x in before.items()):
                raise ValueError('A0 re-voxelization differs from native physical LiDAR')
        official = self.pre.collate_batch(voxels)
        if any(not torch.equal(x, ego['processed_lidar'][k]) for k, x in official.items()):
            raise ValueError('Native per-vehicle LiDAR collates differently from actual detector input')
        return dict(ego=ego, scans=scans, slots=slots, fixed=fixed, corners=fixed_corners, protected=protected,
                    input_sha=array_sha(*(x.points for x in scans)))


def verify_pair(clean, adverse):
    for field in ('record_len', 'anchor_box', 'transformation_matrix'):
        if not clean['ego'][field].equal(adverse['ego'][field]):
            raise ValueError(f'Paired inputs differ in {field}')
    for a, b in zip(clean['scans'], adverse['scans'], strict=True):
        if a.cav != b.cav or a.pose != b.pose or not np.array_equal(a.matrix, b.matrix):
            raise ValueError('Paired active vehicles or poses differ')
