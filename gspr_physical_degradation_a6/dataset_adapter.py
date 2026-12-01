"""Read-only relocated SCOR-W views and historical F targets."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .common import check_digest, digest, evenly, identity, read
from .provenance import Provenance, load


@dataclass
class Cloud:
    cav: str
    pose: list
    clean: np.ndarray
    fog: np.ndarray
    provenance: Provenance


@dataclass
class InputFiles:
    cav: str
    row: dict
    clean: Path
    fog: Path
    yaml: Path
    sidecar: Path
    receipt: dict
    hashes: dict


class Dataset:
    def __init__(self, root, clean_root, split, cfg):
        self.root, self.clean_root, self.split, self.cfg = root, clean_root, split, cfg
        self.manifest_path = root / 'manifests' / (split.upper() + '_SELECTION.json')
        data = read(self.manifest_path)
        self.manifest_sha256 = digest(self.manifest_path)
        self.layouts = {s['scene']: s for s in data['layout']}
        self.rows = {(r['scene'], r['timestamp'], r['cav']): r for r in data['rows']}
        self.keys = []
        expected = set()
        if data['split'] != split or len(self.layouts) != len(data['layout']):
            raise ValueError('Invalid SCOR-W split or duplicated scene')
        for scene, layout in self.layouts.items():
            if not re.fullmatch(r'[0-9_-]+', scene) or not layout['cavs'] or not layout['timestamps']:
                raise ValueError(f'Invalid scene layout: {scene}')
            if len(set(layout['cavs'])) != len(layout['cavs']) or any(
                    not re.fullmatch(r'-?\d+', cav) for cav in layout['cavs']):
                raise ValueError(f'Invalid CAV (vehicle) roster: {scene}')
            stamps = layout['timestamps']
            if stamps != sorted(set(stamps), key=int) or any(not t.isdigit() for t in stamps):
                raise ValueError(f'Invalid chronological order: {scene}')
            self.keys.extend((scene, t) for t in stamps)
            expected.update((scene, t, cav) for cav in layout['cavs'] for t in stamps)
        if list(self.layouts) != sorted(self.layouts) or set(self.rows) != expected or \
                len(self.rows) != len(data['rows']) or len(self.keys) != data['frames']:
            raise ValueError('Incomplete or unordered selection manifest')
        if split == 'validate' and (len(self.layouts), len(self.keys), len(self.rows)) != (
                cfg['expected_scenes'], cfg['expected_frames'], cfg['expected_clouds']):
            raise ValueError('Validate scope differs from the reviewed SCOR-W-Fog split')

    def selection(self, mode):
        if mode == 'full':
            return self.keys
        if mode in {'smoke', 'preflight', 'calibration'}:
            count = self.cfg['calibration_train_scenes' if mode == 'calibration' else 'smoke_scenes']
            return [(scene, self.layouts[scene]['timestamps'][len(self.layouts[scene]['timestamps']) // 2])
                    for scene in evenly(list(self.layouts), count)]
        return [(scene, stamp) for scene, layout in self.layouts.items()
                for stamp in evenly(layout['timestamps'], self.cfg['pilot_per_scene'])]

    def feature_keys(self, mode):
        # Exact same representative frame per scene in Pilot and Full.
        if mode == 'smoke':
            return set(self.selection(mode))
        sampled = {scene: evenly(layout['timestamps'], self.cfg['pilot_per_scene'])
                   for scene, layout in self.layouts.items()}
        return {(scene, stamps[len(stamps) // 2]) for scene, stamps in sampled.items()}

    def active(self, frame):
        scene, stamp = frame
        cavs = self.layouts[scene]['cavs']
        pose = self.rows[scene, stamp, cavs[0]]['pose']
        active = [cav for cav in cavs if np.linalg.norm(np.asarray(self.rows[scene, stamp, cav]['pose'][:2])
                                                        - pose[:2]) <= self.cfg['communication_m']]
        if not active or active[0] != cavs[0]:
            raise ValueError(f'Invalid ego/active vehicle selection: {frame}')
        return active[:self.cfg['max_cavs']], pose

    def files(self, frame, cav, *, metadata, clouds):
        scene, stamp = frame
        row = self.rows[scene, stamp, cav]
        relative = Path(self.split, scene, cav, stamp + '.pcd')
        if row['relative'] != relative.as_posix() or row['split'] != self.split:
            raise ValueError('Path/point identity mismatch in selection')
        clean = self.clean_root / relative
        fog = self.root / 'fog' / relative
        yaml_path = clean.with_suffix('.yaml')
        folder = self.root / 'records' / self.split / scene / 'clouds' / cav / stamp
        commit = read(folder / 'COMMIT.json')
        contract = read(folder / 'CONTRACT.json')
        if commit['status'] != 'passed' or commit['contract'] != contract['identity'] or \
                contract['identity'] != identity(contract['request']):
            raise ValueError(f'Invalid SCOR-W generation commit: {folder}')
        receipt_path = folder / 'RESULT.json'
        hashes = dict(receipt=check_digest(receipt_path, commit['hashes']['RESULT.json']))
        receipt = read(receipt_path)
        sidecar = folder / 'provenance.npz'
        if receipt['relative'] != relative.as_posix() or receipt['input_sha256'] != row['pcd_sha256'] or \
                receipt['yaml_sha256'] != row['yaml_sha256'] or \
                receipt['provenance_sha256'] != commit['hashes']['provenance.npz'] or \
                receipt['point_frame_identity'] != [self.split, scene, stamp, cav, row['pcd_sha256']]:
            raise ValueError(f'SCOR-W generation receipt disagrees with input identity: {folder}')
        if metadata:
            hashes['yaml'] = check_digest(yaml_path, row['yaml_sha256'])
        if clouds:
            hashes['clean'] = check_digest(clean, row['pcd_sha256'])
            hashes['fog'] = check_digest(fog, receipt['output_sha256'])
        if clouds or not metadata:
            hashes['provenance'] = check_digest(sidecar, receipt['provenance_sha256'])
        return InputFiles(cav, row, clean, fog, yaml_path, sidecar, receipt, hashes)

    def frame_files(self, frame):
        active, pose = self.active(frame)
        files = {cav: self.files(frame, cav, metadata=True, clouds=cav in active)
                 for cav in self.layouts[frame[0]]['cavs']}
        return files, active, pose

    def fixed_gt(self, files, active, ego_pose):
        import yaml
        from shared_weather_benchmark.audit import canonical_gt
        from shared_weather_benchmark.geometry import box_corners, inverse, object_matrix, pose_matrix

        metadata = {}
        for cav, item in files.items():
            # Matches the audited D6 loader for the hash-checked dataset YAML files.
            with item.yaml.open(encoding='utf-8') as stream:
                metadata[cav] = yaml.load(stream, Loader=yaml.Loader)
            if list(map(float, metadata[cav]['lidar_pose'])) != item.row['pose']:
                raise ValueError(f'Manifest pose differs from source metadata: {item.yaml}')
        if not any(row['vehicles'] for row in metadata.values()):
            return np.empty((0, 8, 3), np.float32), []
        objects, _ = canonical_gt(metadata, self.cfg['gt_merge_tolerance_m'])
        ids = []
        for key, obj in sorted(objects.items()):
            center = np.asarray(object_matrix(obj))[:3, 3]
            if key != active[0] and min(np.linalg.norm(center - files[v].row['pose'][:3]) for v in active) \
                    <= self.cfg['object_range_m']:
                ids.append(key)
        m = np.asarray(inverse(pose_matrix(ego_pose)))
        boxes = np.asarray([np.asarray(box_corners(objects[key])) @ m[:3, :3].T + m[:3, 3]
                            for key in ids], dtype=np.float32).reshape(-1, 8, 3)
        bounds = self.cfg['gt_range']
        keep = ((boxes[:, :, :2] >= bounds[:2]) & (boxes[:, :, :2] <= bounds[3:5])).all(axis=(1, 2))
        return boxes[keep], [key for key, ok in zip(ids, keep) if ok]

    def audit_historical_gt(self, frame, gt, ids, active):
        scene, stamp = frame
        path = self.root / 'stages' / 'D6' / 'frames' / scene / stamp / 'RESULT.json'
        if not path.is_file():
            return 'D6_GT_CACHE_ABSENT'
        record = read(path)
        if (record['scene'], record['timestamp']) != frame or record['cavs'] != active or \
                record['GT_ids'] != ids or record['clean_GT_sha256'] != identity(gt.tolist()):
            raise ValueError(f'Reconstructed fixed GT or vehicle list differs from D6: {scene}/{stamp}')
        return 'D6_GT_AND_ROSTER_EXACT'


def load_cloud(item):
    from scorw_dataset.io import read_points

    clean, fog = read_points(item.clean), read_points(item.fog)
    provenance = load(item.sidecar, item.row['points'], len(fog), item.receipt['stats'])
    hard = provenance.origin == 0
    if len(clean) != item.row['points'] or not np.allclose(fog[hard, :3], clean[provenance.original_id[hard], :3],
                                                          atol=2e-5, rtol=0):
        raise ValueError(f'Paired hard-return geometry or original row count differs: {item.fog}')
    return Cloud(item.cav, item.row['pose'], clean, fog, provenance)
