"""Verify source colors independently and keep exact within-file physical IDs."""
from collections import Counter
from pathlib import Path

import numpy as np

from .common import require_digest
from .reference.common import WEATHER, array_sha, patched
from .reference.dataset_adapter import Dataset as PairedDataset, verify_pair


def color_valid(points, color):
    return color.shape == (len(points),) and bool(np.isfinite(color).all()) and bool(((color >= 0) & (color <= 1)).all())


def summarize_labels(rows):
    out = {}
    clean_ok = bool(rows['clean'])
    for weather, clouds in rows.items():
        levels = sorted({v for sample in clouds for v in sample['levels']})
        bad = [sample['file'] for sample in clouds if not sample['valid']]
        nonzero = sum(sample['nonzero'] for sample in clouds)
        count = sum(sample['points'] for sample in clouds)
        if weather == 'clean':
            clean_ok &= not bad and levels == [0.]
        out[weather] = dict(levels=levels, invalid_files=bad, raw_points=count, nonzero=nonzero,
                            clouds=len(clouds))
    for weather, row in out.items():
        row['verified'] = bool(clean_ok and not row['invalid_files'] and (weather == 'clean' or (
            len(row['levels']) == 2 and row['levels'][0] == 0 and 0 < row['nonzero'] < row['raw_points'])))
        row['proxy'] = 'verified_recorded_source' if row['verified'] else 'point_count_only_insufficient_source_evidence'
    return out


class Dataset(PairedDataset):
    def audit_source(self, indices, weathers):
        from opencood.utils.pcd_utils import pcd_to_np

        use = ('clean', *weathers)
        rows = {w: [] for w in use}
        for n, index in enumerate(indices, 1):
            scene, stamp = self.keys[index]
            inputs = {r['relative']: r for r in self.files[scene, stamp]}
            for weather in use:
                roster = self.frames[index]['conditions'][weather]['context']['participating_cavs']
                for cav in roster:
                    rel = f'{scene}/{cav}/{stamp}{WEATHER[weather]}.pcd'
                    path = self.overlay / rel
                    if 'test' in path.resolve().parts:
                        raise ValueError(f'Unexpected test file in validation overlay: {path}')
                    require_digest(path, inputs[rel]['sha256'])
                    pc, green = pcd_to_np(str(path), get_weather=True)
                    valid = color_valid(pc, green)
                    rows[weather].append(dict(file=rel, valid=valid, points=len(pc),
                        levels=np.unique(green).tolist() if valid else [], nonzero=int((green != 0).sum()) if valid else 0))
            if n % 30 == 0 or n == len(indices):
                print(f'SOURCE LABEL AUDIT {n}/{len(indices)}', flush=True)
        return summarize_labels(rows)

    def read_labelled(self, index, weather, verified):
        from opencood.utils import pcd_utils
        from hgr_diagnostics.data import slot_source

        original = pcd_utils.pcd_to_np
        scene, stamp = self.keys[index]
        captured = {}
        active_cavs = self.frames[index]['conditions'][weather]['context']['participating_cavs']

        def capture(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if not kwargs.get('get_weather', False):
                return result
            pc, green = result
            rel = Path(path).relative_to(self.overlay)
            cav = rel.parts[1]
            if rel != Path(scene) / cav / (stamp + WEATHER[weather] + '.pcd') or cav in captured:
                raise ValueError(f'Source-label read differs from paired loader path: {path}')
            valid = color_valid(pc, green)
            if verified and cav in active_cavs and not valid:
                raise ValueError('Live source labels changed after the accepted input scan')
            if cav in active_cavs:
                tags = (green != 0).astype(np.int8) if verified else np.full(len(pc), -1, dtype=np.int8)
                captured[cav] = (pc, tags)
            # Native loader indexes the unused DeLiDAR stream by this array. Repair
            # malformed label shape only in that unused stream; physical XYZI is untouched.
            return (pc, green) if valid else (pc, np.ones(len(pc), dtype=np.float32))

        with patched(pcd_utils, 'pcd_to_np', capture):
            data = self.read_frame(index, weather)
        pairs = []
        for scan, slots in zip(data['scans'], data['slots'], strict=True):
            raw, label = captured[scan.cav]
            if not np.array_equal(raw, scan.raw_local):
                raise ValueError('The source-color row and the native XYZI row differ')
            active = slots.ids >= 0
            physical = label[scan.ids]
            exact = label[slots.ids[active]].copy()
            # The historical HGR check leaves identical XYZI rows with conflicting
            # labels unknown. Independently compare all remaining source identities.
            if verified:
                physical = slot_source(scan.points, physical, scan.points)
                lookup = np.full(len(label), -1, dtype=int)
                lookup[scan.ids] = np.arange(len(scan.ids))
                physical_ids = lookup[slots.ids[active]]
                if np.any(physical_ids < 0) or not np.array_equal(scan.points[physical_ids], slots.features['voxel_features'][active]):
                    raise ValueError('A native voxel point does not match its post-FOV physical row')
                from_values = physical[physical_ids]
                known = from_values >= 0
                if not np.array_equal(exact[known], from_values[known]):
                    raise ValueError('Native source identity and HGR exact-value check disagree')
                exact[~known] = -1
            pairs.append(dict(raw=label, physical=physical, slots=exact))
        data['source'] = pairs
        data['index'], data['weather'] = index, weather
        data['label_verified'] = verified
        data['slot_input_sha256'] = array_sha(*(arr for v in data['slots'] for arr in (v.ids, *v.features.values())))
        return data


def input_audit(data):
    rows = []
    for scan, slots, label in zip(data['scans'], data['slots'], data['source'], strict=True):
        def count(name):
            n = Counter(map(int, label[name]))
            return {'retained_class': n[0], 'added_class': n[1], 'unknown': n[-1]}
        rows.append(dict(cav=scan.cav, raw_points=len(scan.raw_local), after_official_filters=len(scan.points),
                         effective_slots=int((slots.ids >= 0).sum()), native_fallback_discarded=scan.fallback,
                         source_sensor_origin_ego_m=scan.matrix[:3, 3].tolist(),
                         source_raw=count('raw'), source_filtered=count('physical'), source_slots=count('slots')))
    return rows


__all__ = ['verify_pair']
