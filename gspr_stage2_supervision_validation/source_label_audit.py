"""Train-only weather source audit using frozen paired scans and source semantics."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from .common import REPO, WEATHERS, bound, checked, digest, read, require, seal, write
from .preflight import boot_cpu, train_manifest

SUFFIX = dict(clean='', fog='_fog_0.060', snow='_snow_2.5_2.0')


def colour_tags(points, green, weather, levels=None):
    from gspr_fusion_interference_a1a5.dataset_adapter import color_valid

    if (points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all()
            or not color_valid(points, green)):
        raise ValueError('Invalid official XYZI or green source channel')
    live = np.unique(green).tolist()
    if weather == 'clean' and any(v != 0 for v in live):
        raise ValueError('A Clean LiDAR scan carries nonzero source labels')
    if levels is not None and not set(live).issubset(levels):
        raise ValueError(f'{weather} source level differs from the accepted Train audit')
    return (green == 0).astype(np.int8), live


def xyz_keys(points):
    xyz = np.ascontiguousarray(points[:, :3], dtype='<f4')
    xyz[xyz == 0] = 0
    return xyz.view([('x', '<f4'), ('y', '<f4'), ('z', '<f4')]).ravel()


def paired_semantics(clean, scan, tags, count):
    reference = np.sort(xyz_keys(clean))
    rows = {}
    for label, name in ((1, 'retained'), (0, 'added')):
        eligible = np.flatnonzero(tags == label)
        sample = eligible[np.linspace(0, len(eligible)-1, min(count, len(eligible)), dtype=int)]
        coords = xyz_keys(scan[sample])
        # Exact membership tests the meaning of the independently recorded green class.
        # It supplies no training target and resolves no unmatched point.
        same = np.searchsorted(reference, coords, side='right') > np.searchsorted(reference, coords)
        rows[f'{name}_candidates'] = len(eligible)
        rows[f'{name}_sampled'] = len(sample)
        rows[f'{name}_exact_clean_xyz'] = int(same.sum())
    return rows


def run(folder, preflight, cfg, code, mode, resume):
    root = Path(preflight['train_root'])
    manifest_path = root / 'manifest.json'
    request = dict(code=code, mode=mode, train=str(root), manifest_sha256=digest(manifest_path),
                   official_runtime=preflight['runtime'], source_samples_per_cloud=cfg['source_samples_per_cloud'],
                   retained_min=cfg['retained_xyz_match_min'], added_max=cfg['added_xyz_match_max'])
    contract = bound(folder, request, resume)
    output = folder / 'TRAIN_SOURCE_LABEL_AUDIT.json'
    if checked(folder):
        if read(output)['status'] != 'verified':
            raise ValueError(f'Train provenance was rejected: {output}')
        return
    boot_cpu(preflight['runtime'])
    sys.path.append(str(REPO / 'gspr_e01'))
    from observe import module_inventory
    from opencood.utils import pcd_utils
    from gspr_e01.e1_data import inventory

    manifest = train_manifest(root, mode == 'pilot')
    pairs = inventory(manifest, root)
    selected = pairs['pairs']
    if mode == 'smoke':
        selected = [selected[i] for i in np.linspace(0, len(selected)-1, 24, dtype=int)]
    levels = {w: set() for w in WEATHERS}
    counts = {w: Counter() for w in WEATHERS}
    by_scene = defaultdict(Counter)
    failures = []
    for i, pair in enumerate(selected, 1):
        scene, cav, stamp = pair['key']
        cloud = {}
        for w in WEATHERS:
            path = (root / 'train' / pair['paths'][w]).resolve(strict=True)
            if 'test' in path.parts:
                raise ValueError(f'Train source points into a test split: {path}')
            require(path, pair['sha256'][w])
            points, green = pcd_utils.pcd_to_np(str(path), get_weather=True)
            try:
                tags, observed = colour_tags(points, green, w)
            except ValueError as exc:
                failures.append(dict(file=pair['paths'][w], reason=str(exc)))
                continue
            cloud[w] = (points, tags)
            levels[w].update(observed)
            counts[w].update(clouds=1, points=len(points))
            if w != 'clean' and 'clean' in cloud:
                support = paired_semantics(cloud['clean'][0], points, tags, cfg['source_samples_per_cloud'])
                counts[w].update(support)
                by_scene[scene, w].update(support)
        if i == len(selected) or i % 250 == 0:
            print(f'TRAIN SOURCE AUDIT {i}/{len(selected)} {scene}/{cav}/{stamp}', flush=True)

    scene_rows = []
    for (scene, w), row in sorted(by_scene.items()):
        retained = row['retained_exact_clean_xyz'] / row['retained_sampled'] if row['retained_sampled'] else None
        added = row['added_exact_clean_xyz'] / row['added_sampled'] if row['added_sampled'] else None
        scene_rows.append(dict(scene=scene, weather=w, retained_exact_fraction=retained, added_exact_fraction=added, **row))
        if ((retained is not None and retained < cfg['retained_xyz_match_min']) or
                (added is not None and added > cfg['added_xyz_match_max'])):
            failures.append(dict(scene=scene, weather=w, reason='Recorded class meaning failed paired-geometry verification'))
    for w in ('fog', 'snow'):
        if sorted(levels[w])[:1] != [0.] or len(levels[w]) != 2 or min(counts[w]['retained_sampled'], counts[w]['added_sampled']) == 0:
            failures.append(dict(weather=w, reason='Missing a verified retained or added class'))
    if levels['clean'] != {0.}:
        failures.append(dict(weather='clean', reason='No valid all-zero Clean reference class'))
    verify_runtime = module_inventory(Path(preflight['runtime']))
    require(manifest_path, request['manifest_sha256'])
    write(output, dict(status='rejected' if failures else 'verified', mode=mode, manifest_sha256=request['manifest_sha256'],
                      manifest_identity=manifest['identity'], pair_inventory=pairs['identity'], pairs_checked=len(selected),
                      green_levels={k: sorted(v) for k, v in levels.items()}, counts=counts, scene=scene_rows,
                      failures=failures, contract=contract, official_modules=verify_runtime,
                      semantics='official green=0 DeLiDAR retention, checked independently against paired Clean XYZ; no approximate label transfer'))
    seal(folder, contract, (output.name,))
    if failures:
        raise ValueError(f'Train provenance failed: {output}')
