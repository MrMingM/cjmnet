"""Inspect actual pairing, sidecar identity and scope before proposing P5 work."""
from collections import defaultdict
from pathlib import Path

from gspr_context_propagation_a7.common import select_even
from reference_weather.common import object_hash

from ..common import bound, checked, digest, env_path, protect, read, require, seal, write


def sample_frames(frames, limit):
    grouped = defaultdict(list)
    for row in frames:
        grouped[row['scene']].append(row)
    if not grouped:
        raise ValueError('No validation frames in the candidate manifest')
    base, extra = divmod(limit, len(grouped))
    chosen = [r for i, (_, rows) in enumerate(sorted(grouped.items())) for r in select_even(rows, base + (i < extra))]
    return chosen


def reference(root, mode):
    path = root / 'manifest.json'
    if not path.is_file():
        return dict(status='missing', file=str(path))
    manifest = read(path)
    if manifest['status'] != 'complete' or object_hash(manifest['protocol']) != manifest['identity']:
        raise ValueError('Reference-weather generation manifest is incomplete or changed')
    validation = manifest['splits']['validate']
    frames = read(root / 'validate_frames.json')
    if [[item['scene'], item['timestamp']] for item in frames] != validation['frame_keys']:
        raise ValueError('Reference-weather validation frame index differs')
    chosen = sample_frames(frames, 24 if mode == 'smoke' else 250)
    proof = []
    for row in chosen:
        for cav, original in row['entries']:
            relative = Path(row['scene']) / str(cav) / (row['timestamp'] + '.pcd')
            clean = root / 'clean/validate' / relative
            if clean.resolve(strict=True) != Path(original).resolve(strict=True) or 'test' in clean.resolve().parts:
                raise ValueError(f'Reference-weather Clean pair points at a different scan or split: {clean}')
            clear, yaml = digest(clean), digest(clean.with_suffix('.yaml'))
            for weather in sorted(validation['conditions']):
                receipt = root / 'records' / weather / 'validate' / relative.with_suffix('.json')
                evidence = read(receipt)
                target = root / weather / 'validate' / relative
                if (evidence['identity'] != manifest['identity'] or evidence['source_sha256'] != clear or evidence['yaml_sha256'] != yaml
                        or 'test' in target.resolve().parts or digest(target.with_suffix('.yaml')) != yaml):
                    raise ValueError(f'Reference-weather paired metadata or generation receipt differs: {receipt}')
                require(target, evidence['output_sha256'])
                proof.append(dict(relative=relative.as_posix(), weather=weather, receipt=digest(receipt),
                                  source=clear, annotation=yaml, generated=evidence['output_sha256']))
    return dict(status='paired_validation_verified', manifest=digest(path), split='validate',
                frames=[[x['scene'], x['timestamp']] for x in chosen], clouds=proof,
                generators={'fog': 'published Hahner fog; shared model family with SCOR-W-Fog',
                            'snow': 'Hahner snow', 'rain': 'LISA rain'},
                supports=dict(paired_annotations=True, original_point_index=False, added_or_replaced_identity=False,
                              optical_thickness=False, physical_strength_and_geometry_controls=False),
                proposed_scopes=['future registered target/background region swap after P3/P4c gate'],
                reason='The generation receipts record scan hashes but omit row provenance and per-path tau')


def physics_fixed(root):
    path = root / 'manifest.json'
    if not path.is_file():
        return dict(status='missing', file=str(path))
    manifest = read(path)
    return dict(status='metadata_inventory' if manifest.get('status') == 'complete' else 'unaccepted', manifest=digest(path),
                split='validate', source=manifest.get('source_roots', {}).get('validate'), conditions=manifest.get('conditions'),
                supports=dict(original_point_index=False, added_or_replaced_identity=False, optical_thickness=False),
                reason='Materialized RGB intensity and condition inventory require a separate exact paired scan/GT audit')


def declared_validate(manifest, root):
    if not manifest.is_file():
        return dict(status='validate_pair_manifest_missing', formal_test_present=(root / 'fog/test').is_dir(),
                    reason='A published test set cannot be used for training, pilot selection or parameter tuning')
    data = read(manifest)
    if data['split'] != 'validate' or not data['pairs']:
        raise ValueError('OPV2V-W needs independently bound nonempty Validate pairing')
    required = ('clean', 'weather', 'clean_yaml', 'weather_yaml')
    seen = set()
    for row in data['pairs']:
        key = tuple(row['frame'])
        if key in seen or len(key) != 4:
            raise ValueError('Duplicate or malformed Validate weather/scene/vehicle/time key')
        seen.add(key)
        for name in required:
            file = (root / row[name]['path']).resolve(strict=True)
            if root not in file.parents or 'test' in file.parts or 'validate' not in file.parts:
                raise ValueError(f'Pair escapes the registered Validate dataset: {file}')
            require(file, row[name]['sha256'])
        if row['clean_yaml']['sha256'] != row['weather_yaml']['sha256']:
            raise ValueError('Validate annotations or coordinates do not share the exact YAML identity')
        for name in required:
            p = Path(row[name]['path'])
            if p.parts[-3:-1] != key[1:3] or p.stem != key[3]:
                raise ValueError('Validate pair path does not match its scene, vehicle and timestamp')
    return dict(status='validate_paths_hashes_and_annotations_verified', pairs=len(seen), manifest=digest(manifest),
                supports=dict(paired_annotations=True, original_point_index=False, optical_thickness=False),
                context_gate='Need generation/source pairing evidence and positive P4c before any OPV2V-W region intervention')


def supervised_checkpoint(root):
    weights, config = (root / name for name in ('net_best_validation.pth', 'config.yaml'))
    if not all(path.is_file() for path in (weights, config)):
        return dict(status='historical_supervised_checkpoint_missing', root=str(root))
    expected = '93598c7f6cde8caa54155cde98bbe75ff2921481b24928a2172e2d6c5dd4c1'
    require(weights, expected)
    import yaml

    try:
        data = yaml.load(config.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f'Archived OPV2V configuration cannot be read: {config}') from exc
    if data['model']['core_method'] != 'point_pillar_gspr_attfuse':
        raise ValueError('Archived OPV2V checkpoint architecture differs from the A6 lineage')
    return dict(status='historical_supervised_checkpoint_verified', weights=str(weights), weights_sha256=expected,
                config=str(config), config_sha256=digest(config), requires_dataset_specific_evaluation_binding=True)


def run(root, folder, code, mode, resume):
    roots = dict(reference=env_path('S2_REFERENCE_ROOT', '/data/cjm/datasets/opv2v-reference-weather-v1'),
        physics_fixed=env_path('S2_PHYSICS_ROOT', '/data/new_disk/opv2v-physics-fixed-v1'),
        opv2vw=env_path('S2_OPV2VW_ROOT', '/data/new_disk/opv2v-w'))
    declared = env_path('S2_OPV2VW_VAL_PAIRS', roots['opv2vw'] / 'VALIDATE_PAIRS.json')
    model = env_path('S2_OPV2V_MODEL_DIR', '/data/cjm/datasets/logs/gspr_joint_full_v1_seed20260907_20260907_161155')
    protect(root, [*roots.values(), declared, model])
    inputs = [roots['reference'] / n for n in ('manifest.json', 'validate_frames.json')]
    inputs += [roots['physics_fixed'] / 'manifest.json', declared, model / 'config.yaml', model / 'net_best_validation.pth']
    contract = bound(folder, dict(code=code, mode=mode, roots={k: str(v) for k, v in roots.items()},
                         inputs={str(p): digest(p) if p.is_file() else None for p in inputs}), resume)
    if checked(folder):
        return
    audits = {'reference_weather': lambda: reference(roots['reference'], mode), 'physics_fixed': lambda: physics_fixed(roots['physics_fixed']),
              'opv2vw': lambda: declared_validate(declared, roots['opv2vw']), 'opv2v_supervised': lambda: supervised_checkpoint(model)}
    outcomes = {}
    for key, audit in audits.items():
        try:
            outcomes[key] = audit()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            outcomes[key] = dict(status='rejected', reason=str(exc))
    accepted_model = outcomes.pop('opv2v_supervised')
    write(folder / 'CROSS_DATASET_READINESS.json', dict(mode=mode, datasets=outcomes, model=accepted_model,
        status='preparation_only', physical_gate='wait_for_P3', context_gate='wait_for_P4c',
        future_physical_arms={'strength_restore': ['exact_retained_original_indices', 'paired_clean_intensity'],
          'simple_strength_control': ['registered_hard_returns', 'independent_Train_calibration'],
          'target_geometry': ['exact_original_indices', 'verified_missing_or_replaced_origin', 'fixed_target_annotations'],
          'background_geometry': ['exact_original_indices', 'verified_missing_or_replaced_origin', 'fixed_target_protection'],
          'joint': ['accepted_single_factors', 'per_path_tau_if_using_attenuated_restored_strength']}))
    seal(folder, contract, ('CROSS_DATASET_READINESS.json',))
