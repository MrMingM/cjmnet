"""One pass over the selected frames, sharing reads across all interventions."""
from time import perf_counter

import numpy as np

from .common import EXTRA, identity, load_receipt, save_receipt
from .dataset_adapter import load_cloud
from .feature_hooks import Comparison
from .interventions import apply, bounded_gain, choose_random_deletions, intensity_stats
from .provenance import load
from .voxel import flow, identical, reuse_control, voxelize


def calibrate(dataset, cfg):
    counts = []
    for frame in dataset.selection('calibration'):
        active, _ = dataset.active(frame)
        for cav in active:
            item = dataset.files(frame, cav, metadata=False, clouds=False)
            stats = item.receipt['stats']
            source = load(item.sidecar, item.row['points'], stats['output'], stats)
            gain = bounded_gain(source.tau[source.origin == 0], cfg['gain_max'])
            counts.append(dict(scene=frame[0], timestamp=frame[1], cav=cav, eligible=len(gain),
                               gain_sum=float(gain.sum()), hashes=item.hashes))
    count = sum(row['eligible'] for row in counts)
    if not count:
        raise ValueError('Independent training calibration has no eligible hard returns')
    return dict(method='Per-point mean of capped inverse attenuation on emitted origin=0, Train only',
                maximum_gain=cfg['gain_max'], training_manifest_sha256=dataset.manifest_sha256, clouds=counts, eligible=count,
                uniform_gain=sum(row['gain_sum'] for row in counts) / count)


def target_metadata(gt, ids, clouds, base, ego_pose, cfg):
    from scorw_diagnostics.point_flow import membership

    distance = np.linalg.norm(gt.mean(axis=1), axis=1)
    clean_count = np.zeros(len(gt), np.int64)
    fog_count = np.zeros(len(gt), np.int64)
    for cloud, slots in zip(clouds, base):
        members, count = membership(cloud.clean, cloud.pose, ego_pose, gt, cfg['point_box_tolerance_m'])
        eligible = np.zeros(len(cloud.clean), dtype=bool)
        source = cloud.provenance
        eligible[source.original_id[slots.effective & (source.origin == 0)]] = True
        for i, rows in enumerate(members):
            unique = rows[count[rows] == 1]
            clean_count[i] += len(unique)
            fog_count[i] += eligible[unique].sum()
    return dict(ids=ids, boxes=gt.tolist(), gt_sha256=identity(gt.tolist()), distance_m=distance.tolist(),
                clean_points=clean_count.tolist(), fog_hard_effective_points=fog_count.tolist())


def prepare(runtime, name, clouds, ego_pose, cfg, gain, base=None, c2=None):
    slots = []
    origins = []
    for i, cloud in enumerate(clouds):
        points, ids, keep = apply(name, cloud, cfg, gain=gain,
                                  remove=c2[i] if c2 is not None else None,
                                  original_slots=base[i].effective if base is not None else None)
        slot = voxelize(runtime, points, ids, keep, cloud.pose, ego_pose)
        slots.append(slot)
        if name == 'Clean':
            source = cloud.provenance
            mapped = np.full(len(cloud.clean), -1, dtype=np.int32)
            mapped[source.original_id] = source.origin
            origins.append(mapped[slot.source_rows])
        else:
            origins.append(cloud.provenance.origin[slot.source_rows])
        if name in {'A6b', 'A6c', 'A6b_fixed_slots'} and (origins[-1] == 1).any():
            raise ValueError('A weather row remained in a deletion condition')
        if name == 'A6b_fixed_slots' and not np.array_equal(slot.effective, keep):
            raise ValueError('Fixed-slot deletion changed the prescribed surviving point set')
    if name in {'A6a', 'A6d', 'C1', 'A6a_frozen_gspr', 'A6d_frozen_gspr'}:
        reuse_control(base, slots)
    return slots, origins


def intensity_by_cloud(clouds, base, distances, cfg, gain):
    return [dict(cav=c.cav, all_emitted=intensity_stats(c, np.ones(len(c.fog), dtype=bool), dist, cfg, gain),
                 a0_effective=intensity_stats(c, slot.effective, dist, cfg, gain))
            for c, slot, dist in zip(clouds, base, distances)]


def frame_work(dataset, frame, runtime, out, contract_id, names, has_features, gain, smoke):
    from scorw_r3.core import array_hash

    cfg = dataset.cfg
    files, active, ego = dataset.frame_files(frame)
    start = perf_counter()
    scene, stamp = frame
    key = dict(contract=contract_id, frame=list(frame), active=active,
               verified_inputs={cav: item.hashes for cav, item in files.items()})
    path = out / 'frames' / scene / (stamp + '.json')
    paths = {name: out / name / 'frames' / scene / (stamp + '.json') for name in names}
    shared = load_receipt(path, key) if path.exists() else None
    results = {name: load_receipt(file, key | {'experiment': name}) for name, file in paths.items() if file.exists()}
    if len(results) == len(names) and shared is not None:
        return shared, results, True

    gt, ids = dataset.fixed_gt(files, active, ego)
    historical_audit = dataset.audit_historical_gt(frame, gt, ids, active) if has_features else 'NON_DIAGNOSTIC_FRAME'
    clouds = [load_cloud(files[cav]) for cav in active]
    # Group C2 by the measured return position in the source vehicle's sensor frame.
    distances = [np.linalg.norm(c.fog[:, :3].astype(float), axis=1) for c in clouds]
    read_elapsed = perf_counter() - start
    start = perf_counter()
    base, base_origins = prepare(runtime, 'A0', clouds, ego, cfg, gain)
    base_elapsed = perf_counter() - start
    if shared is None:
        shared = dict(scene=scene, timestamp=stamp, active=active, includes_features=has_features, historical_gt_audit=historical_audit,
                      targets=target_metadata(gt, ids, clouds, base, ego, cfg), read_decode_s=read_elapsed,
                      source_receipts={cav: item.receipt['stats'] for cav, item in files.items()},
                      clouds=intensity_by_cloud(clouds, base, distances, cfg, gain))
        save_receipt(path, key, shared)
    elif identity(gt.tolist()) != shared['targets']['gt_sha256'] or ids != shared['targets']['ids']:
        raise ValueError('Reconstructed GT differs from committed frame')

    c2, c2_report, c2_elapsed = None, [], 0.
    if 'C2' in names and 'C2' not in results:
        c2_start = perf_counter()
        c2 = []
        for cloud, slot, dist in zip(clouds, base, distances):
            removal, groups = choose_random_deletions(cloud.provenance.origin, dist, slot.density, slot.effective,
                                                      cfg, *frame, cloud.cav)
            c2.append(removal)
            c2_report.append(dict(cav=cloud.cav, groups=groups))
        c2_elapsed = perf_counter() - c2_start

    references = {}
    comparison = Comparison(gt, runtime.pre.lidar_range[:3], runtime.pre.voxel_size, runtime.pre.grid_size, runtime.anchor_xy)
    frozen = None
    for name in names:
        existing = results.get(name)
        if existing is not None and (not has_features or name not in {'A0', 'Clean'}):
            continue
        print(f'  START {name} {scene}/{stamp}', flush=True)
        start = perf_counter()
        if name == 'A0':
            slots, origins = base, base_origins
        else:
            slots, origins = prepare(runtime, name, clouds, ego, cfg, gain, base, c2 if name == 'C2' else None)
        prep_elapsed = base_elapsed if name == 'A0' else perf_counter() - start
        fixed = frozen if name in EXTRA[:2] else None
        if name in EXTRA[:2] and fixed is None:
            raise ValueError('No exact A0 GSPR output available for frozen-reliability diagnostic')
        result, trace, weights = runtime.predict(slots, origins, gt, capture=has_features, fixed=fixed,
                                                  save_gspr=has_features and name == 'A0', fingerprint=smoke and name == 'A0')
        result['timing_s']['intervention_voxel_trace'] = prep_elapsed + (c2_elapsed if name == 'C2' else 0.)
        result['slot_identity_sha256'] = identity([dict(cav=c.cav, ids=array_hash(slot.ids),
                                                        coordinates=array_hash(slot.features['voxel_coords']))
                                                    for c, slot in zip(clouds, slots)])
        if name == 'A0':
            frozen = weights
            if smoke and existing is None:
                again_slots, again_origins = prepare(runtime, 'A0', clouds, ego, cfg, gain)
                again, _, _ = runtime.predict(again_slots, again_origins, gt, fingerprint=True)
                checked = ('boxes', 'scores', 'matches', 'output_tensor_hashes')
                if not identical(slots, again_slots) or any(result[k] != again[k] for k in checked):
                    raise ValueError(f'A0 repeat or hook equivalence failed on {scene}/{stamp}')
                runtime.assert_frozen()
                result['smoke_repeat'] = dict(slot_identity_exact=True, hook_on_off_equal=True, frozen_state_equal=True)
        if has_features:
            if name in {'A0', 'Clean'}:
                references[name] = trace
            if name == 'Clean':
                result['feature_pairs'] = {'A0': comparison.compare(trace, references['A0'], clean_pair=True),
                                           'A0_to_Clean': comparison.compare(references['A0'], trace, clean_pair=True)}
            elif name != 'A0':
                result['feature_pairs'] = {'A0': comparison.compare(trace, references['A0']),
                                           'Clean': comparison.compare(trace, references['Clean'], clean_pair=True)}
        if name != 'Clean':
            result['point_flow'] = [dict(cav=c.cav, **flow(slot, b, c.provenance.origin, dist, cfg))
                                    for c, slot, b, dist in zip(clouds, slots, base, distances)]
        if name == 'C2':
            result['c2_matching'] = c2_report
        if existing is None:
            save_receipt(paths[name], key | {'experiment': name}, result)
            results[name] = result
        elif any(result[k] != existing[k] for k in ('boxes', 'scores', 'matches', 'slot_identity_sha256')):
            raise ValueError('Reconstructed reference differs from previously committed predictions')
        # Keep only A0 and Clean feature references for the current frame.
        del result, trace, weights, slots, origins
        print(f'  PASS  {name} {scene}/{stamp}', flush=True)
    return shared, results, False
