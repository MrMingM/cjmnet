"""Pair each weather with a single physical Clean read; all effects start at A0."""
import numpy as np

from .background_interventions import prepare
from .common import array_sha, identity
from .dataset_adapter import verify_pair
from .feature_hooks import compare
from .propagation_diagnostics import lock_target_reliability, scale_patch, scatter_background
from .target_protection import Geometry


def assert_equal(before, after, label):
    fields = ('boxes', 'scores', 'none', 'matches', 'tensor_hashes')
    if any(before.get(key) != after.get(key) for key in fields):
        raise ValueError(f'Baseline identity check failed: {label}')


def geometry(dataset, clean):
    limits = dataset.pre.lidar_range
    return Geometry(clean['protected'], clean['corners'], limits[:3], dataset.pre.voxel_size, dataset.pre.grid_size)


def supports(base):
    from opencood.pcdet_utils.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu
    boxes = np.asarray([row['box'] for row in base['fixed']], dtype=np.float32).reshape(-1, 7)
    values = []
    for slot in base['slots']:
        points = slot.features['voxel_features'][slot.ids >= 0, :3]
        if len(boxes) and len(points):
            n = np.asarray(points_in_boxes_cpu(np.ascontiguousarray(points), boxes[:, [0, 1, 2, 5, 4, 3, 6]])).sum(1)
        else:
            n = np.zeros(len(boxes), int)
        values.append(n.tolist())
    return values


def clean_check(dataset, runtime, index, clean, geo, probe, smoke):
    radius = dataset.cfg['radius_m']
    region = geo.region(0, radius)
    owners = range(len(clean['slots']))
    original, obs = runtime.infer(dataset, clean, clean['slots'], geo, observe=probe, fingerprint=True)
    after, audit, _, _ = prepare(dataset, clean, clean, geo, region, owners)
    same, _ = runtime.infer(dataset, clean, after, geo, fingerprint=True)
    assert_equal(original, same, 'Clean → Clean restoration')
    if smoke:
        original['smoke'] = parity(dataset, runtime, index, 'clean', clean, geo, original)
    original.update(geometry_audit=audit, clean_same_condition_exact=True, physical_lidar_fallbacks=[s.cav for s in clean['scans'] if s.fallback])
    return original, obs


def parity(dataset, runtime, index, weather, base, geo, baseline):
    repeated, _ = runtime.infer(dataset, base, base['slots'], geo, fingerprint=True)
    assert_equal(baseline, repeated, f'{weather} exact repeat and observer/no observer')
    fallback = [s.cav for s in base['scans'] if s.fallback]
    single_pillar = sum(len(x.ids) for x in base['slots']) == 1
    if not fallback and not single_pillar:
        official = dict(base, ego=dataset.read_frame(index, weather, audited=False))
        if any(not v.equal(official['ego']['processed_lidar'][k]) for k, v in base['ego']['processed_lidar'].items()):
            raise ValueError('Official unobserved data loading differs')
        native, _ = runtime.infer(dataset, official, None, geo, fingerprint=True, native=True)
        assert_equal(baseline, native, f'{weather} untouched official physical LiDAR forward')
    runtime.check_state()
    return dict(exact_repeat=True, observer_parity=True, exact_native_without_fallback=not fallback and not single_pillar,
                single_pillar_axis_adapter=single_pillar,
                removed_official_lidar_fallbacks=fallback, unchanged_weights_bn=True)


def verify_control(real, random):
    rows = []
    for a, b in zip(real, random, strict=True):
        if not a['edited_vehicle']:
            continue
        def gap(field):
            return b[field] - a[field] if b[field] is not None and a[field] is not None else None
        def hist_l1(x, y):
            n = max(len(x), len(y))
            return int(np.abs(np.pad(x, (0, n-len(x)))-np.pad(y, (0, n-len(y)))).sum())
        rows.append(dict(cav=a['cav'], same_vehicle=b['edited_vehicle'], same_region=a['region_cells'] == b['region_cells'],
                         net_point_error=gap('net_points'), changed_pillar_error=gap('changed_voxels'),
                         active_slot_count_error=gap('new_slots'), intensity_shift_error=gap('intensity_quantile_change'),
                         l2sq_slot_change_error=gap('slot_input_l2sq'),
                         density_hist_l1=hist_l1(a['density_after'], b['density_after']),
                         boundary_hist_l1=hist_l1(a['boundary_m_hist'], b['boundary_m_hist'])))
    return rows


def weather_frame(dataset, runtime, index, weather, clean, clean_obs, geo, names, probe, smoke):
    cfg = dataset.cfg
    base = dataset.read_frame(index, weather)
    verify_pair(clean, base)
    n = len(base['slots'])
    all_owners, peers = tuple(range(n)), tuple(range(1, n))
    region = geo.region(0, cfg['radius_m'])
    empty_mask = np.zeros((n, *region.shape), bool)
    original, base_obs = runtime.infer(dataset, base, base['slots'], geo, observe=probe, fingerprint=smoke or n == 1)
    _, audit, _, _ = prepare(dataset, base, clean, geo, region, ())
    original.update(geometry_audit=audit, physical_lidar_fallbacks=[s.cav for s in base['scans'] if s.fallback])
    if probe:
        original['features'] = {'Clean': compare(base_obs, clean_obs, geo, runtime.strides, empty_mask, cfg)}
    if smoke:
        original['smoke'] = parity(dataset, runtime, index, weather, base, geo, original)
    solo, _ = runtime.infer(dataset, base, base['slots'][:1], geo, candidate_trace=False, fingerprint=smoke)
    if smoke:
        # Genuine single-CAV frames are included when present. Otherwise test an actual ego scan in isolation.
        isolated = dict(base, scans=base['scans'][:1], slots=base['slots'][:1])
        isolated_slots, _, _, _ = prepare(dataset, isolated, clean, geo, region, ())
        checked, _ = runtime.infer(dataset, isolated, isolated_slots, geo, candidate_trace=False, fingerprint=True)
        assert_equal(solo, checked, f'{weather} single-car peer-intervention identity')
        original['smoke']['single_vehicle_noop'] = 'native_frame' if n == 1 else 'isolated_ego_from_native_frame'
    out = {'A0': original, 'Single_Ego': solo}
    if 'point_support' not in clean:
        clean['point_support'] = supports(clean)
    original_count, weather_count = clean['point_support'], supports(base)
    out['A0']['cohorts'] = target_cohorts(original, solo, original_count, weather_count, base)
    restored, restored_obs, restored_mask, scope = None, None, None, None

    def run(name, slots, masks, audit=None, changes=None, hooks=(), fingerprint=False):
        print(f'  START {weather}/{name} frame={index}', flush=True)
        row, obs = runtime.infer(dataset, base, slots, geo, hooks=hooks, observe=probe, fingerprint=fingerprint)
        if audit is not None:
            row['geometry_audit'], row['background'] = audit, changes
        if probe:
            row['features'] = {'A0': compare(obs, base_obs, geo, runtime.strides, masks, cfg, slots, base['slots']),
                               'Clean': compare(obs, clean_obs, geo, runtime.strides, empty_mask, cfg)}
        out[name] = row
        print(f'  PASS {weather}/{name} frame={index}', flush=True)
        return row, obs

    for name in names:
        if name == 'A0':
            continue
        order = {'A7a': (0,), 'A7b': peers, 'A7c': all_owners}
        owners = order.get(name, all_owners)
        rng = None
        if name.startswith('A7d_'):
            seed = int(name.split('_')[-1])
            rng = np.random.default_rng(int(identity([seed, weather, *dataset.keys[index]])[:16], 16))
        slots, protection, changes, masks = prepare(dataset, base, clean, geo, region, owners, rng)
        row, obs = run(name, slots, masks, protection, changes, fingerprint=name == 'A7b' and n == 1)
        if name == 'A7b' and n == 1:
            assert_equal(original, row, 'native single-vehicle frame A7b')
            row['single_vehicle_noop_exact'] = True
        if name == 'A7c':
            restored, restored_obs, restored_mask, scope = slots, obs, masks, changes
        if rng is not None:
            if scope is None:
                raise ValueError('A7d requires prior A7c on same frame')
            row['matched_random_control'] = verify_control(scope, changes)
    if probe and restored_obs is not None:
        if len(base_obs.coords) and len(restored_obs.coords):
            lock = lock_target_reliability(runtime, geo, base_obs, restored_obs, base['slots'], restored)
            row, observed = run('D2', restored, restored_mask, hooks=(lock,))
            base_target = geo.protected[base_obs.coords[:, 2], base_obs.coords[:, 3]]
            after_target = geo.protected[observed.coords[:, 2], observed.coords[:, 3]]
            locked = observed.points[after_target, :, 0]
            if not np.array_equal(locked, base_obs.points[base_target, :, 0]):
                raise ValueError('D2 failed to restore the original protected point reliability')
            row['hook_audit'] = dict(locked_voxels=int(after_target.sum()),
                    locked_valid_slots=int(observed.point_valid[after_target].sum()), reliability_sha256=array_sha(locked))
            del observed
            d3 = scatter_background(runtime, geo, region, base_obs, restored_obs)
            scatter_delta = ((restored_obs.maps['scatter'] != base_obs.maps['scatter']).any(1) & region[None])
            row, observed = run('D3', base['slots'], scatter_delta, hooks=(d3,))
            protected = observed.maps['scatter'][..., geo.protected]
            if not np.array_equal(protected, base_obs.maps['scatter'][..., geo.protected]):
                raise ValueError('D3 protected Scatter feature changed')
            row['hook_audit'] = dict(protected_scatter_sha256=array_sha(protected), changed_background_cells=int(scatter_delta.sum()))
            del observed
            for scale, _ in enumerate(runtime.strides):
                for label, owners in (('ego', (0,)), ('peer', peers)):
                    if not owners:
                        continue
                    for route in ('fusion', 'continuation'):
                        if route == 'continuation' and scale == len(runtime.strides)-1:
                            continue
                        hook = scale_patch(runtime, geo, scale, owners, restored_obs, route)
                        d4, observed = run(f'D4_{route}_{label}_s{scale+1}', base['slots'], empty_mask, hooks=(hook,))
                        invariant = ([f'backbone_{k}' for k in range(len(runtime.strides)) if k != scale]
                                     if route == 'fusion' else [f'backbone_{k}' for k in range(scale+1)])
                        if any(not np.array_equal(observed.maps[tag], base_obs.maps[tag]) for tag in invariant):
                            raise ValueError(f'D4 patched the wrong scale route: {route}/{scale}')
                        d4['hook_audit'] = dict(route=route, owners=list(owners), unaffected_branch_layers=invariant)
                        del observed
        else:
            out['A0']['diagnostic_skip'] = 'At least one frame condition has no physical LiDAR voxels'
        for inner, outer in [(0, r) for r in cfg['diagnostic_radii_m'] if r != cfg['radius_m']] + cfg['diagnostic_bands_m']:
            alt = geo.region(inner, outer)
            slots, protection, changes, masks = prepare(dataset, base, clean, geo, alt, all_owners)
            run(f'R{inner}_{outer}', slots, masks, protection, changes)
    return out


def target_cohorts(base, solo, clean_counts, adverse_counts, sample):
    hits = {str(r['object_id']) for r in base['matches']['0.7']['pairs']}
    single = {str(r['object_id']) for r in solo['matches']['0.7']['pairs']}
    result = {}
    for i, row in enumerate(sample['fixed']):
        oid = str(row['object_id'])
        c, w = [x[i] for x in clean_counts], [x[i] for x in adverse_counts]
        result[oid] = dict(original_correct=oid in hits, original_miss=oid not in hits, single_hit_cooperative_miss=oid in single-hits,
                           weak_ego_peer_support=bool(c[0] and w[0] < .7*c[0] and any(w[1:])),
                           distance_ego_m=float(np.linalg.norm(sample['corners'][i].mean(0))),
                           clean_ego_slots=c[0], weather_ego_slots=w[0], weather_total_slots=sum(w),
                           clean_total_slots=sum(c), slots_by_vehicle=w)
    return result


def frame_key(data, index, protocol):
    files = data.frame_input(index)
    return dict(contract=protocol, frame=list(data.keys[index]), input_files_sha256=identity(files),
                fixed_gt_sha256=identity(data.frames[index]['conditions']['clean']['final_gt']))


def frame_data(dataset, index):
    clean = dataset.read_frame(index, 'clean')
    geo = geometry(dataset, clean)
    return clean, geo, dict(cavs=[s.cav for s in clean['scans']], poses=[list(s.pose) for s in clean['scans']],
                            clean_input_sha256=clean['input_sha'], protected_columns_sha256=array_sha(geo.protected),
                            annotated_box_count=len(clean['protected']), fixed_target_count=len(clean['fixed']))
