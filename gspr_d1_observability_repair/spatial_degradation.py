"""Disjoint per-sensor target cell states and geometry at fixed effective point count."""
from collections import Counter

import numpy as np

from .identity_adapter import box_description
from .observability import cell_counts, retained


def spatial(clear, weather, geo, boxes, observations, targets, within, detected, ratio_limit, groups):
    masks = {k: [np.zeros_like(within) for _ in clear] for k in ('S1','S2')}
    ownership = {k: [dict() for _ in clear] for k in masks}
    output = []
    for j, (box, row) in enumerate(zip(boxes, observations, strict=True)):
        clear_counts, current_counts, current_xyz, space = [], [], [], []
        for a, b in zip(clear, weather, strict=True):
            cr, wr = retained(a,j,'effective'), retained(b,j,'effective')
            clear_counts.append(cell_counts(a['cells'][cr]))
            current_counts.append(cell_counts(b['cells'][wr]))
            current_xyz.append(b['points'][wr, :2])
            raw_ids = retained(b,j,'raw')
            raw = b['scan'].raw[raw_ids]
            xyz = geo.address(raw)
            in_range = ((xyz >= 0) & (xyz < geo.grid)).all(1)
            membership = [cell_counts(xyz[in_range & flag, 1::-1]) for flag in
                          (~b['physical_raw'][raw_ids], b['physical_raw'][raw_ids] & ~b['effective_raw'][raw_ids], b['effective_raw'][raw_ids])]
            added = b['rows']['effective'][j]
            snow_cells = cell_counts(b['cells'][added[b['source']['slots'][added] == 1]])
            space.append((*membership, snow_cells, b['effective_grid']))
        sky = set().union(*clear_counts)
        live = set().union(*current_counts)
        counts, ratios = Counter(), []
        for i, (before, after, (filtered, capped, ambiguous, added, active)) in enumerate(zip(clear_counts, current_counts, space, strict=True)):
            for cell, c in before.items():
                n = after[cell]
                ratio = n/c
                ratios.append([c, n, ratio])
                if not n:
                    state = 'S2'
                    counts['S2_empty_effective_pillar'] += int(cell not in active)
                    counts['S2_present_added_target_points'] += int(added[cell] > 0)
                    counts['S2_raw_retained_filtered_or_truncated'] += int(filtered[cell]+capped[cell] > 0)
                    counts['S2_raw_retained_filtered_before_voxel'] += int(filtered[cell] > 0)
                    counts['S2_raw_retained_lost_in_voxelization'] += int(capped[cell] > 0)
                    counts['S2_raw_retained_reached_slots_with_unknown_label'] += int(ambiguous[cell] > 0)
                    counts['S2_other_effective_only'] += int(cell in active and not added[cell])
                    counts['S2_peers_have_observation'] += int(cell in live)
                    counts['S2_all_vehicles_missing'] += int(cell not in live)
                    if i == 0:
                        counts['S3_ego_missing_peer_supported'] += int(cell in live)
                        counts['ego_missing_all_vehicles_missing'] += int(cell not in live)
                elif n < c:
                    state = 'S1'
                    counts['S1_below_70pct'] += int(ratio < ratio_limit)
                else:
                    continue
                counts[state] += 1
                if j in targets and within[cell]:
                    masks[state][i][cell] = True
                    ownership[state][i].setdefault(cell, set()).add(j)
        counts['S4_unique_clean_cells_all_missing'] = len(sky-live)
        counts['clean_sensor_pillars'] = sum(map(len, clear_counts))
        center, size, yaw, _ = box_description(box)
        xy = np.concatenate(current_xyz)
        if len(xy):
            axes = np.asarray([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            spread = np.ptp((xy-center[:2])@axes, axis=0)/size[:2]
            density = [n for cav in current_counts for n in cav.values()]
            concentration = sum((n/len(xy))**2 for n in density)
        else:
            spread, concentration = [0., 0.], None
        denom = max(sum(v['effective_points'] for v in row['vehicles']),1)
        output.append(dict(id=row['id'], detected=j in detected, retained_points=row['effective_retained'], distance_m=row['distance_m'],
            dimensions_m=size.tolist(), cavs=len(clear), noise_fraction=sum(v['effective_added'] for v in row['vehicles'])/denom,
            unknown_fraction=sum(v['effective_unknown'] for v in row['vehicles'])/denom, pillar_counts=counts,
            clean_to_weather_counts=ratios, ego_occupied=len(current_counts[0]), occupied_sensor_pillars=sum(map(len,current_counts)),
            occupied_union=len(live), clear_union=len(sky), clean_union_retained=len(live & sky), added_coverage=len(live-sky),
            ego_clean_coverage=len(set(current_counts[0]) & set(clear_counts[0]))/len(clear_counts[0]) if clear_counts[0] else None,
            joint_clean_coverage=len(live & sky)/len(sky) if sky else None, length_coverage=float(spread[0]),
            width_coverage=float(spread[1]), concentration=concentration))
    exclusions = 0
    for i, (a,b) in enumerate(zip(masks['S1'], masks['S2'], strict=True)):
        # Targets can touch inside a selected group. Mixed state at one sensor/column is ambiguous.
        conflict = a & b
        exclusions += int(conflict.sum())
        a[conflict] = False
        b[conflict] = False
        for key in zip(*np.where(conflict), strict=True):
            ownership['S1'][i].pop(key)
            ownership['S2'][i].pop(key)
        for name, mask in [('S1',a),('S2',b)]:
            owner = ownership[name][i]
            ambiguous = [cell for cell, chosen in owner.items() if any(g[cell] for j,g in enumerate(groups) if j not in chosen)]
            for cell in ambiguous:
                mask[cell] = False
                del owner[cell]
            exclusions += len(ambiguous)
    masks['S3'] = [a | b for a,b in zip(masks['S1'],masks['S2'],strict=True)]
    ownership['S3'] = [a | b for a,b in zip(ownership['S1'],ownership['S2'],strict=True)]
    return dict(targets=output, ambiguous_sensor_columns=exclusions), masks, ownership
