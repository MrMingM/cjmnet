"""Register raw, filtered and effective observations in the fixed target boxes."""
from collections import Counter

import numpy as np

from gspr_evidential_geometry_cooperation.diagnostics.d1_observability import inside, target_stratum


def annotate(sample):
    result = []
    for scan, slot, source in zip(sample['scans'], sample['slots'], sample['source'], strict=True):
        valid = slot.ids >= 0
        points = slot.features['voxel_features'][valid]
        cells = np.repeat(slot.features['voxel_coords'], slot.features['voxel_num_points'], axis=0)[:, 1:]
        rows = dict(raw=inside(scan.raw, sample['corners']), physical=inside(scan.points, sample['corners']),
                    effective=inside(points, sample['corners']))
        effective_raw, physical_raw = np.zeros(len(scan.raw),bool), np.zeros(len(scan.raw),bool)
        effective_raw[slot.ids[valid]] = True
        physical_raw[scan.ids] = True
        result.append(dict(scan=scan, slot=slot, valid=valid, points=points, cells=cells, source=source, rows=rows,
                           effective_raw=effective_raw, physical_raw=physical_raw,
                           effective_grid=set(map(tuple, slot.features['voxel_coords'][:, 1:]))))
    return result


def retained(column, target, kind):
    row = column['rows'][kind][target]
    label = column['source']['slots' if kind == 'effective' else kind]
    return row[label[row] == 0]


def cell_counts(cells):
    return Counter(map(tuple, cells.tolist()))


def observed(cavs, r, b, corners, ids, minimum):
    observations = []
    for j, (oid, box) in enumerate(zip(ids, corners, strict=True)):
        agents = []
        for cav, rel, bel in zip(cavs, r, b, strict=True):
            raw, slots = (cav['rows'][k][j] for k in ('raw', 'effective'))
            labels = cav['source']['slots'][slots]
            agents.append(dict(cav=cav['scan'].cav, raw_points=len(raw), raw_retained=len(retained(cav,j,'raw')),
                raw_unknown=int((cav['source']['raw'][raw] == -1).sum()), effective_points=len(slots),
                effective_added=int((labels == 1).sum()), effective_unknown=int((labels == -1).sum()),
                effective_retained=int((labels == 0).sum()), high_reliability=int((rel[cav['valid']][slots] >= minimum).sum()),
                retained_evidence=float(bel[cav['valid']][slots][labels == 0].sum())))
        total = sum(v['effective_retained'] for v in agents)
        observations.append(dict(id=oid, distance_m=float(np.linalg.norm(box.mean(0))), effective_retained=total,
                                 stratum=target_stratum(total), vehicles=agents))
    return observations


def strata(observations):
    n = np.asarray([row['effective_retained'] for row in observations])
    return {'Rall': n >= 0, 'Rzero': n == 0, 'Rpositive': n > 0, 'R3': n >= 3,
            'Rsparse': (n > 0) & (n <= 20), 'Rdense': n > 20}


def donor_grid(cavs, geo):
    grid = np.zeros_like(geo.protected)
    for cav in cavs:
        xyz = geo.address(cav['scan'].points)
        valid = ((xyz >= 0) & (xyz < geo.grid)).all(axis=1)
        grid[tuple(xyz[valid,1::-1].T)] = True
    return grid
