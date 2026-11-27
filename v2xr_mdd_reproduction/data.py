"""Run the pinned loader with training-only label supervision and real empty slots."""
import ast
import inspect
from pathlib import Path
import textwrap
from types import MethodType

import numpy as np

from runtime import build


def bind_native(dataset, method, edit, **symbols):
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    edit(tree.body[0])
    scope = {**method.__globals__, **symbols}
    exec(compile(ast.fix_missing_locations(tree), inspect.getfile(method), 'exec'), scope)
    return MethodType(scope[method.__name__], dataset)


def read_lidar(dataset, path, car):
    from opencood.utils.pcd_utils import pcd_to_np

    if not dataset.training:
        car['lidar_np'] = pcd_to_np(path)
        return
    points, labels = pcd_to_np(path, get_weather=True)
    if (labels.shape != (len(points),) or not np.isfinite(labels).all()
            or not ((labels >= 0) & (labels <= 1)).all()):
        raise ValueError(f'Invalid official green channel in {path}')
    clean = labels == 0
    car['lidar_np'] = points
    car['de_lidar_np'] = points[clean]
    if dataset.label_audit is not None:
        dataset.label_audit[str(car['id'])] = dict(
            file=str(path), raw_points=len(points), green_zero=int(clean.sum()),
            green_nonzero=int((~clean).sum()),
            fraction_retained=float(clean.mean()) if len(points) else None,
            transformation=np.asarray(car['params']['transformation_matrix']).tolist())


def edit_read(function):
    loop = next(n for n in function.body if isinstance(n, ast.For)
                and isinstance(n.target, ast.Tuple)
                and [i.id for i in n.target.elts] == ['cav_id', 'cav_content'])
    targets = [i for i, stmt in enumerate(loop.body) if isinstance(stmt, ast.Assign)
               and ('get_weather=True' in ast.unparse(stmt)
                    or "['de_lidar_np'] =" in ast.unparse(stmt))]
    if len(targets) != 2 or targets[1] != targets[0] + 1:
        raise ValueError('Official green-label read path differs')
    loop.body[targets[0]:targets[1] + 1] = ast.parse(
        '_r1_read_lidar(self, lidar_file, data[cav_id])').body


def edit_car(function):
    """Retain the official target processing and delete its three fallback types."""
    block = next(stmt for stmt in function.body
                 if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == 'self.use_DeLidar')
    fov = next(stmt for stmt in block.body
               if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == 'self.fov')
    if len(fov.body) != 4 or not isinstance(fov.body[1], ast.If) or not isinstance(fov.body[3], ast.While):
        raise ValueError('Official denoising empty-point fallback differs')
    fov.body = [fov.body[0], fov.body[2]]
    copies = [stmt for stmt in block.body if isinstance(stmt, ast.If)
              and ast.unparse(stmt.test).startswith(('len(radar_np) == 0', 'len(lidar_np) == 0'))]
    if len(copies) != 2:
        raise ValueError('Official input modality fallback differs')
    for statement in copies:
        block.body.remove(statement)
    shuffle = next(stmt for stmt in block.body if isinstance(stmt, ast.Assign)
                   and ast.unparse(stmt.value) == 'shuffle_points(de_lidar_np)')
    shuffle.value.func.id = '_r1_target_shuffle'
    loops = [stmt for stmt in function.body if isinstance(stmt, ast.While)]
    if [{n.id for n in ast.walk(stmt.test) if isinstance(n, ast.Name)} for stmt in loops
            ] != [{'processed_lidar'}, {'processed_radar'}]:
        raise ValueError('Official input modality random fallbacks differ')
    for statement in loops:
        function.body.remove(statement)


def target_shuffle(points):
    from opencood.utils.pcd_utils import shuffle_points

    state = np.random.get_state()
    try:
        return shuffle_points(points)
    finally:
        np.random.set_state(state)


def dataset_for(config, split='validate', condition='clean', visualize=False):
    dataset, cfg = build(config, split=split, condition=condition, visualize=visualize)
    native = dataset.native
    native.label_audit = None
    native.retrieve_base_data = bind_native(native, type(native).retrieve_base_data,
                                            edit_read, _r1_read_lidar=read_lidar)
    if split == 'train':
        native.use_DeLidar = True
        native.get_item_single_car = bind_native(native, type(native).get_item_single_car,
                                               edit_car, _r1_target_shuffle=target_shuffle)
    return dataset, cfg


def audit_samples(dataset):
    """Capture actual raw file identities, transforms and processed point counts."""
    native = dataset.native
    process_car = native.get_item_single_car
    selected = []
    native.label_audit = {}

    def observed(car, pose, params):
        result = process_car(car, pose, params)
        row = native.label_audit[str(car['id'])]
        row.update({name: dict(points=len(result[f'projected_{name}']),
                               pillars=len(result[f'processed_{name}_features']['voxel_coords']))
                    for name in ('lidar', 'radar', 'de_lidar')})
        return result

    native.get_item_single_car = observed
    try:
        for index in range(min(len(dataset), 96)):
            native.label_audit.clear()
            item = dataset[index]
            ego = item['ego']
            batch = native.collate_batch_train([item])['ego']
            rows = {car: row for car, row in native.label_audit.items() if 'lidar' in row}
            if len(rows) != int(batch['record_len'].sum()):
                raise ValueError('Label audit car grouping differs')
            if any(row['de_lidar']['points'] > row['green_zero'] for row in rows.values()):
                raise ValueError('Processed denoising points exceed label-selected source')
            keys = {(Path(row['file']).parts[-3], Path(row['file']).name.split('.')[0].split('_')[0])
                    for row in rows.values()}
            if len(keys) != 1:
                raise ValueError('Car timestamps differ in the same frame')
            selected.append(dict(requested_key=dataset.keys[index], actual_key=list(keys)[0],
                                 record_len=batch['record_len'].tolist(),
                                 pairwise_t_matrix=ego['pairwise_t_matrix'].tolist(), vehicles=rows))
            retained_rows = [row for frame in selected for row in frame['vehicles'].values()]
            criteria = coverage(retained_rows)
            if all(criteria.values()):
                return dict(frames=selected, coverage=criteria)
    finally:
        native.get_item_single_car = process_car
        native.label_audit = None
    raise ValueError(f'Real data audit lacks required coverage: {criteria}')


def coverage(rows):
    return dict(clean=any('_fog_' not in row['file'] for row in rows),
                fog_with_point_labels=any('_fog_' in row['file'] and row['green_nonzero'] and row['green_zero']
                                          for row in rows),
                empty_input=any(not row['lidar']['pillars'] or not row['radar']['pillars'] for row in rows))
