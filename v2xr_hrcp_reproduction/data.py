"""Reuse frozen point filtering and GT. Change only the model's pillar inputs."""
import ast

import numpy as np
import torch

from runtime import GuardedDataset, build as lr0_build, no_synthetic_points
from v2xr_mdd_reproduction.data import bind_native


def local_lidar(projected, transform):
    local = projected.copy()
    local[:, :3] = (projected[:, :3] - transform[:3, 3]) @ transform[:3, :3]
    return local


def edit_car(function):
    for name, expression in {
            'processed_lidar': 'self.pre_processor.preprocess(_local_lidar(lidar_np, transformation_matrix))',
            'processed_radar': '{}'}.items():
        assign = [stmt for stmt in function.body if isinstance(stmt, ast.Assign)
                  and ast.unparse(stmt.targets[0]) == name]
        loops = [stmt for stmt in function.body if isinstance(stmt, ast.While)
                 and {node.id for node in ast.walk(stmt.test) if isinstance(node, ast.Name)} == {name}]
        if len(assign) != 1 or len(loops) != 1:
            raise ValueError(f'Pinned V2X-R point path differs: {name}')
        assign[0].value = ast.parse(expression, mode='eval').body
        function.body.remove(loops[0])


def edit_frame(function):
    car_loop = next(stmt for stmt in function.body if isinstance(stmt, ast.For)
                    and ast.unparse(stmt.target) == '(cav_id, selected_cav_base)')
    location = next(i for i, stmt in enumerate(car_loop.body)
                    if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == 'selected_cav_processed')
    car_loop.body[location:location] = ast.parse(
        "hrcp_to_ego.append(selected_cav_base['params']['transformation_matrix'])").body
    function.body.insert(function.body.index(car_loop), ast.parse('hrcp_to_ego = []').body[0])
    returns = [stmt for stmt in function.body if isinstance(stmt, ast.Return)]
    if len(returns) != 1 or ast.unparse(returns[0].value) != 'processed_data_dict':
        raise ValueError('Pinned V2X-R frame path differs')
    function.body.insert(function.body.index(returns[0]), ast.parse(
        "processed_data_dict['ego']['hrcp_to_ego'] = hrcp_to_ego").body[0])


class HybridDataset(GuardedDataset):
    def __getitem__(self, index):
        with no_synthetic_points():
            sample = self.native.__getitem__(index)
        ego = sample['ego']
        points = ego['projected_radar']
        if len(ego['hrcp_to_ego']) != ego['cav_num'] or len(points) != ego['cav_num']:
            raise ValueError('Vehicle IDs, point inputs and transform order disagree')
        radar = np.concatenate(points, axis=0)
        pillars = self.native.pre_processor.preprocess(radar)
        ego['processed_radar'] = self.native.merge_features_to_dict([pillars])
        ego['hrcp_radar_counts'] = [len(radar), int(pillars['voxel_num_points'].sum())]
        return sample


def build(config, split='validate', condition='clean', visualize=False):
    dataset, cfg = lr0_build(config, split=split, condition=condition, visualize=visualize)
    native = dataset.native
    native.get_item_single_car = bind_native(native, type(native).get_item_single_car, edit_car,
                                           _local_lidar=local_lidar)
    native.__getitem__ = bind_native(native, type(native).__getitem__, edit_frame)
    collate = native.collate_batch_train

    def collate_hybrid(batch):
        result = collate(batch)
        ego = result['ego']
        ego['hrcp_to_ego'] = torch.from_numpy(
            np.concatenate([np.asarray(s['ego']['hrcp_to_ego'], dtype=np.float32) for s in batch]))
        ego['hrcp_radar_counts'] = torch.as_tensor([s['ego']['hrcp_radar_counts'] for s in batch])
        return result

    native.collate_batch_train = collate_hybrid
    return HybridDataset(native, dataset.keys), cfg


def empty_slots(ego):
    return {
        'lidar_car': int(ego['record_len'].sum()) - len(ego['processed_lidar']['voxel_coords'][:, 0].unique()),
        'radar_frame': len(ego['record_len']) - len(ego['processed_radar']['voxel_coords'][:, 0].unique()),
        'radar_filtered_points': int(ego['hrcp_radar_counts'][:, 0].sum()),
        'radar_retained_points': int(ego['hrcp_radar_counts'][:, 1].sum()),
    }
