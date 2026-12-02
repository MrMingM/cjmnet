"""Strict tensor reuse across the historical D, B0 and matched-training variants."""
from pathlib import Path

import numpy as np

from .common import require


def set_weights(runtime, checkpoint, sha):
    from observe import normalize_state

    path = Path(checkpoint)
    require(path, sha)
    state = normalize_state(runtime.torch.load(path, map_location='cpu', weights_only=True))
    native = runtime.model.state_dict()
    if state.keys() != native.keys() or any(v.shape != native[k].shape or v.dtype != native[k].dtype for k, v in state.items()):
        raise ValueError('Checkpoint does not match the plain LiDAR GSPR+AttFuse tensor schema')
    runtime.model.load_state_dict(state, strict=True)
    require(path, sha)
    runtime.state = runtime.state_sha()
    runtime.artifacts = {'checkpoint': str(path), 'weight_sha256': sha}


def check_config(runtime, row):
    from opencood.hypes_yaml import yaml_utils

    path = Path(row['config'])
    require(path, row['config_sha256'])
    history = yaml_utils.load_yaml(str(path))
    reference = runtime.hypes
    for section in ('model', 'preprocess', 'postprocess', 'fusion', 'loss'):
        mismatch = section
        if section in history and section in reference:
            mismatch = config_difference(history[section], reference[section], section)
        if mismatch is not None:
            raise ValueError(f'Historical configuration differs from plain B0 at {mismatch}')
    if history['model']['args']['use_modality'] != 'processed_lidar':
        raise ValueError('Only the plain LiDAR pathway is registered')


def config_difference(left, right, path):
    """Return the first differing key or sequence index in the parsed configuration."""
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        same = (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and np.array_equal(left, right))
        return None if same else path
    if isinstance(left, dict) or isinstance(right, dict):
        if not (isinstance(left, dict) and isinstance(right, dict)):
            return path
        if left.keys() != right.keys():
            return f'{path}.{min(left.keys() ^ right.keys(), key=str)}'
        for key in left:
            mismatch = config_difference(left[key], right[key], f'{path}.{key}')
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if type(left) is not type(right) or len(left) != len(right):
            return path
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            mismatch = config_difference(a, b, f'{path}[{i}]')
            if mismatch is not None:
                return mismatch
        return None
    return None if left == right else path
