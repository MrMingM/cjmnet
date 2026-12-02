"""Historical B0, official V2X-R operations, fixed-state inference only."""
from contextlib import ExitStack, nullcontext
from importlib import metadata
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from .common import REPO, array_sha, digest, identity, read, require_sha


class Runtime:
    def __init__(self, paths, cfg):
        import torch
        if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('A7 requires one visible ROCm/HIP device')

        sys.path.insert(0, str(REPO / 'v2xr_official_repro'))
        from observe import bootstrap, normalize_state
        bootstrap(paths['runtime'])
        sys.path.append(str(REPO))
        sys.path[1:1] = [str(REPO / x) for x in ('gspr_repe', 'v2xr_protocol_audit', 'v2xr_fusion_pot/parallel')]
        from common import identity as official_identity
        from models import Model, OBSERVATIONS
        from opencood.hypes_yaml import yaml_utils
        from v2xr_raygen_e0e3.stable_crop import configure

        if Path(sys.modules['models'].__file__).resolve() != REPO / 'gspr_repe/models.py':
            raise ValueError('Imported model is not the historical B0 implementation')
        for key in ('selected', 'checkpoint', 'yaml'):
            if not paths[key].is_file():
                raise FileNotFoundError(f'Frozen B0 {key} missing: {paths[key]}')
        selected = read(paths['selected'])
        if (selected['identity'] != official_identity({k: v for k, v in selected.items() if k != 'identity'})
                or selected['status'] != 'complete' or selected['epoch'] != cfg['weight_epoch']
                or selected['checkpoint_sha256'] != cfg['weight_sha256'] or selected['weather_used'] is not False
                or selected['candidate_count'] != 20):
            raise ValueError('Selected.json does not match historical B0 / GGCA A0 epoch 19')
        require_sha(paths['checkpoint'], cfg['weight_sha256'])
        require_sha(paths['yaml'], cfg['yaml_sha256'])
        self.artifacts = dict(selected_sha256=digest(paths['selected']), weight_sha256=cfg['weight_sha256'],
                              config_sha256=cfg['yaml_sha256'], historical_model='B0 / historical GGCA A0', epoch=selected['epoch'])
        self.hypes = yaml_utils.load_yaml(str(paths['yaml']))
        args = self.hypes['model']['args']
        if (self.hypes['model']['core_method'] != 'point_pillar_intermediate' or args['use_modality'] != 'processed_lidar'
                or list(args['point_pillar_scatter']['grid_size']) != [704, 200, 1]
                or list(args['voxel_size']) != [.4, .4, 4]
                or self.hypes['preprocess']['args']['max_points_per_voxel'] != 32
                or self.hypes['postprocess']['order'] != 'hwl'
                or len(args['base_bev_backbone']['layer_strides']) != 3):
            raise ValueError('Wrong official LiDAR B0 architecture or voxel configuration')
        random.seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        backend = configure(torch)
        model = Model(args, 'B0')
        if model.flags != (False, False, False) or model.force_unit_weights or model.backbone.compress:
            raise ValueError('B0 flags or backbone compression differ')
        checkpoint = normalize_state(torch.load(paths['checkpoint'], map_location='cpu', weights_only=True))
        state = model.state_dict()
        if checkpoint.keys() != state.keys() or any(v.dtype != state[k].dtype or v.shape != state[k].shape
                                                      for k, v in checkpoint.items()):
            raise ValueError('Frozen B0 state tensor schema differs')
        model.load_state_dict(checkpoint, strict=True)
        self.torch, self.model, self.paths = torch, model.requires_grad_(False).eval(), paths
        self.observations = OBSERVATIONS
        self.device = torch.device('cuda:0')
        self.state = self.state_sha()
        model.to(self.device).eval()
        self.strides = np.cumprod(args['base_bev_backbone']['layer_strides']).tolist()
        names = ('numpy', 'scipy', 'shapely', 'torch', 'open3d', 'spconv', 'spconv-cu120', 'cumm', 'cumm-cu120', 'PyYAML')
        versions = {}
        for name in names:
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
        self.env = dict(packages=versions, python=sys.version, hip=torch.version.hip,
                        gpu=torch.cuda.get_device_name(0), deterministic_backend=backend,
                        hash_seed=os.environ.get('PYTHONHASHSEED'))

    def module_audit(self):
        from observe import module_inventory
        return {name: row['sha256'] for name, row in module_inventory(self.paths['runtime']).items()}

    def state_sha(self):
        return identity({k: array_sha(v.detach().cpu().contiguous().numpy()) for k, v in self.model.state_dict().items()})

    def check_state(self):
        from v2xr_raygen_e0e3.stable_crop import check_backend
        check_backend(self.torch)
        if (any(m.training for m in self.model.modules()) or any(p.requires_grad for p in self.model.parameters())
                or self.state_sha() != self.state):
            raise ValueError('Frozen B0 parameter or BN state changed during A7')

    def infer(self, dataset, base, slots, geo=None, *, hooks=(), observe=False, candidate_trace=True,
              fingerprint=False, native=False):
        from .evaluate import postprocess
        from .feature_hooks import Observer

        torch, model = self.torch, self.model
        start = perf_counter()
        collated = base['ego']['processed_lidar'] if native else dataset.pre.collate_batch([s.features for s in slots])
        count = int(base['ego']['record_len'][0]) if native else len(slots)
        data = dict(processed_lidar={k: v.to(self.device) for k, v in collated.items()},
                    record_len=torch.tensor([count], dtype=torch.int64, device=self.device))
        post = {k: base['ego'][k].to(self.device) for k in ('anchor_box', 'transformation_matrix')}
        observer = Observer(self, geo, post) if observe else None

        def preserve_empty_agents(_, __, output):
            x = output['spatial_features']
            if len(x) > count:
                raise ValueError('Invalid native scatter vehicle index')
            if len(x) < count:
                merged = torch.cat((x, x.new_zeros((count - len(x), *x.shape[1:]))))
                output['spatial_features'] = merged
                output['spatial_features_3d'] = merged.unsqueeze(2)
            return output

        def preserve_single_pillar(_, __, output):
            # Official squeeze removes the row axis for a single physical pillar.
            p = output['pillar_features']
            if p.ndim == 1:
                output['pillar_features'] = p.unsqueeze(0)
            return output

        with torch.inference_mode(), ExitStack() as stack:
            if not native:
                stack.callback(model.scatter.register_forward_hook(preserve_empty_agents).remove)
                stack.callback(model.pillar_vfe.register_forward_hook(preserve_single_pillar).remove)
            for hook in hooks:
                stack.enter_context(hook)
            stack.enter_context(observer if observer else nullcontext())
            if len(collated['voxel_coords']):
                pred = model(data)
            else:
                pred = self.empty_forward(data, observer, hooks)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if any(not torch.isfinite(v).all() for v in pred.values()):
                raise ValueError('Nonfinite frozen-model outputs')
            result = postprocess(dataset.models['clean'].post_processor, post, pred, base['fixed'], base['corners'], candidate_trace)
            if fingerprint:
                result['tensor_hashes'] = {k: array_sha(v.cpu().numpy()) for k, v in pred.items()}
            result['forward_seconds'] = elapsed
        self.observations.clear()
        return result, observer

    def empty_forward(self, data, observer, hooks):
        if hooks:
            raise ValueError('Feature interventions require at least one physical native voxel in the frame')
        model = self.model
        v = data['processed_lidar']['voxel_features']
        n = int(data['record_len'][0])
        grid = v.new_zeros((n, model.scatter.num_bev_features, model.scatter.ny, model.scatter.nx))
        weights = v.new_empty(v.shape[:2])
        if observer:
            observer.capture_empty(grid, weights)
        output = model.backbone(dict(spatial_features=grid, record_len=data['record_len']))['spatial_features_2d']
        return dict(psm=model.cls_head(output), rm=model.reg_head(output), point_reliability=weights, point_uncertainty=weights,
                    point_valid_mask=weights.bool())
