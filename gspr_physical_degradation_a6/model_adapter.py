"""Use the trained GSPR detector without changing model source or weights."""
from contextlib import nullcontext
import importlib.metadata
import os
import platform
import random
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .common import check_digest, digest, env_path
from .feature_hooks import Observer


def align_scatter(torch, native):
    class ActiveScatter(torch.nn.Module):
        def forward(self, batch):
            coords = batch['voxel_coords']
            count = int(batch['record_len'].sum().item())
            if len(coords):
                result = native(batch)
                found = result['spatial_features']
                if len(found) > count:
                    raise ValueError('Native scatter found more vehicle indices than the fixed roster')
                if len(found) < count:
                    result['spatial_features'] = torch.cat((found, found.new_zeros((count - len(found), *found.shape[1:]))))
                return result
            batch['spatial_features'] = batch['pillar_features'].new_zeros(
                (count, native.num_bev_features * native.nz, native.ny, native.nx))
            return batch

    return ActiveScatter()


class Runtime:
    def __init__(self, cfg):
        import torch
        from attfuse_gspr.point_pillar_gspr_attfuse import PointPillarGsprAttfuse
        from opencood.data_utils.pre_processor import build_preprocessor
        from opencood.data_utils.post_processor import build_postprocessor
        from opencood.hypes_yaml.yaml_utils import load_yaml
        from opencood.utils import box_overlaps, box_utils, common_utils, pcd_utils
        from scorw_diagnostics.voxel_trace import Tracer
        from scorw_r3.runtime import validate_project_first
        from scorw_repair.range_adapter import gt_range

        if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expected one visible physical ROCm/HIP device via ROCR_VISIBLE_DEVICES')
        self.torch, self.pcd, self.box, self.common = torch, pcd_utils, box_utils, common_utils
        model_dir = env_path('A6_MODEL_DIR', cfg['model_dir_history'])
        checkpoint = env_path('A6_CHECKPOINT', str(model_dir / 'net_best_validation.pth'))
        model_yaml = env_path('A6_MODEL_CONFIG', str(model_dir / 'config.yaml'))
        checkpoint_hash = check_digest(checkpoint, cfg['checkpoint_sha256'])
        self.paths = (model_yaml, checkpoint)
        self.model_files = dict(checkpoint_sha256=checkpoint_hash, model_config_sha256=digest(model_yaml))
        self.h = h = load_yaml(str(model_yaml))
        if h['model']['core_method'] != 'point_pillar_gspr_attfuse':
            raise ValueError('Expected the original supervised OPV2V GSPR AttFuse architecture')
        validate_project_first(h)
        if h['train_params']['max_cav'] != cfg['max_cavs'] or gt_range() != cfg['gt_range']:
            raise ValueError('Fixed F vehicle cap or GT range differs from the reviewed protocol')
        if h['preprocess']['args']['max_points_per_voxel'] != 32 or h['model']['args']['gspr']['intensity_index'] != 3:
            raise ValueError('The slot capacity or XYZI intensity channel differs from the reviewed model')
        if (h['model']['args']['voxel_size'] != h['preprocess']['args']['voxel_size'] or
                h['model']['args']['lidar_range'] != h['preprocess']['cav_lidar_range'] or
                h['postprocess']['anchor_args']['cav_lidar_range'] != h['preprocess']['cav_lidar_range']):
            raise ValueError('Incompatible preprocessing, backbone or anchor coordinates')

        random.seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        self.device = torch.device('cuda:0')  # PyTorch also names the visible HIP device cuda:0.
        self.model = PointPillarGsprAttfuse(h['model']['args']).eval().requires_grad_(False)
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = weights.get('state_dict', weights)
        model_state = self.model.state_dict()
        if any(key in model_state and value.dtype != model_state[key].dtype for key, value in state.items()):
            raise ValueError('Checkpoint dtype mismatch')
        self.model.load_state_dict(state, strict=True)
        self.model.scatter = align_scatter(torch, self.model.scatter)
        self.initial = self.state_hash()
        self.model.to(self.device).eval()
        self.pre = build_preprocessor(h['preprocess'], False)
        self.tracer = Tracer(self.pre)
        self.post = build_postprocessor(h['postprocess'], False)
        anchors = self.post.generate_anchor_box()
        self.anchor_xy = anchors[:, :, 0, :2].copy()
        self.anchors = torch.from_numpy(anchors).to(self.device)
        packages = {}
        for package in ('numpy', 'open3d', 'PyYAML', 'shapely', 'scipy', 'torch', 'spconv', 'spconv-cu120', 'cumm', 'cumm-cu120'):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                continue
        self.environment = dict(python=platform.python_version(), packages=packages, hip=torch.version.hip,
                                torch_version=str(torch.__version__), device=torch.cuda.get_device_name(0),
                                platform=platform.machine(), spconv_api=self.pre.spconv,
                                cpu_box_overlap_extension_sha256=digest(box_overlaps.__file__),
                                threads={key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                                            'OPENBLAS_NUM_THREADS')})

    def state_hash(self):
        from scorw_r3.core import array_hash
        from .common import identity
        return identity({key: array_hash(value.detach().cpu().contiguous().numpy())
                         for key, value in self.model.state_dict().items()})

    def assert_frozen(self):
        if any(m.training for m in self.model.modules()) or any(p.requires_grad for p in self.model.parameters()) or \
                self.state_hash() != self.initial:
            raise ValueError('Frozen parameters, buffers or evaluation flags changed')

    def _forward_empty(self, batch, observer):
        """All-empty frame: an empty point/pillar stage and zero BEV per fixed vehicle."""
        vox = batch['processed_lidar']
        feature = vox['voxel_features']
        points = feature.new_empty(feature.shape[:2])
        empty_pillars = feature.new_empty((0, self.model.pillar_vfe.get_output_feature_dim()))
        if observer:
            observer._take('pillar_vfe', empty_pillars)
        x = self.model.scatter(dict(voxel_coords=vox['voxel_coords'], pillar_features=empty_pillars,
                                    record_len=batch['record_len']))
        fused = self.model.backbone(x)['spatial_features_2d']
        return dict(psm=self.model.cls_head(fused), rm=self.model.reg_head(fused),
                    point_reliability=points, point_uncertainty=points, point_valid_mask=points.bool())

    def predict(self, slots, origins, gt, *, capture=False, fixed=None, save_gspr=False, fingerprint=False):
        from scorw_repair.iou_audit import IoUAudit
        from scorw_repair.range_adapter import literal_range_filter
        from scorw_training.iou import exact_iou
        from .evaluate import matched_output, raw_target_scores

        torch = self.torch
        start = perf_counter()
        features = [slot.features for slot in slots]
        collated = self.pre.collate_batch(features)
        coordinates = np.concatenate([np.pad(s['voxel_coords'], ((0, 0), (1, 0)), constant_values=i)
                                      for i, s in enumerate(features)])
        valid = np.concatenate([s.ids >= 0 for s in slots])
        if not np.array_equal(collated['voxel_coords'].numpy(), coordinates) or not np.array_equal(
                collated['voxel_num_points'].numpy(), valid.sum(1)) or not np.array_equal(
                collated['voxel_features'].numpy(), np.concatenate([x['voxel_features'] for x in features])):
            raise ValueError('Native collation changed the verified slot identities/features')
        batch = dict(processed_lidar={k: v.to(self.device) for k, v in collated.items()},
                     record_len=torch.tensor([len(slots)], device=self.device), anchor_box=self.anchors,
                     transformation_matrix=torch.eye(4, device=self.device))
        self.torch.cuda.synchronize()
        prepared = perf_counter()
        observer = Observer(self.model) if capture else None
        override = patch.object(self.model.gspr, 'forward', lambda *args: fixed) if fixed is not None else nullcontext()
        audit = IoUAudit()
        with torch.inference_mode(), observer or nullcontext(), override:
            pred = self.model(batch) if len(coordinates) else self._forward_empty(batch, observer)
            torch.cuda.synchronize()
            inferred = perf_counter()
            if not all(bool(torch.isfinite(value).all()) for value in pred.values()):
                raise ValueError('Nonfinite detector or GSPR output')
            native_valid = pred['point_valid_mask'].cpu().numpy()
            if not np.array_equal(native_valid, valid):
                raise ValueError('GSPR validity differs from the verified original slots')
            with literal_range_filter(self.box), exact_iou(self.common, audit):
                boxes, scores = self.post.post_process({'ego': batch}, {'ego': pred})
            boxes = np.empty((0, 8, 3), np.float32) if boxes is None else boxes.cpu().numpy()
            scores = np.empty(0, np.float32) if scores is None else scores.cpu().numpy()
            processed = perf_counter()
            result = matched_output(boxes, scores, gt, audit)
            if capture:
                result['raw_targets'] = raw_target_scores(self, pred, gt, audit)
            if fingerprint:
                from scorw_r3.core import array_hash
                result['output_tensor_hashes'] = {k: array_hash(v.cpu().contiguous().numpy()) for k, v in pred.items()}
            result['timing_s'] = dict(batch=prepared - start, forward=inferred - prepared,
                                      postprocess=processed - inferred, evaluation=perf_counter() - processed)
            result['zero_voxel_vehicle_indices'] = [k for k, v in enumerate(slots) if not v.ids.size]
            result['iou_finite_warning_count'] = audit.report['intersection_warnings_with_finite_result']
            result['gspr_by_origin'] = {}
            weights = None
            trace = None
            if save_gspr:
                weights = {k: v for k, v in pred.items() if k not in {'psm', 'rm'}}
            gspr = observer.gspr if observer and observer.gspr is not None else pred
            point_values = torch.stack((gspr['point_reliability'], gspr['point_uncertainty']), dim=-1).cpu().numpy()[valid]
            kinds = np.concatenate(origins)
            for kind in np.unique(kinds):
                subset = point_values[kinds == kind]
                result['gspr_by_origin'][str(kind)] = dict(count=len(subset), reliability_sum=float(subset[:, 0].sum(dtype=float)),
                                                          uncertainty_sum=float(subset[:, 1].sum(dtype=float)))
            if capture:
                trace = dict(features=observer.values, coords=coordinates,
                             point_ids=np.concatenate([(i << 32) + s.ids[s.ids >= 0] for i, s in enumerate(slots)]),
                             origins=kinds, point_xy=collated['voxel_features'].numpy()[valid, :2], point_values=point_values)
        return result, trace, weights
