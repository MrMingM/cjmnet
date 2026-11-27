"""Independent HRCP with local LiDAR features and one radar encoding per frame."""
from contextlib import ExitStack

import torch
from torch import nn
import torch.nn.functional as F

from empty_input import preserve_empty_vehicle_slots
from opencood.models.common_modules.att_bev_backbone import AttBEVBackbone
from opencood.models.common_modules.pillar_vfe import PillarVFE
from opencood.models.common_modules.point_pillar_scatter import PointPillarScatter
from opencood.tools import train_utils


def warp(features, transforms, origin, spacing):
    """Map each ego output center to the source BEV in normalized coordinates."""
    height, width = features.shape[-2:]
    extent = features.new_tensor([width, height]) * spacing / 2
    center = features.new_tensor(origin) + extent - spacing / 2
    yaw = torch.atan2(transforms[:, 1, 0], transforms[:, 0, 0])
    cosine, sine = yaw.cos(), yaw.sin()
    inverse = torch.stack((cosine, sine, -sine, cosine), dim=-1).reshape(-1, 2, 2)
    linear = inverse * extent[None, None, :] / extent[None, :, None]
    translation = (inverse @ (center - transforms[:, :2, 3]).unsqueeze(-1)).squeeze(-1)
    theta = torch.cat((linear, ((translation - center) / extent).unsqueeze(-1)), dim=-1)
    grid = F.affine_grid(theta, features.shape, align_corners=False)
    return F.grid_sample(features, grid, mode='bilinear', padding_mode='zeros', align_corners=False)


class ModalFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.radar_to_lidar = nn.Conv2d(channels, channels, 3, padding=1)
        self.lidar_to_radar = nn.Conv2d(channels, channels, 3, padding=1)
        self.embedding = nn.Conv2d(3 * channels, channels, 1)
        self.attention = nn.Conv1d(channels, channels, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, lidar, radar):
        lidar_gated = lidar * self.radar_to_lidar(radar).sigmoid()
        radar_gated = radar * self.lidar_to_radar(lidar).sigmoid()
        embedded = self.embedding(torch.cat((lidar_gated, radar_gated, radar), dim=1))
        pooled = embedded.amax(dim=(-1, -2)).unsqueeze(-1)
        weight = self.attention(pooled).sigmoid().unsqueeze(-1)
        return lidar_gated + self.output(embedded + embedded * weight)


class Detector(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.voxel = args['voxel_size'][0]
        self.origin = tuple(low + self.voxel / 2 for low in args['lidar_range'][:2])
        channels = args['point_pillar_scatter']['num_features']
        encoder = dict(num_point_features=4, voxel_size=args['voxel_size'],
                       point_cloud_range=args['lidar_range'])
        self.lidar_pillar_vfe = PillarVFE(args['pillar_vfe'], **encoder)
        self.radar_pillar_vfe = PillarVFE(args['pillar_vfe'], **encoder)
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = AttBEVBackbone(args['base_bev_backbone'], channels)
        self.lidar_projection = nn.Conv2d(self.backbone.num_bev_features, channels, 1)
        self.radar_projection = nn.Sequential(nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False),
                                              nn.BatchNorm2d(channels, eps=1e-3, momentum=.01), nn.ReLU())
        self.fusion = ModalFusion(channels)
        self.cls_head = nn.Conv2d(channels, args['anchor_number'], 1)
        self.reg_head = nn.Conv2d(channels, 7 * args['anchor_num'], 1)
        preserve_empty_vehicle_slots(self)

    def pillars(self, encoder, points, record_len):
        return self.scatter(encoder(dict(points, record_len=record_len)))['spatial_features']

    def forward(self, ego):
        lengths = ego['record_len']
        lidar = self.pillars(self.lidar_pillar_vfe, ego['processed_lidar'], lengths)
        radar = self.pillars(self.radar_pillar_vfe, ego['processed_radar'], torch.ones_like(lengths))
        lidar_seen = presence(ego['processed_lidar'], len(lidar))
        radar_seen = presence(ego['processed_radar'], len(radar))
        is_neighbor = torch.ones(len(lidar), dtype=torch.bool, device=lidar.device)
        is_neighbor[lengths.cumsum(0) - lengths] = False
        ids = is_neighbor.nonzero(as_tuple=True)[0]
        transforms = ego['hrcp_to_ego'][ids]
        scales = []
        for level, (block, fuse, up) in enumerate(zip(self.backbone.blocks, self.backbone.fuse_modules,
                                                     self.backbone.deblocks, strict=True)):
            lidar = block(lidar) * lidar_seen
            aligned = lidar
            if len(ids):
                neighbors = warp(lidar[ids], transforms, self.origin, self.voxel * 2 ** (level + 1))
                aligned = lidar.index_copy(0, ids, neighbors)
            scales.append(up(fuse(aligned, lengths)))
        lidar = self.lidar_projection(torch.cat(scales, dim=1))
        radar = self.radar_projection(radar) * radar_seen
        fused = self.fusion(lidar, radar)
        return {'psm': self.cls_head(fused), 'rm': self.reg_head(fused)}


def presence(points, count):
    ids = points['voxel_coords'][:, 0].long()
    seen = torch.zeros(count, dtype=torch.bool, device=ids.device)
    seen[ids.unique()] = True
    return seen[:, None, None, None]


def components(cfg, batches):
    model = Detector(cfg['model']['args']).to('cuda:0')
    criterion = train_utils.create_loss(cfg).to('cuda:0')
    optimizer = train_utils.setup_optimizer(cfg, model)
    scheduler = train_utils.setup_lr_schedular(cfg, optimizer, n_iter_per_epoch=batches)
    return model, criterion, optimizer, scheduler


def checked_forward(model, ego):
    shapes = {}

    def record(name):
        def hook(_, inputs, output):
            shape = dict(inputs=[list(x.shape) for x in inputs if torch.is_tensor(x)], output=list(output.shape))
            if not torch.isfinite(output).all():
                raise ValueError(f'Nonfinite intermediate feature: {name}')
            shapes[name] = shape
        return hook

    with ExitStack() as stack:
        for name, module in [('fusion', model.fusion), ('radar_stride_2', model.radar_projection),
                             *[(f'attfuse_{2 ** (i+1)}', f) for i, f in enumerate(model.backbone.fuse_modules)]]:
            stack.callback(module.register_forward_hook(record(name)).remove)
        outputs = model(ego)
    frames, cars = len(ego['record_len']), int(ego['record_len'].sum())
    height, width = model.scatter.ny // 2, model.scatter.nx // 2
    if (ego['hrcp_to_ego'].shape != (cars, 4, 4)
            or not torch.isfinite(ego['hrcp_to_ego']).all()
            or shapes['fusion']['inputs'] != [[frames, 64, height, width]] * 2
            or outputs['psm'].shape != (frames, 2, height, width)
            or outputs['rm'].shape != (frames, 14, height, width)):
        raise ValueError('Unexpected HRCP input or feature geometry')
    for key in outputs:
        if not torch.isfinite(outputs[key]).all():
            raise ValueError(f'Nonfinite detection head: {key}')
        shapes[key] = list(outputs[key].shape)
    shapes['parameters'] = sum(p.numel() for p in model.parameters())
    shapes['modal_fusion_parameters'] = sum(p.numel() for p in model.fusion.parameters())
    return outputs, shapes


def step(model, criterion, optimizer, batch, epoch, inspect=False):
    model.train()
    optimizer.zero_grad()
    ego = train_utils.to_device({key: batch['ego'][key] for key in (
        'processed_lidar', 'processed_radar', 'record_len', 'hrcp_to_ego', 'label_dict')}, torch.device('cuda:0'))
    prediction, shapes = checked_forward(model, ego) if inspect else (model(ego), None)
    loss = criterion(prediction, ego['label_dict'])
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite HRCP detection loss')
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is None:
            allowed = any(name.startswith(sensor + '_pillar_vfe.') and not len(ego[f'processed_{sensor}']['voxel_coords'])
                          for sensor in ('lidar', 'radar'))
            if not allowed:
                raise ValueError(f'Missing gradient: {name}')
        elif not torch.isfinite(p.grad).all():
            raise ValueError(f'Nonfinite gradient: {name}')
    if inspect:
        watched = {name: p for name, p in model.named_parameters() if name.startswith((
            'lidar_pillar_vfe.pfn_layers.0.linear.weight', 'radar_pillar_vfe.pfn_layers.0.linear.weight',
            'fusion.'))}
        grad = {name: float(p.grad.norm()) for name, p in watched.items() if p.grad is not None}
        if len(grad) != len(watched) or not all(grad.values()):
            raise ValueError('Both observation paths and fusion require nonzero gradients')
        before = {name: p.detach().clone() for name, p in watched.items()}
    optimizer.step()
    if inspect:
        if any(torch.equal(before[name], p) or not torch.isfinite(p).all() for name, p in watched.items()):
            raise ValueError('Adam did not update a watched parameter correctly')
        shapes.update(watched_gradient_l2=grad, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return float(loss.detach()), shapes
