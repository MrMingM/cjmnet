"""Use the pinned official detector and diffusion formulas."""
from contextlib import ExitStack

import torch
from torch.utils.checkpoint import checkpoint

from empty_input import preserve_empty_vehicle_slots
from opencood.models.point_pillar_intermediate_lrf_MDD import PointPillarIntermediateLRFMDD
from opencood.tools import train_utils


class Detector(PointPillarIntermediateLRFMDD):
    def __init__(self, cfg, recompute):
        super().__init__(cfg['model']['args'])
        preserve_empty_vehicle_slots(self)
        if recompute:
            self.mdd.gen_pred = self.recomputed_prediction

    def recomputed_prediction(self, radar, noisy_lidar, upsam=False, t=None):
        native = type(self.mdd).gen_pred
        if self.training and torch.is_grad_enabled():
            # Recompute only the stateless U-Net, leaving every random draw
            # in the official diffusion loop outside the recomputed graph.
            return checkpoint(lambda r, x, step: native(self.mdd, r, x, upsam, step),
                              radar, noisy_lidar, t, use_reentrant=False)
        return native(self.mdd, radar, noisy_lidar, upsam, t)

    def forward(self, ego):
        if (bool(ego['train']) != self.training or self.mdd.training != self.training
                or (ego.get('processed_de_lidar') is not None) != self.training):
            raise ValueError('Detector mode, diffusion mode and target presence disagree')
        inputs = {key: ego[key] for key in ('train', 'processed_lidar', 'processed_radar', 'record_len')}
        if self.training:
            inputs['processed_de_lidar'] = ego['processed_de_lidar']
            return super().forward(inputs)
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(ego['r1_frame_seed'])
            result = super().forward(inputs)
        if 'gt_feature' in result:
            raise ValueError('Inference read a target feature')
        return result


def components(cfg, batches, recompute):
    model = Detector(cfg, recompute).to('cuda:0')
    criterion = train_utils.create_loss(cfg).to('cuda:0')
    optimizer = train_utils.setup_optimizer(cfg, model)
    scheduler = train_utils.setup_lr_schedular(cfg, optimizer, n_iter_per_epoch=batches)
    return model, criterion, optimizer, scheduler


def detection_loss(criterion):
    def loss(outputs, targets):
        return criterion({key: outputs[key] for key in ('psm', 'rm')}, targets)
    return loss


def inspect_forward(model, ego):
    shapes = {}
    cars, frames = int(ego['record_len'].sum()), len(ego['record_len'])
    h, w = model.scatter.ny, model.scatter.nx

    def diffusion(_, args, out):
        for key, label in (('bf_spatial_features', 'lidar'), ('ra_spatial_features', 'radar'),
                           ('de_spatial_features', 'target'), ('pred_feature', 'official_mdd_raw')):
            feature = out[key]
            allowed = [(cars, 64, h, w)]
            if label == 'official_mdd_raw' and cars == 1:
                allowed.append((64, h, w))
            if tuple(feature.shape) not in allowed or not torch.isfinite(feature).all():
                raise ValueError(f'Invalid feature shape or values: {label}')
            shapes[label] = list(feature.shape)
        for name, key in (('lidar', 'bf_spatial_features'), ('radar', 'ra_spatial_features'),
                          ('de_lidar', 'de_spatial_features')):
            present = set(ego[f'processed_{name}']['voxel_coords'][:, 0].unique().tolist())
            if any(torch.count_nonzero(out[key][idx]) for idx in range(cars) if idx not in present):
                raise ValueError(f'Empty {name} slot contains nonzero features')

    def fusion(index):
        def hook(_, args, out):
            stride = 2 ** (index + 1)
            dims = (128 * 2 ** index, h // stride, w // stride)
            if (args[0].shape != (cars, *dims) or out.shape != (frames, *dims)
                    or not torch.equal(args[1], ego['record_len'])):
                raise ValueError(f'Official AttFuse scale {index} differs')
            shapes[f'attfuse_stride_{stride}'] = dict(input=list(args[0].shape), output=list(out.shape))
        return hook

    with ExitStack() as stack:
        stack.callback(model.mdd.register_forward_hook(diffusion).remove)
        for index, layer in enumerate(model.backbone.fuse_modules):
            stack.callback(layer.register_forward_hook(fusion(index)).remove)
        output = model(ego)
    for key, expected in (('psm', (frames, 2, h // 2, w // 2)),
                          ('rm', (frames, 14, h // 2, w // 2)),
                          ('pred_feature', (cars, 64, h, w)),
                          ('gt_feature', (cars, 64, h, w))):
        if output[key].shape != expected or not torch.isfinite(output[key]).all():
            raise ValueError(f'Official output differs: {key}')
        shapes[key] = list(output[key].shape)
    if output['gt_feature'].requires_grad:
        raise ValueError('The official supervision encoding must be detached')
    shapes['timesteps'] = model.mdd.num_timesteps
    shapes['betas'] = model.mdd.betas.tolist()
    shapes['mdd_input_channels'] = model.mdd.denoiser.conv_in.in_channels
    return output, shapes


def step(model, criterion, optimizer, batch, epoch, inspect=False):
    model.train()
    optimizer.zero_grad()
    ego = train_utils.to_device(batch['ego'], torch.device('cuda:0'))
    ego['epoch'] = epoch
    output, details = inspect_forward(model, ego) if inspect else (model(ego), None)
    loss = criterion(output, ego['label_dict'])  # Official entry leaves epoch at its default.
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite R1 loss')
    watched = {name: p for name, p in model.named_parameters() if name.startswith('mdd.')}
    if inspect:
        diff = criterion.diff_loss_func(output['pred_feature'], output['gt_feature'],
                                        criterion.sigmoid_weight(3, 1))
        gradient = torch.autograd.grad(diff, model.mdd.denoiser.conv_out.bias, retain_graph=True)[0]
        if not torch.isfinite(gradient).all() or not torch.count_nonzero(gradient):
            raise ValueError('Official denoising loss did not send a finite nonzero gradient to MDD')
        details['denoise_only_gradient_l2'] = float(gradient.norm().detach())
        details['weighted_losses'] = dict(criterion.loss_dict)
        previous = {name: p.detach().clone() for name, p in watched.items()}
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            for sensor in ('lidar', 'radar'):
                if name.startswith(sensor + '_pillar_vfe.') and not len(ego[f'processed_{sensor}']['voxel_coords']):
                    break
            else:
                raise ValueError(f'Missing gradient: {name}')
        elif not torch.isfinite(parameter.grad).all():
            raise ValueError(f'Nonfinite gradient: {name}')
    optimizer.step()
    if inspect:
        details['mdd_gradient_l2'] = float(sum(p.grad.square().sum() for p in watched.values()).sqrt())
        details['mdd_parameters_updated'] = sum(not torch.equal(previous[n], p) for n, p in watched.items())
        if not details['mdd_parameters_updated'] or any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('Invalid parameters after first Adam update')
    return float(loss.detach()), details
