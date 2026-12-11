"""Small shared encoders. Group normalization is per vehicle."""
from torch import nn
import torch


def body(channels, output, final_activation):
    layers = [
        nn.Conv2d(channels, 32, 1), nn.GroupNorm(4, 32), nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.GroupNorm(4, 32), nn.SiLU(),
        nn.Conv2d(32, output, 1),
    ]
    if final_activation:
        layers.extend((nn.GroupNorm(4, output), nn.SiLU()))
    else:
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


def select_geometry_input(features, counts):
    return torch.cat([torch.cat((x[:1], x[1:].detach())) for x in features.split(counts)])
