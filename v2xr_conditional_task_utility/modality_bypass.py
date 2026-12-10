"""Independent ego modality encoders and zero-initialized output corrections."""
import torch
from torch import nn


def head(channels):
    net = nn.Sequential(nn.Conv2d(64,32,1), nn.GroupNorm(4,32), nn.SiLU(), nn.Conv2d(32,channels,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Bypass(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(64,64,3,stride=2,padding=1,groups=64),
                                     nn.GroupNorm(4,64),nn.SiLU(),nn.Conv2d(64,64,1),
                                     nn.GroupNorm(4,64),nn.SiLU())
        self.classifier = head(2)
        self.regressor = head(14)

    def forward(self, source, available):
        keep = available[:,None,None,None]
        encoding = self.encoder(source.detach()) * keep
        return encoding, dict(psm=self.classifier(encoding)*keep, rm=self.regressor(encoding)*keep)
