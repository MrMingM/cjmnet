"""Four-way routing with masked, one-hot forward and a straight-through backward."""
import torch
from torch import nn
from torch.nn import functional as F

COMBINATIONS = ("00", "10", "01", "11")
TASKS = ("cls", "reg")


def valid_combinations(lidar, radar):
    return torch.stack((torch.ones_like(lidar), lidar, radar, lidar & radar), 1)[:, :, None, None]


def masked_logits(logits, valid):
    return logits.masked_fill(~valid, torch.finfo(logits.dtype).min)


def choice(logits, valid, mode="full"):
    logits = masked_logits(logits, valid)
    p = logits.softmax(1)
    selected = logits.argmax(1)
    if mode in COMBINATIONS or mode == "off":
        index = 0 if mode == "off" else COMBINATIONS.index(mode)
        selected = torch.where(valid[:, index], index, 0).expand_as(selected)
    hard = F.one_hot(selected, num_classes=4).permute(0, 3, 1, 2).to(p)
    z = p if mode == "soft" else hard + (p - p.detach()) if mode == "full" else hard
    return z, selected, p


def routed(joint, left, right, z):
    return joint + (z[:, 1:2] + z[:, 3:4])*left + (z[:, 2:3] + z[:, 3:4])*right


def alternatives(joint, left, right):
    yield joint
    yield joint + left
    yield joint + right
    yield joint + left + right


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(384, 32, 1)
        self.net = nn.Sequential(nn.Conv2d(169, 32, 1), nn.GroupNorm(4,32), nn.SiLU(), nn.Conv2d(32,8,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[::4] = 3

    def forward(self, joint, lidar, radar, e_l, e_r):
        x = torch.cat((self.context(joint.detach()), lidar.detach(), radar.detach(), e_l.detach(), e_r.detach()), 1)
        return dict(zip(TASKS, self.net(x).chunk(2, dim=1), strict=True))


def route(pack, shared=False, mode="full"):
    valid = pack["valid"]
    logits = pack["logits"]
    if shared or mode == "shared":
        x = 0.5*(logits["cls"]+logits["reg"])
        logits = dict.fromkeys(TASKS, x)
    if mode == "mask11":
        valid = valid.clone()
        valid[:, 3] = False
    applied_mode = mode if mode in (*COMBINATIONS,"off","soft") else "full"
    heads, ids, probs = {}, {}, {}
    for task, name in zip(TASKS, ("psm","rm"), strict=True):
        z, ids[task], probs[task] = choice(logits[task], valid, applied_mode)
        heads[name] = routed(pack["joint"][name], pack["left"][name], pack["right"][name], z)
    return heads, ids, probs
