"""Native D0 and the exact G first-scale forward with formal initialization."""
from contextlib import contextmanager
from hashlib import sha256

import torch
from torch import nn

from attfuse_gspr.reliability import GeometryFirstPillarReliability
from v2xr_conditional_task_utility.baseline import make
from v2xr_conditional_task_utility.losses import components
from v2xr_geometry_ambiguity_resolution.geometry_encoder import body
from v2xr_geometry_ambiguity_resolution.losses import compute
from v2xr_geometry_ambiguity_resolution.model import Model as GModel
from v2xr_geometry_ambiguity_resolution.sensor_coordinates import sensor_method
from .contract import PROTOCOL, REPO, derive_seed, read


@contextmanager
def init_stream(purpose, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(derive_seed(purpose, seed))
        yield


class Geometry(GModel):
    def __init__(self, shared, job, cfg, seed):
        nn.Module.__init__(self)
        self.shared, self.job, self.cfg = shared, job, cfg
        self.correct_sensor = sensor_method(shared.gspr)
        if job == "G0":
            return
        with init_stream("init_geo_shared", seed):
            self.encoder = body(137, 32, True)
            self.foreground = nn.Conv2d(32, 1, 1)
        with init_stream("init_geo_heads", seed):
            self.attributes = nn.ModuleList(nn.Conv2d(32, n, 1) for n in (17, 17, 17, 17, 12))
        if job == "G3":
            with init_stream("init_geo_infer", seed):
                self.scales = nn.Parameter(torch.zeros(2))
                self.embed = body(16, 128, False)


def build(hypes, info, job, seed):
    torch.manual_seed(seed)
    shared, criterion, _, _ = make(hypes, "D0", info["config"])
    if job == "D0":
        return shared, criterion
    args = hypes["model"]["args"]
    settings = read(REPO / "v2xr_gspr_clean/settings.json")
    with init_stream("init_gspr", seed):
        shared.gspr = GeometryFirstPillarReliability(settings["model"], args["voxel_size"], args["lidar_range"])
    if job == "D5":
        from .d5 import PointGeometry
        return PointGeometry(Geometry(shared, "G0", PROTOCOL, seed), seed), criterion
    return Geometry(shared, job, PROTOCOL, seed), criterion


def stage(model, epoch):
    if isinstance(model, Geometry):
        model.stage(epoch)


def forward(model, ego, xyz, anchors, epoch, arm="Full", **kwargs):
    if isinstance(model, Geometry):
        return model(ego, xyz, anchors, epoch, arm, **kwargs)
    if getattr(model, "job", None) == "D5":
        return model(ego, xyz, anchors, epoch, arm, **kwargs)
    return model(ego, epoch)


def losses(model, criterion, out, ego, labels, targets, info, epoch):
    if isinstance(model, Geometry):
        return compute(model, criterion, out, ego, labels, targets, info, epoch)
    if getattr(model, "job", None) == "D5":
        from .d5 import auxiliary
        terms = components(model.shared, criterion, out, ego["label_dict"], labels, info["config"], epoch)[0]
        for key, value in auxiliary(out, targets, ego["record_len"].tolist()).items():
            terms[key] = value
            terms["total"] = terms["total"] + dict(foreground=.1, single=.2, cooperative=.3)[key] * value
        terms["zero_weight_supervised_cells"] = terms["total"].new_tensor(out["zero_weight_supervised_cells"])
        if not all(torch.isfinite(value) for value in terms.values()):
            raise ValueError("Nonfinite D5 training loss")
        return terms
    return components(model, criterion, out, ego["label_dict"], labels, info["config"], epoch)[0]


def tensors_sha(values):
    h = sha256()
    for name, tensor in sorted(values.items()):
        value = tensor.detach().contiguous().cpu()
        h.update(repr((name, str(value.dtype), tuple(value.shape))).encode() + b"\0")
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def state_sha(model):
    return tensors_sha(model.state_dict())


def shared_state(model):
    if isinstance(model, Geometry):
        return {"native": model.shared.native, "gspr": model.shared.gspr}
    return {"native": model.native}
