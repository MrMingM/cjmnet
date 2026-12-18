"""Use the frozen GGCA math with opt-in diagnostics and a single PFN BN read."""
import ast
from contextlib import ExitStack, contextmanager
from functools import lru_cache

import torch
from torch.utils.checkpoint import checkpoint

from gspr_context_propagation_a7.common import patched
from .contract import REPO, read, require


@lru_cache(maxsize=1)
def implementations():
    path = REPO / "gspr_ggca/modules.py"
    source = ast.parse(path.read_bytes(), filename=str(path))
    prefix = []
    for node in source.body:
        if isinstance(node, ast.ImportFrom) and node.module == "bridge":
            break
        prefix.append(node)
    original = next(n for n in prefix if isinstance(n, ast.ClassDef) and n.name == "GGCA")
    require(all(isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Expr))
                for n in prefix), "Unexpected statement in frozen A1 math")
    found = {getattr(n, "attr", "") for n in ast.walk(original) if isinstance(n, ast.Attribute)}
    require({"last", "pillar_rows"} <= found and not any(
        isinstance(n, ast.Attribute) and n.attr in {"last", "pillar_rows"} and isinstance(n.ctx, ast.Load)
        for n in ast.walk(original)), "A1 mathematical path reads a diagnostic buffer")
    env = {"__name__": __name__}
    exec(compile(ast.Module(body=prefix, type_ignores=[]), str(path), "exec"), env)
    base = env["GGCA"]
    chunk = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == "chunk")
    boundary = [i for i, n in enumerate(chunk.body) if isinstance(n, ast.Assign)
                and ast.unparse(n.targets[0]) == "protected"]
    require(len(boundary) == 1 and ast.unparse(chunk.body[-1]) == "return (result, diag)",
            "A1 diagnostic boundary changed")
    chunk.body = chunk.body[:boundary[0]] + ast.parse("return result").body
    chunk.name = "math_only"
    exec(compile(ast.fix_missing_locations(ast.Module(body=[chunk], type_ignores=[])), str(path), "exec"), env)

    class Quiet(base):
        diagnostics = False

        def forward(self, features, base, xyz, valid, r, u, ranges, level):
            require(level == 1, "Phase 2 only uses A1")
            if self.diagnostics:
                return super().forward(features, base, xyz, valid, r, u, ranges, level)
            if self.force_zero or not len(base):
                return base
            outputs = []
            for start in range(0, len(base), self.cfg["pillar_chunk"]):
                stop = start + self.cfg["pillar_chunk"]
                args = tuple(value[start:stop] for value in (features, base, xyz, valid, r, u, ranges))

                def calculate(*values):
                    return env["math_only"](self, *values, level)

                if self.training and torch.is_grad_enabled() and self.cfg["checkpoint_chunks"]:
                    outputs.append(checkpoint(calculate, *args, use_reentrant=False))
                else:
                    outputs.append(calculate(*args))
            return torch.cat(outputs)

    return base, Quiet


@lru_cache(maxsize=1)
def historical_origins():
    from opencood.utils.transformation_utils import x1_to_x2

    file = REPO / "v2xr_lr1/lr1_model.py"
    tree = ast.parse(file.read_bytes(), filename=str(file))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sensor_origins")
    env = {"torch": torch, "x1_to_x2": x1_to_x2}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(file), "exec"), env)
    return env["sensor_origins"]


def new_module(original=False):
    settings = read(REPO / "gspr_ggca/settings.json")
    required = dict(neighbors=4, relation_dim=8, pillar_chunk=256, checkpoint_chunks=True,
                    relation_logit_bound=.5, geometric_adjustment_bound=.5, residual_bound=.5, extra_loss=0.)
    require(all(settings[k] == v for k, v in required.items()), "Frozen A1 settings differ")
    result = implementations()[not original](settings)
    require(sum(p.numel() for p in result.parameters()) == 5570 and not result.project.weight.count_nonzero(),
            "A1 initialization differs")
    return result


@contextmanager
def attach(model, sensor_xyz):
    block = model.phase2_a1
    if block.force_zero:
        yield
        return
    lidar = model.shared.native.lidar_pillar_vfe
    require(len(lidar.pfn_layers) == 1 and lidar.pfn_layers[0].linear.out_features == 64,
            "A1 only supports the frozen single LiDAR PFN")
    pfn = lidar.pfn_layers[0]
    original = model.correct_sensor
    observation = {}

    def observe(voxel, count, coords, sensor):
        point = original(voxel, count, coords, sensor)
        observation.update(point=point, xyz=voxel[..., :3])
        return point

    def norm_read(_, args, value):
        require("features" not in observation, "LiDAR PFN BN executed twice")
        observation["features"] = value.transpose(1, 2).relu()

    def after(_, args, value):
        base = value["pillar_features"]
        if not base.numel():
            require("point" not in observation, "Empty LiDAR ran A1 or point reliability")
            return None
        point = observation["point"]
        ranges = (sensor_xyz.square().sum(-1) + 1e-6).sqrt()
        output = block(observation["features"], base.reshape(-1, 64), observation["xyz"],
                       point["point_valid_mask"], point["point_reliability"],
                       point["point_uncertainty"], ranges, 1)
        return value | {"pillar_features": output.reshape_as(base)}

    with ExitStack() as stack:
        stack.enter_context(patched(model, "correct_sensor", observe))
        stack.callback(pfn.norm.register_forward_hook(norm_read).remove)
        stack.callback(lidar.register_forward_hook(after).remove)
        yield


def compare_implementation(device):
    """Two original repeats establish exact noise; all inputs and parameter grads are compared."""
    original, quiet = (new_module(original=flag).to(device).train() for flag in (True, False))
    generator = torch.Generator(device=device).manual_seed(8173)
    options = dict(device=device, generator=generator)
    samples = [torch.rand(shape, **options) for shape in (
        (259, 5, 64), (259, 64), (259, 5, 3), (259, 5), (259, 5), (259, 5))]
    valid = torch.arange(5, device=device)[None, :] < (torch.arange(259, device=device) % 6)[:, None]
    with torch.no_grad():
        original.project.weight.copy_(torch.rand(original.project.weight.shape, **options) * .02 - .01)
    quiet.load_state_dict(original.state_dict())

    def run(module):
        leaves = [tensor.detach().clone().requires_grad_(True) for tensor in samples]
        f, b, x, r, u, dist = leaves
        out = module(f, b, x, valid, r, u, dist, 1)
        grads = torch.autograd.grad(out.square().mean(), (*leaves, *module.parameters()), allow_unused=True)
        require(all(g is not None and g.isfinite().all() for g in grads), "A1 comparison lacks a finite gradient")
        return (out.detach(), *grads, *module.state_dict().values())

    observed = run(original)
    require(all(x.equal(y) for x, y in zip(observed, run(original), strict=True)), "Original A1 repeat differed")
    require(all(x.equal(y) for x, y in zip(observed, run(quiet), strict=True)), "Quiet A1 changed values or gradients")
    require(not quiet.last, "Disabled diagnostics produced a summary")
    return dict(checkpoint=True, nonzero_projection=True, original_repeat_exact=True,
                all_inputs_and_parameter_gradients_exact=True, parameters=5570)
