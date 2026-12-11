"""Isolated CPU integration check using the frozen native model and synthetic slots."""
import ast
import math
from types import SimpleNamespace

import numpy as np
import torch

from v2xr_geometry_ambiguity_resolution.common import HERE, REPO, d, read

RUNTIME = REPO / "v2xr_official_repro/upstream"


def run():
    torch.set_num_threads(1)
    d.boot(RUNTIME)
    from v2xr_conditional_task_utility.baseline import official_hypes, YAML
    from v2xr_geometry_ambiguity_resolution.model import build
    from v2xr_geometry_ambiguity_resolution.preflight import anchor_grid

    cfg = read(HERE / "config.json")
    cfg_d = read(REPO / "v2xr_conditional_task_utility/config.json")
    pins = read(REPO / "v2xr_official_repro/UPSTREAM.json")["files"]
    info = dict(paths=dict(runtime=str(RUNTIME), train=str(REPO), validation=str(REPO)),
                official_yaml=pins[YAML], config=cfg_d)
    h = official_hypes(info)
    # The proposal decoder file imports a server-only extension. The anchor generator
    # itself uses NumPy and can be exercised from the pinned source on Windows.
    path = RUNTIME / "opencood/data_utils/post_processor/voxel_postprocessor.py"
    source = ast.parse(path.read_text(encoding="utf8"))
    owner = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "VoxelPostprocessor")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "generate_anchor_box")
    namespace = dict(np=np, math=math)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    processor = SimpleNamespace(params=h["postprocess"], anchor_num=2)
    processor.generate_anchor_box = lambda: namespace["generate_anchor_box"](processor)
    anchor = torch.as_tensor(anchor_grid(processor), dtype=torch.float32)
    models = {}
    for name in ("G0","G1","G2","G3"):
        torch.manual_seed(cfg["seed"])
        model,_ = build(h,info,cfg,name)
        models[name] = model.eval()
    assert all(torch.equal(v, models["G3"].state_dict()[k]) for k,v in models["G2"].state_dict().items())

    def data(offset):
        vox = torch.zeros(2,32,4)
        vox[:,0,:] = torch.tensor([[.4,.4,-.15, .4],[.4+offset,.4,-.15,.4]])
        return dict(voxel_coords=torch.tensor([[0,0,101,353],[1,0,101,353]]),
                    voxel_num_points=torch.tensor([1,1]), voxel_features=vox)
    laser, radar = data(0.0), data(0.08)
    ego = dict(record_len=torch.tensor([2]), processed_lidar=laser, processed_radar=radar)
    xyz = laser["voxel_features"][...,:3].clone()
    xyz[1,0,0] -= 2
    with torch.inference_mode():
        root = models["G0"](ego,xyz,anchor,1)
        for name in ("G1","G2","G3"):
            model = models[name]
            epoch = 1 if name == "G1" else 3
            out = model(ego,xyz,anchor,epoch,diagnostics=True)
            for key,v in root["prediction"].items():
                torch.testing.assert_close(out["prediction"][key],v,atol=2e-5,rtol=2e-5)
            if name != "G1":
                assert out["embed_response"]["residual_l2"] == 0.
                assert out["embed_response"]["empty_cells"] > 0
    print("PASS stock native stage-0 through stage-2 synthetic integration", flush=True)


if __name__ == "__main__":
    run()
