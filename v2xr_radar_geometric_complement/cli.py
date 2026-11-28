"""Single entry point with separate smoke and confirmed full execution."""
import argparse
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path

from .io import HERE, atomic, bind, initialize, read, require, sha
from .collect import collect
from .runtime import bootstrap
from .analyze import report


def environment(out):
    import torch
    require(os.environ.get("ROCR_VISIBLE_DEVICES") in ("0","3","4"),"Select physical GPU 0,3 or4")
    require(not os.environ.get("HIP_VISIBLE_DEVICES") and not os.environ.get("CUDA_VISIBLE_DEVICES"),
            "Conflicting device visibility variables")
    require(torch.version.hip and torch.cuda.is_available() and torch.cuda.device_count()==1,
            "Expected one visible HIP device")
    physical_gpu=int(os.environ["ROCR_VISIBLE_DEVICES"])
    free,total=torch.cuda.mem_get_info()
    require(0<=free<=total and total>0,"Invalid HIP memory telemetry")
    mib=2**20
    print(f"HIP physical GPU {physical_gpu}: {free // mib} MiB free / "
          f"{total // mib} MiB total at preflight",flush=True)
    runtime=bootstrap()
    import scipy,sklearn,shapely,open3d,spconv
    from opencood.utils import box_overlaps
    from opencood.pcdet_utils.roiaware_pool3d import roiaware_pool3d_cuda
    rt=dict(host=platform.node(),python=sys.executable,python_version=platform.python_version(),
            torch=torch.__version__,hip=torch.version.hip,numpy=__import__("numpy").__version__,
            scipy=scipy.__version__,sklearn=sklearn.__version__,shapely=shapely.__version__,
            open3d=open3d.__version__,runtime=str(runtime),dtk_env=os.environ.get("D4G_DTK_ENV"),
            device=torch.cuda.get_device_name(0),physical_gpu=physical_gpu,
            free_memory=free,total_memory=total,native_extensions="imported")
    directory=out/"environment"
    directory.mkdir(exist_ok=True)
    atomic(directory/f"gpu{rt['physical_gpu']}.json",rt)
    return rt


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("init","collect","report"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--stage",choices=("smoke","full"))
    p.add_argument("--role",choices=("shared","local0","local1"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    try:
        if a.action=="init":
            rt=environment(a.out)
            from v2xr_radar_ra_rb import model
            model_file=Path(model.__file__).resolve()
            require(model_file==HERE/"support_snapshot/v2xr_radar_ra_rb/model.py",
                    f"Unexpected frozen F0 model path: {model_file}")
            print("FROZEN_F0_IMPORT_PASS",flush=True)
            binding=initialize(a.out)
            atomic(a.out/"ENVIRONMENT.json",dict(verified=True,first_device=rt,
                   package=str(HERE),migration_source_thread="01a211a1-2f66-7330-afc4-428afe08f153",
                   binding=binding))
        elif a.action=="collect":
            require(a.stage is not None and a.role is not None,"Stage and GPU role required")
            require(os.environ["ROCR_VISIBLE_DEVICES"]==dict(shared="3",local0="0",local1="4")[a.role],
                    "GPU role mismatch")
            environment(a.out)
            collect(a.out,a.stage,sha(a.out/"CONTRACT.json"),a.role)
        else:
            for role in ("shared","local0","local1"):
                mark=read(a.out/"lanes"/a.stage/(role+".json"))
                require(mark==dict(binding=sha(a.out/"CONTRACT.json"),role=role,status="complete"),
                        "An inference lane is incomplete")
            report(a.out,a.stage,sha(a.out/"CONTRACT.json"))
    except BaseException as error:
        if not isinstance(error,(KeyboardInterrupt,SystemExit)):
            atomic(a.out/("FAILURE_"+(a.role or a.action)+".json"),
                   dict(action=a.action,role=a.role,stage=a.stage,error=repr(error),trace=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
