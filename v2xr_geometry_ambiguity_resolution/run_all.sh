#!/bin/sh
set -eu
pkg=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$pkg/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
G_OUT=${G_OUT:-"$HOME/cjm_logs/v2xr_geometry_ambiguity_resolution"}
MODE=${MODE:-all}
TASK=${TASK:-all}
RESUME=${RESUME:-0}
GPU_LIST=${GPU_LIST:-2,3,4,5}
PYTHONHASHSEED=20261017
PYTHONPATH=$PWD
export G_OUT MODE TASK RESUME GPU_LIST PYTHONHASHSEED PYTHONPATH
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
log=$("$PYTHON" -B -c 'from v2xr_geometry_ambiguity_resolution.common import locations; root,_=locations(); root.mkdir(parents=True,exist_ok=True); print(root/"run_all.log")')
printf 'G0–G3 log %s\n' "$log"
exec "$PYTHON" -B -u -m v2xr_geometry_ambiguity_resolution.scheduler >> "$log" 2>&1
