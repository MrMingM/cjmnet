#!/bin/sh
set -eu
pkg=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$pkg/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
E_OUT=${E_OUT:-"$HOME/cjm_logs/v2xr_ctu_failure_diagnostics"}
MODE=${MODE:-all}
TASK=${TASK:-all}
RESUME=${RESUME:-0}
GPU_LIST=${GPU_LIST:-2,3,4,5}
PYTHONHASHSEED=20261017
PYTHONPATH=$PWD
export E_OUT MODE TASK RESUME GPU_LIST PYTHONHASHSEED PYTHONPATH
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
log=$("$PYTHON" -B -c 'from v2xr_ctu_failure_diagnostics.common import locations; root,_=locations(); root.mkdir(parents=True,exist_ok=True); print(root/"run_all.log")')
printf 'E1-E4 log %s\n' "$log"
exec "$PYTHON" -B -u -m v2xr_ctu_failure_diagnostics.scheduler >> "$log" 2>&1
