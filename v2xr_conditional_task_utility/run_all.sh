#!/bin/sh
set -eu
pkg=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$pkg/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
CTU_OUT=${CTU_OUT:-"$HOME/cjm_logs/v2xr_conditional_task_utility"}
GPU_LIST=${GPU_LIST:-2,3,4,5}
MODE=${MODE:-all}
TASK=${TASK:-all}
RESUME=${RESUME:-0}
PYTHONHASHSEED=20261017
PYTHONPATH=$PWD
export CTU_OUT GPU_LIST MODE TASK RESUME PYTHONHASHSEED PYTHONPATH
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
log=$("$PYTHON" -B -c 'from v2xr_conditional_task_utility.common import locations,output_guard; p=locations(); output_guard(p); p["output"].mkdir(parents=True,exist_ok=True); print(p["output"]/"run_all.log")')
printf 'D0-D3 log %s\n' "$log"
exec "$PYTHON" -B -u -m v2xr_conditional_task_utility.scheduler >> "$log" 2>&1
