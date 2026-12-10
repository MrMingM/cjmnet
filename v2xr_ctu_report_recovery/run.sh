#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
CTU_SOURCE=${CTU_SOURCE:-"$HOME/v2xr_conditional_task_utility_src"}
CTU_OUT=${CTU_OUT:-"$HOME/cjm_logs/v2xr_conditional_task_utility"}
export CTU_OUT
unset HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
ROCR_VISIBLE_DEVICES=
CUDA_VISIBLE_DEVICES=
PYTHONHASHSEED=20261017
export ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES PYTHONHASHSEED
test -f "$CTU_OUT/preflight/COMPLETE.json"
printf '%s\n' "D0-D3 recovery log $CTU_OUT/run_all.log"
exec "$PYTHON" -B -u "$here/recover.py" "$CTU_SOURCE" >> "$CTU_OUT/run_all.log" 2>&1
