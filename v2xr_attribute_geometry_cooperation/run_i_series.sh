#!/bin/sh
set -eu
pkg=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$pkg/.."
PYTHON=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
I_OUT=${I_OUT:-$HOME/cjm_logs/v2xr_attribute_geometry_cooperation}
MODE=${MODE:-all}
TASK=${TASK:-all}
RESUME=${RESUME:-0}
GPU_LIST=${GPU_LIST:-4,5,6,7}
PYTHONHASHSEED=20261017
PYTHONPATH=$PWD
export I_OUT MODE TASK RESUME GPU_LIST PYTHONHASHSEED PYTHONPATH
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
if [ "$MODE" = status ] || [ "$MODE" = pack ]; then
    exec "$PYTHON" -B -u -m v2xr_attribute_geometry_cooperation.scheduler "$@"
fi
log=$("$PYTHON" -B -c 'from v2xr_attribute_geometry_cooperation.common import locations; root, _ = locations(); root.mkdir(parents=True, exist_ok=True); print(root / "run_i_series.log")')
printf 'I0–I3 log %s\n' "$log"
exec "$PYTHON" -B -u -m v2xr_attribute_geometry_cooperation.scheduler "$@" >> "$log" 2>&1
