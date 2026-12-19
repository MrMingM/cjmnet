#!/bin/sh
set -eu
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
export PYTHONPATH="$root" PYTHONHASHSEED=20261017 PYTHONDONTWRITEBYTECODE=1
export ROCR_VISIBLE_DEVICES=
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
python_bin=${PYTHON:-"$HOME/miniconda3/envs/opencood/bin/python"}
exec "$python_bin" -B -u -m v2xr_formal20_evidential_q0.launcher "$@"
