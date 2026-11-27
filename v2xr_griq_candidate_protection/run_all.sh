#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export GRIQ_PROTECT_OUT="${GRIQ_PROTECT_OUT:-/data/new_disk/cjm_logs/v2xr-griq-candidate-protection-v1}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=20261017 LR0_EMPTY_POLICY=zero
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
mkdir -p "$GRIQ_PROTECT_OUT"
exec "${GRIQ_PROTECT_PYTHON:-/home/cjm/miniconda3/envs/opencood/bin/python}" -uB -m v2xr_griq_candidate_protection.launch "$@"
