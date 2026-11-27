#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export COMPLEMENT_OUT="${COMPLEMENT_OUT:-/data/cjm/datasets/logs/v2xr-radar-gspr-complement-audit-v1}"
export COMPLEMENT_CARDS="${COMPLEMENT_CARDS:-3,5}"
export PYTHONHASHSEED=20261017 LR0_EMPTY_POLICY=zero
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=/data/cjm/datasets/tmp/v2xr-radar-gspr-complement-audit
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
mkdir -p "$COMPLEMENT_OUT" "$TMPDIR"
exec "${COMPLEMENT_PYTHON:-/home/cjm/miniconda3/envs/opencood/bin/python}" -uB -m v2xr_radar_gspr_complement_audit.launch "$@"
