#!/bin/sh
set -eu
cd "$(dirname "$0")"
mode=${1:-formal}
case "$mode" in
    smoke|formal) ;;
    *) echo 'Usage: sh run_all.sh [smoke|formal]' >&2; exit 2 ;;
esac
primary=/data/new_disk/cjm_logs/v2xr-mdd-r1-v1
fallback=/data/cjm/datasets/logs/v2xr-mdd-r1-v1
if [ -d "$primary" ] && [ -d "$fallback" ]; then
    echo 'R1 directories exist in both log roots. Keep a single active directory.' >&2
    exit 1
elif [ -d "$fallback" ]; then
    R1_OUTPUT=$fallback
elif mkdir -p "$primary" 2>/dev/null && [ -w "$primary" ]; then
    R1_OUTPUT=$primary
else
    mkdir -p "$fallback"
    R1_OUTPUT=$fallback
fi
test -w "$R1_OUTPUT"
echo "R1_OUTPUT=$R1_OUTPUT MODE=$mode"
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES LR0_EMPTY_POLICY
ROCR_VISIBLE_DEVICES=1
PYTHONHASHSEED=20261017
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
TMPDIR="$R1_OUTPUT/tmp"
mkdir -p "$TMPDIR"
export R1_OUTPUT ROCR_VISIBLE_DEVICES PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS TMPDIR
exec /home/cjm/miniconda3/envs/opencood/bin/python -uB main.py "$mode"
