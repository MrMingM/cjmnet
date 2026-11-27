#!/bin/sh
set -eu
cd "$(dirname "$0")"
mode=${1:-all}
case "$mode" in
    smoke|all) ;;
    *) echo 'Usage: sh run_all.sh [smoke|all]' >&2; exit 2 ;;
esac
primary=/data/new_disk/cjm_logs/v2xr-hrcp-independent-v1
fallback=/data/cjm/datasets/logs/v2xr-hrcp-independent-v1
if [ -d "$fallback" ] && [ -d "$primary" ]; then
    echo 'Two HRCP result directories exist; select a single result directory' >&2
    exit 1
elif [ -d "$fallback" ]; then
    HRCP_OUTPUT=$fallback
elif mkdir -p "$primary" 2>/dev/null && [ -w "$primary" ]; then
    HRCP_OUTPUT=$primary
else
    mkdir -p "$fallback"
    HRCP_OUTPUT=$fallback
fi
test -w "$HRCP_OUTPUT"
echo "HRCP_OUTPUT=$HRCP_OUTPUT MODE=$mode"
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES LR0_EMPTY_POLICY
ROCR_VISIBLE_DEVICES=4
PYTHONHASHSEED=20261017
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
TMPDIR="$HRCP_OUTPUT/tmp"
mkdir -p "$TMPDIR"
export HRCP_OUTPUT ROCR_VISIBLE_DEVICES PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS TMPDIR
exec /home/cjm/miniconda3/envs/opencood/bin/python -uB main.py "$mode"
