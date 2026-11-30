#!/bin/sh
set -eu
mode=${1:-all}
case "$mode" in all|smoke) ;; *) printf '%s\n' 'Usage: run_all.sh [all|smoke]' >&2; exit 2 ;; esac
if [ "$#" -gt 1 ]; then exit 2; fi
cd "$(dirname "$0")/.."
: "${OPV_RUN:?Set OPV_RUN to an absolute output directory}"
: "${OPV_PYTHON:=/home/cjm/miniconda3/envs/opencood/bin/python}"
: "${OPV_GPU:=3}"
case "$OPV_GPU" in [0-7]) ;; *) printf '%s\n' 'OPV_GPU must be one physical card index (0-7)' >&2; exit 2 ;; esac
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL PYTHONPATH
ROCR_VISIBLE_DEVICES=$OPV_GPU
export ROCR_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261017
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$OPV_PYTHON" -B -u -m opv2vw_a1_verify.run "$mode"
