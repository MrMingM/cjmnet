#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${OPV_RUN:?Set OPV_RUN to the existing original output directory}"
: "${OPV_SOURCE:=/home/cjm/opv2vw-a1-verify-source-v1}"
: "${OPV_PYTHON:=/home/cjm/miniconda3/envs/opencood/bin/python}"
: "${OPV_GPU:=3}"
case "$OPV_GPU" in [0-7]) ;; *) exit 2 ;; esac
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL PYTHONPATH
ROCR_VISIBLE_DEVICES=$OPV_GPU
export OPV_SOURCE OPV_RUN ROCR_VISIBLE_DEVICES PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261017
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$OPV_PYTHON" -B -u resume.py
