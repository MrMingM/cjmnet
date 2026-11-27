#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${RECON_OUT:=/data/new_disk/cjm_logs/v2xr-observation-reconstruction-v1}"
: "${GPU_T1:=4}"
: "${GPU_T2:=5}"
: "${PYTHON:=/home/cjm/miniconda3/envs/opencood/bin/python}"
[ "$GPU_T1" != "$GPU_T2" ]
export RECON_OUT GPU_T1 GPU_T2 LR0_EMPTY_POLICY=zero PYTHONHASHSEED=20261017
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
mkdir -p "$RECON_OUT"
exec 9>"$RECON_OUT/.lock"
flock -n 9
stage=preflight
trap 'code=$?; printf "%s %s\n" "$stage" "$code" > "$RECON_OUT/status.txt"' 0
operation=${1:-full}
case "$operation" in smoke|full|resume) ;; *) exit 2 ;; esac
run_groups() {
    mode=$1
    mkdir -p "$RECON_OUT/$mode/T0" "$RECON_OUT/$mode/T1" "$RECON_OUT/$mode/T2"
    ROCR_VISIBLE_DEVICES='' "$PYTHON" -uB fit.py "$mode" T0 >> "$RECON_OUT/$mode/T0/run.log" 2>&1 & a=$!
    ROCR_VISIBLE_DEVICES="$GPU_T1" "$PYTHON" -uB fit.py "$mode" T1 >> "$RECON_OUT/$mode/T1/run.log" 2>&1 & b=$!
    ROCR_VISIBLE_DEVICES="$GPU_T2" "$PYTHON" -uB fit.py "$mode" T2 >> "$RECON_OUT/$mode/T2/run.log" 2>&1 & c=$!
    x=0; y=0; z=0
    wait "$a" || x=$?
    wait "$b" || y=$?
    wait "$c" || z=$?
    printf 'T0=%s T1=%s T2=%s\n' "$x" "$y" "$z" | tee "$RECON_OUT/$mode/exits.txt"
    [ "$x$y$z" = 000 ]
}
"$PYTHON" -uB extract.py preflight
"$PYTHON" -B -m unittest test_protocol
if [ "$operation" != resume ] || [ ! -f "$RECON_OUT/smoke/COMPLETE.json" ]; then
    stage=smoke_cache
    ROCR_VISIBLE_DEVICES="$GPU_T1" "$PYTHON" -uB extract.py smoke
    sleep 8
    stage=smoke_parallel
    run_groups smoke
    "$PYTHON" -uB summarize.py smoke
fi
if [ "$operation" != smoke ]; then
    sleep 8
    stage=full_cache
    ROCR_VISIBLE_DEVICES="$GPU_T1" "$PYTHON" -uB extract.py full
    sleep 8
    stage=full_parallel
    run_groups full
    stage=report
    "$PYTHON" -uB summarize.py full
fi
stage=complete
