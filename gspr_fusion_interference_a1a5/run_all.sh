#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$script_dir/.."
MODE=${MODE:-pilot}
RESUME=${RESUME:-0}
PYTHON=${PYTHON:-python}
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODE RESUME PYTHONPATH
A15_OUT=$("$PYTHON" -B -m gspr_fusion_interference_a1a5.run --output-path)
export A15_OUT
mkdir -p "$A15_OUT"
printf 'A1-A5 %s, log %s\n' "$MODE" "$A15_OUT/run_all.log"
exec >> "$A15_OUT/run_all.log" 2>&1
child=
finish() {
    code=$?
    if [ "$code" -eq 0 ]; then kind=COMPLETE; else kind=STOP; fi
    printf '%s %s A1-A5 mode=%s launcher=%s worker=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$kind" "$MODE" "$$" "${child:-none}" "$code"
}
terminate() {
    echo "STOP launcher received $1 during A1-A5 $MODE"
    if [ -n "$child" ]; then
        kill -TERM "$child" 2>/dev/null || :
        wait "$child" || :
    fi
    exit "$2"
}
trap finish 0
trap 'terminate TERM 143' TERM
trap 'terminate INT 130' INT
trap 'terminate HUP 129' HUP
case "$MODE" in preflight|smoke|pilot|full) ;; *) echo "Invalid MODE: $MODE" >&2; exit 2;; esac
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME: $RESUME" >&2; exit 2;; esac
card=${GPU:-${ROCR_VISIBLE_DEVICES:-}}
case "$card" in ''|*[!0-9]*) echo 'Set GPU or ROCR_VISIBLE_DEVICES to one physical card.' >&2; exit 2;; esac
ROCR_VISIBLE_DEVICES=$card
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
PYTHONHASHSEED=20261016
OMP_NUM_THREADS=${A15_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
export ROCR_VISIBLE_DEVICES PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
printf '%s START A1-A5 mode=%s pid=%s resume=%s physical_gpu=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$MODE" "$$" "$RESUME" "$card"
"$PYTHON" -u -B -m gspr_fusion_interference_a1a5.run &
child=$!
wait "$child"
