#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$script_dir/.."
MODE=${MODE:-pilot}
RESUME=${RESUME:-0}
case "$MODE" in preflight|smoke|pilot|full|tracecheck) ;; *) echo "Invalid MODE: $MODE" >&2; exit 2;; esac
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME: $RESUME" >&2; exit 2;; esac
PYTHON=${PYTHON:-python}
card=${GPU:-${ROCR_VISIBLE_DEVICES:-}}
case "$card" in ''|*[!0-9]*) echo 'Set GPU or ROCR_VISIBLE_DEVICES to one physical card.' >&2; exit 2;; esac
ROCR_VISIBLE_DEVICES=$card
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
PYTHONHASHSEED=20261016
OMP_NUM_THREADS=${A7_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODE RESUME ROCR_VISIBLE_DEVICES PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS PYTHONPATH
A7_OUT=$("$PYTHON" -B -m gspr_context_propagation_a7.run --output-path)
export A7_OUT
mkdir -p "$A7_OUT"
printf 'A7 %s, GPU %s, log %s\n' "$MODE" "$card" "$A7_OUT/run_all.log"
exec >> "$A7_OUT/run_all.log" 2>&1
child=
finish() {
    code=$?
    if [ "$code" -eq 0 ]; then kind=COMPLETE; else kind=STOP; fi
    printf '%s %s A7 mode=%s launcher=%s worker=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$kind" "$MODE" "$$" "${child:-none}" "$code"
}
terminate() {
    echo "STOP launcher received $1 during A7 $MODE"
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
printf '%s START A7 mode=%s pid=%s resume=%s physical_gpu=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$MODE" "$$" "$RESUME" "$card"
"$PYTHON" -u -B -m gspr_context_propagation_a7.run &
child=$!
wait "$child"
