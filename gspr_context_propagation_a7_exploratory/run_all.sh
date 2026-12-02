#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$script_dir/.."
PYTHON=${PYTHON:-python}
RESUME=${RESUME:-0}
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME: $RESUME" >&2; exit 2;; esac
card=${GPU:-${ROCR_VISIBLE_DEVICES:-}}
case "$card" in ''|*[!0-9]*) echo 'Set GPU or ROCR_VISIBLE_DEVICES to one physical card.' >&2; exit 2;; esac
ROCR_VISIBLE_DEVICES=$card
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
PYTHONHASHSEED=20261016
OMP_NUM_THREADS=${A7_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RESUME ROCR_VISIBLE_DEVICES PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS PYTHONPATH

A7_EXPLORATORY_OUT=$("$PYTHON" -B -m gspr_context_propagation_a7_exploratory.run --output-path)
export A7_EXPLORATORY_OUT
mkdir -p "$A7_EXPLORATORY_OUT"
printf 'A7 exploratory_full, GPU %s, log %s\n' "$card" "$A7_EXPLORATORY_OUT/run_all.log"
exec >> "$A7_EXPLORATORY_OUT/run_all.log" 2>&1

child=
finish() {
    code=$?
    if [ "$code" -eq 0 ]; then kind=COMPLETE; else kind=STOP; fi
    printf '%s %s A7 exploratory_full launcher=%s worker=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$kind" "$$" "${child:-none}" "$code"
}
terminate() {
    echo "STOP launcher received $1 during A7 exploratory_full"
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
printf '%s START A7 exploratory_full launcher=%s physical_gpu=%s resume=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$$" "$card" "$RESUME"
"$PYTHON" -u -B -m gspr_context_propagation_a7_exploratory.run &
child=$!
wait "$child"
