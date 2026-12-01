#!/bin/sh
# POSIX launcher. A single Python child runs all paired conditions sequentially.
set -eu

script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$script_dir/.."
MODE=${MODE:-pilot}
RESUME=${RESUME:-0}
case "$MODE" in preflight|smoke|pilot|full) ;; *) echo "Invalid MODE: $MODE" >&2; exit 2;; esac
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME: $RESUME" >&2; exit 2;; esac
PYTHON=${PYTHON:-python}
card=${GPU:-${ROCR_VISIBLE_DEVICES:-}}
case "$card" in ''|*[!0-9]*) echo 'Set GPU to the desired physical HIP card number.' >&2; exit 2;; esac
ROCR_VISIBLE_DEVICES=$card
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
PYTHONHASHSEED=0
OMP_NUM_THREADS=${A6_CPU_THREADS:-1}
MKL_NUM_THREADS=$OMP_NUM_THREADS
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODE RESUME ROCR_VISIBLE_DEVICES PYTHONHASHSEED OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS PYTHONPATH

A6_OUT=$("$PYTHON" -B -m gspr_physical_degradation_a6.run --check-paths)
export A6_OUT
mkdir -p "$A6_OUT"
log="$A6_OUT/run_all.log"
printf 'A6 %s, GPU %s, log %s\n' "$MODE" "$card" "$log"
exec >> "$log" 2>&1

child=
finish() {
    code=$?
    if [ "$code" -eq 0 ]; then kind=COMPLETE; else kind=STOP; fi
    printf '%s %s launcher pid=%s mode=%s child=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$kind" "$$" "$MODE" "${child:-none}" "$code"
}
stop_child() {
    echo "STOP launcher $$ received $1 (worker ${child:-not started})"
    if [ -n "$child" ]; then
        kill -TERM "$child" 2>/dev/null || :
        wait "$child" || :
    fi
    exit "$2"
}
trap finish 0
trap 'stop_child TERM 143' TERM
trap 'stop_child INT 130' INT
trap 'stop_child HUP 129' HUP
printf '%s START launcher pid=%s mode=%s resume=%s physical_gpu=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$$" "$MODE" "$RESUME" "$card"
"$PYTHON" -u -B -m gspr_physical_degradation_a6.run &
child=$!
if wait "$child"; then
    exit 0
else
    exit "$?"
fi
