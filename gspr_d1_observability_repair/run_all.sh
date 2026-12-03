#!/bin/sh
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$here/.."
PYTHON=${PYTHON:-python}
MODE=${MODE:-all}
RESUME=${RESUME:-0}
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PYTHONHASHSEED=20261016
OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
export MODE RESUME PYTHONPATH PYTHONHASHSEED OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
D1R_OUT=$("$PYTHON" -B -m gspr_d1_observability_repair.runner --output)
export D1R_OUT
mkdir -p "$D1R_OUT"
exec >> "$D1R_OUT/run_all.log" 2>&1
child=
finish() {
    status=$?
    if [ "$status" -eq 0 ]; then event=COMPLETE; else event=STOP; fi
    printf '%s %s launcher=%s worker=%s mode=%s exit=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$event" "$$" "${child:-none}" "$MODE" "$status"
}
trap finish 0
trap 'if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi; exit 143' TERM
printf '%s START mode=%s resume=%s card=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$MODE" "$RESUME" "${ROCR_VISIBLE_DEVICES:-4}"
"$PYTHON" -B -u -m gspr_d1_observability_repair.runner &
child=$!
wait "$child"
