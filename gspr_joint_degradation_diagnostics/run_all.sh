#!/bin/sh
set -eu
source_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
cd "$source_dir/.."
TASK=${TASK:-p0}
MODE=${MODE:-pilot}
RESUME=${RESUME:-0}
PYTHON=${PYTHON:-python}
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TASK MODE RESUME PYTHONPATH
P03_OUT=$("$PYTHON" -B -m gspr_joint_degradation_diagnostics.run --output-path)
export P03_OUT
mkdir -p "$P03_OUT"
printf 'Stage 1 %s/%s log %s\n' "$TASK" "$MODE" "$P03_OUT/run_all.log"
exec >> "$P03_OUT/run_all.log" 2>&1
child=
finish() {
    code=$?
    if [ "$code" -eq 0 ]; then kind=COMPLETE; else kind=STOP; fi
    printf '%s %s task=%s mode=%s launcher=%s worker=%s exit=%s\n' \
        "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$kind" "$TASK" "$MODE" "$$" "${child:-none}" "$code"
}
terminate() {
    printf 'STOP task=%s mode=%s signal=%s\n' "$TASK" "$MODE" "$1"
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
case "$RESUME" in 0|1) ;; *) echo "Invalid RESUME: $RESUME" >&2; exit 2;; esac
case "$TASK:$MODE" in
    p0:*|report:*) card=CPU ;;
    p1:smoke|p1:pilot|p1:peer|p2:smoke|p2:pilot|v2xr:smoke|v2xr:pilot|v2xr:peer|scorw:smoke|scorw:pilot)
        card=${GPU:-${ROCR_VISIBLE_DEVICES:-}}
        case "$card" in ''|*[!0-9]*) echo 'Set GPU or ROCR_VISIBLE_DEVICES to one physical card.' >&2; exit 2;; esac
        ROCR_VISIBLE_DEVICES=$card
        export ROCR_VISIBLE_DEVICES
        unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ;;
    *) echo "Invalid TASK or MODE: $TASK/$MODE" >&2; exit 2 ;;
esac
case "$TASK" in
    p1|p2|v2xr) PYTHONHASHSEED=20261016 ;;
    scorw) PYTHONHASHSEED=20261201 ;;
    *) PYTHONHASHSEED=20261202 ;;
esac
OMP_NUM_THREADS=${P03_CPU_THREADS:-1}
OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONHASHSEED OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
printf '%s START task=%s mode=%s launcher=%s resume=%s card=%s\n' \
    "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$TASK" "$MODE" "$$" "$RESUME" "$card"
"$PYTHON" -B -u -m gspr_joint_degradation_diagnostics.run &
child=$!
wait "$child"
