#!/bin/sh
set -eu

mode=${1:-}
case "$mode" in
  smoke|full|report) shift ;;
  *) echo 'Usage: run_all.sh smoke|full|report [--group A|B|C|D] [--rerun]' >&2; exit 2 ;;
esac
group=
rerun=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --group) shift; group=${1:?missing group} ;;
    --rerun) rerun=1 ;;
    *) echo "Unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
case "$group" in A|B|C|D|'') ;; *) exit 2 ;; esac
if [ "$rerun" -eq 1 ] && { [ "$mode" != full ] || [ -z "$group" ]; }; then
  echo '--rerun requires full --group X' >&2
  exit 2
fi

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
cd "$here/.."
if [ -n "${RADAR_SOURCE_OUT:-}" ]; then
  out=$RADAR_SOURCE_OUT
elif [ -w /data/new_disk/cjm_logs ]; then
  out=/data/new_disk/cjm_logs/v2xr-radar-source-audit-v1
else
  out=/data/cjm/datasets/logs/v2xr-radar-source-audit-v1
fi
case "$out" in /*) ;; *) echo 'RADAR_SOURCE_OUT must be absolute' >&2; exit 2 ;; esac
case "$(realpath -m "$out")" in
  /data/new_disk/cjm_logs/v2xr-radar-source-audit-*|/data/cjm/datasets/logs/v2xr-radar-source-audit-*) ;;
  *) echo 'Use an independent radar-source-audit server directory' >&2; exit 2 ;;
esac
mkdir -p "$out/logs"
probe=$(mktemp "$out/.write-test.XXXXXX")
rm -f "$probe"
exec 9>"$out/.lock"
if ! flock -n 9; then echo "Already running at $out" >&2; exit 1; fi
py=${RADAR_SOURCE_PYTHON:-/home/cjm/miniconda3/envs/opencood/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled
run() { "$py" -uB -m v2xr_radar_source_audit.run "$@" --out "$out"; }

if [ "$mode" = smoke ]; then
  if [ -n "$group" ]; then echo 'Smoke requires all four lanes' >&2; exit 2; fi
  sh -n "$here/run_all.sh"
  "$py" -B -c 'import sys; from pathlib import Path; p=Path(sys.argv[1]); assert bytes([13]) not in (p/"run_all.sh").read_bytes(); [compile(f.read_bytes(),str(f),"exec") for f in p.glob("*.py")]' "$here"
  "$py" -uB -m unittest -v v2xr_radar_source_audit.test_interventions >"$out/unit_tests.log" 2>&1
  run preflight
else
  if [ ! -f "$out/PRECHECK.json" ]; then echo 'Three-weather smoke gate is required' >&2; exit 1; fi
  run preflight
  run gate
fi

if [ "$mode" = report ]; then
  run report --stage full
  exit 0
fi
if [ "$rerun" -eq 1 ]; then
  old=$out/full/$group
  if [ -d "$old" ]; then
    backup=$(mktemp -d "$out/archive-${group}.XXXXXX")
    mv "$old" "$backup/"
    for f in COMPLETE.json RESULTS.md SOURCE_CONTRIBUTION.md TARGET_ANALYSIS.md SCIENTIFIC_ASSESSMENT.md RESULTS.json TARGET_TRANSITIONS.jsonl.gz FRAME_DIFFERENCES.jsonl.gz; do
      if [ -f "$out/$f" ]; then mv "$out/$f" "$backup/"; fi
    done
  fi
fi
lanes=${group:-'A B C D'}
devices=$(rocm-smi --showmeminfo vram)
for g in $lanes; do
  case "$g" in A) card=4 ;; B) card=5 ;; C) card=6 ;; D) card=7 ;; esac
  used=$(printf '%s\n' "$devices" | awk -F ': ' "/HCU\\[$card\\].*Total Used Memory/ {print \$NF+0}")
  if [ -z "$used" ] || [ "$used" -gt 256 ]; then echo "GPU $card for $g is not idle" >&2; exit 1; fi
done
pids=
cleanup() { for pid in $pids; do kill "$pid" 2>/dev/null || :; done; wait || :; }
trap cleanup 0
trap 'exit 130' INT
trap 'exit 143' TERM
for g in $lanes; do
  case "$g" in A) card=4 ;; B) card=5 ;; C) card=6 ;; D) card=7 ;; esac
  log=$out/logs/$mode-$g.log
  rm -f "$out/logs/$mode-$g.status"
  (
    unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
    export ROCR_VISIBLE_DEVICES=$card
    status=0
    setsid "$py" -uB -m v2xr_radar_source_audit.run infer --stage "$mode" --group "$g" --out "$out" &
    child=$!
    trap '/bin/kill -TERM -- "-$child" 2>/dev/null || :; wait "$child" 2>/dev/null || :; exit 143' TERM INT
    wait "$child" || status=$?
    printf '%s\n' "$status" > "$out/logs/$mode-$g.status"
    exit "$status"
  ) >>"$log" 2>&1 &
  pids="$pids $!"
  echo "START $mode $g GPU $card $log"
done
while :; do
  waiting=0
  for g in $lanes; do
    status=$out/logs/$mode-$g.status
    if [ ! -s "$status" ]; then waiting=1; continue; fi
    if [ "$(cat "$status")" != 0 ]; then
      echo "FAILED $mode $g, see $out/logs/$mode-$g.log" >&2
      exit 1
    fi
  done
  [ "$waiting" -eq 1 ] || break
  active=0
  for pid in $pids; do if kill -0 "$pid" 2>/dev/null; then active=1; fi; done
  if [ "$active" -eq 0 ]; then echo 'A lane stopped before writing exit status' >&2; exit 1; fi
  sleep 2
done
for pid in $pids; do wait "$pid"; done
pids=
if [ "$mode" = smoke ]; then
  run gate
elif [ -z "$group" ]; then
  run report --stage full
fi
