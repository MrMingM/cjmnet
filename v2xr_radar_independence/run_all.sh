#!/bin/sh
set -eu
mode=${1:-}
case "$mode" in smoke|screen|full) ;; *) echo 'Usage: sh run_all.sh smoke|screen|full' >&2; exit 2 ;; esac
[ "$#" -eq 1 ] || exit 2
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
cd "$here/.."
base=/data/cjm/datasets/logs
if [ -w /data/new_disk/cjm_logs ]; then base=/data/new_disk/cjm_logs; fi
out=${D4_OUT:-$base/v2xr-radar-independence-v1}
case "$(realpath -m "$out")" in
  /data/cjm/datasets/logs/v2xr-radar-independence-*|/data/new_disk/cjm_logs/v2xr-radar-independence-*) ;;
  *) echo 'Use an independent D4 research output directory' >&2; exit 2 ;;
esac
mkdir -p "$out/logs"
exec 9>"$out/.lock"
flock -n 9 || { echo "D4 is already running at $out" >&2; exit 1; }
py=${D4_PYTHON:-/home/cjm/miniconda3/envs/opencood/bin/python}
card=${D4_GPU:-4}
case "$card" in 0|1|2|3|4|5|6|7) ;; *) echo 'D4_GPU must specify one physical GPU index' >&2; exit 2;; esac
used=$(rocm-smi --showmeminfo vram | awk -F ': ' "/HCU\\[$card\\].*Total Used Memory/ {print \$NF+0}")
[ -n "$used" ] && [ "$used" -le 256 ] || { echo "Physical GPU $card is busy or unavailable" >&2; exit 1; }
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
export ROCR_VISIBLE_DEVICES=$card OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled
run() { "$py" -uB -m v2xr_radar_independence.run "$@" --out "$out"; }
sh -n "$here/run_all.sh"
"$py" -B -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); assert all(bytes([13]) not in f.read_bytes() for f in p.iterdir() if f.suffix in (".sh",".md",".py")); [compile(f.read_bytes(),str(f),"exec") for f in p.glob("*.py")]' "$here"
"$py" -uB -m unittest -v v2xr_radar_independence.test_design >"$out/logs/unit_tests.log" 2>&1
echo "D4 $mode physical GPU $card output $out"
run init
stage() {
  name=$1; shift
  for weather in "$@"; do
    log=$out/logs/$name-$weather.log
    echo "START $name $weather $log"
    if ! run infer --stage "$name" --weather "$weather" >>"$log" 2>&1; then
       echo "D4 failed at $name $weather, see $log" >&2
       exit 1
    fi
  done
  run report --stage "$name"
}
if [ "$mode" = smoke ]; then
  stage smoke clean fog snow
else
  [ -f "$out/PREFLIGHT.json" ] || { echo 'Pass real-data smoke before starting' >&2; exit 1; }
  run report --stage smoke
  stage screen fog snow
  if [ "$mode" = full ]; then
    if "$py" -B -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["advance"] else 1)' "$out/SCREEN.json"; then
       stage full clean fog snow
    else
       echo 'D4 stopped at the prespecified screen gate'
    fi
  fi
fi
