#!/usr/bin/env bash
# The isolator's kernels, products and blocks against the float64 readings, on a GPU machine:
# the package's records of a real mix (capture.py, kept under RUN/capture once made), each
# kernel and product alone and each whole block (voxasr-cuda-check isolator-stages, with KERNEL's source), and
# compare.py's verdicts. Exits non-zero when any stage fails.
#
# With HISTORY=fp8 the capture is made under the FP8 history variant (capture.py --history fp8); with BLOCK=4 at 4
# frames a step, its steps at frames 0 and 1196.
#
#   PY=<the package's venv python> CHECKPOINT=<denoiser_realtime.safetensors> [HISTORY=fp8] [BLOCK=4] \
#     tools/isolator/trial.sh RUN CLIP [KERNEL]
set -uo pipefail
. "$(dirname "$0")/../cuda/common.sh"
here=$(cd "$(dirname "$0")" && pwd)
run=$1 clip=$2 kernel=${3:-$kernels/isolator.cu}
mkdir -p "$run"
build || exit 1
if [ ! -d "$run/capture" ]; then
  timeout -k 10 3600 "$PY" -I "$here/capture.py" --clip "$clip" --out "$run/capture" --checkpoint "$CHECKPOINT" \
    ${HISTORY:+--history "$HISTORY"} ${BLOCK:+--block "$BLOCK" --frames 0 1196} > "$run/capture.log" 2>&1 || { tail -5 "$run/capture.log"; rm -rf "$run/capture"; exit 1; }
fi
tag=$(basename "$kernel" .cu)
status=0
for d in "$run"/capture/frame-*; do
  f=$(basename "$d")
  out=$run/$tag/$f
  mkdir -p "$out"
  if ! timeout -k 10 1800 "$bin" isolator-stages --checkpoint "$CHECKPOINT" --capture "$d" --out "$out/stages" \
    --kernel "$kernel" > "$out/stages.log" 2>&1; then
    echo "$f: stages failed: $(tail -1 "$out/stages.log")"
    status=1
    continue
  fi
  timeout -k 10 1800 "$PY" -I "$here/compare.py" --capture "$d" --got "$out/stages" --checkpoint "$CHECKPOINT" \
    --out "$out/report.json" > "$out/compare.log" 2>&1 || status=1
  echo "$f: $(tail -1 "$out/compare.log")"
done
exit $status
