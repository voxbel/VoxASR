#!/usr/bin/env bash
# Greedy search on the GPU machine: each kernel alone on the NumPy reading's
# inputs, against it (greedy_ref.py `stages`); one step on RUN's feed, held
# by greedy_ref.py's criterion to the package's greedy graph on TensorRT and on
# the CPU provider (greedy_today.py's today-trt.npz, today-cpu.npz).
# RUN holds params-greedy/ (greedy_weights.py: the reading's) and
# greedy-184.npz (capture.py --greedy-feed); the kernels read the runtime
# file of $VOXASR_PACKAGE (common.sh). KERNEL is greedy.cu in place of the
# crate's.
#
#   tools/cuda/greedy_trial.sh RUN [KERNEL]
set -euo pipefail
. "$(dirname "$0")/common.sh"
run=$(cd "$1" && pwd)
kernel=${2:-$kernels/greedy.cu}
py=$ort
build
cd "$run"
[ -d greedy-184 ] || "$py" -I "$tools/greedy_ref.py" blob --feed greedy-184.npz --out greedy-184
# Named by the reading's hash: a changed reading makes its own stages.
stages=greedy-stages-$(sha256sum "$tools/greedy_ref.py" | cut -c1-12)
[ -d "$stages" ] || "$py" -I "$tools/greedy_ref.py" stages --params params-greedy --feed greedy-184.npz \
  --out "$stages"
name=$(basename "$kernel")
read -ra params <<< "$(params_of greedy params-greedy)"
common=("${params[@]}" --greedy-kernel "$kernel")
status=0
echo "== $name: each kernel on the reading's inputs, against it"
timeout -k 10 600 "$bin" greedy-stages "${common[@]}" --refs "$stages" \
  --out "greedy-stages-$name"
timeout -k 10 600 "$py" -I "$tools/greedy_ref.py" stages-check --stages "$stages" \
  --got "greedy-stages-$name" || status=1
timeout -k 10 600 "$bin" greedy-run "${common[@]}" --refs greedy-184 --out "greedy-out-$name"
for today in trt cpu; do
  echo "== $name against today's greedy graph, $today"
  timeout -k 10 600 "$py" -I "$tools/greedy_ref.py" check --params params-greedy --feed greedy-184.npz \
    --today "today-$today.npz" --got "greedy-out-$name" || status=1
done
exit $status
