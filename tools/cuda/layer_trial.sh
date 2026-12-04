#!/usr/bin/env bash
# One layer on the GPU machine (the kernel and layer
# checks): the quantiser against QuantizeLinear's division at every scale;
# each kernel alone on the references' inputs to it against
# layer_ref.py's NumPy reading, the attention core's own flips traced; one
# step against the references, the K/V rings' carried-over slots included.
# RUN holds params/ (layer_weights.py: the NumPy reading's) and refs/; the
# kernels read the runtime file of $VOXASR_PACKAGE (common.sh), layer
# $LAYER or RUN's name. KERNEL is layer.cu in place of the crate's.
#
#   tools/cuda/layer_trial.sh RUN [KERNEL]
set -euo pipefail
. "$(dirname "$0")/common.sh"
run=$(cd "$1" && pwd)
kernel=${2:-$kernels/layer.cu}
build
cd "$run"
read -ra params <<< "$(params_of "${LAYER:-$(basename "$run")}" params)"
common=("${params[@]}" --refs refs --kernel "$kernel")
name=$(basename "$kernel")
status=0
echo "== $name: the quantiser against QuantizeLinear's division at the layer's scales"
timeout -k 10 600 "$bin" layer-quant "${common[@]}" || status=1
echo "== $name: each kernel on ref8's inputs, against the NumPy reading"
timeout -k 10 600 "$bin" layer-stages "${common[@]}" --out "stages-$name"
timeout -k 10 600 "$nemo" -I "$tools/layer_ref.py" --refs refs --params params --got "stages-$name" || status=1
echo "== $name: the attention core's own quantisers' flips (core_trace.py)"
# A mutant that edits a line the trace patches cannot be traced: its other checks must kill it.
if python3 "$tools/core_trace.py" make "$kernel" "trace-$name" > /dev/null 2>&1; then
  VOXASR_TRACE_CORE=1 timeout -k 10 600 "$bin" layer-stages "${common[@]/$kernel/trace-$name}" \
    --out "stages-trace-$name" > /dev/null || status=1
  timeout -k 10 600 "$nemo" -I "$tools/core_trace.py" check --refs refs --params params \
    --got "stages-trace-$name" | tail -3 || status=1
else
  echo "$name: the core's trace does not apply to this kernel; not traced"
fi
echo "== $name: one step against the references"
timeout -k 10 600 "$bin" layer-run "${common[@]}" --out "out-$name"
timeout -k 10 600 "$nemo" -I "$tools/layer_reference.py" check --refs refs --got "out-$name" --params params || status=1
echo "== $name: the output and new cache frames against a NumPy reading of the whole layer (no pass mark)"
timeout -k 10 600 "$nemo" -I "$tools/layer_ref.py" --refs refs --params params --whole --got "out-$name" || status=1
exit $status
