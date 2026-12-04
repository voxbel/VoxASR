#!/usr/bin/env bash
# The whole encoder on the GPU machine: layer_trial.sh on each layer (LAYERS/<L>),
# then the layers chained (encoder-run) against the references
# (encoder_check.py). LAYERS is encoder_refs.py's directory with each
# layer's params/ beside its refs/; the kernels read the runtime file of
# $VOXASR_PACKAGE (common.sh) at lookahead $RIGHT. KERNEL is layer.cu in
# place of the crate's.
#
#   tools/cuda/encoder_trial.sh LAYERS [KERNEL]
set -uo pipefail
usage="usage: tools/cuda/encoder_trial.sh LAYERS [KERNEL]"
if [ $# -lt 1 ] || [ $# -gt 2 ]; then echo "$usage" >&2; exit 2; fi
if [ $# -eq 2 ] && [[ $2 != *.cu ]]; then echo "KERNEL is a .cu file, not $2; $usage" >&2; exit 2; fi
. "$(dirname "$0")/common.sh"
layers=$(cd "$1" && pwd) || exit 2
kernel=${2:-$kernels/layer.cu}
py=$ort
build
status=0
for dir in "$layers"/[0-9]*; do
  l=$(basename "$dir")
  if "$tools/layer_trial.sh" "$dir" "$kernel" > "$dir/trial.log" 2>&1; then
    echo "layer $l: part 1's checks hold"
  else
    status=1
    echo "layer $l: FAILED; $(grep -E "below|breached|NOT|Error" "$dir/trial.log" | head -3 | tr '\n' ' ')"
  fi
done
name=$(basename "$kernel")
if [ -n "${VOXASR_PACKAGE:-}" ]; then
  params=(--package "$VOXASR_PACKAGE" --right "${RIGHT:-1}")
else
  params=(--params "$layers")
fi
timeout -k 10 1800 "$bin" encoder-run "${params[@]}" --refs "$layers" --kernel "$kernel" \
  --out "$layers/../encoder-out-$name" || status=1
timeout -k 10 600 "$py" -I "$tools/encoder_check.py" --layers "$layers" --got "$layers/../encoder-out-$name" \
  || status=1
exit $status
