#!/usr/bin/env bash
# The pre-encoder on the GPU machine (the kernel check for
# kernels with no quantiser): each kernel alone on the references' own input
# to it against pre_ref.py's NumPy reading; the whole pre-encoder from the
# features against the reading and the CPU provider's, reported. PRE is
# pre_refs.py's directory; the kernels read the runtime file of
# $VOXASR_PACKAGE at lookahead $RIGHT. KERNEL is pre.cu in place of the
# crate's.
#
#   tools/cuda/pre_trial.sh PRE [KERNEL]
set -euo pipefail
. "$(dirname "$0")/common.sh"
pre=$(cd "$1" && pwd)
kernel=${2:-$kernels/pre.cu}
build
name=$(basename "$kernel")
args=(--package "${VOXASR_PACKAGE:?set VOXASR_PACKAGE: the kernels read its runtime file}" --right "${RIGHT:-1}" --refs "$pre"
  --kernel "$kernel")
status=0
echo "== $name: each kernel on the references' inputs, against the NumPy reading"
timeout -k 10 600 "$bin" pre-stages "${args[@]}" --out "$pre/../pre-stages-$name"
timeout -k 10 600 "$nemo" -I "$tools/pre_ref.py" --refs "$pre" --got "$pre/../pre-stages-$name" --rule "${PRE_RULE:-bound}" || status=1
echo "== $name: the whole pre-encoder from the features (no pass mark)"
timeout -k 10 600 "$bin" pre-run "${args[@]}" --out "$pre/../pre-run-$name"
timeout -k 10 600 "$nemo" -I "$tools/pre_ref.py" --refs "$pre" --got "$pre/../pre-run-$name" --whole || status=1
exit $status
