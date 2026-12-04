#!/usr/bin/env bash
# compute-sanitizer on the pre-encoder's kernels: memcheck with padded
# allocations, racecheck, synccheck and initcheck, over the whole
# pre-encoder (pre-run) and each kernel alone (pre-stages). Logs go to
# PRE/../san-pre/.
#
#   tools/cuda/pre_san.sh PRE [KERNEL]
set -uo pipefail
. "$(dirname "$0")/common.sh"
pre=$(cd "$1" && pwd)
kernel=${2:-$kernels/pre.cu}
san=$CUDA_HOME/bin/compute-sanitizer
build || exit 1
out=$pre/../san-pre
mkdir -p "$out"
args=(--package "${VOXASR_PACKAGE:?set VOXASR_PACKAGE: the kernels read its runtime file}" --right "${RIGHT:-1}" --refs "$pre"
  --kernel "$kernel")
ours='regex=^(cast_t|conv0|dw|out_bias)$'
status=0
for cmd in pre-run pre-stages; do
  for tool in memcheck racecheck synccheck initcheck; do
    extra=()
    if [ "$tool" = memcheck ]; then extra=(--padding 1048576); fi
    log=$out/$cmd-$tool.log
    timeout -k 10 3600 "$san" --tool "$tool" "${extra[@]}" --kernel-name "$ours" --error-exitcode 9 "$bin" "$cmd" \
      "${args[@]}" --out "$out/out-$cmd-$tool" > "$log" 2>&1
    rc=$?
    echo "$cmd $tool: exit $rc; $(grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$log" | tail -1 | sed 's/=========//')"
    if [ "$rc" != 0 ]; then status=1; fi
  done
done
exit $status
