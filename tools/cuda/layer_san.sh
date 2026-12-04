#!/usr/bin/env bash
# compute-sanitizer on the layer's kernels (1d): memcheck with padded
# allocations (an over-read otherwise lands in a neighbour in cudarc's
# pool), racecheck, synccheck and initcheck, over one step (layer-run) and
# each kernel alone (layer-stages). Logs go to RUN/san-layer/. With FP16
# set, the fp16 path's (layer16-run, layer16-stages), from VOXASR_PACKAGE's fp16 runtime file. A first
# pass per command lists the launches the filter checks, and fails on one
# of ours it leaves out.
#
#   [FP16=1] tools/cuda/layer_san.sh RUN [KERNEL]
set -uo pipefail
. "$(dirname "$0")/common.sh"
run=$(cd "$1" && pwd)
kernel=${2:-$kernels/layer.cu}
san=$CUDA_HOME/bin/compute-sanitizer
build || exit 1
cd "$run"
mkdir -p san-layer
read -ra params <<< "$(params_of "${LAYER:-$(basename "$run")}" params)"
common=("${params[@]}" --refs refs --kernel "$kernel")
# Every kernel the layer runs: the FP8 path's, the 80 ms core's in fp16, the fp16 path's and setup.cu's.
ours='regex=^(ln_in|swish_q|res_ln_ff1|res_ln_att|res_ln_conv|res_ln_ff2|kv_write|kv_write16|attn_core8|attn_core16'
ours+='|conv_module|advance|ln_in16|swish16|res_ln16_ff1|res_ln16_att|res_ln16_conv|res_ln16_ff2|attn_core16h'
ours+='|conv_module16|quant|dequant|pos_table|pos_table16)$'
cmds=(layer-run layer-stages)
if [ -n "${FP16:-}" ]; then cmds=(layer16-run layer16-stages); fi
status=0
for cmd in "${cmds[@]}"; do
  # --dump-kernel-launches counts each launch as an error, so this pass reads its exit code alone.
  log=san-layer/$cmd-launches.log
  LD_LIBRARY_PATH=$CUDA_HOME/lib timeout -k 10 3600 "$san" --tool memcheck --dump-kernel-launches --kernel-name "$ours" \
    "$bin" "$cmd" "${common[@]}" --out "san-layer/out-$cmd-launches" > "$log" 2>&1
  rc=$?
  launches=$(awk '/Launch #/ { f = /filtered/ } /  Kernel: / { print (f ? "skip" : "check"), $3 }' "$log")
  checked=$(awk '$1 == "check" { print $2 }' <<< "$launches" | sort -u | tr '\n' ' ')
  # cuBLASLt's kernels (nvjet_*, and its C++ ones, mangled _Z*) are not ours.
  missed=$(awk '$1 == "skip" && $2 !~ /^(nvjet_|_Z)/ { print $2 }' <<< "$launches" | sort -u | tr '\n' ' ')
  echo "$cmd launches: exit $rc; checked ${checked:-none}; ours not checked ${missed:-none}"
  if [ "$rc" != 0 ] || [ -z "$checked" ] || [ -n "$missed" ]; then status=1; fi
  for tool in memcheck racecheck synccheck initcheck; do
    extra=()
    if [ "$tool" = memcheck ]; then extra=(--padding 1048576); fi
    log=san-layer/$cmd-$tool.log
    LD_LIBRARY_PATH=$CUDA_HOME/lib timeout -k 10 3600 "$san" --tool "$tool" "${extra[@]}" --kernel-name "$ours" \
      --error-exitcode 9 "$bin" "$cmd" "${common[@]}" --out "san-layer/out-$cmd-$tool" > "$log" 2>&1
    rc=$?
    echo "$cmd $tool: exit $rc; $(grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$log" | tail -1 | sed 's/=========//')"
    if [ "$rc" != 0 ]; then status=1; fi
  done
done
exit $status
