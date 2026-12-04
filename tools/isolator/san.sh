#!/usr/bin/env bash
# compute-sanitizer on the isolator's kernels: memcheck with padded allocations, racecheck, synccheck and
# initcheck over voxasr-cuda-check isolator-stages on one captured step (trial.sh's RUN/capture/FRAME), our
# kernels alone (cuBLASLt's are not ours). A first pass lists the launches the filter checks and fails on one of
# ours it leaves out, as tools/cuda/layer_san.sh does. Logs to RUN/san/.
#
#   CHECKPOINT=<denoiser_realtime.safetensors> tools/isolator/san.sh RUN FRAME
set -uo pipefail
. "$(dirname "$0")/../cuda/common.sh"
run=$(cd "$1" && pwd)
frame=$2
san=$CUDA_HOME/bin/compute-sanitizer
build || exit 1
mkdir -p "$run/san"
ours='regex=^(ln_bf16|ln_add|add_bf16|gelu|to_bf16|rope_write|rope_write_fp8|time_attention|time_attention_fp8'
ours+='|exclusive|band_attention|conv_silu'
ours+='|softplus_dt|scan|add_cast|cat_cast)$'
common=(isolator-stages --checkpoint "$CHECKPOINT" --capture "$run/capture/$frame" --kernel "$kernels/isolator.cu")
log=$run/san/launches.log
timeout -k 10 3600 "$san" --tool memcheck --dump-kernel-launches --kernel-name "$ours" "$bin" "${common[@]}" \
  --out "$run/san/out-launches" > "$log" 2>&1
rc=$?
launches=$(awk '/Launch #/ { f = /filtered/ } /  Kernel: / { print (f ? "skip" : "check"), $3 }' "$log")
checked=$(awk '$1 == "check" { print $2 }' <<< "$launches" | sort -u | tr '\n' ' ')
missed=$(awk '$1 == "skip" && $2 !~ /^(nvjet_|_Z)/ { print $2 }' <<< "$launches" | sort -u | tr '\n' ' ')
echo "launches: exit $rc; checked ${checked:-none}; ours not checked ${missed:-none}"
status=0
if [ "$rc" != 0 ] || [ -z "$checked" ] || [ -n "$missed" ]; then status=1; fi
for tool in memcheck racecheck synccheck initcheck; do
  extra=()
  if [ "$tool" = memcheck ]; then extra=(--padding 1048576); fi
  log=$run/san/$tool.log
  timeout -k 10 3600 "$san" --tool "$tool" "${extra[@]}" --kernel-name "$ours" --error-exitcode 9 "$bin" \
    "${common[@]}" --out "$run/san/out-$tool" > "$log" 2>&1
  rc=$?
  echo "$tool: exit $rc; $(grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$log" | tail -1 | sed 's/=========//')"
  if [ "$rc" != 0 ]; then status=1; fi
done
exit $status
