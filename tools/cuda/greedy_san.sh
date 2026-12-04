#!/usr/bin/env bash
# compute-sanitizer on greedy search's kernels (1d), as tools/layer_san.sh
# runs it on the layer's: memcheck with padded allocations, racecheck,
# synccheck and initcheck, over one step (greedy-run) and each kernel alone
# (greedy-stages). Logs go to RUN/san-greedy/.
#
#   tools/cuda/greedy_san.sh RUN [KERNEL]
set -uo pipefail
. "$(dirname "$0")/common.sh"
run=$(cd "$1" && pwd)
kernel=${2:-$kernels/greedy.cu}
san=$CUDA_HOME/bin/compute-sanitizer
build || exit 1
cd "$run"
mkdir -p san-greedy
read -ra params <<< "$(params_of greedy params-greedy)"
stages=greedy-stages-$(sha256sum "$tools/greedy_ref.py" | cut -c1-12)
[ -d "$stages" ] || { echo "no $stages: run tools/greedy_trial.sh first" >&2; exit 1; }
ours='regex=^(enc_frames|enc_frames16|joint|decide|lstm_cell|frame_start)$'
status=0
for cmd in greedy-run greedy-stages; do
  refs=greedy-184
  if [ "$cmd" = greedy-stages ]; then refs=$stages; fi
  for tool in memcheck racecheck synccheck initcheck; do
    extra=()
    if [ "$tool" = memcheck ]; then extra=(--padding 1048576); fi
    log=san-greedy/$cmd-$tool.log
    LD_LIBRARY_PATH=$CUDA_HOME/lib timeout -k 10 3600 "$san" --tool "$tool" "${extra[@]}" --kernel-name "$ours" \
      --error-exitcode 9 "$bin" "$cmd" "${params[@]}" --refs "$refs" --greedy-kernel "$kernel" \
      --out "san-greedy/out-$cmd-$tool" > "$log" 2>&1
    rc=$?
    echo "$cmd $tool: exit $rc; $(grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$log" | tail -1 | sed 's/=========//')"
    if [ "$rc" != 0 ]; then status=1; fi
  done
done
exit $status
