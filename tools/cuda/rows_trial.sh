#!/usr/bin/env bash
# The kernel and layer rows at row counts in other row ranges than the
# references' (src/ranges.rs: each range pins its own cuBLASLt algorithms):
# layer_trial.sh on LAYERS/<L> for each layer in $ROWS_LAYERS (0 and 13 by
# default) and pre_trial.sh on PRE, each cut to each of ROWS by
# slice_refs.py. LAYERS is encoder_refs.py's directory, PRE pre_refs.py's;
# each run logs under OUT/l<L>-r<ROWS>/ and OUT/pre-r<ROWS>/.
#
#   tools/cuda/rows_trial.sh LAYERS PRE OUT ROWS...
set -uo pipefail
. "$(dirname "$0")/common.sh"
layers=$(cd "$1" && pwd)
pre=$(cd "$2" && pwd)
out=$3
shift 3
mkdir -p "$out"
build || exit 1
status=0
for r in "$@"; do
  for l in ${ROWS_LAYERS:-0 13}; do
    d=$out/l$l-r$r
    rm -rf "$d" && mkdir -p "$d"
    ln -s "$layers/$l/params" "$d/params"
    "$nemo" -I "$tools/slice_refs.py" "$layers/$l/refs" "$d/refs" "$r" > /dev/null || { echo "layer $l at $r rows: slice failed"; status=1; continue; }
    t=$SECONDS rc=0
    LAYER=$l "$tools/layer_trial.sh" "$d" > "$d/trial.log" 2>&1 || rc=$?
    echo "layer $l at $r rows: exit $rc in $((SECONDS - t)) s"
    [ "$rc" = 0 ] || { status=1; grep -E "NOT|breached|below|Error" "$d/trial.log" | head -5; }
  done
  d=$out/pre-r$r
  rm -rf "$d" && mkdir -p "$d"
  "$nemo" -I "$tools/slice_refs.py" "$pre" "$d/pre" "$r" > /dev/null || { echo "pre-encoder at $r rows: slice failed"; status=1; continue; }
  t=$SECONDS rc=0
  "$tools/pre_trial.sh" "$d/pre" > "$d/trial.log" 2>&1 || rc=$?
  echo "pre-encoder at $r rows: exit $rc in $((SECONDS - t)) s; $(grep -E 'against the reading:' "$d/trial.log")"
  [ "$rc" = 0 ] || status=1
done
exit $status
