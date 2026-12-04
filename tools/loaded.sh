#!/usr/bin/env bash
# One test of a built test binary, RUNS times on a host loaded to a set
# measure: a systemd scope on CPUS, held to QUOTA percent of a CPU per
# 100 ms period, with SPINNERS busy loops in it beside the test. The cap
# stalls every thread in the scope for the rest of each period, as a
# loaded host withholds a CPU; the host loses at most QUOTA percent of one.
# Busy loops alone do not load it: the scheduler runs a test's short
# wakeups before them.
#
#     tools/loaded.sh CPUS QUOTA SPINNERS RUNS BINARY TEST
#
# CPUS as systemd's AllowedCPUs takes it (6-7), QUOTA as CPUQuota's percent
# (50), TEST the test's full name; `cargo nextest list` names the binaries.
# `6-7 50 2` is a load at which wall-clock bounds on the fake backend fail;
# `6-7 200 0` is the same scope unloaded.
# Prints a line a run, with the first failure's message, then the count.
set -euo pipefail
[ $# -eq 6 ] || {
  sed -n '2,16p' "$0" >&2
  exit 2
}
cpus=$1 quota=$2 spinners=$3 runs=$4 bin=$5 test=$6
exec systemd-run --scope -q --collect -p AllowedCPUs="$cpus" -p CPUQuota="$quota"% \
  --unit="voxasr-loaded-$$" -- bash -c '
  set -u
  spinners=$1 runs=$2 bin=$3 test=$4 cpus=$5 quota=$6
  pids=()
  for _ in $(seq "$spinners"); do (while :; do :; done) & pids+=($!); done
  trap "kill ${pids[*]:-} 2> /dev/null" EXIT
  failed=0
  for i in $(seq "$runs"); do
    t=${EPOCHREALTIME/./}
    if out=$(timeout -k 5 120 "$bin" --exact "$test" --test-threads 1 2>&1); then
      r=ok
    else
      r=FAILED
      failed=$((failed + 1))
    fi
    ms=$(((${EPOCHREALTIME/./} - t) / 1000))
    echo "$i $r $ms ms"
    [ "$r" = ok ] || grep -A1 "panicked at" <<< "$out" | head -2 | cut -c1-400
  done
  echo "$test: cpus $cpus, quota $quota%, $spinners busy loops: failed $failed of $runs"
' _ "$spinners" "$runs" "$bin" "$test" "$cpus" "$quota"
