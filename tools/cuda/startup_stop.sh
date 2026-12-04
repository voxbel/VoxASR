#!/usr/bin/env bash
# The stop before ready, on the card: `voxasr serve` from SRC, signalled
# at a start-up line plus a delay, RUNS times a case, each run's delay the next
# of the case's delays in turn. A run passes when it exits with the status
# wanted, within 5 s of the signal, with the case's line in its log and no
# crash. A run that dies by a signal (139, SIGSEGV) is a CRASH, counted apart
# from the other failures: at a commit without the lines, every run fails on
# its log, and the crashes are the red.
#   startup_stop.sh SRC OUT [RUNS]
# Settings, from the environment:
#   MODEL      the release (folder or <owner>/<name>) the cases start
#   CAL_MODEL  a release with no table scales, for the calibration case
#              (none: the case is skipped, and says so)
#   CAL_AUDIO  calibration's audio for CAL_MODEL (default: <cache>/datasets)
#   CASES      the cases to run (default: all five)
set -uo pipefail
src=$1 out=$(mkdir -p "$2" && cd "$2" && pwd) runs=${3:-10}
. "$src/tools/cuda/common.sh"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
: "${MODEL:?MODEL: the release the cases start}"
cases=${CASES:-model_ready engines_warm calibration error short_bound}
port=18375
t=$SECONDS
(cd "$src" && CARGO_TARGET_DIR=$target timeout -k 30 1800 cargo build -q --release --locked -p voxasr-server) \
  > "$out/build.log" 2>&1 || { echo "build failed"; tail -20 "$out/build.log"; exit 1; }
echo "build: $((SECONDS - t)) s"
bin=$target/release/voxasr
echo "voxasr $(sha256sum "$bin" | cut -c1-16) at $(cat "$src/.commit" 2>/dev/null || basename "$src")"
# One cache for every run, so kernels compile and the runtime file converts once.
cache=$out/cache
serve=(serve --cache "$cache" --cuda-include "$CUDA_HOME/include" --host 127.0.0.1 --port $port --grpc-port 0)

# The first start fills the cache; its time sets nothing.
t=$SECONDS
timeout -k 10 900 "$bin" "${serve[@]}" --model "$MODEL" > "$out/fill.log" 2>&1 &
pid=$!
until grep -q ' ready addr=' "$out/fill.log"; do
  kill -0 $pid 2>/dev/null || { echo "fill: exited before ready"; tail -20 "$out/fill.log"; exit 1; }
  sleep 0.5
done
kill -TERM $pid; wait $pid
echo "fill: ready in $((SECONDS - t)) s, exit $?"
# Calibration runs the fp16 runtime file, converted once at fp16's first
# start: without it every calibration run is signalled during the conversion.
if [ -n "${CAL_MODEL:-}" ] && [[ " $cases " == *" calibration "* ]]; then
  t=$SECONDS
  timeout -k 10 900 "$bin" "${serve[@]}" --model "$CAL_MODEL" --precision fp16 > "$out/fill-cal.log" 2>&1 &
  pid=$!
  until grep -q ' ready addr=' "$out/fill-cal.log"; do
    kill -0 $pid 2>/dev/null || { echo "fill-cal: exited before ready"; tail -20 "$out/fill-cal.log"; exit 1; }
    sleep 0.5
  done
  kill -TERM $pid; wait $pid
  echo "fill-cal: ready in $((SECONDS - t)) s, exit $?"
fi

# run CASE N LINE DELAY STATUS WANT [ENV=VALUE...] -- ARGS...: one start,
# signalled DELAY s after LINE, or never when LINE is "-".
fails=0 crashes=0
run() {
  local case=$1 n=$2 line=$3 delay=$4 status=$5 want=$6
  shift 6
  local envs=()
  while [ "$1" != -- ]; do envs+=("$1"); shift; done
  shift
  local log=$out/$case-$n.log
  env "${envs[@]}" timeout -k 10 900 "$bin" "${serve[@]}" "$@" > "$log" 2>&1 &
  local pid=$! t0 t1 rc took
  if [ "$line" != - ]; then
    until grep -q "$line" "$log"; do
      kill -0 $pid 2>/dev/null || break
      sleep 0.02
    done
    sleep "$delay"
    t0=$(date +%s.%N)
    kill -TERM $pid 2>/dev/null
  else
    t0=$(date +%s.%N)
  fi
  wait $pid; rc=$?
  t1=$(date +%s.%N)
  took=$(awk "BEGIN { print $t1 - $t0 }")
  local ok=pass why=""
  if [ $rc -gt 128 ] && [ $rc -ne 137 ]; then ok=CRASH why="signal $((rc - 128))"; crashes=$((crashes + 1))
  elif [ $rc -ne "$status" ]; then ok=FAIL why="exit $rc, want $status"
  elif [ "$line" != - ] && awk "BEGIN { exit !($took >= 5) }"; then ok=FAIL why="exit after $took s"
  elif ! grep -qE "$want" "$log"; then ok=FAIL why="no /$want/ in the log"
  fi
  [ $ok = FAIL ] && fails=$((fails + 1))
  printf '%-5s %-12s run %2d delay %-5s exit %3d in %6.2f s %s\n' "$ok" "$case" "$n" "$delay" $rc "$took" "$why"
}

for case in $cases; do
  t=$SECONDS
  for n in $(seq 1 "$runs"); do
    case $case in
      model_ready)
        # Into the turn models and the backend's build.
        d=(0 0.1 0.25 0.5 1 1.5 2 3); delay=${d[$(((n - 1) % ${#d[@]}))]}
        run $case "$n" "model ready" "$delay" 0 "the backend dropped|start-up abandoned|start-up stopped" \
          -- --model "$MODEL" ;;
      engines_warm)
        # Into the curve and the voice detector's warm-up.
        d=(0 0.05 0.1 0.2 0.4 0.8); delay=${d[$(((n - 1) % ${#d[@]}))]}
        run $case "$n" "engines warm" "$delay" 0 "the backend dropped|start-up abandoned|start-up stopped" \
          -- --model "$MODEL" ;;
      calibration)
        if [ -z "${CAL_MODEL:-}" ]; then echo "skip calibration: no CAL_MODEL"; break; fi
        rm -rf "$cache/scales"
        d=(0 0.5 1 2 3 5 8); delay=${d[$(((n - 1) % ${#d[@]}))]}
        run $case "$n" "calibrating FP8 scales" "$delay" 0 "start-up stopped|start-up abandoned" \
          ${CAL_AUDIO:+VOXASR_CALIBRATION_AUDIO=$CAL_AUDIO} -- --model "$CAL_MODEL" ;;
      error)
        # The backend's refusal of rows past the card's memory, raised on
        # the engine thread inside the build, which holds a context, a
        # stream and the refusal's probe allocations, and no weights yet.
        run $case "$n" - 0 1 "need [0-9]+ bytes and the card has [0-9]+ free" -- --model "$MODEL" --max-streams 100000 ;;
      short_bound)
        d=(0 0.1 0.25 0.5 1); delay=${d[$(((n - 1) % ${#d[@]}))]}
        run $case "$n" "model ready" "$delay" 0 "start-up abandoned" VOXASR_STARTUP_STOP_MS=1 \
          -- --model "$MODEL" ;;
    esac
  done
  echo "== $case: $((SECONDS - t)) s"
done
echo "crashed: $crashes, failed otherwise: $fails"
[ $fails -eq 0 ] && [ $crashes -eq 0 ]
