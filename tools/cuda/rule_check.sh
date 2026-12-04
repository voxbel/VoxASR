#!/usr/bin/env bash
# The calibration rule's box check (`voxasr_model::calibration::scales`), on the
# package $VOXASR_PACKAGE: calibrate.py's inputs again with seed 0, ModelOpt
# 0.47.0's max calibration on them (--calibration_method max
# --calibration_eps cpu), the fp32 graph's maxima on the same inputs
# (rule_maxima.py), then the rule's probe (crates/model/tests/gpu.rs). What
# it makes is the model's statistics and stays in WORK on the GPU machine:
#
#     VOXASR_PACKAGE=<package> tools/cuda/rule_check.sh WORK
#
# Every step prints its time and runs as its own process group, killed
# whole past its limit; its log is WORK/<step>.log. A step that passed
# leaves WORK/.<step>.done, and a run again starts after it.
set -euo pipefail
work=${1:?usage: rule_check.sh WORK}
package=${VOXASR_PACKAGE:?the package whose scales the rule is checked against}
. "$(dirname "$0")/common.sh"
cache=$VOXASR_BOX_CACHE
modelopt=$cache/venv-modelopt/bin/python
mkdir -p "$work"
export work package src cache nemo modelopt target

step() {
  local name=$1 limit=$2 t0=$SECONDS rc=0
  echo "== $name"
  if [ -e "$work/.$name.done" ]; then
    echo "$name passed before"
    return 0
  fi
  set -m
  bash -c "set -euo pipefail; $(declare -f "$name"); $name" > "$work/$name.log" 2>&1 &
  local pid=$!
  set +m
  (sleep "$limit" && kill -TERM -- "-$pid" && sleep 30 && kill -KILL -- "-$pid") > /dev/null 2>&1 &
  local watchdog=$!
  disown "$watchdog"
  wait "$pid" || rc=$?
  pkill -P "$watchdog" 2> /dev/null || true
  kill "$watchdog" 2> /dev/null || true
  if [ "$rc" -ne 0 ]; then
    echo "$name failed (exit $rc) after $((SECONDS - t0)) s; see $work/$name.log" >&2
    tail -20 "$work/$name.log" >&2
    exit 1
  fi
  touch "$work/.$name.done"
  echo "$name done in $((SECONDS - t0)) s"
}

# LibriSpeech's dev sets as calibrate.py takes them, from the archives the
# box keeps in $cache/librispeech.
dev_sets() {
  local set
  mkdir -p "$work/dev"
  for set in dev-clean dev-other; do ln -f "$cache/librispeech/$set.tar.gz" "$work/dev/"; done
  "$nemo" -I "$src/tools/wer/prepare.py" --out "$work/dev" --sets dev-clean,dev-other
  (cd "$src" && CARGO_TARGET_DIR=$target cargo build -q --release --locked -p voxasr-loadgen --bin voxasr-wer)
  "$target/release/voxasr-wer" decode --manifest "$work/dev/manifest.jsonl" --audio mulaw --out "$work/dev/decoded-mulaw"
}

calibrate() {
  HF_HOME="$cache/hf" "$nemo" -I "$src/tools/export/calibrate.py" --package "$package" \
    --manifest "$work/dev/manifest.jsonl" --decoded "$work/dev/decoded-mulaw" \
    --checkpoint "$cache/checkpoint/nemotron-speech-streaming-en-0.6b.nemo" --out "$work/calib"
  cmp "$work/calib/calibration.json" "$package/calibration.json"
}

# Each lookahead's fp32 graph at opset 19 as fp8.py gives it to ModelOpt,
# beside a copy of its weights (onnx's checker refuses weights with a second
# hard link), then ModelOpt's max calibration of it.
modelopt_max() {
  local right
  for right in $("$nemo" -I -c 'import json, sys; print(*[l["right"] for l in json.load(open(sys.argv[1]))["lookaheads"]])' "$package/meta.json"); do
    cp --reflink=auto "$package/encoder-r$right.onnx" "$package/encoder-r$right.data" "$work/"
    "$modelopt" -I -c 'import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import fp8; print(fp8.opset19(Path(sys.argv[2]), Path(sys.argv[3])), "Splits written out")' \
      "$src/tools/export" "$work/encoder-r$right.onnx" "$work/encoder-r$right.opset19.onnx"
    "$modelopt" -I -m modelopt.onnx.quantization --onnx_path "$work/encoder-r$right.opset19.onnx" --quantize_mode fp8 \
      --calibration_data_path "$work/calib/calib-r$right.npz" --output_path "$work/encoder-r$right.fp8.onnx" \
      --use_external_data_format --nodes_to_exclude "/pre_encode/.*" --calibration_method max --calibration_eps cpu
  done
}

maxima() {
  "$modelopt" -I "$src/tools/cuda/rule_maxima.py" --package "$package" --calibration "$work/calib" --work "$work"
}

probe() {
  cd "$src" && VOXASR_RULE="$work" VOXASR_RUNTIME_FILE="$package/runtime.fp8.safetensors" CARGO_TARGET_DIR=$target \
    cargo nextest run -p voxasr-model --features gpu --profile gpu --run-ignored only -E 'test(probe_the_rule_)' \
    --success-output immediate
}

df -h "$work" | tail -1
step dev_sets 3600
step calibrate 10800
step modelopt_max 10800
step maxima 10800
rm -f "$work/.probe.done"
step probe 1800
cat "$work/probe.log" | grep -E "roles|equal|groups|below" || true
df -h "$work" | tail -1
