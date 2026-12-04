#!/usr/bin/env bash
# `voxasr serve` from SRC on the GPU machine: the release binary at
# 160 ms in FP8, the four LibriSpeech fixture clips through /v1/listen
# (voxasr-wer stream, then score), then start-up with --lookahead 560,
# --precision fp16 and --max-step-rows 1024, each expected to be refused.
#   serve_check.sh SRC OUT
set -uo pipefail
src=$1 out=$(mkdir -p "$2" && cd "$2" && pwd)
. "$src/tools/cuda/common.sh"
cache=$VOXASR_BOX_CACHE pkg=$VOXASR_BOX_CACHE/packages/nemotron-ac55a6141e60 port=18374
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
t=$SECONDS
(cd "$src" && CARGO_TARGET_DIR=$target timeout -k 30 1800 cargo build -q --release --locked -p voxasr-server -p voxasr-loadgen) \
  > "$out/build.log" 2>&1 || { echo "build failed"; tail -20 "$out/build.log"; exit 1; }
echo "build: $((SECONDS - t)) s"
bin=$target/release/voxasr wer=$target/release/voxasr-wer
echo "voxasr $(sha256sum "$bin" | cut -c1-16) at $(cat "$src/.commit" 2>/dev/null || basename "$src")"
serve=(serve --model "$pkg" --cache "$out/cache" --cuda-include "$CUDA_HOME/include" --host 127.0.0.1 --port $port --max-streams 64)
fix=$src/crates/backend-ort/tests/fixtures/librispeech
python3 -I - "$fix" "$out/manifest.jsonl" <<'PY'
import json, sys
fix, out = sys.argv[1:]
with open(out, "w") as f:
    for c in json.load(open(f"{fix}/clips.json")):
        s16 = f"{fix}/{c['id']}.s16"
        f.write(json.dumps({"id": c["id"], "set": "fixtures", "text": c["text"], "s16": s16, "ulaw": s16,
                            "samples": c["samples"]}) + "\n")
PY
t=$SECONDS
"$bin" "${serve[@]}" --lookahead 160 --precision fp8 > "$out/serve.log" 2>&1 &
pid=$!
until curl -sf "http://127.0.0.1:$port/ready" > /dev/null; do
  kill -0 $pid 2>/dev/null || { echo "serve exited before ready"; tail -20 "$out/serve.log"; exit 1; }
  [ $((SECONDS - t)) -lt 300 ] || { echo "not ready in 300 s"; kill $pid; exit 1; }
  sleep 1
done
echo "ready in $((SECONDS - t)) s"
timeout -k 10 300 "$wer" stream --addr 127.0.0.1:$port --manifest "$out/manifest.jsonl" --audio linear16 \
  --lookahead-ms 160 --concurrency 4 --out "$out/hyp.jsonl" > "$out/stream.log" 2>&1
echo "stream: exit $?"
timeout -k 10 60 "$wer" score --manifest "$out/manifest.jsonl" --hypotheses "$out/hyp.jsonl" 2>&1 | tail -6
kill -INT $pid; wait $pid; echo "serve: exit $? after SIGINT"
k=0
for flags in "--lookahead 560 --precision fp8" "--lookahead 160 --precision fp16" "--lookahead 160 --precision fp8 --max-step-rows 1024"; do
  k=$((k + 1)) t=$SECONDS
  timeout -k 10 300 "$bin" "${serve[@]}" $flags > "$out/refused-$k.log" 2>&1
  rc=$?
  echo "== $flags: exit $rc in $((SECONDS - t)) s"
  tail -2 "$out/refused-$k.log" | cut -c1-400
done
