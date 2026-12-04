#!/usr/bin/env bash
# Every G.711 code decoded by ffmpeg, checked against sox, and every 16-bit
# sample encoded to mu-law by sox, checked against G.711's table: the fixtures
# crates/audio/src/g711.rs is held to.
#
#     tools/fixtures/g711.sh crates/audio/tests/fixtures
#
# Writes g711_mulaw.s16 and g711_alaw.s16: codes 0 to 255 in order, each as
# 16-bit little-endian PCM; and g711_mulaw_encoded.ul: the mu-law code of each
# sample from -32768 to 32767 in order, one byte each. sox rounds a sample to
# G.711's 14 bits before its table (Sun's g711.c linear2ulaw), as the WER
# harness's mu-law audio was made; ffmpeg floors, and differs at 992 samples.
set -euo pipefail
out=${1:?usage: g711.sh <fixture dir>}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
printf '%b' "$(printf '\\%03o' $(seq 0 255))" > "$work/codes"
test "$(stat -c %s "$work/codes")" -eq 256
for law in mulaw alaw; do
  sox_type=$([ "$law" = mulaw ] && echo ul || echo al)
  ffmpeg -nostdin -v error -f "$law" -ar 8000 -ac 1 -i "$work/codes" -f s16le -c:a pcm_s16le "$work/$law.ffmpeg"
  sox -t "$sox_type" -r 8000 -c 1 "$work/codes" -t s16 -e signed-integer -b 16 -L "$work/$law.sox"
  cmp "$work/$law.ffmpeg" "$work/$law.sox"
  test "$(stat -c %s "$work/$law.ffmpeg")" -eq 512
  cp "$work/$law.ffmpeg" "$out/g711_$law.s16"
done
python3 -I -c 'import struct, sys; sys.stdout.buffer.write(struct.pack("<65536h", *range(-32768, 32768)))' > "$work/samples"
# Two samples past G.711's range clip, which sox warns of.
sox -t s16 -e signed-integer -b 16 -L -r 8000 -c 1 "$work/samples" -t ul -D "$work/encoded" 2> /dev/null
python3 -I -c '
import sys

SEGMENT_ENDS = [0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF]


def g711(v):
    mask = 0x7F if v < 0 else 0xFF
    v = min(abs(v), 8159) + 0x21
    seg = next((i for i, e in enumerate(SEGMENT_ENDS) if v <= e), 8)
    return (0x7F if seg == 8 else (seg << 4) | ((v >> (seg + 1)) & 0xF)) ^ mask


got = open(sys.argv[1], "rb").read()
want = bytes(g711(min(8191, (x + 2) >> 2)) for x in range(-32768, 32768))
bad = sum(a != b for a, b in zip(got, want))
sys.exit(f"sox mu-law is not G.711 table at {bad} samples" if bad or len(got) != 65536 else 0)
' "$work/encoded"
cp "$work/encoded" "$out/g711_mulaw_encoded.ul"
