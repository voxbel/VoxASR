#!/usr/bin/env bash
# A FLAC file of known samples, the fixture crates/audio/src/flac.rs is held
# to: half a second of 16 kHz mono 16-bit PCM (a chirp from 100 Hz to 7 kHz
# and every extreme sample value), encoded losslessly by ffmpeg, as
# LibriSpeech's own files are FLAC of the same shape.
#
#     tools/fixtures/flac.sh crates/audio/tests/fixtures
#
# Writes chirp.s16 (the samples, little-endian) and chirp.flac, and the same
# samples as 8 kHz FLAC, chirp-8k.flac, a shape calibration refuses. Also
# steps.flac, three seconds of a 440 Hz tone whose level steps every 80 ms,
# so each window of calibration's tests reads a level of its own.
set -euo pipefail
out=${1:?usage: flac.sh <fixture dir>}
python3 -I -c '
import math, struct, sys
n = 8000
x = [round(30000 * math.sin(2 * math.pi * (100 * t + (7000 - 100) * t * t / 2))) for t in (k / 16000 for k in range(n))]
x[:4] = [32767, -32768, 0, -1]
sys.stdout.buffer.write(struct.pack(f"<{n}h", *x))
' > "$out/chirp.s16"
ffmpeg -nostdin -v error -y -f s16le -ar 16000 -ac 1 -i "$out/chirp.s16" -c:a flac "$out/chirp.flac"
ffmpeg -nostdin -v error -y -f s16le -ar 8000 -ac 1 -i "$out/chirp.s16" -c:a flac "$out/chirp-8k.flac"
python3 -I -c '
import math, random, struct, sys
rng = random.Random(7)
n, step = 48000, 1280
levels = [rng.uniform(0.01, 0.9) for _ in range(n // step + 1)]
x = [round(32767 * levels[k // step] * math.sin(2 * math.pi * 440 * k / 16000)) for k in range(n)]
sys.stdout.buffer.write(struct.pack(f"<{n}h", *x))
' | ffmpeg -nostdin -v error -y -f s16le -ar 16000 -ac 1 -i - -c:a flac "$out/steps.flac"
