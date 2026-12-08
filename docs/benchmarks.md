# Benchmarks

What was measured, on which card, under which conditions and when, and a command that reproduces each from this tree. An entry's figures are from the image of the date it gives; its flags are this tree's names for what ran then.

## The cards and the audio

- An NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) in a GCP `g4-standard-48` (48 vCPUs of an AMD EPYC 9B45, 177 GB of memory), and an NVIDIA L4 (24 GB). Driver 580.178.04; the image's CUDA 13.4.3.
- Public audio only: LibriSpeech (CC BY 4.0). Accuracy uses test-clean (2,620 utterances, 52,576 words) and test-other (2,939, 52,343 words); load loops the four test-clean clips in `crates/backend-ort/tests/fixtures/librispeech`. Nemotron 3.5 uses FLEURS; end of turn uses LiveKit's eot-bench.

## The package and the image

The package is the English release exported with NeMo; the entries that name it run it from disk.

```sh
cargo build --release --locked -p voxasr-loadgen
# NeMo 3.0.0 and the pins in tools/export/package.sh in one Python environment; ModelOpt in another for fp8.py and s16.py
python -I tools/export/package.py --checkpoint <nemotron-speech-streaming-en-0.6b.nemo> \
  --clips crates/backend-ort/tests/fixtures/librispeech --out <package>
python -I tools/wer/prepare.py --sets dev-clean,dev-other --out <dev>
target/release/voxasr-wer decode --manifest <dev>/manifest.jsonl --audio mulaw --out <dev>/decoded-mulaw
python -I tools/export/calibrate.py --package <package> --manifest <dev>/manifest.jsonl \
  --decoded <dev>/decoded-mulaw --checkpoint <nemotron-speech-streaming-en-0.6b.nemo> --out <calibration>
python -I tools/export/fp8.py --package <package> --calibration <calibration>
python -I tools/export/s16.py --package <package>
python -I tools/export/runtime.py --package <package>

docker build -t voxasr .
```

## Accuracy

Word error rate, %, against NeMo 3.0.0 streaming the same samples in fp32 with `pad_and_drop_preencoded`, the first window VoxASR runs. Each utterance is one `/v1/listen` call with endpointing off, as 16 kHz linear16 and as 8 kHz G.711 mu-law (sox's default anti-alias filter, no dither). References and hypotheses are normalised alike: lower case, straight apostrophes, everything but letters, digits and inner apostrophes made a space. VoxASR is the package and NVIDIA's release by name, on the RTX PRO 6000 from an image built 2026-11-26; the release's FP8 runs on the scales its first start calibrated ([FP8 calibration](#fp8-calibration)). NeMo measured 2026-11-02.

| Lookahead | Set | Encoding | NeMo | Package fp16 | Release fp16 | Package FP8 | Release FP8 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 80 ms | test-clean | linear16 | 2.93 | 2.94 | 2.93 | 2.99 | 2.99 |
| 80 ms | test-clean | mu-law | 3.15 | 3.16 | 3.16 | 3.19 | 3.20 |
| 80 ms | test-other | linear16 | 6.09 | 6.09 | 6.09 | 6.23 | 6.22 |
| 80 ms | test-other | mu-law | 7.19 | 7.17 | 7.17 | 7.32 | 7.35 |
| 160 ms | test-clean | linear16 | 2.83 | 2.84 | 2.83 | 2.88 | 2.91 |
| 160 ms | test-clean | mu-law | 3.02 | 3.01 | 3.02 | 3.12 | 3.07 |
| 160 ms | test-other | linear16 | 5.84 | 5.84 | 5.86 | 5.99 | 5.90 |
| 160 ms | test-other | mu-law | 6.78 | 6.77 | 6.76 | 6.94 | 6.95 |
| 560 ms | test-clean | linear16 | 2.65 | 2.64 | 2.64 | 2.69 | 2.72 |
| 560 ms | test-clean | mu-law | 2.82 | 2.81 | 2.81 | 2.88 | 2.85 |
| 560 ms | test-other | linear16 | 5.40 | 5.39 | 5.39 | 5.56 | 5.56 |
| 560 ms | test-other | mu-law | 6.28 | 6.29 | 6.28 | 6.34 | 6.38 |
| 1120 ms | test-clean | linear16 | 2.58 | 2.58 | 2.58 | 2.61 | 2.64 |
| 1120 ms | test-clean | mu-law | 2.75 | 2.76 | 2.75 | 2.76 | 2.77 |
| 1120 ms | test-other | linear16 | 5.17 | 5.18 | 5.17 | 5.27 | 5.31 |
| 1120 ms | test-other | mu-law | 5.99 | 5.99 | 5.99 | 6.18 | 6.11 |

In fp16 VoxASR is within 0.02 points of NeMo in every cell, the package and the release alike. NeMo's own first chunk, in place of the padded first window, scores lower in most cells, by up to 0.19 points (5.65 against 5.84 at 160 ms, test-other, linear16). The release's FP8 is at most 0.18 points past the package's fp16 and at most 0.09 from the package's FP8.

```sh
python -I tools/wer/prepare.py --out <sets>
target/release/voxasr-wer decode --manifest <sets>/manifest.jsonl --audio mulaw --out <sets>/decoded-mulaw
python -I tools/wer/nemo.py --checkpoint <nemotron-speech-streaming-en-0.6b.nemo> --manifest <sets>/manifest.jsonl \
  --audio mulaw --decoded <sets>/decoded-mulaw --lookahead-ms 160 --first padded --out nemo.jsonl
docker run -d --gpus all --network host -v <cache>:/cache -v <package>:/model:ro voxasr --model /model \
  --port 8000 --lookahead 80,160,560,1120 --max-streams 1024 --segment-ms 60000 --min-endpointing-ms 0 \
  --precision fp16
target/release/voxasr-wer stream --addr 127.0.0.1:8000 --manifest <sets>/manifest.jsonl --audio mulaw \
  --lookahead-ms 160 --out voxasr.jsonl
target/release/voxasr-wer score --manifest <sets>/manifest.jsonl --set test-other --hypotheses voxasr.jsonl
```

## The FP8 rule

FP8 holds within 0.3 points of fp16 in every word error rate cell, each set and encoding at each lookahead; a cell past that is a fault. Each cell is given with its paired 95% bootstrap interval over utterances. One calibration draw moves a cell by about 0.1 points, so a cell within 0.1 of the margin is rerun with two more calibration seeds and judged on their mean. Under `--precision auto` a release runs FP8 only where its architecture's FP8 holds this rule, and fp16 otherwise: the English release runs FP8, and Nemotron 3.5 fp16 ([Nemotron 3.5](#nemotron-35)).

## Capacity at 160 ms

The capacity protocol: the most streams a card holds. Each stream opens within a 20 s ramp, loops one clip from a random offset as 16 kHz linear16, and sends 20 ms every 20 ms, with interim results on and endpointing off. A level runs 300 s and holds when no connect is refused, no call breaks, it ends within 3 s of its time, and its last quarter's window p95 is within 10% of the whole level's and of the first quarter's after the ramp. Window latency is, for every window that emitted a word, from the moment the audio it needs has been sent to the first `Results` carrying its newest word. At each count a level warms the card and is discarded, then five run; the edge is the highest count whose five all hold, and the next count up held at most two. The server measures an edge with the tick rule off (`--no-tick-rule`).

The package at 160 ms, one lookahead a server, each card and host to the run, measured 2026-11-17:

| Card | Precision | Streams | Window p95 at the edge |
| --- | --- | ---: | --- |
| RTX PRO 6000 | FP8 | 5,952 | 68.8 to 71.0 ms |
| RTX PRO 6000 | fp16 | 5,568 | 71.4 to 77.0 ms |
| L4 | FP8 | 1,408 | 100.4 to 101.9 ms |
| L4 | fp16 | 1,152 | 99.1 to 99.3 ms |

```sh
docker run -d --gpus all --network host --ulimit nofile=65536:65536 -v <cache>:/cache -v <package>:/model:ro \
  voxasr --model /model --host 127.0.0.1 --port 8000 --max-streams 7168 --no-tick-rule --lookahead 160 --precision fp8
# FRAMING: the 160 ms entry of the package's meta.json, its first, window, shift and frames, comma separated
target/release/voxasr-load --addr 127.0.0.1:8000 --streams 5952 --seconds 300 --ramp-seconds 20 \
  --clips crates/backend-ort/tests/fixtures/librispeech --seed 5952 --framing "$FRAMING" --query model=voxasr-160
```

On the L4, `--max-streams 2048`.

## Streams from the card

With no `--max-streams`, a server's slots are the tick rule's count ([the engine](architecture.md#4-the-engine)), from its step curve at start, then refitted to the host under load. Each count, at start and after a minute's load, is set against the edge by the capacity protocol, and five levels at each count must all hold. NVIDIA's release, calibrated as a first start calibrates it; the RTX PRO 6000 on an image built 2026-11-30, the L4 on one built 2026-12-01.

| Card | Load | Precision | At start | After the fit | Edge | Window p95 at the start's count |
| --- | --- | --- | ---: | ---: | ---: | --- |
| RTX PRO 6000 | 160 ms | FP8 | 5,815 | 5,396 | 5,952 | 65.9 to 67.0 ms |
| RTX PRO 6000 | 160 ms | fp16 | 5,164 | 4,891 | 5,568 | 63.6 to 66.6 ms |
| RTX PRO 6000 | 80 ms | FP8 | 3,968 | 3,968 | 4,032 | 44.5 to 49.2 ms |
| RTX PRO 6000 | 1120 ms | FP8 | 4,737 | 4,050 | 7,680 | 47.8 to 51.0 ms |
| RTX PRO 6000 | half 160 ms, half 1120 ms | FP8 | 2,208 | 1,990 | 5,696 | 47.6 to 55.5 ms |
| L4 | 160 ms | FP8 | 1,180 | 1,127 | 1,408 | 64.6 to 65.7 ms |
| L4 | 160 ms | fp16 | 887 | 887 | 1,152 | 58.4 to 59.3 ms |

Every level holds. At 160 ms and 80 ms the count at start is at least 80% of the edge and the count after the fit at least 78%, except on the L4 in fp16, where a 20 ms tick holds 887 streams of a step that takes 17.1 ms. At 1120 ms and in the mix a step's time is mostly fixed, so a tick holds few of its rows; those edges hold with a standing backlog, window p95 of 1.44 to 2.32 s at 1120 ms and up to 0.78 s in the mix, against under 80 ms at every count the rule admits.

From a warm cache, all four lookaheads in FP8, the container's start to "engine running" takes 13.6 s with no `--max-streams`, against 3.1 s with `--max-streams 64`. On the L4, all four lookaheads with `--turn-scorer smart-turn` and no `--max-streams` come up in 74.6 s in FP8 and 58.4 s in fp16.

```sh
docker run -d --gpus all --network host --ulimit nofile=65536:65536 -v <cache>:/cache voxasr \
  --model <release> --host 127.0.0.1 --port 8000 --lookahead 160 --precision fp8
curl -fs http://127.0.0.1:8000/metrics | grep voxasr_tick_admits
```

The start log gives the count at start and `voxasr_tick_admits` the count after a minute's load; the levels at each count run as in Capacity at 160 ms.

## Start-up

Release 0.2.0's image, `voxbel/voxasr:0.2.0`, on the RTX PRO 6000, measured 2026-12-07. Each model starts by name with the quick start's command, run with `-d`, into an empty named volume of its own, then again on that volume after a stop. Each start is timed from the command below to `/ready` answering, polled every 0.2 s. A first start downloads the model from Hugging Face over the network of the box, a GCP VM in europe-west2. Driver 580.178.04, CUDA 13.0.

| Model | First start | Restart |
| --- | ---: | ---: |
| `nvidia/nemotron-speech-streaming-en-0.6b`, calibrating FP8 at its first start | 162.7 s | 3.56 s |
| `nvidia/nemotron-3.5-asr-streaming-0.6b`, `--language de-DE` at its first start; the restart without `--language` | 59.2 s | 6.3 s |

```sh
docker volume create <volume>
docker run -d --gpus all -p 8000:8000 -p 50051:50051 -v <volume>:/cache voxbel/voxasr:0.2.0 \
  --model nvidia/nemotron-3.5-asr-streaming-0.6b --language de-DE
until curl -fs http://127.0.0.1:8000/ready; do sleep 0.2; done
```

The package in FP8 on the RTX PRO 6000, `--max-streams 1024`, measured 2026-11-10: ready in 10.8 s at `--lookahead 160` and 15.8 s at `--lookahead 80,160,560,1120`. The most streams a server with all four lookaheads starts with, measured 2026-11-18; a start past it is refused, naming the lookahead group that does not fit:

| Card | FP8 | fp16 |
| --- | ---: | ---: |
| RTX PRO 6000 | 13,027 | 10,279 |
| L4 | 2,421 | 1,844 |

```sh
docker run -d --gpus all --network host -v <cache>:/cache -v <package>:/model:ro voxasr --model /model \
  --port 8000 --max-streams 1024 --lookahead 80,160,560,1120 --precision fp8
until curl -fs http://127.0.0.1:8000/ready; do sleep 0.1; done
```

## From NVIDIA's release

The server serving NVIDIA's release by name, in fp16, on the RTX PRO 6000, against the package in fp16 on the same image, built 2026-11-26. At 160 ms with `--max-streams 1024`, a first start into an empty cache is ready in 52.5 s and a later one on that cache in 6.0 s.

Word error rate is the Release fp16 column in [Accuracy](#accuracy). Every cell is within 0.011 points of the package's, each paired 95% interval of the difference inside [-0.025, +0.027]. On the four parity clips the release and the package give the same tokens at 14 of the 16 lookahead and clip pairs; at the other two, each run falls either side of an fp16 decision, within the fp16 parity bar. Capacity at 160 ms in fp16: 5,568 streams hold five of five (window p95 69.9 to 71.7 ms) and 5,760 none, the package's edge.

```sh
docker run -d --gpus all --network host -v <cache>:/cache voxasr \
  --model nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a817142986528bbbee5dba8db7b38ed50 \
  --port 8000 --lookahead 80,160,560,1120 --max-streams 1024 --segment-ms 60000 --min-endpointing-ms 0
target/release/voxasr-wer stream --addr 127.0.0.1:8000 --manifest <sets>/manifest.jsonl --audio mulaw \
  --lookahead-ms 160 --out release.jsonl
```

## FP8 calibration

A release's FP8 activation scales, as its first start calibrates them, for NVIDIA's release on the RTX PRO 6000, from an image built 2026-11-26. `voxasr calibrate --model <release>` into an empty cache takes 84.6 s. At 160 ms with `--max-streams 1024`, a first start by name into an empty cache, calibration included, is ready in 166.1 s, and a later one on that cache in 5.8 s.

Word error rate is the Release FP8 column in [Accuracy](#accuracy), within [the FP8 rule](#the-fp8-rule). Capacity at 160 ms in FP8: 5,952 streams on the release hold five of five (window p95 65.9 to 70.2 ms) and 6,144 one of five, the package's edge.

```sh
voxasr calibrate --model <release> --cache <cache>
docker run -d --gpus all --network host -v <cache>:/cache voxasr \
  --model nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a817142986528bbbee5dba8db7b38ed50 \
  --port 8000 --lookahead 160 --max-streams 1024
```

## Nemotron 3.5

NVIDIA's [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) at `ea30d66debe3740a08b573244286791d423d6b3e`, as the server fetches it, on the RTX PRO 6000, from an image built 2026-12-01 unless dated otherwise.

The audio is FLEURS's test splits (Google, CC BY 4.0) at `70bb2e84b976b7e960aa89f1c648e09c59f894dd`: 16 configurations, 11,189 utterances and 37.5 hours, each `raw_transcription` the reference. Measured: each of NVIDIA's transcription-ready languages at one locale, and Mandarin (zh-CN) of its broad-coverage tier. Each utterance is one `/v1/listen` call in 16 kHz linear16 with endpointing off, at the configuration's locale (`language=de-DE`) or at `language=multi`, the release's `auto`. NeMo is the pinned commit `d2e512a` (`tools/fixtures/requirements-3.5.txt`) in fp32 on the GPU. References and hypotheses are normalised alike: NFC, lower case, straight apostrophes, and everything but letters, digits, combining marks and inner apostrophes made a space. Japanese, Korean and Mandarin are scored by character error rate, the rest by word error rate.

NVIDIA's figures are the model card's at that revision, after a normalisation that also aligns numerals and formatting; in every WER set they sit 1.7 to 7.8 points under NeMo's own here. The comparison that holds VoxASR to the model is against NeMo on this normaliser.

### Accuracy at 320 ms

WER or CER, %, at each configuration's locale and at `auto`:

| Set | Locale | Measure | NeMo | VoxASR fp16 | VoxASR FP8 | NVIDIA | NeMo, auto | fp16, auto | FP8, auto | NVIDIA, auto |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| es_419 | es-US | WER | 6.68 | 6.68 | 6.65 | 4.39 | 6.70 | 6.69 | 6.73 | 4.48 |
| it_it | it-IT | WER | 6.57 | 6.55 | 6.61 | 4.83 | 6.71 | 6.69 | 6.69 | 4.84 |
| pt_br | pt-BR | WER | 8.91 | 8.91 | 9.03 | 5.81 | 8.91 | 8.85 | 8.95 | 5.82 |
| hi_in | hi-IN | WER | 15.25 | 15.26 | 15.14 | 7.41 | 15.86 | 15.89 | 15.71 | 9.88 |
| ko_kr | ko-KR | CER | 9.10 | 9.14 | 9.37 | 7.27 | 9.55 | 9.50 | 9.84 | 7.81 |
| en_us | en-US | WER | 11.15 | 11.18 | 11.20 | 8.27 | 12.01 | 11.91 | 11.94 | 8.84 |
| de_de | de-DE | WER | 10.71 | 10.74 | 10.77 | 8.83 | 10.90 | 10.90 | 11.07 | 8.87 |
| fr_fr | fr-FR | WER | 12.11 | 12.14 | 12.45 | 9.79 | 12.32 | 12.30 | 12.43 | 9.84 |
| ru_ru | ru-RU | WER | 13.38 | 13.40 | 13.84 | 9.87 | 14.48 | 14.48 | 14.68 | 11.01 |
| tr_tr | tr-TR | WER | 14.51 | 14.50 | 14.95 | 12.05 | 14.65 | 14.67 | 15.15 | 11.93 |
| vi_vn | vi-VN | WER | 15.16 | 15.12 | 15.54 | 12.29 | 15.27 | 15.26 | 15.69 | 12.40 |
| nl_nl | nl-NL | WER | 14.63 | 14.59 | 15.10 | 12.17 | 14.78 | 14.79 | 15.56 | 12.62 |
| ja_jp | ja-JP | CER | 14.27 | 14.28 | 14.44 | 12.22 | 14.73 | 14.76 | 14.82 | 13.00 |
| ar_eg | ar-AR | WER | 16.11 | 16.07 | 16.36 | 12.55 | 16.20 | 16.20 | 16.35 | 12.67 |
| uk_ua | uk-UA | WER | 16.94 | 16.89 | 17.33 | 14.55 | 19.56 | 19.51 | 20.34 | 16.79 |
| cmn_hans_cn | zh-CN | CER | 19.88 | 19.79 | 19.94 | 20.03 | 20.39 | 20.37 | 20.35 | 20.59 |

VoxASR in fp16 is within 0.1 points of NeMo in every cell but en_us at `auto`, 0.10 under NeMo (paired 95% interval [-0.30, +0.02]). Where a set runs at both prompts, VoxASR's cost of `auto` is at most 0.5 points over NVIDIA's in fp16; in FP8 it is over by 0.77 for uk_ua.

### Each cell

Differences in points, with paired 95% intervals over utterances (`tools/wer/bootstrap.py`). Calibration draws its windows from six sets (en_us, de_de, es_419, fr_fr, ja_jp, cmn_hans_cn), at seed 0.

| Lookahead | Set | Prompt | fp16 less NeMo [95%] | FP8 less fp16, seed 0 [95%] |
| --- | --- | --- | ---: | ---: |
| 80 ms | es_419 | es-US | +0.00 [-0.03, +0.04] | -0.06 [-0.21, +0.10] |
| 80 ms | en_us | en-US | -0.03 [-0.12, +0.04] | +0.23 [-0.04, +0.54] |
| 80 ms | de_de | de-DE | +0.00 [-0.05, +0.06] | +0.32 [+0.02, +0.60] |
| 80 ms | fr_fr | fr-FR | -0.01 [-0.07, +0.05] | +0.15 [-0.11, +0.42] |
| 80 ms | ja_jp | ja-JP | +0.04 [-0.07, +0.15] | +0.06 [-0.26, +0.40] |
| 80 ms | cmn_hans_cn | zh-CN | -0.04 [-0.12, +0.01] | -0.04 [-0.36, +0.28] |
| 320 ms | es_419 | es-US | +0.00 [-0.03, +0.03] | -0.03 [-0.15, +0.10] |
| 320 ms | es_419 | auto | -0.01 [-0.03, +0.01] | +0.04 [-0.10, +0.18] |
| 320 ms | it_it | it-IT | -0.02 [-0.06, +0.01] | +0.06 [-0.12, +0.24] |
| 320 ms | it_it | auto | -0.01 [-0.04, +0.01] | -0.01 [-0.22, +0.19] |
| 320 ms | pt_br | pt-BR | +0.01 [-0.03, +0.04] | +0.12 [-0.03, +0.28] |
| 320 ms | pt_br | auto | -0.06 [-0.10, -0.02] | +0.10 [-0.06, +0.26] |
| 320 ms | hi_in | hi-IN | +0.01 [-0.04, +0.06] | -0.12 [-0.41, +0.17] |
| 320 ms | hi_in | auto | +0.03 [-0.02, +0.10] | -0.18 [-0.52, +0.15] |
| 320 ms | ko_kr | ko-KR | +0.03 [+0.00, +0.08] | +0.23 [+0.04, +0.47] |
| 320 ms | ko_kr | auto | -0.06 [-0.12, -0.01] | +0.34 [+0.01, +0.69] |
| 320 ms | en_us | en-US | +0.03 [-0.02, +0.09] | +0.02 [-0.26, +0.28] |
| 320 ms | en_us | auto | -0.10 [-0.30, +0.02] | +0.03 [-0.54, +0.55] |
| 320 ms | de_de | de-DE | +0.03 [-0.01, +0.07] | +0.04 [-0.23, +0.31] |
| 320 ms | de_de | auto | +0.01 [-0.07, +0.08] | +0.17 [-0.14, +0.50] |
| 320 ms | fr_fr | fr-FR | +0.03 [-0.03, +0.09] | +0.31 [+0.05, +0.59] |
| 320 ms | fr_fr | auto | -0.02 [-0.07, +0.04] | +0.12 [-0.18, +0.42] |
| 320 ms | ru_ru | ru-RU | +0.02 [-0.01, +0.06] | +0.44 [+0.17, +0.71] |
| 320 ms | ru_ru | auto | +0.00 [-0.06, +0.06] | +0.19 [-0.09, +0.48] |
| 320 ms | tr_tr | tr-TR | -0.01 [-0.09, +0.06] | +0.45 [+0.14, +0.79] |
| 320 ms | tr_tr | auto | +0.01 [-0.05, +0.09] | +0.49 [+0.15, +0.83] |
| 320 ms | vi_vn | vi-VN | -0.04 [-0.08, +0.00] | +0.43 [+0.20, +0.67] |
| 320 ms | vi_vn | auto | -0.00 [-0.06, +0.05] | +0.43 [+0.19, +0.68] |
| 320 ms | nl_nl | nl-NL | -0.05 [-0.13, +0.02] | +0.51 [+0.02, +0.98] |
| 320 ms | nl_nl | auto | +0.01 [-0.04, +0.06] | +0.78 [+0.34, +1.24] |
| 320 ms | ja_jp | ja-JP | +0.01 [-0.03, +0.06] | +0.15 [-0.29, +0.49] |
| 320 ms | ja_jp | auto | +0.03 [-0.02, +0.08] | +0.06 [-0.32, +0.41] |
| 320 ms | ar_eg | ar-AR | -0.04 [-0.11, +0.03] | +0.29 [-0.02, +0.60] |
| 320 ms | ar_eg | auto | +0.00 [-0.05, +0.05] | +0.15 [-0.16, +0.46] |
| 320 ms | uk_ua | uk-UA | -0.05 [-0.12, +0.01] | +0.43 [+0.06, +0.84] |
| 320 ms | uk_ua | auto | -0.05 [-0.24, +0.10] | +0.83 [+0.34, +1.34] |
| 320 ms | cmn_hans_cn | zh-CN | -0.09 [-0.20, +0.01] | +0.14 [-0.19, +0.47] |
| 320 ms | cmn_hans_cn | auto | -0.02 [-0.08, +0.04] | -0.02 [-0.47, +0.39] |
| 560 ms | es_419 | es-US | -0.02 [-0.04, +0.00] | +0.09 [-0.04, +0.23] |
| 560 ms | en_us | en-US | +0.08 [-0.02, +0.23] | -0.06 [-0.32, +0.20] |
| 560 ms | de_de | de-DE | +0.00 [-0.03, +0.03] | +0.05 [-0.19, +0.29] |
| 560 ms | fr_fr | fr-FR | +0.02 [+0.00, +0.05] | +0.40 [+0.15, +0.66] |
| 560 ms | ja_jp | ja-JP | +0.01 [-0.02, +0.06] | +0.02 [-0.19, +0.24] |
| 560 ms | cmn_hans_cn | zh-CN | -0.02 [-0.08, +0.03] | +0.23 [-0.17, +0.61] |
| 1120 ms | es_419 | es-US | +0.01 [-0.01, +0.03] | +0.09 [-0.06, +0.22] |
| 1120 ms | en_us | en-US | +0.01 [-0.04, +0.07] | +0.01 [-0.21, +0.22] |
| 1120 ms | de_de | de-DE | -0.02 [-0.06, +0.01] | +0.10 [-0.16, +0.35] |
| 1120 ms | fr_fr | fr-FR | +0.01 [-0.04, +0.04] | +0.26 [+0.03, +0.49] |
| 1120 ms | ja_jp | ja-JP | +0.01 [-0.02, +0.05] | +0.20 [-0.03, +0.45] |
| 1120 ms | cmn_hans_cn | zh-CN | +0.01 [-0.05, +0.07] | +0.06 [-0.31, +0.43] |

In the six calibration sets FP8 is a median of 0.08 points over fp16, and three of 30 cells pass 0.3; outside them, a median of 0.31, and ten of 20 pass 0.3. By [the FP8 rule](#the-fp8-rule) its FP8 is more than 0.3 points over fp16 in 13 of these cells at seed 0, the draw a server calibrates, so 3.5 runs fp16 under `--precision auto` and does not calibrate.

### Streams from the card at 320 ms

With no `--max-streams`, at 320 ms alone, checked as [Streams from the card](#streams-from-the-card) checks it; fp16 on an image built 2026-12-02, FP8 on the 2026-12-01 image:

| Precision | At start | After the fit | Edge | Window p95 at the edge | Window p95 at the start's count |
| --- | ---: | ---: | ---: | --- | --- |
| FP8 | 6,020 | 5,396 | 6,976 | 126.3 to 291.6 ms | 65.1 to 69.5 ms |
| fp16 | 5,282 | 4,940 | 6,464 | 103.4 to 181.4 ms | 65.2 to 68.8 ms |

Every level holds. `--precision fp8` gives an edge of 6,976 streams against fp16's 6,464, at the cost per language in Each cell. A first start by name into an empty cache takes about 53 s in fp16 and about 200 s in FP8, which calibrates; a later start on that cache, about 6 s.

```sh
docker run -d --gpus all --network host -v <cache>:/cache voxasr \
  --model nvidia/nemotron-3.5-asr-streaming-0.6b@ea30d66debe3740a08b573244286791d423d6b3e --lookahead 320 --port 8000
target/release/voxasr-wer stream --addr <server> --manifest <fleurs>/de_de/manifest.jsonl --audio linear16 \
  --lookahead-ms 320 --language de-DE --endpointing false --concurrency 512 --out <hypotheses>
python -I tools/wer/nemo.py --checkpoint <nemotron-3.5-asr-streaming-0.6b.nemo> --manifest <fleurs>/de_de/manifest.jsonl \
  --audio linear16 --lookahead-ms 320 --first padded --language de-DE --reference-device cuda \
  --reference crates/backend-cuda/tests/fixtures/fleurs --out <nemo>
target/release/voxasr-wer score --manifest <fleurs>/de_de/manifest.jsonl --hypotheses <hypotheses>
python3 -I tools/wer/bootstrap.py <fleurs>/de_de/manifest.jsonl de_de <hypotheses> <nemo>
```

`<fleurs>/<set>/manifest.jsonl` is `tools/wer/prepare.py`'s form for one configuration's test split; `--chars` scores ja_jp, ko_kr and cmn_hans_cn.

## End of turn on eot-bench

`/v2/listen`'s ends of turn on the 2,288 English rows of LiveKit's eot-bench (`livekit/eot-bench-data` at `ae834af9e9bddf73d1f550c190aaeb99bf31f523`, CC BY 4.0): 1,744 shifts, 2,305 holds and 174.4 minutes of speech. Each `EndOfTurn` is taken at its audio window's end (`tools/eot/turn.py`):

- False ends: the holds with an end of turn inside them, of all holds.
- Misses: the shifts with none inside them, of all shifts.
- Shift latency: from the end of speech to a shift's first end of turn, p50 and p90.
- Cut-ins: ends of turn while the speaker speaks, per minute of speech and as a share of all ends.
- Ends per hold and per shift: every end of turn inside each kind of labelled silence, on average. Outside: ends in no labelled silence and not in the speaker's speech, past the end of a row's audio.

NVIDIA's release at the revision the command below pins, FP8, 160 ms and the image's voice detector, on the RTX PRO 6000. The `silence` scorer ends a turn at its `eot_timeout_ms` of pause alone; `smart-turn` at `eot_threshold` 0.5, 0.7 and 0.9, each at the default `eot_timeout_ms` of 5,000. Each row streams in real time in 20 ms messages, 64 rows at a time; each setting ran 5 times, and each cell is the median over the runs, with that run's 95% bootstrap interval over the rows:

| Scorer and setting | false ends | misses | shift latency p50 ms | p90 ms | cut-ins a minute | cut-ins' share of ends | ends per hold | ends per shift | outside |
|---|---|---|---|---|---|---|---|---|---|
| `silence`, 500 ms | 26.5% (24.1% to 28.7%) | 0.8% (0.4% to 1.3%) | 580 (580 to 600) | 1000 (980 to 1060) | 0.99 (0.82 to 1.17) | 6.8% (5.7% to 7.9%) | 0.27 | 1.00 | 6 |
| `silence`, 800 ms | 13.0% (11.2% to 14.8%) | 1.2% (0.7% to 1.7%) | 860 (840 to 868) | 1312 (1252 to 1348) | 0.32 (0.23 to 0.42) | 2.7% (1.9% to 3.6%) | 0.13 | 0.99 | 1 |
| `silence`, 1,200 ms | 5.3% (4.2% to 6.5%) | 3.2% (2.3% to 4.0%) | 1256 (1256 to 1260) | 1732 (1668 to 1764) | 0.11 (0.06 to 0.15) | 1.0% (0.6% to 1.5%) | 0.05 | 0.97 | 4 |
| `silence`, 2,000 ms | 1.8% (1.2% to 2.4%) | 24.8% (22.9% to 26.9%) | 2056 (2056 to 2084) | 2564 (2532 to 2596) | 0.02 (0.00 to 0.04) | 0.2% (0.0% to 0.5%) | 0.02 | 0.75 | 0 |
| `silence`, 5,000 ms, the default | 0.1% (0.0% to 0.2%) | 100.0% (100.0% to 100.0%) | none | none | 0.00 (0.00 to 0.00) | 0.0% (0.0% to 0.0%) | 0.00 | 0.00 | 0 |
| `smart-turn`, 0.5 | 28.2% (26.0% to 30.3%) | 11.1% (9.6% to 12.6%) | 248 (240 to 268) | 680 (588 to 780) | 1.11 (0.94 to 1.29) | 7.9% (6.8% to 9.0%) | 0.29 | 0.91 | 7 |
| `smart-turn`, 0.7, the default | 24.8% (22.6% to 26.9%) | 12.3% (10.8% to 13.8%) | 268 (252 to 268) | 852 (748 to 876) | 0.92 (0.77 to 1.10) | 6.9% (5.9% to 8.1%) | 0.25 | 0.89 | 9 |
| `smart-turn`, 0.9 | 17.3% (15.4% to 19.1%) | 17.7% (16.0% to 19.6%) | 300 (300 to 332) | 1068 (972 to 1176) | 0.61 (0.49 to 0.74) | 5.4% (4.4% to 6.5%) | 0.18 | 0.84 | 11 |

A setting's runs differ by at most two ends of turn in a count, or 4 ms in a latency. Each labelled shift runs from the end of speech to the end of its row, 1.5 to 3.5 s, so a `silence` timeout past it misses the shift, and at 5,000 ms every shift is missed. A shorter timeout or a lower threshold trades misses and latency for false ends.

```sh
pip install -r tools/eot/requirements.txt
python -I tools/eot/fetch.py --out <data>
docker run -d --gpus all --network host --ulimit nofile=65536:65536 -v <cache>:/cache voxasr \
  --model nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a817142986528bbbee5dba8db7b38ed50 \
  --port 8000 --lookahead 160 --precision fp8 --turn-scorer smart-turn --max-streams 1024
python -I tools/eot/stream.py --url ws://127.0.0.1:8000 --dir <data> --parallel 64 \
  --query eot_threshold=0.5 --out 64-0.5-1.jsonl
python -I tools/eot/score.py --dir <data> --streams 64-0.5-1.jsonl
```

The `silence` rows run the same server with `--turn-scorer silence`, each stream with `--query eot_timeout_ms=<ms>`.

### Without a threshold

The event scores depend on where the threshold sits. To rank instead, each labelled silence of at least d ms is an item, decided d ms after the speech ends, at d of 0, 200 and 500 ms. An item hears its turn, from the first speech after the row's previous shift to the decision point. Smart Turn scores each item on our kernels with the server's features and window (`crates/turn/examples/eot_items.rs`). The area under the curve (AUC) of shifts against holds, ties counted half, says how well a score ranks them at any threshold. Two baselines score the same items: the time since the turn's start, and a logistic regression on Silero's mean probability over the last 0.5 s and 5 s, fitted on other rows (5 folds by row). Each AUC has a 95% interval from 1,000 draws of the rows (`tools/eot/auc.py`):

| Decision point | Items | Shifts | Holds | Smart Turn | Silero regression | Time since the turn's start |
|---|---|---|---|---|---|---|
| +0 ms | 4,049 | 1,744 | 2,305 | 0.819 (0.805 to 0.832) | 0.547 (0.527 to 0.567) | 0.377 (0.356 to 0.398) |
| +200 ms | 3,904 | 1,744 | 2,160 | 0.818 (0.804 to 0.831) | 0.545 (0.523 to 0.567) | 0.388 (0.368 to 0.410) |
| +500 ms | 2,784 | 1,744 | 1,040 | 0.815 (0.796 to 0.833) | 0.533 (0.508 to 0.560) | 0.408 (0.380 to 0.436) |

The time since the turn's start scores a longer turn as a shift; under 0.5, shorter turns are the shifts. Silero hears silence at every decision point, so its probabilities say little about which silence ends a turn.

Calibration: the threshold with the most balanced accuracy, chosen on four folds of rows and applied to the fifth, gives a held-out balanced accuracy of 0.738 at +0 ms, 0.734 at +200 ms and 0.739 at +500 ms, against 0.722, 0.730 and 0.741 at the default 0.7.

What the event scores leave out: a hold counts one false end however many ends land in it, and a shift is judged by its first end alone; ends per hold and per shift give the rest. Each row is one channel, the user's: no agent speaks in it, so a shift is scored on the user's silence alone.

```sh
python -I tools/eot/auc.py items --dir <data> --out items.jsonl
VOXASR_SMART_TURN=<smart-turn-v3.2-gpu.onnx> VOXASR_SILERO_VAD=<silero_vad.onnx> CUDA_HOME=<cuda> \
  cargo run --release -p voxasr-turn --features gpu --example eot_items -- \
  --dir <data> --items items.jsonl --out probs.jsonl
python -I tools/eot/auc.py score --items items.jsonl --probs probs.jsonl
```

## The isolator

`isolate=true` on `/v2/listen`: the voice detector and the turn scorer hear the stream's audio through the Voice Isolator, and the transcript stays the client's. NVIDIA's release, FP8, 160 ms, `--isolator-streams 63`, on the RTX PRO 6000 from an image built 2026-12-08.

### End of turn

The rows of [End of turn on eot-bench](#end-of-turn-on-eot-bench), as `tools/eot/fetch.py` writes them. Each scorer ran every row twice on one server, isolation off and on, 32 rows at a time. The difference is on less off, over the same rows. Its 95% interval is the 2.5th and 97.5th percentiles over 10,000 draws of the rows with replacement, each drawn row bringing its result in both runs:

| Scorer and setting | false ends off | on | difference | cut-ins a minute off, on | misses off | on | difference | shift latency p50 off, on ms | p90 off, on ms |
|---|---|---|---|---|---|---|---|---|---|
| `silence`, 1,200 ms | 5.3% | 5.0% | -0.35 points (-0.63 to -0.09) | 0.11, 0.15 | 3.1% | 3.1% | 0.00 points (0.00 to 0.00) | 1256, 1352 | 1732, 1732 |
| `smart-turn`, 0.7 | 24.8% | 22.0% | -2.82 points (-4.07 to -1.61) | 0.91, 1.43 | 12.4% | 12.9% | +0.52 points (-0.40 to +1.39) | 268, 332 | 848, 876 |

The isolator releases each sample at most 108 ms after it arrives: the analysis frame and its read-ahead, the resampling filters and two ticks. The shift latency's p50 shows it, 96 ms later with `silence` and 64 ms with `smart-turn`. The same lag moves some ends of turn out of the pause and into the speech that resumes it, where they count as cut-ins.

```sh
docker run -d --gpus all --network host --ulimit nofile=65536:65536 -v <cache>:/cache voxasr \
  --model nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a817142986528bbbee5dba8db7b38ed50 \
  --port 8000 --lookahead 160 --precision fp8 --turn-scorer silence --isolator-streams 63
python -I tools/eot/stream.py --url ws://127.0.0.1:8000 --dir <data> --parallel 32 \
  --query 'eot_timeout_ms=1200&isolate=true' --out on.jsonl
python -I tools/eot/score.py --dir <data> --streams on.jsonl
```

The off run drops `&isolate=true`. The `smart-turn` rows run the server with `--turn-scorer smart-turn` and each stream with `--query 'eot_threshold=0.7&eot_timeout_ms=5000'`.

### Capacity

The plain `/v2/listen` streams the tick rule admits beside each count of isolated streams, by the capacity protocol ([Capacity at 160 ms](#capacity-at-160-ms)): a warm-up level, then five levels of 300 s. The isolated streams join on the same tick and loop the four clips; the plain ones ramp in over 20 s. Both use the `silence` scorer.

| Isolated streams | Plain streams beside them | Levels held |
| ---: | ---: | --- |
| 0 | 2,651 | 5 of 5 |
| 25 | 2,463 | 5 of 5 |
| 50 | 103 | 5 of 5 |
| 63, `--no-tick-rule`, the isolator's time counted alongside the steps | 99 | 5 of 5 |

On `/v2` the server first admitted 5,807 streams and refused connects until its host fit settled at 2,651. In the first run at 25, one level's isolated streams fell back to the client's audio, as the server does when a stream's backlog passes 2 s; a rerun of the point held all six levels. The L4 is not measured.

```sh
docker run -d --gpus all --network host --ulimit nofile=65536:65536 -v <cache>:/cache voxasr \
  --model <release> --host 127.0.0.1 --port 8000 --lookahead 160 --precision fp8 --turn-scorer silence \
  --isolator-streams 63
target/release/voxasr-load --addr 127.0.0.1:8000 --streams 25 --seconds 320 --ramp-seconds 0 --v2 \
  --query isolate=true --clips crates/backend-ort/tests/fixtures/librispeech --seed 32 --framing "$FRAMING" &
target/release/voxasr-load --addr 127.0.0.1:8000 --streams 2463 --seconds 300 --ramp-seconds 20 --v2 \
  --clips crates/backend-ort/tests/fixtures/librispeech --seed 2463 --framing "$FRAMING"
```
