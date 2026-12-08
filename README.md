# VoxASR

A high performance streaming ASR runtime for NVIDIA GPUs. It serves Deepgram, OpenAI and NVIDIA Riva ASR APIs, with turn detection support in the same process. Denoising in the same process is next on the roadmap.

## Quick start

English, with Nemotron ASR Streaming:

```sh
docker run --gpus all -p 8000:8000 -p 50051:50051 -v voxasr-cache:/cache voxbel/voxasr \
  --model nvidia/nemotron-speech-streaming-en-0.6b
```

32 locales across 28 languages, with Nemotron 3.5 ASR (leave out `--language` and the model transcribes the language it hears, naming it where it ends a sentence):

```sh
docker run --gpus all -p 8000:8000 -p 50051:50051 -v voxasr-cache:/cache voxbel/voxasr \
  --model nvidia/nemotron-3.5-asr-streaming-0.6b --language de-DE
```

The first start downloads the model from Hugging Face, lays out its weights, compiles its kernels for the card and, for the English model, calibrates FP8. It takes minutes, and later starts on the same cache take seconds; [start-up](docs/benchmarks.md#start-up) gives the times by card. The server is ready when `/ready` answers.

## Features

- **Deepgram, OpenAI and Riva APIs.** Deepgram `/v1/listen` and `/v2/listen`, OpenAI Realtime transcription and `/v1/audio/transcriptions`, and NVIDIA Riva's gRPC API. CI runs each vendor's SDK, and LiveKit's and Pipecat's plugins, against the server.
- **Two NVIDIA models.** Nemotron ASR Streaming for English, and Nemotron 3.5 ASR for 32 locales across 28 languages, each stream fixing its language or leaving it to the model.
- **NeMo's accuracy.** In fp16, word error rate is within 0.02 points of NVIDIA's NeMo reference at every lookahead on the English model ([accuracy](docs/benchmarks.md#accuracy)), and no more than 0.1 above it on 3.5 ([Nemotron 3.5](docs/benchmarks.md#nemotron-35)).
- **Streams per card.** At 160 ms in FP8, 5,952 live streams on an RTX PRO 6000 and 1,408 on an L4 ([capacity](docs/benchmarks.md#capacity-at-160-ms)).
- **Lookahead per stream.** How much future audio the model waits for: shorter answers sooner, longer is more accurate. The server runs one model, so it reads the model name Deepgram, OpenAI and Riva clients can already set as the lookahead: `voxasr-160` asks for 160 ms. A lookahead the model has but the server did not load is refused, and any other name gets the default. This works on `/v1/listen`, `/v1/realtime` and Riva's streaming API.
- **Voice isolation for end of turn.** With `isolate=true`, a `/v2/listen` stream's end of turn hears its audio through Inworld's Voice Isolator, at most 108 ms later, while the transcript stays the client's. On eot-bench's audio it lowers false ends and leaves misses within their interval ([the isolator](docs/benchmarks.md#the-isolator)).
- **Voice-agent events.** End-of-turn detection on `/v2/listen`, scored by Pipecat's [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) under `--turn-scorer smart-turn`; `Finalize`, endpointing, interim results and word timings on `/v1/listen`.
- **Telephony audio.** 8 kHz mu-law and A-law go straight in.
- **Bounded under load.** The server measures what the card can process in real time and refuses a new stream it cannot keep up with at connect: HTTP 503, or RESOURCE_EXHAUSTED on Riva's gRPC API.
- **Single binary.** One Rust binary, with no Python, NeMo or TensorRT. The model comes from Hugging Face and is cached. `/health`, `/ready`, Prometheus `/metrics`, and a drain for rolling deploys.

Every figure in Features links to [docs/benchmarks.md](docs/benchmarks.md), with the card, conditions, date and commands.

## APIs

| Endpoint | Protocol | Use |
| --- | --- | --- |
| `/v1/listen` | Deepgram streaming, WebSocket | live audio: interim and final results, endpointing, `Finalize` |
| `/v2/listen` | Deepgram Flux, WebSocket | live audio with end-of-turn events, for voice agents |
| `/v1/realtime` | OpenAI Realtime transcription, WebSocket | live audio |
| `/v1/audio/transcriptions` | OpenAI, HTTP | a file: WAV (16-bit PCM, 8-bit mu-law or A-law), or raw PCM, PCMU or PCMA |
| port 50051 | NVIDIA Riva ASR, gRPC | live audio (`StreamingRecognize`) and a file (`Recognize`) |

Audio is mono, at 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz. [docs/protocols.md](docs/protocols.md) gives the fields each protocol takes and sends.

## Performance

Nemotron ASR Streaming at the 160 ms lookahead. Live streams one card holds, by the capacity protocol in [docs/benchmarks.md](docs/benchmarks.md#capacity-at-160-ms):

| Card | FP8 | fp16 |
| --- | ---: | ---: |
| RTX PRO 6000 Blackwell Server Edition | 5,952 | 5,568 |
| L4 | 1,408 | 1,152 |

Word error rate, %, on LibriSpeech, against NVIDIA's NeMo 3.0.0 streaming the same audio ([NVIDIA's model served by name](docs/benchmarks.md#from-nvidias-release), [FP8 calibration](docs/benchmarks.md#fp8-calibration)):

| Set | Audio | NeMo | VoxASR fp16 | VoxASR FP8 |
| --- | --- | ---: | ---: | ---: |
| test-clean | 16 kHz linear16 | 2.83 | 2.83 | 2.91 |
| test-clean | 8 kHz mu-law | 3.02 | 3.02 | 3.07 |
| test-other | 16 kHz linear16 | 5.84 | 5.86 | 5.90 |
| test-other | 8 kHz mu-law | 6.78 | 6.76 | 6.95 |

Nemotron 3.5's figures, by language and lookahead, are in [docs/benchmarks.md](docs/benchmarks.md#nemotron-35).

## Running it

- **The card.** An NVIDIA driver at CUDA 13.0 or newer, and compute capability 7.5 or newer; without one, the start is refused and says why. FP8 needs compute capability 8.9 or newer, and older cards serve fp16.
- **The cache volume** keeps what a first start fetches and builds: the model, its weights laid out, its FP8 scales and the compiled kernels. Keep it across restarts.
- **Pinning.** The first start records the commit `main` names, and `--model <name>@<commit>` pins one. `HF_TOKEN` opens a gated or private repository, `HF_ENDPOINT` names a mirror, and `--model /path/to/folder` serves the model's files from disk.
- **Riva.** The gRPC API listens on 50051, as Riva and Speech NIM do; `--grpc-port` moves it, and 0 turns it off. A Riva client switches by address alone ([NVIDIA Riva gRPC](docs/protocols.md#6-nvidia-riva-grpc)).
- **Lookaheads.** `--lookahead 80,160,560,1120` loads several of the model's set (80 to 1120 ms), and the first is the default; a server started without it loads one.
- **End of turn.** `/v2/listen` ends a turn only at its `eot_timeout_ms` by default (`--turn-scorer silence`); `--turn-scorer smart-turn` scores each pause with Smart Turn v3.2, which the image carries ([End of turn](docs/architecture.md#8-end-of-turn)).
- **The isolator.** `--isolator-streams N` lets up to N `/v2/listen` streams ask for `isolate=true`, so end of turn hears the caller with the sound around them taken out. The first start fetches the Voice Isolator's weights into the cache volume; `--isolator-weights` reads them from a file instead. A start whose N does not fit the tick is refused, naming the most that fit.
- **Access.** `--api-key` (or `VOXASR_API_KEYS`) accepts only the keys given, and `--tls-cert` with `--tls-key` serves `wss://` and `https://`.
- **Rolling deploys.** `--lame-duck-ms` keeps serving while `/ready` fails, then the drain lets live streams finish.
- **Help.** `docker run --rm voxbel/voxasr --help` lists every flag, and each flag also reads an environment variable.

## Model and licences

VoxASR is licensed under the Apache License 2.0 ([LICENSE](LICENSE)), and [NOTICE](NOTICE) lists the third-party parts. The speech models are NVIDIA's: [Nemotron ASR Streaming](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) under the NVIDIA Open Model License, and [Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) under OpenMDW-1.1. The server downloads a model from NVIDIA's repository at its first start; VoxASR does not redistribute it. The image carries Pipecat's Smart Turn v3.2 (BSD 2-Clause), built on Whisper Tiny's encoder (MIT), for `--turn-scorer smart-turn`, and Silero VAD (MIT), the voice detector `/v2/listen` uses; [NOTICE](NOTICE) has their licences. With `--isolator-streams` set, the server downloads Inworld's [Voice Isolator](https://huggingface.co/inworld/voice-isolator) weights from Inworld's repository, under the Apache License 2.0; VoxASR does not redistribute them. The image is built on Ubuntu 24.04 and carries NVIDIA's cuBLASLt and NVRTC libraries and four CUDA headers, unmodified, under the CUDA Toolkit EULA, which is in the image at /opt/voxasr/licenses/cuda.EULA.

## Building and testing

[CONTRIBUTING.md](CONTRIBUTING.md) covers the build, the checks a change passes and the GPU tests. How VoxASR works is in [docs/architecture.md](docs/architecture.md), and the results in [docs/benchmarks.md](docs/benchmarks.md).
