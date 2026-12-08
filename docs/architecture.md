# How VoxASR works

What VoxASR is built of, how the parts work together, and what keeps them right. This page changes when the architecture does. Flags and their defaults are in `voxasr serve --help`, the fields each protocol sends are in [protocols.md](protocols.md), and every measured figure is in [benchmarks.md](benchmarks.md).

## 1. What VoxASR is

VoxASR is a streaming speech recognition server for NVIDIA GPUs. One process owns one card. Every live stream on the card is stepped together, one batched step per lookahead each tick, so the card's cost is shared across every call it serves.

It runs NVIDIA's cache-aware streaming models: a FastConformer encoder that carries a cache of its own past from one step to the next, and an RNNT decoder read greedily. The model is the model maker's own release, named on the command line and fetched from Hugging Face.

Clients connect with protocols they already speak: Deepgram's live `/v1/listen` and its Flux `/v2/listen`, which adds end of turn; OpenAI's Realtime transcription and its file transcription; and NVIDIA Riva's gRPC speech recognition. VoxASR ships as one container, and the process serves health, readiness, Prometheus metrics and a drain for rolling deploys.

## 2. The parts

The server is Rust, in one workspace of crates. Each has one job:

| Crate | Its job | What it does not see |
| --- | --- | --- |
| `voxasr-audio` | Client audio to the engine's samples: G.711 and linear PCM, WAV and FLAC, resampling | The engine |
| `voxasr-engine` | Streams, the tick, lookahead groups, features, endpointing, text, admission and turn state | Protocols and the GPU: it knows the backend, the scorer and the voice detector only as traits |
| `voxasr-model` | The model package and the release: reading them, checking them against their hashes, laying the weights out, the cache, the calibration windows | |
| `voxasr-backend-cuda` | The cuda backend, on our own kernels (section 5) | |
| `voxasr-backend-ort` | The ONNX Runtime backend, the tests' reference (section 5) | |
| `voxasr-protocol` | Each protocol's wire types and its session, a state machine from client messages and engine events to what the server sends | Any I/O |
| `voxasr-turn` | The turn models: the Smart Turn scorer and the Silero VAD voice detector, on VoxASR's own kernels, and on ONNX Runtime's CPU provider beside the fake backend | |
| `voxasr-riva` | Riva's messages, client and server, generated from its vendored protos | |
| `voxasr-server` | The `voxasr` binary: `serve` and `calibrate`, HTTP, WebSocket and gRPC, the connect, the session loop, fetching, sizing, health, metrics and the drain | |
| `voxasr-loadgen` | `voxasr-load` and `voxasr-wer`: the load generator and the word error rate harness | |
| `voxasr-mutants` | Mutation runs from a spec of hand-picked mutants, sharded and merged | |

`tools/` holds what runs off the serving path, in Python and shell: the package export, the NeMo reference fixtures, the cuda kernels' references, the word error rate sets and scoring, the end-of-turn benchmark, the client conformance suite and the image check.

`voxasr-backend-cuda` also holds a port of Inworld's Voice Isolator to our kernels, checked against Inworld's own package by `voxasr-cuda-check`'s isolator commands (`tools/isolator` holds the references). The server runs it for `/v2/listen` streams that ask for it (section 8).

## 3. The life of an audio chunk

1. **Connect.** A client connects to its protocol's endpoint. The server checks the key, that it is serving, and admission (section 4). It then makes the protocol's session and opens an engine stream in the lookahead the client asked for.
2. **The session loop.** One task per session reads the client's messages and gives each to the session, which answers with actions: send the client a message, give the engine audio or a request, or close.
3. **Audio.** The task decodes and resamples the audio to the engine's rate and queues it for the engine. The queue is bounded: while it is full, the task stops reading the client.
4. **The tick.** On each tick the engine takes every stream's new audio, computes log-mel features for the streams with a window ready, steps each lookahead group's ready streams in one batch through the encoder and greedy decoding, and turns the new tokens into text.
5. **Endpointing.** Each encoder frame is labelled with the token emitted at it, or blank. Riva's rule ends an utterance once almost every frame in the stream's stop is blank, the stop being the silence the client asked for. An end sends the utterance's final.
6. **Events.** The engine sends each stream its new text, finals and ends, and the session turns them into its protocol's messages: interim results, finals, speech started, utterance end, or turn events.

Besides an endpoint, a final comes from a finish: Deepgram's `Finalize`, OpenAI's commit, Riva's `force_eou`, Flux's `ForceEndTurn`, or a close. A finish pads the stream with silence so that its last windows and their lookahead decode, and answers with every token up to the end of that padding. A close then ends the stream; any other finish leaves it running. The padding is in the stream's timeline but not in the client's audio, so the session takes it out of every time it reports.

## 4. The engine

One thread owns the backend and runs a fixed tick. Each tick it takes new streams and every stream's input, computes features in parallel across streams, runs one batched step for each lookahead group over the streams with a window ready (at most one window per stream), then runs endpointing and sends events.

A **group** is one loaded lookahead: its own window, its own encoder graph, and its streams. Streams of different lookaheads never share a step, but they share the state memory. A client picks its lookahead when it connects, each protocol its own way ([protocols.md](protocols.md)); a client that picks none gets the server's default.

**Admission** decides at connect, before any audio is read. A server has slots (`--max-streams`) and a tick to fit its work in. At start it times each group's step on the card across batch sizes, and from then on it admits a load only while one tick's work, the host's part and every group's step, fits in the tick. The host's part is refitted as the server runs, from its own ticks over the last minute, so the host's real cost, the scorer's included, enters admission. With no `--max-streams`, the slots are what that rule allows and what the card's memory holds, the state rows after the weights and graphs; the start log names which bound set them. A connect past either limit is refused with the protocol's own error.

**Past capacity**, which a slow tick or a load admission did not refuse can cause, each step stays full and the tick's host work does not grow with the backlog: latency rises, and once the load falls back the backlog drains at the full step rate.

**Files** run as streams too, in the largest loaded group and behind live streams in a step, and admission counts each as the live streams it costs.

**The drain**: on SIGTERM readiness fails, new connects are taken for the lame-duck period and then refused, and each live stream finishes with its protocol's close.

## 5. The backend boundary

The engine reaches the model through the `Backend` trait. A backend says what it was built for, its state rows, its groups and whether it steps rows by index, and runs one step of a group: for the given members, the encoder and greedy decoding over their features, reading and writing their state. The backend owns that state.

**The cuda backend** (`voxasr-backend-cuda`) is the one the server runs. Its kernels are CUDA C++ compiled at start by NVRTC for the card the process finds, and its products run on cuBLASLt. Each lookahead's step is a CUDA graph for each bucket of batch sizes, captured at start. Every stream's state, the encoder's attention and convolution caches and the decoder's state, is one row in a slab on the card, updated in place. A stream keeps its row from its first step to its end, so the engine moves no rows. On a card with a committed table, a stream's result does not depend on the streams it is batched with, within a range of batch sizes: each product's cuBLASLt algorithm is pinned per range, from a table committed per card model, cuBLASLt version and lookahead. Elsewhere the products run cuBLASLt's own picks, the start log names them, and that is not promised. It runs the encoder in FP8 or in fp16 (section 6). With no card it runs on, the start is refused, naming why.

**The ONNX Runtime backend** (`voxasr-backend-ort`) runs the model package's fp32 graphs on ONNX Runtime's CPU provider, as the reference the cuda backend's checks and the GPU tests compare against. It steps contiguous ranges of rows from one state set into another, and the engine packs each of its steps into a range.

**The fake backend** returns scripted tokens, so every CPU test runs the real engine and server without a model.

## 6. Models

`--model` names a Hugging Face repository (pinned with `@<revision>`), a local folder holding a release or a package, or the URL of a package.

A **release** is the model maker's files in the transformers layout. The server fetches them into the cache volume, each checked against the hash Hugging Face publishes, and at start lays the weights out for its kernels. The laid-out file is cached, keyed by what it was made from, so a later start maps it at once. A **package** is what `tools/export` builds: the same model with a manifest of every file's hash, checked as each file is read.

**Precision** is `--precision auto`, `fp8` or `fp16`. Under `auto`, a release runs FP8 where its architecture's FP8 holds the accuracy rule in [benchmarks.md](benchmarks.md#the-fp8-rule), and fp16 where it does not, where the card cannot run FP8, or where calibration cannot run; a package runs the precision its manifest names. An explicit precision is never changed: where the card cannot run it, the start is refused.

**Calibration**: FP8 needs activation scales. A release with no known scales calibrates them on the card at its first start, before it is ready, on public audio the image carries or a start outside the image fetches once into the cache, and caches them. `voxasr calibrate` does the same ahead of a deploy.

A release with a **language prompt** takes each stream's language from its protocol's language field, or detects it.

## 7. Protocols

Every protocol is served on one session model. A protocol supplies its wire types, its session (in `voxasr-protocol`), where its key is carried, how it reads its parameters, and its error bodies. The server supplies the rest, the same for every protocol:

- the connect's shared steps: the key, the warmth and admission;
- one action type for every session's answers;
- one session loop over a transport, a WebSocket or a gRPC stream, with hooks where protocols differ: the idle timeout, a half-close, the drain and a message the protocol does not take;
- one file path for OpenAI's file transcription and Riva's `Recognize`.

What each endpoint takes and sends is in [protocols.md](protocols.md).

## 8. End of turn

`/v2/listen` is a stream with a turn on top. The turn starts at its first token. A pause is the client's silence by the voice detector while no token comes; once a pause has lasted long enough, the stream is due for scoring, and again while it lasts. The scorer gives the probability that the turn is over: a score at or over the eager threshold sends `EagerEndOfTurn`, and at or over the end threshold `EndOfTurn`, each after a finish so that the turn's last word is in its text. A token after an eager end resumes the turn. `eot_timeout_ms` of pause, or the client's `ForceEndTurn`, ends a turn whatever the score.

The scorer and the voice detector are traits in the engine. Their calls are batched once a tick and run beside the step, on VoxASR's own kernels on the backend's card, each model on its own CUDA stream; only the released files run there, checked by their SHA-256. Beside the fake backend they run on ONNX Runtime's CPU provider. The scorers are `silence`, which ends a turn only at its timeout, and `smart-turn`, Smart Turn on the turn's audio. The voice detector is Silero VAD, with an optional level gate that counts a voice well under the caller's own level as silence.

**The isolator.** With `--isolator-streams N` above 0, a `/v2/listen` stream may ask for isolation: the voice detector and the scorer hear its audio with the sound around the caller taken out by the Voice Isolator, and the recogniser still hears the client's audio. Each tick the engine hands the isolated streams' new audio to the isolator's own thread, which steps them as one batch on the backend's card and answers them a tick later. Its weights are fetched at start from Inworld's repository at a pinned commit, or read from `--isolator-weights`, and checked against the pin's size and SHA-256. The isolator opens before the backend sizes itself, so the backend takes the memory it leaves; it is warmed and its time a tick is timed at isolated counts up to N, with every stream in a crossfade, the most a tick holds. A start whose N does not fit the tick on that time is refused. Admission counts the isolator's time at the open isolated count as part of a tick's work, so isolated streams leave less room for others, and admits an isolated stream only under N. An isolated stream falls back to the client's audio for the rest of its life if the isolator falls too far behind it, a step fails, the thread ends, or it has no row for the stream; once fallen back it no longer counts against N or the tick. A failed step or an ended thread stops the isolator for the rest of the server's life, since a failed step may leave its state unsound: every isolated stream falls back, and a later `isolate=true` is a bad parameter.

## 9. Invariants, and what checks each

| Invariant | What checks it |
| --- | --- |
| A stream's tokens are the same whether it runs alone, batched, or while others join and leave | The engine's tests on the fake backend; the GPU tests on the cuda backend, within each range of batch sizes, on a card with a committed table |
| The tokens are the model's | The ONNX Runtime backend against NeMo's tokens on fixed audio; the cuda backend's kernels and layers against float64 readings of the fp32 graph, and its tokens against the ONNX Runtime backend's; word error rate against NeMo's ([benchmarks.md](benchmarks.md)) |
| A finish's answer holds every token before it, none twice, and every time is in the client's audio | The engine's and the protocol sessions' tests |
| A connect is refused before any audio is read; past capacity, a tick's host work does not grow with the backlog; a backend that steps by index has no row moved | The engine's and the server's tests |
| Each protocol keeps its contract | The server's tests, which pin protocols.md's rules; the sessions' tests; the client conformance suite, which drives the real Deepgram, OpenAI, LiveKit, Pipecat and Riva clients against the server on the fake backend |
| FP8 holds the accuracy rule | The word error rate cells in benchmarks.md |
| The tree stays clean | The guards, tests named `guard_`: every relative Markdown link resolves, no private address is in a tracked file, every documented command names flags the binary takes |

Unit tests, the engine on the fake backend and client conformance run in CI on CPU. The GPU tests are behind a cargo feature and run on a machine with a card.

## 10. Where the rest lives

- `voxasr serve --help`: every flag, its environment variable and its default.
- [protocols.md](protocols.md): each endpoint's fields, audio and events.
- [benchmarks.md](benchmarks.md): accuracy, capacity and start-up, with the cards, conditions and commands, the FP8 rule and the capacity protocol.
- [CONTRIBUTING.md](../CONTRIBUTING.md): the build, the checks a change passes and the GPU tests.
- [README.md](../README.md): running the container.
