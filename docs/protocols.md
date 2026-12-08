# What each endpoint takes and sends

The wire contract of each protocol VoxASR serves: the request fields it honours, ignores or refuses, the audio it takes, and what each event carries. This page changes only when a wire contract does. How the protocols share one session model is in [architecture.md's Protocols](architecture.md#7-protocols).

## 1. Every protocol

- **Audio.** Mono, at 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz; any other rate is refused at connect. Linear 16-bit PCM, G.711 mu-law and A-law. Everything is resampled to the engine's 16 kHz in the session's task.
- **The lookahead.** On every protocol but Flux (section 3) and files (section 5), a model name `voxasr-<ms>` picks the lookahead, for any lookahead the release lists and the server loaded (`--lookahead`); any other model name gets the server's default. A session asking for a lookahead the server has not loaded is refused.
- **Endpointing.** A stop the client asks for is honoured as asked, raised to the lookahead's floor (`--min-endpointing-ms`). Where the client asks for no stop it is 800 ms, raised the same way, on every protocol that endpoints. An utterance ends once 98% of the encoder frames in the last stop are blank.
- **Finishes.** A finish (Deepgram's `Finalize`, OpenAI's commit, Riva's `force_eou`, Flux's `ForceEndTurn`) answers with every token for the audio received before it, and the stream goes on. Times count the client's audio only: the padding a finish decodes is never in a reported time.
- **The idle timeout** (`--idle-timeout-ms`, by default Deepgram's `/v1/listen` close) counts from the client's last message the protocol takes, so a client that is sending is never closed for idle.
- **Keys.** With `--api-key`, each protocol's key is checked where that protocol carries it; without, any key or none is accepted.
- **Admission.** A connect the server has no room for is refused before any audio is read, with the protocol's own error.
- **Language**, on a release with a language prompt: a locale (`de-DE`) or a language (`de`) from the release's prompt dictionary, matched without case: the locale as given, then its language alone, then a bare language the dictionary holds only in locales (`zh` is `zh-CN`). Anything else is refused with the protocol's error for a bad parameter. Unset, it is the server's `--language`. On a release without a prompt, Deepgram's and OpenAI's language fields are accepted and ignored, and Riva takes only `en-US`.
- **Detected language**, under `auto`: the model names the language with a tag only after it ends a sentence, so many live finals carry none. A live final reports the last tag the model wrote in its utterance, and no stream carries a language from one utterance to the next; a client that wants a running label keeps the last one it saw. A file reports the last tag the model wrote anywhere in it.

## 2. Deepgram `/v1/listen`

- Over `ws://` and `wss://`. `Authorization: Token <key>` or `Bearer <key>`, or `Sec-WebSocket-Protocol: token, <key>`. `dg-request-id` on the 101.
- Query: `encoding` (`linear16`, `mulaw`, `alaw`), `sample_rate`, `channels=1`, `interim_results`, `endpointing`, `utterance_end_ms`, `vad_events`, `model` (any; `voxasr-<ms>` picks the lookahead) and `lookahead_ms`, which picks it too; a connect where the two disagree is refused. `channels` above 1 is refused. `punctuate`, `smart_format`, `detect_language` and unknown parameters are accepted and ignored.
- `endpointing`: unset or `true` is 800 ms, not Deepgram's documented 10 ms; a number is raised to the floor; `false` or 0 turns it off.
- `language`: the stream's language (section 1), `multi` for detection. Under `multi` the detected language (section 1), as the tag's language alone (`de`), is in a final at an endpoint, a finish or a close, in `channel.alternatives[0].languages` and each of its words' `language`; neither field is sent otherwise. A segment reports none, and its utterance's final can report a tag the model wrote in a segment before it.
- Text frames: `KeepAlive` (no reply; resets the idle timer), `Finalize`, `CloseStream`, and `Configure`, answered `ConfigureFailure` with `CONFIGURE_KEYTERMS_NOT_SUPPORTED`. An unparseable frame gets a non-fatal `Error`.
- `Results`: with `interim_results`, `is_final: false` whenever a step adds tokens, with the utterance's text so far; greedy RNNT never revises a token, so interims only grow, and they carry the final's punctuation. At an endpoint, `is_final: true, speech_final: true` with the whole utterance. An utterance longer than `--segment-ms` goes out first as `is_final: true, speech_final: false` segments. A `Finalize` is always answered by `is_final: true` with `from_finalize: true`, even with an empty transcript.
- Every `Results` carries `type`, `channel_index`, `start`, `duration`, `is_final`, `speech_final`, `channel.alternatives[0]` with `transcript`, `confidence` and `words[]` (`word`, `start`, `end`, `confidence`, `punctuated_word`), and `metadata` with `request_id` and `model_info`.
- Word times come from token frames at 80 ms resolution, a word spanning its pieces. Confidence is 1.0.
- `SpeechStarted` (with `vad_events`) at the utterance's first token, later than the speech's onset by the encoder's latency. `UtteranceEnd` (with `utterance_end_ms`) once that long has passed since the last word's end.
- `CloseStream`: the last `Results`, then `Metadata`, then close 1000. Idle: close 1011 with `NET-0001`.
- Refused at the upgrade: HTTP 400 for a bad parameter and 503 for no room, with Deepgram's error body and `dg-error`.

## 3. Deepgram Flux `/v2/listen`

Deepgram Flux's live API with end of turn, as its clients use it: Deepgram's [Flux reference](https://developers.deepgram.com/reference/speech-to-text/listen-flux), its SDKs, and Pipecat's and LiveKit's Flux services. Where Deepgram's documents leave a point open (close codes, the idle limit, a bad parameter, `dg-request-id`, the audio window, `end_of_turn_confidence` before a score, and what `ForceEndTurn` decodes), the rule below is VoxASR's.

**The connect**

- Over `ws://` and `wss://`, with section 2's keys. Served only with a voice detector (`--turn-vad`); without one, HTTP 503.
- `encoding` (`linear16`, `mulaw` or `alaw`) and `sample_rate` (section 1's rates) are required. Containers, opus and `linear32` are refused.
- `eot_threshold`: 0.5 to 1.0, default 0.7. `eager_eot_threshold`: 0.3 to 0.9 and at most `eot_threshold`; unset, no eager events are sent. `eot_timeout_ms`: 500 to 60,000, default 5,000.
- `keyterm`, repeated, is kept and echoed in `ConfigureSuccess`; nothing biases toward it. `model` is any and not read: `/v2/listen` runs the server's default lookahead. `language_hint`, `redact`, `redact_usage`, `numerals`, `profanity_filter`, `tag`, `mip_opt_out` and unknown parameters are accepted and ignored. The language is the server's.
- A bad parameter is HTTP 400 at the upgrade with an error body.
- `dg-request-id` on the upgrade, equal to `Connected.request_id`, a UUID.
- `isolate`: `true` or `false`, default `false`; VoxASR's own. With `true` the end-of-turn models hear the stream's audio through the Voice Isolator, which takes out the sound around the caller; the transcript is always of the client's audio.
  - On a server started without `--isolator-streams`, or whose isolator has stopped after a failed step or its thread ending, which is for the rest of the server's life, it is a bad parameter, HTTP 400.
  - Past the isolator's streams, or where its time no longer fits the tick, it is refused for room, HTTP 503.
  - An isolated stream's upgrade carries `voxasr-isolate: on`; a stream that is not isolated carries no such header, whatever it asked, so a client reads the header, not its request. The header means the stream started isolated: it falls back to the client's audio if the isolator falls behind or stops, with no message to the client.

**Server messages**

- Every message carries `type` and `sequence_id`, which counts every message from 0, and every one but `Error` carries `request_id`.
- `Connected`: once, first.
- `TurnInfo`, every field on every message: `event`, `turn_index`, `audio_window_start`, `audio_window_end`, `transcript` (the turn so far), `words` (each `word`, `confidence`, `start` and `end`, from token frames as on `/v1/listen`) and `end_of_turn_confidence`; `trigger` on `EndOfTurn` only (`model`, `manual` or `timeout`).
  - `audio_window_end` is the end of the last window decoded. `audio_window_start` is the start of the open turn's first word, or `audio_window_end` before a turn starts. Both are seconds of the client's audio.
  - `end_of_turn_confidence` is the scorer's latest probability for the open turn; 0 before it has scored it.
- `event`:
  - `Update`: on the first step after each 250 ms of the client's audio, through silence too, empty before a turn starts.
  - `StartOfTurn`: at the turn's first token, never empty.
  - `EagerEndOfTurn`: with `eager_eot_threshold` set, at the first score at or above it, after a finish.
  - `TurnResumed`: a token after `EagerEndOfTurn`, before any changed text; the turn goes on.
  - `EndOfTurn`: a score at or above `eot_threshold` (`trigger: model`), `eot_timeout_ms` of pause (`timeout`), or `ForceEndTurn` (`manual`), each after a finish so that the turn's last word is in it. With no `TurnResumed` since `EagerEndOfTurn`, its text is the eager text. `turn_index` goes up by one after it.
- `ConfigureSuccess`: `thresholds` (`eager_eot_threshold`, `eot_threshold`, `eot_timeout_ms`) and `keyterms`, the whole active configuration.
- `ConfigureFailure`: `code` `INVALID_CONFIGURATION` and `description`.
- `Warning`: `code` and `description`; the action is ignored and the stream stays open.
- `Error`: `code` and `description`, then a close: `UNPARSABLE_CLIENT_MESSAGE` and 1008, or `INTERNAL_SERVER_ERROR` and 1011.

**Client messages**

- Binary frames: the audio.
- `CloseStream`: the stream decodes what it has, its last `Update` goes out with no `EndOfTurn`, and the socket closes with no status code, which clients see as 1005.
- `ForceEndTurn`: ends the open turn on the audio received before it; audio after it belongs to the next turn. The `EndOfTurn` carries the latest score, and supersedes a pending eager end without `TurnResumed`. With no turn open, a `Warning` `FORCE_END_TURN_NO_ACTIVE_TURN`.
- `Configure`: `thresholds` (only the fields given change) and `keyterms` (replaces them, `[]` clears, at most 100), applied in order with the audio. A bad value gets `ConfigureFailure` and leaves the settings as they were. `language_hints`, `numerals` and `redact_usage` are accepted and ignored.
- A JSON `KeepAlive` is accepted and ignored. Any other unknown message: `Error` `UNPARSABLE_CLIENT_MESSAGE`, then close 1008.
- Idle: WebSocket pings are answered and count as activity. With no audio, message or ping for `--v2-idle-timeout-ms`, by default Deepgram's own `/v2` timeout, the stream closes 1011 with `NET-0001`.

**What clients rely on**

- Deepgram's Python SDK sends query values through `urlencode`, so a boolean arrives as `True`; no parameter VoxASR reads is a boolean.
- Its Go SDK pings every 60 s when keep-alive is on.
- Its Rust SDK fails to read a `TurnInfo` missing a required field, and reads `request_id` as a UUID and `sequence_id` as a `u32`.
- Its JS SDK reconnects unless the close is 1000, or 1005 after `CloseStream`.
- Pipecat sends `model`, `sample_rate` and `encoding=linear16`, and waits 10 s for `Connected` and 5 s for an answer to `Configure`. It matches `EndOfTurn` against the eager text ignoring case and punctuation, and never reads `end_of_turn_confidence`, `turn_index`, `trigger` or the audio window.
- LiveKit sends 16 kHz `linear16` in 50 ms chunks, always with `mip_opt_out`. It indexes each word's `confidence` directly, takes times from the audio window and the word times, and pings after 2 s idle with a 6 s liveness timeout.

## 4. OpenAI Realtime transcription

- `/v1/realtime?intent=transcription`, `model=` in the query tolerated. A bearer key or the `openai-insecure-api-key.<key>` subprotocol.
- `session.created` first. GA `session.update` (settings under `session.audio.input`) is answered `session.updated`, beta `transcription_session.update` `transcription_session.updated`: the server answers in the dialect the client used.
- Formats: `audio/pcm` at 24 kHz (another stated rate is an error at the update), `audio/pcmu`, `audio/pcma`; beta `pcm16` (a rate from section 1 if given, else 24 kHz), `g711_ulaw`, `g711_alaw`. G.711 is decoded at 8 kHz whatever rate is stated.
- `turn_detection`: `server_vad` maps `silence_duration_ms` to the stop, raised to the floor; `semantic_vad`, and `server_vad` without `silence_duration_ms`, take 800 ms; `null` leaves turns to the client's commit. Unset, it is `server_vad`, except for models named from `gpt-live-transcribe` or `gpt-realtime-whisper`, where it is `null`. A later update may change it; the new stop applies from the audio after it.
- The lookahead can be named in the query or in the first `session.update`. Appended audio is held until the first update or 1 s of audio; if that update names another loaded lookahead, the stream reopens there before any audio goes in, and a full group or an unloaded lookahead is an error and a close. Once audio is in, an update naming another lookahead is ignored without an error event.
- `language`, in either dialect, is the stream's language (section 1): at the first update, and at a later one from the next window stepped. `languages` with one code is that code, and with several is `auto`; under `auto` the detected language (section 1) is in `.completed` as `languages: [{"code": "de"}]`, an empty array where the final has none.
- `input_audio_buffer.append`; `.commit`, a finish, then `.committed` (an empty commit gets `input_audio_buffer_commit_empty`); `.clear`, answered `.cleared`, the open item ending without `.completed` and its tokens on audio before the clear dropped.
- Events: `input_audio_buffer.speech_started` and `.speech_stopped` only while `server_vad` or `semantic_vad` is on, at an item's first token and at its endpoint; `conversation.item.input_audio_transcription.delta` per step with new tokens, and `.completed` per utterance, with one `item_id` from start to completion.
- Errors are `error` events, sent only where the session cannot do what was asked, and the session stays open where it can go on. Binary frames are dropped.
- Idle: the stream finishes as a close does, then the socket closes 1000.

## 5. OpenAI file transcription

- `POST /v1/audio/transcriptions`, multipart: `file`, `model` (any; `voxasr-<ms>` is not read, the file runs in the largest loaded lookahead), `language` or `languages` (as section 4 reads them), `prompt` and `chunking_strategy` (ignored), `response_format` `json`, `text` or `verbose_json`, and `stream`.
- `stream=true` answers with SSE `transcript.text.delta` events, then `transcript.text.done`.
- The file: a RIFF/WAVE header is read and wins over the part's type (16-bit PCM, or 8-bit G.711 mu-law or A-law, mono, a rate from section 1). Raw audio is taken only when the part's type says what it is: `audio/pcm;rate=<hz>` (16-bit little-endian, mono), `audio/pcmu` or `audio/pcma` at 8 kHz. Anything else is 400, naming what is accepted.
- Size: up to `--max-file-mb`, by default OpenAI's own limit. A larger body is refused with 413 `file_too_large` as it arrives.
- A file runs with endpointing off and ends with one close: its text is that close's final. `verbose_json` cuts segments where two words are at least the lookahead's floor apart, never inside a word, with word times as section 2's. Its `language`: under `auto` the detected language (`de`), the last tag in the file (section 1), or an empty string where it has none; else the code asked, and where none is, `en` on a release without a prompt, and the server's `--language` on one with a prompt. Under `auto` the `json` response gains `languages: [{"code": "de"}]`, an empty array where the file has no tag.
- No room, or a draining server past its lame-duck period: 503 with OpenAI's error body and `Retry-After: 1`. A file still running at the drain timeout gets the same 503 (or an SSE error block), never text cut short.

## 6. NVIDIA Riva gRPC

Riva's speech recognition API, `nvidia.riva.asr.RivaSpeechRecognition` from nvidia-riva/common's protos, vendored with their licence. A client written for Riva or Speech NIM switches by address alone.

- On `--grpc-port`, by default the port Riva uses, on `--host`; 0 turns it off. With `--tls-cert` and `--tls-key`, gRPC over TLS. Keys: the `authorization: Bearer <key>` metadata.
- `StreamingRecognize`: the first message carries `StreamingRecognitionConfig`, the rest `audio_content`.
  - `encoding` `LINEAR_PCM`, `MULAW` or `ALAW`, and `sample_rate_hertz` one of section 1's rates.
  - `language_code`: `en-US` on a release without a language prompt; on one with a prompt, the stream's language (section 1). A `voxasr-<ms>` `model` picks the lookahead.
  - `interim_results`, `enable_word_time_offsets` and `enable_automatic_punctuation` are read.
  - Unset fields: `ENCODING_UNSPECIFIED` is `LINEAR_PCM`, an `audio_channel_count` of 0 is 1, an empty `language_code` is `en-US` or the server's language. A `sample_rate_hertz` of 0 is `INVALID_ARGUMENT`.
  - `endpointing_config.stop_history`, in milliseconds, is the stop, raised to the floor; unset, 800 ms. Riva's other endpointing fields are accepted and ignored.
  - `runtime_config`'s `force_eou` set to `true` is a finish: a final for the audio so far, the stream going on.
  - The client's half-close finishes the stream as a close does.
  - A second config is `INVALID_ARGUMENT`.
- `Recognize`: a whole file in one request and one `RecognizeResponse`, run as section 5 runs a file. A WAV's RIFF header wins over the config, so an unspecified encoding and rate take the header's.
- `GetRivaSpeechRecognitionConfig`: the loaded lookaheads, as models, and on a release with a prompt the dictionary's full locales.
- Responses: one result a response and one alternative a result, with `alternatives[0].transcript`, `is_final`, `stability` and `audio_processed`; a request's `id` comes back in its responses.
  - An interim carries the utterance so far, its `stability` 1.0; a final's `stability` is 0, the proto's "not set". `confidence` is 0.
  - `audio_processed` is the client's audio stepped so far, in seconds.
  - Word times come on finals only. A final at an endpoint or the stream's end goes out when it has words; a `force_eou`'s always does.
  - Under detection, the detected locale (section 1) is in `SpeechRecognitionAlternative.language_code` and `WordInfo.language_code`.
  - Without `enable_automatic_punctuation`, the model's punctuation is taken out of the transcript and words, their case kept.
- An encoding, rate, channel count or language the server does not take is `INVALID_ARGUMENT`, naming it. Any other field it does not use is accepted and ignored.
- No room: `RESOURCE_EXHAUSTED` before any audio is read. Draining, or still warming: `UNAVAILABLE`.
- Idle: the stream finishes as its half-close does, then ends with OK.
