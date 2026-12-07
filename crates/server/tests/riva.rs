//! Riva's gRPC API on the fake backend over a real socket, one test for each of
//! its rules, as tests/server.rs holds `/v1/listen`'s.
#![cfg(feature = "fake")]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tonic::transport::{Channel, Endpoint, Uri};
use tonic::{Code, Request, Status};
use voxasr_riva::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;
use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
use voxasr_riva::asr::{
    EndpointingConfig, RecognitionConfig, RecognizeRequest, RivaSpeechRecognitionConfigRequest,
    StreamingRecognitionConfig, StreamingRecognitionResult, StreamingRecognizeRequest,
    StreamingRecognizeResponse,
};
use voxasr_riva::{AudioEncoding, RequestId};
use voxasr_server::{Device, FakeDevice, Floors, Holds, Options, Server, Source};

type Client = RivaSpeechRecognitionClient<Channel>;

fn options(dir: &std::path::Path) -> Options {
    Options {
        model: Source::Dir(dir.to_owned()),
        cache: dir.join("cache"),
        lookaheads: vec![],
        max_streams: Some(4),
        tick_rule: true,
        cores: 8,
        spare_rows: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        grpc: Some("127.0.0.1:0".parse().unwrap()),
        precision: None,
        tls: None,
        api_keys: vec![],
        device: Device::Fake(FakeDevice {
            warm_up: Duration::ZERO,
            fp8: true,
            ..Default::default()
        }),
        tick: Duration::from_millis(20),
        idle_timeout: Duration::from_secs(10),
        lame_duck: Duration::ZERO,
        drain_timeout: Duration::from_secs(30),
        segment: Duration::from_secs(10),
        min_endpointing: Some(Floors::Every(Duration::ZERO)),
        word_hold: Holds::Every(0),
        cache_lock_timeout: Duration::from_secs(60),
        max_step_runs: 4,
        max_step_rows: Some(256),
        calibration_audio: None,
        max_file_bytes: 25 << 20,
        language: None,
        isolator: Default::default(),
        turns: Default::default(),
    }
}

async fn start(edit: impl FnOnce(&mut Options)) -> (Server, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    edit(&mut o);
    (Server::start(o).await.unwrap(), dir)
}

async fn client(addr: SocketAddr) -> Client {
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    RivaSpeechRecognitionClient::new(channel)
}

/// `seconds` of a 440 Hz tone then as long of silence, 16 kHz linear16; the
/// fake emits a token on every frame with sound.
fn tone_then_silence(seconds: f32) -> Vec<u8> {
    let n = (16_000.0 * seconds) as usize;
    (0..2 * n)
        .flat_map(|i| {
            let x = if i < n {
                0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin()
            } else {
                0.0
            };
            ((x * 32767.0) as i16).to_le_bytes()
        })
        .collect()
}

fn silence(seconds: f32) -> Vec<u8> {
    vec![0u8; (32_000.0 * seconds) as usize]
}

fn config(set: impl FnOnce(&mut RecognitionConfig)) -> StreamingRecognizeRequest {
    let mut c = RecognitionConfig {
        encoding: AudioEncoding::LinearPcm.into(),
        sample_rate_hertz: 16_000,
        language_code: "en-US".into(),
        ..Default::default()
    };
    set(&mut c);
    StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::StreamingConfig(
            StreamingRecognitionConfig {
                config: Some(c),
                interim_results: true,
            },
        )),
        ..Default::default()
    }
}

fn audio(bytes: &[u8]) -> StreamingRecognizeRequest {
    StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::AudioContent(bytes.to_vec())),
        ..Default::default()
    }
}

fn force_eou() -> StreamingRecognizeRequest {
    StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::AudioContent(Vec::new())),
        runtime_config: [("force_eou".to_owned(), "true".to_owned())].into(),
        ..Default::default()
    }
}

/// `first`, then `bytes` in 20 ms messages, then the half-close: every
/// response, or the status the stream ended with.
async fn stream(
    client: &mut Client,
    first: StreamingRecognizeRequest,
    bytes: &[u8],
) -> Result<Vec<StreamingRecognizeResponse>, Status> {
    let mut requests = vec![first];
    requests.extend(bytes.chunks(640).map(audio));
    let mut answers = client
        .streaming_recognize(futures_util::stream::iter(requests))
        .await?
        .into_inner();
    let mut out = Vec::new();
    while let Some(a) = answers.message().await? {
        out.push(a);
    }
    Ok(out)
}

/// A stream whose requests the test sends as it goes: its sender and its
/// responses.
async fn open(
    client: &mut Client,
    first: StreamingRecognizeRequest,
) -> Result<
    (
        mpsc::Sender<StreamingRecognizeRequest>,
        tonic::Streaming<StreamingRecognizeResponse>,
    ),
    Status,
> {
    let (tx, rx) = mpsc::channel(64);
    tx.send(first).await.unwrap();
    let requests =
        futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|m| (m, rx)) });
    let answers = client.streaming_recognize(requests).await?.into_inner();
    Ok((tx, answers))
}

/// The next final, waiting up to `limit`.
async fn next_final(
    answers: &mut tonic::Streaming<StreamingRecognizeResponse>,
    limit: Duration,
) -> Option<StreamingRecognitionResult> {
    tokio::time::timeout(limit, async {
        while let Some(a) = answers.message().await.unwrap() {
            if let Some(r) = a.results.into_iter().find(|r| r.is_final) {
                return Some(r);
            }
        }
        None
    })
    .await
    .ok()
    .flatten()
}

fn results(answers: &[StreamingRecognizeResponse]) -> Vec<&StreamingRecognitionResult> {
    answers.iter().flat_map(|a| &a.results).collect()
}

fn finals(answers: &[StreamingRecognizeResponse]) -> Vec<String> {
    results(answers)
        .into_iter()
        .filter(|r| r.is_final)
        .map(|r| r.alternatives[0].transcript.clone())
        .collect()
}

fn refused<T: std::fmt::Debug>(got: Result<T, Status>, code: Code, naming: &str) {
    let status = got.expect_err("refused");
    assert_eq!(status.code(), code, "{status:?}");
    assert!(
        status.message().contains(naming),
        "{naming:?} in {status:?}"
    );
}

async fn get(addr: SocketAddr, path: &str) -> String {
    let mut tcp = TcpStream::connect(addr).await.unwrap();
    tcp.write_all(
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .unwrap();
    let mut raw = String::new();
    tcp.read_to_string(&mut raw).await.unwrap();
    raw.split_once("\r\n\r\n").unwrap().1.to_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stream_gets_interims_and_finals_and_ends_ok_at_the_half_close() {
    let (server, _dir) = start(|_| {}).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let answers = stream(&mut c, config(|_| {}), &tone_then_silence(1.0))
        .await
        .unwrap();
    let all = results(&answers);
    assert!(all.iter().any(|r| !r.is_final), "interims: {answers:?}");
    let f = finals(&answers);
    assert!(!f.is_empty() && f.iter().all(|t| !t.is_empty()), "{f:?}");
    assert!(
        all.iter().all(|r| r.alternatives.len() == 1),
        "one alternative: {answers:?}"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_argument_names_the_field_and_each_unset_field_has_its_meaning() {
    let (server, _dir) = start(|_| {}).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let sound = tone_then_silence(0.5);
    for (set, field) in [
        (
            Box::new(|c: &mut RecognitionConfig| c.encoding = AudioEncoding::Flac.into())
                as Box<dyn Fn(&mut RecognitionConfig)>,
            "encoding",
        ),
        (Box::new(|c| c.sample_rate_hertz = 0), "sample_rate_hertz"),
        (Box::new(|c| c.sample_rate_hertz = 44), "sample_rate_hertz"),
        (
            Box::new(|c| c.audio_channel_count = 2),
            "audio_channel_count",
        ),
        (
            Box::new(|c| c.language_code = "fr-FR".into()),
            "language_code",
        ),
        (Box::new(|c| c.model = "voxasr-1120".into()), "model"),
    ] {
        refused(
            stream(&mut c, config(|c| set(c)), &sound).await,
            Code::InvalidArgument,
            field,
        );
    }
    // Audio before the config, and a second config.
    refused(
        stream(&mut c, audio(&sound), &sound).await,
        Code::InvalidArgument,
        "streaming_config",
    );
    let mut twice = vec![config(|_| {}), config(|_| {})];
    twice.extend(sound.chunks(640).map(audio));
    let got = async {
        let mut a = c
            .streaming_recognize(futures_util::stream::iter(twice))
            .await?
            .into_inner();
        while a.message().await?.is_some() {}
        Ok::<_, Status>(())
    }
    .await;
    refused(got, Code::InvalidArgument, "streaming_config");
    // Unset: ENCODING_UNSPECIFIED is LINEAR_PCM, 0 channels is 1, and an
    // empty language en-US.
    let unset = config(|c| {
        c.encoding = AudioEncoding::EncodingUnspecified.into();
        c.audio_channel_count = 0;
        c.language_code = String::new();
    });
    let answers = stream(&mut c, unset, &tone_then_silence(1.0))
        .await
        .unwrap();
    assert!(!finals(&answers).is_empty(), "{answers:?}");
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_full_server_refuses_before_any_audio_is_read_and_a_draining_one_is_unavailable() {
    let (server, _dir) = start(|o| {
        o.max_streams = Some(1);
        o.drain_timeout = Duration::from_millis(500);
    })
    .await;
    let addr = server.grpc_addr().unwrap();
    let mut c = client(addr).await;
    let (held, mut held_answers) = open(&mut c, config(|_| {})).await.unwrap();
    // The config alone: the refusal comes with no audio sent.
    let (_tx, rx) = mpsc::channel::<StreamingRecognizeRequest>(1);
    let _ = _tx.send(config(|_| {})).await;
    let requests =
        futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|m| (m, rx)) });
    let got = tokio::time::timeout(Duration::from_secs(5), async {
        let mut a = c.streaming_recognize(requests).await?.into_inner();
        a.message().await
    })
    .await
    .expect("answered before any audio");
    refused(got, Code::ResourceExhausted, "");
    held.send(audio(&tone_then_silence(0.5))).await.unwrap();
    let started = std::time::Instant::now();
    let drain = tokio::spawn(server.drain());
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut late = client(addr).await;
    refused(
        stream(&mut late, config(|_| {}), &silence(0.2)).await,
        Code::Unavailable,
        "",
    );
    // The held stream, still open, is closed at the drain timeout as its
    // half-close would: its last final, then OK, and the drain ends then,
    // not at the 10 s grace a stream left open waits out.
    let mut last = None;
    while let Some(a) = held_answers.message().await.unwrap() {
        last = a.results.into_iter().last();
    }
    let ended = started.elapsed();
    assert!(
        Duration::from_millis(500) <= ended && ended < Duration::from_secs(5),
        "closed at the drain timeout: {ended:?}"
    );
    assert!(last.is_some_and(|r| r.is_final), "the last result a final");
    tokio::time::timeout(Duration::from_secs(5), drain)
        .await
        .expect("the drain ends with the stream")
        .unwrap();
    drop(held);
}

#[tokio::test(flavor = "multi_thread")]
async fn before_the_engines_are_warm_a_stream_is_unavailable() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let mut c = client(starting.grpc_addr().unwrap()).await;
    refused(
        stream(&mut c, config(|_| {}), &silence(0.2)).await,
        Code::Unavailable,
        "warming up",
    );
    let server = starting.ready().await.unwrap();
    stream(&mut c, config(|_| {}), &silence(0.2)).await.unwrap();
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn with_keys_a_stream_needs_its_bearer_key() {
    let (server, _dir) = start(|o| o.api_keys = vec!["k1".into()]).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let sound = tone_then_silence(0.5);
    for given in [None, Some("Bearer k2"), Some("k1"), Some("Token k1")] {
        let mut requests = vec![config(|_| {})];
        requests.extend(sound.chunks(640).map(audio));
        let mut req = Request::new(futures_util::stream::iter(requests));
        if let Some(v) = given {
            req.metadata_mut()
                .insert("authorization", v.parse().unwrap());
        }
        refused(
            c.streaming_recognize(req).await.map(|_| ()),
            Code::Unauthenticated,
            "",
        );
    }
    let mut requests = vec![config(|_| {})];
    requests.extend(sound.chunks(640).map(audio));
    let mut req = Request::new(futures_util::stream::iter(requests));
    req.metadata_mut()
        .insert("authorization", "Bearer k1".parse().unwrap());
    let mut a = c.streaming_recognize(req).await.unwrap().into_inner();
    while a.message().await.unwrap().is_some() {}
    let mut file = Request::new(RecognizeRequest {
        config: Some(RecognitionConfig {
            sample_rate_hertz: 16_000,
            ..Default::default()
        }),
        audio: sound.clone(),
        id: None,
    });
    file.metadata_mut()
        .insert("authorization", "Bearer k2".parse().unwrap());
    refused(c.recognize(file).await, Code::Unauthenticated, "");
    server.drain().await;
}

/// With a 400 ms floor, five frames, two tones 0.5 s apart are one
/// utterance, which a stop of 100 ms, two frames, splits.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_history_below_the_floor_is_raised_to_it() {
    let (server, _dir) =
        start(|o| o.min_endpointing = Some(Floors::Every(Duration::from_millis(400)))).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let tone = &tone_then_silence(0.5)[..16_000];
    let sound = [tone, &silence(0.5), tone, &silence(2.0)].concat();
    let first = config(|c| {
        c.endpointing_config = Some(EndpointingConfig {
            stop_history: Some(100),
            ..Default::default()
        });
    });
    let (tx, mut answers) = open(&mut c, first).await.unwrap();
    for chunk in sound.chunks(640) {
        tx.send(audio(chunk)).await.unwrap();
    }
    let first_final = next_final(&mut answers, Duration::from_secs(10)).await;
    assert!(
        first_final.is_some(),
        "a final at the long silence, before the half-close"
    );
    drop(tx);
    let mut rest = Vec::new();
    while let Some(a) = answers.message().await.unwrap() {
        rest.push(a);
    }
    assert!(
        finals(&rest).is_empty(),
        "one utterance across the 0.5 s gap: {rest:?}"
    );
    server.drain().await;
}

/// The finals of two tones `gap` seconds apart then 3 s of silence, on
/// `model`, the stream setting `stop_history` or not.
async fn utterances(
    server: &Server,
    model: &str,
    stop_history: Option<i32>,
    gap: f32,
) -> Vec<String> {
    let mut c = client(server.grpc_addr().unwrap()).await;
    let tone = &tone_then_silence(0.5)[..16_000];
    let sound = [tone, &silence(gap), tone, &silence(3.0)].concat();
    let first = config(|c| {
        c.model = model.into();
        c.endpointing_config = stop_history.map(|ms| EndpointingConfig {
            stop_history: Some(ms),
            ..Default::default()
        });
    });
    finals(&stream(&mut c, first, &sound).await.unwrap())
}

/// An end falls on a frame: on the fake at 80 ms, a 1.0 s gap between two tones
/// holds 9 blank frames and a 1.08 s gap 10. A stop of 800 ms, 10 frames, ends
/// nothing in the first and the first tone's utterance in the second; 720 ms
/// ends it in both and 880 ms in neither. Under a 400 ms floor a stream that
/// sets no stop_history gives what 800 gives.
#[tokio::test(flavor = "multi_thread")]
async fn an_unset_stop_history_is_800_ms_above_a_lower_floor() {
    let (server, _dir) = start(|o| {
        o.lookaheads = vec![80, 160];
        o.min_endpointing = Some(Floors::Every(Duration::from_millis(400)));
    })
    .await;
    for (gap, n, below, above) in [(1.0, 1, 2, 1), (1.08, 2, 2, 1)] {
        let at = |ms| utterances(&server, "voxasr-80", ms, gap);
        let set = at(Some(800)).await;
        assert_eq!(set.len(), n, "set 800 at a {gap} s gap: {set:?}");
        assert_eq!(at(Some(720)).await.len(), below, "set 720 at a {gap} s gap");
        assert_eq!(at(Some(880)).await.len(), above, "set 880 at a {gap} s gap");
        assert_eq!(
            at(None).await,
            set,
            "stop_history unset gives what a set 800 ms gives at a {gap} s gap"
        );
    }
    server.drain().await;
}

/// A floor above 800 ms raises the unset stop to it: with a 1,200 ms floor,
/// 15 frames, two tones 1.3 s apart, which 800 ms splits, are one utterance.
#[tokio::test(flavor = "multi_thread")]
async fn a_floor_above_800_ms_raises_an_unset_stop_history() {
    let (server, _dir) =
        start(|o| o.min_endpointing = Some(Floors::Every(Duration::from_millis(1200)))).await;
    let got = utterances(&server, "", None, 1.3).await;
    assert_eq!(
        got.len(),
        1,
        "stop_history unset, the floor 1,200 ms: {got:?}"
    );
    let got = utterances(&server, "", None, 1.6).await;
    assert_eq!(
        got.len(),
        2,
        "stop_history unset, the floor 1,200 ms, gap 1.6 s: {got:?}"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn force_eou_is_answered_with_a_final_and_the_stream_goes_on() {
    let (server, _dir) = start(|_| {}).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let (tx, mut answers) = open(&mut c, config(|_| {})).await.unwrap();
    let tone = &tone_then_silence(0.5)[..16_000];
    for chunk in tone.chunks(640) {
        tx.send(audio(chunk)).await.unwrap();
    }
    tx.send(force_eou()).await.unwrap();
    let f = next_final(&mut answers, Duration::from_secs(10)).await;
    assert!(
        f.is_some_and(|r| !r.alternatives[0].transcript.is_empty()),
        "the finish's final"
    );
    for chunk in tone.chunks(640) {
        tx.send(audio(chunk)).await.unwrap();
    }
    drop(tx);
    let mut rest = Vec::new();
    while let Some(a) = answers.message().await.unwrap() {
        rest.push(a);
    }
    assert!(!finals(&rest).is_empty(), "the audio after it: {rest:?}");
    server.drain().await;
}

/// No transcript or word opens with punctuation alone (the engine's
/// `Text::has_letter`): at 560 ms the fake's "?" after a tone comes after the
/// endpoint's final, and is dropped, punctuated or not, streamed or recognized.
#[tokio::test(flavor = "multi_thread")]
async fn no_transcript_or_word_opens_with_punctuation_alone() {
    let (server, _dir) = start(|o| {
        o.lookaheads = vec![560];
        o.max_streams = Some(64);
    })
    .await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    // Each tone and its two seconds of silence: the "?" comes in the
    // second window without sound.
    let tone = [tone_then_silence(1.0), silence(1.0)].concat();
    let sound = [&tone[..], &tone[..]].concat();
    let whole = |alt: &voxasr_riva::asr::SpeechRecognitionAlternative, ctx: &str| {
        let t = &alt.transcript;
        assert!(
            t.is_empty() || t.starts_with(char::is_alphanumeric),
            "{t:?}: {ctx}"
        );
        for w in &alt.words {
            assert!(
                w.word.chars().any(char::is_alphanumeric),
                "{:?}: {ctx}",
                w.word
            );
        }
    };
    for punctuation in [true, false] {
        let first = config(|c| {
            c.enable_automatic_punctuation = punctuation;
            c.enable_word_time_offsets = true;
            c.endpointing_config = Some(EndpointingConfig {
                stop_history: Some(10),
                ..Default::default()
            });
        });
        let answers = stream(&mut c, first, &sound).await.unwrap();
        let ctx = format!("streamed, punctuation {punctuation}: {answers:#?}");
        assert!(
            finals(&answers).iter().filter(|t| !t.is_empty()).count() >= 2,
            "a final for each tone: {ctx}"
        );
        for r in results(&answers) {
            whole(&r.alternatives[0], &ctx);
        }
        let file = c
            .recognize(RecognizeRequest {
                config: Some(RecognitionConfig {
                    sample_rate_hertz: 16_000,
                    enable_automatic_punctuation: punctuation,
                    enable_word_time_offsets: true,
                    ..Default::default()
                }),
                audio: sound.clone(),
                id: None,
            })
            .await
            .unwrap()
            .into_inner();
        let ctx = format!("recognized, punctuation {punctuation}: {file:#?}");
        assert!(!file.results.is_empty(), "{ctx}");
        for r in &file.results {
            whole(&r.alternatives[0], &ctx);
        }
    }
    server.drain().await;
}

/// A recognized file never opens with punctuation alone (the engine's
/// `Text::has_letter`), punctuated or not: the package's fake opens the file's
/// stream with ".", which goes, so no transcript opens with it and no word
/// lacks a letter or digit.
#[tokio::test(flavor = "multi_thread")]
async fn a_recognized_file_opens_with_no_punctuation_alone() {
    let (server, _dir) = start(|o| {
        let Source::Dir(d) = &o.model else {
            unreachable!("a package folder")
        };
        voxasr_server::fake::write_punctuation_first_package(d).unwrap();
    })
    .await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let sound = tone_then_silence(1.0);
    let mut wrong = Vec::new();
    for punctuation in [true, false] {
        let file = c
            .recognize(RecognizeRequest {
                config: Some(RecognitionConfig {
                    sample_rate_hertz: 16_000,
                    enable_automatic_punctuation: punctuation,
                    enable_word_time_offsets: true,
                    ..Default::default()
                }),
                audio: sound.clone(),
                id: None,
            })
            .await
            .unwrap()
            .into_inner();
        let ctx = format!("punctuation {punctuation}: {file:#?}");
        assert!(!file.results.is_empty(), "{ctx}");
        let alt = &file.results[0].alternatives[0];
        if !alt.transcript.starts_with("hello") {
            wrong.push(format!("transcript {:?}: {ctx}", alt.transcript));
        }
        for r in &file.results {
            for w in &r.alternatives[0].words {
                if !w.word.chars().any(char::is_alphanumeric) {
                    wrong.push(format!("word {:?}: {ctx}", w.word));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    server.drain().await;
}

/// The stream's lookahead by the metric of streams open in each group,
/// while it is open.
async fn lookahead_of(server: &Server, model: &str) -> Vec<String> {
    let mut c = client(server.grpc_addr().unwrap()).await;
    let (tx, _answers) = open(&mut c, config(|c| c.model = model.into()))
        .await
        .unwrap();
    tx.send(audio(&silence(0.2))).await.unwrap();
    let mut open_in = Vec::new();
    for _ in 0..100 {
        let m = get(server.addr(), "/metrics").await;
        open_in = m
            .lines()
            .filter(|l| l.starts_with("voxasr_streams{") && l.ends_with(" 1"))
            .map(str::to_owned)
            .collect();
        if !open_in.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    open_in
}

#[tokio::test(flavor = "multi_thread")]
async fn a_voxasr_model_picks_the_lookahead_and_another_name_the_default() {
    let (server, _dir) = start(|o| o.lookaheads = vec![160, 560]).await;
    assert_eq!(
        lookahead_of(&server, "voxasr-560").await,
        [r#"voxasr_streams{lookahead_ms="560"} 1"#]
    );
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        lookahead_of(&server, "nemotron").await,
        [r#"voxasr_streams{lookahead_ms="160"} 1"#]
    );
    server.drain().await;
}

/// A model naming a lookahead the server has not loaded is the client's
/// mistake, named with the models this server runs.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_naming_a_lookahead_not_loaded_is_invalid_and_names_the_loaded_ones() {
    let (server, _dir) = start(|_| {}).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    refused(
        stream(
            &mut c,
            config(|c| c.model = "voxasr-560".into()),
            &silence(0.2),
        )
        .await,
        Code::InvalidArgument,
        "model: the 560 ms lookahead is not loaded here; this server runs voxasr-160",
    );
    server.drain().await;
}

/// A `Recognize` is a Riva session: while its file runs, the session is counted
/// under riva.
#[tokio::test(flavor = "multi_thread")]
async fn a_recognize_is_counted_as_a_riva_session_while_it_runs() {
    let (server, _dir) = start(|o| o.max_streams = Some(64)).await;
    let c = client(server.grpc_addr().unwrap()).await;
    let mut running = c.clone();
    let file = tokio::spawn(async move {
        running
            .recognize(RecognizeRequest {
                config: Some(RecognitionConfig {
                    sample_rate_hertz: 16_000,
                    ..Default::default()
                }),
                audio: tone_then_silence(15.0),
                id: None,
            })
            .await
    });
    let t0 = std::time::Instant::now();
    let open = loop {
        let m = get(server.addr(), "/metrics").await;
        let open: Vec<String> = m
            .lines()
            .filter(|l| l.starts_with("voxasr_sessions{") && !l.ends_with(" 0"))
            .map(str::to_string)
            .collect();
        if !open.is_empty() || file.is_finished() || t0.elapsed() > Duration::from_secs(10) {
            break open;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(open, [r#"voxasr_sessions{protocol="riva"} 1"#]);
    file.await.unwrap().unwrap();
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn word_times_come_on_finals_only_and_only_when_asked() {
    let (server, _dir) = start(|_| {}).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let sound = tone_then_silence(1.0);
    let answers = stream(
        &mut c,
        config(|c| c.enable_word_time_offsets = true),
        &sound,
    )
    .await
    .unwrap();
    let all = results(&answers);
    assert!(
        all.iter()
            .filter(|r| !r.is_final)
            .all(|r| r.alternatives[0].words.is_empty()),
        "{answers:?}"
    );
    let words: Vec<_> = all
        .iter()
        .filter(|r| r.is_final)
        .flat_map(|r| &r.alternatives[0].words)
        .collect();
    assert!(!words.is_empty(), "{answers:?}");
    assert!(
        words
            .iter()
            .all(|w| 0 <= w.start_time && w.start_time < w.end_time && w.end_time <= 2_000),
        "{words:?}"
    );
    let untimed = stream(&mut c, config(|_| {}), &sound).await.unwrap();
    assert!(
        results(&untimed)
            .iter()
            .all(|r| r.alternatives[0].words.is_empty()),
        "{untimed:?}"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_streams_id_comes_back_in_its_responses() {
    let (server, _dir) = start(|_| {}).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let id = RequestId {
        value: "call-42".into(),
    };
    let first = StreamingRecognizeRequest {
        id: Some(id.clone()),
        ..config(|_| {})
    };
    let answers = stream(&mut c, first, &tone_then_silence(1.0))
        .await
        .unwrap();
    assert!(!answers.is_empty());
    assert!(
        answers.iter().all(|a| a.id.as_ref() == Some(&id)),
        "{answers:?}"
    );
    server.drain().await;
}

fn wav(rate: u32, pcm: &[u8]) -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(pcm);
    w
}

#[tokio::test(flavor = "multi_thread")]
async fn recognize_runs_a_file_and_a_wav_header_wins_over_the_config() {
    // Room for a file while the one before it frees its group at its tick's end.
    let (server, _dir) = start(|o| o.max_streams = Some(64)).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let pcm = tone_then_silence(1.0);
    let recognize = |config: RecognitionConfig, audio: Vec<u8>| RecognizeRequest {
        config: Some(config),
        audio,
        id: Some(RequestId {
            value: "file-1".into(),
        }),
    };
    let raw = c
        .recognize(recognize(
            RecognitionConfig {
                sample_rate_hertz: 16_000,
                enable_word_time_offsets: true,
                ..Default::default()
            },
            pcm.clone(),
        ))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(raw.id.as_ref().map(|i| i.value.as_str()), Some("file-1"));
    assert_eq!(raw.results.len(), 1, "{raw:?}");
    let alt = &raw.results[0].alternatives[0];
    assert!(
        !alt.transcript.is_empty() && !alt.words.is_empty(),
        "{raw:?}"
    );
    assert!(
        (raw.results[0].audio_processed - 2.0).abs() < 0.01,
        "{raw:?}"
    );
    // The header says 16 kHz where the config says 8 kHz, and unset: it wins.
    for config in [
        RecognitionConfig {
            sample_rate_hertz: 8_000,
            encoding: AudioEncoding::Mulaw.into(),
            ..Default::default()
        },
        RecognitionConfig::default(),
    ] {
        let from_wav = c
            .recognize(recognize(config, wav(16_000, &pcm)))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(
            from_wav.results[0].alternatives[0].transcript, alt.transcript,
            "{from_wav:?}"
        );
    }
    // Raw audio with no rate cannot be read.
    refused(
        c.recognize(recognize(RecognitionConfig::default(), pcm.clone()))
            .await,
        Code::InvalidArgument,
        "sample_rate_hertz",
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_config_lists_the_loaded_lookaheads_as_models() {
    let (server, _dir) = start(|o| o.lookaheads = vec![160, 560]).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let got = c
        .get_riva_speech_recognition_config(RivaSpeechRecognitionConfigRequest::default())
        .await
        .unwrap()
        .into_inner();
    let names: Vec<_> = got
        .model_config
        .iter()
        .map(|m| m.model_name.as_str())
        .collect();
    assert_eq!(names, ["voxasr-160", "voxasr-560"]);
    assert!(
        got.model_config
            .iter()
            .all(|m| m.parameters.get("language_code").map(String::as_str) == Some("en-US")),
        "{got:?}"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn grpc_runs_over_tls_with_the_http_ports_certificate() {
    let dir = tempfile::tempdir().unwrap();
    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    let (cert_pem, key_pem) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
    std::fs::write(&cert_pem, cert.pem()).unwrap();
    std::fs::write(&key_pem, signing_key.serialize_pem()).unwrap();
    let (server, _pkg) = start(|o| o.tls = Some((cert_pem, key_pem))).await;
    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert.der().clone()).unwrap();
    let mut tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    tls.alpn_protocols = vec![b"h2".to_vec()];
    let (tls, addr) = (Arc::new(tls), server.grpc_addr().unwrap());
    let connector = tower::service_fn(move |_: Uri| {
        let tls = tls.clone();
        async move {
            let tcp = TcpStream::connect(addr).await?;
            let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            let io = tokio_rustls::TlsConnector::from(tls)
                .connect(name, tcp)
                .await?;
            Ok::<_, std::io::Error>(hyper_util::rt::TokioIo::new(io))
        }
    });
    let channel = Endpoint::from_static("https://localhost")
        .connect_with_connector(connector)
        .await
        .unwrap();
    let mut c = RivaSpeechRecognitionClient::new(channel);
    let answers = stream(&mut c, config(|_| {}), &tone_then_silence(1.0))
        .await
        .unwrap();
    assert!(!finals(&answers).is_empty(), "{answers:?}");
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_grpc_address_there_is_no_grpc_listener() {
    let (server, _dir) = start(|o| o.grpc = None).await;
    assert_eq!(server.grpc_addr(), None);
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn refusals_are_counted_by_reason() {
    let (server, _dir) = start(|o| o.api_keys = vec!["k1".into()]).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let _ = stream(&mut c, config(|_| {}), &silence(0.1)).await;
    let m = get(server.addr(), "/metrics").await;
    assert!(
        m.contains(r#"voxasr_refused_connects_total{reason="unauthorized"} 1"#),
        "{m}"
    );
    server.drain().await;
}

/// A stream's requests are activity, and its idle timeout finishes it as its
/// half-close would: audio every 100 ms holds a stream open past the 400 ms
/// timeout, and once it stops the stream ends OK with its last final, the
/// client's side still open.
#[tokio::test(flavor = "multi_thread")]
async fn requests_hold_a_stream_open_and_its_idle_timeout_ends_it_as_a_half_close_does() {
    let (server, _dir) = start(|o| o.idle_timeout = Duration::from_millis(400)).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let (tx, mut answers) = open(&mut c, config(|_| {})).await.unwrap();
    let mut last = std::time::Instant::now();
    // 1.2 s of audio, 100 ms a request.
    for chunk in tone_then_silence(0.6).chunks(3_200) {
        tx.send(audio(chunk)).await.unwrap();
        last = std::time::Instant::now();
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let got = tokio::time::timeout(Duration::from_secs(5), async {
        let mut got = Vec::new();
        while let Some(a) = answers.message().await.unwrap() {
            got.push(a);
        }
        got
    })
    .await
    .expect("ended by the idle timeout");
    let ended = last.elapsed();
    assert!(
        Duration::from_millis(400) <= ended && ended < Duration::from_secs(2),
        "ended {ended:?} after the last request"
    );
    assert!(
        results(&got).last().is_some_and(|r| r.is_final),
        "the last result a final: {got:?}"
    );
    drop(tx);
    server.drain().await;
}

/// A stream refused for want of room is counted `full`, once (`connect`).
#[tokio::test(flavor = "multi_thread")]
async fn a_stream_refused_for_want_of_room_is_counted_full_once() {
    let (server, _dir) = start(|o| o.max_streams = Some(1)).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let (held, _answers) = open(&mut c, config(|_| {})).await.unwrap();
    refused(
        stream(&mut c, config(|_| {}), &silence(0.2)).await,
        Code::ResourceExhausted,
        "",
    );
    let m = get(server.addr(), "/metrics").await;
    assert!(
        m.contains(r#"voxasr_refused_connects_total{reason="full"} 1"#),
        "{m}"
    );
    drop(held);
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn sessions_are_counted_by_protocol() {
    let (server, _dir) = start(|_| {}).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let (tx, _answers) = open(&mut c, config(|_| {})).await.unwrap();
    tx.send(audio(&silence(0.1))).await.unwrap();
    let mut m = String::new();
    for _ in 0..100 {
        m = get(server.addr(), "/metrics").await;
        if m.contains(r#"voxasr_sessions{protocol="riva"} 1"#) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(m.contains(r#"voxasr_sessions{protocol="riva"} 1"#), "{m}");
    drop(tx);
    drop(_answers);
    for _ in 0..100 {
        m = get(server.addr(), "/metrics").await;
        if m.contains(r#"voxasr_sessions{protocol="riva"} 0"#) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(m.contains(r#"voxasr_sessions{protocol="riva"} 0"#), "{m}");
    server.drain().await;
}

/// With a hold of four windows (`floors::Holds`) and the next tone inside it,
/// the held final goes out before any interim of the next utterance: each
/// interim before it is a prefix of it. The finals are the hold 0's.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_final_goes_out_before_the_next_utterances_interims() {
    let mut want = None;
    for hold in [0, 4] {
        let (server, _dir) = start(|o| o.word_hold = Holds::Every(hold)).await;
        let mut c = client(server.grpc_addr().unwrap()).await;
        let tone = &tone_then_silence(0.5)[..16_000];
        let sound = [tone, &silence(1.0), tone, &silence(3.0)].concat();
        let first = config(|c| {
            c.endpointing_config = Some(EndpointingConfig {
                stop_history: Some(240),
                ..Default::default()
            });
        });
        let answers = stream(&mut c, first, &sound).await.unwrap();
        let got = results(&answers);
        let text = |r: &StreamingRecognitionResult| r.alternatives[0].transcript.clone();
        let end = got.iter().position(|r| r.is_final).expect("a final");
        for &r in &got[..end] {
            assert!(
                text(got[end]).starts_with(&text(r)),
                "hold {hold}: an interim before the final is the final's: {:?} then {:?}",
                text(r),
                text(got[end])
            );
        }
        let finals: Vec<_> = got.iter().filter(|r| r.is_final).map(|r| text(r)).collect();
        assert!(finals.len() >= 2, "hold {hold}: two utterances: {finals:?}");
        match &want {
            None => want = Some(finals),
            Some(w) => assert_eq!(&finals, w, "hold {hold}: the finals of hold 0"),
        }
        server.drain().await;
    }
}

/// The splitting package at 80 ms gives a sound's first token "hello" and
/// its end "."; after a 20 ms sound, a 320 ms pause fills the ratio rule's
/// start window and ends "hello." on the frame before the next sound's "lo".
/// At hold 0 the first final is "hello." and the next opens with "lo"; a
/// hold of one window withdraws that end, and the interims grow through it
/// into one final.
#[tokio::test(flavor = "multi_thread")]
async fn a_withdrawn_end_gives_one_final_its_interims_growing_through_it() {
    for hold in [0, 1] {
        let (server, _dir) = start(|o| {
            let Source::Dir(d) = &o.model else {
                unreachable!("a package folder")
            };
            voxasr_server::fake::write_splitting_package(d).unwrap();
            o.lookaheads = vec![80];
            o.word_hold = Holds::Every(hold);
        })
        .await;
        let mut c = client(server.grpc_addr().unwrap()).await;
        let tone = tone_then_silence(0.5);
        let sound = [&tone[..640], &silence(0.32), &tone[..16_000], &silence(3.0)].concat();
        let first = config(|c| {
            c.model = "voxasr-80".into();
            c.enable_automatic_punctuation = true;
            c.endpointing_config = Some(EndpointingConfig {
                stop_history: Some(80),
                ..Default::default()
            });
        });
        let answers = stream(&mut c, first, &sound).await.unwrap();
        let got = results(&answers);
        let text = |r: &StreamingRecognitionResult| r.alternatives[0].transcript.clone();
        let finals: Vec<_> = got.iter().filter(|r| r.is_final).map(|r| text(r)).collect();
        if hold == 0 {
            assert_eq!(finals[0], "hello.", "{finals:?}");
            assert!(finals[1].starts_with("lo "), "the word split: {finals:?}");
            server.drain().await;
            continue;
        }
        assert_eq!(finals.len(), 1, "one final: {finals:?}");
        assert!(finals[0].starts_with("hello.lo "), "{finals:?}");
        let end = got.iter().position(|r| r.is_final).unwrap();
        for &r in &got[..end] {
            assert!(
                finals[0].starts_with(&text(r)),
                "an interim of the one utterance: {:?} then {:?}",
                text(r),
                finals[0]
            );
        }
        server.drain().await;
    }
}

/// Riva's config comes in its stream's first message, read after the warmth: a
/// bad config while warming is UNAVAILABLE, not the config's INVALID_ARGUMENT.
#[tokio::test(flavor = "multi_thread")]
async fn a_bad_config_while_warming_is_unavailable() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let mut c = client(starting.grpc_addr().unwrap()).await;
    let bad = || config(|c| c.sample_rate_hertz = 7);
    refused(
        stream(&mut c, bad(), &silence(0.2)).await,
        Code::Unavailable,
        "warming up",
    );
    let server = starting.ready().await.unwrap();
    refused(
        stream(&mut c, bad(), &silence(0.2)).await,
        Code::InvalidArgument,
        "sample_rate_hertz",
    );
    server.drain().await;
}

/// The synthetic prompted release, the server's language `language`.
async fn start_prompted(language: &str, lookaheads: Vec<u32>) -> (Server, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(voxasr_server::Precision::Fp16);
    o.language = Some(language.into());
    o.lookaheads = lookaheads;
    o.max_streams = Some(64);
    (Server::start(o).await.unwrap(), dir)
}

/// `text` is the scripted piece for `prompt` over and over.
fn at_prompt(text: &str, prompt: u32, what: &str) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let model = voxasr_model::release::Release::open(dir.path(), &voxasr_model::synthetic::BUILT)
        .unwrap()
        .model;
    let piece = voxasr_server::fake::prompted_piece(&model, prompt);
    assert!(
        !text.is_empty()
            && text
                .split_whitespace()
                .collect::<String>()
                .replace(&piece, "")
                .is_empty(),
        "{what}: prompt {prompt}'s {piece:?} over and over: {text:?}"
    );
}

/// `language_code` through the release's dictionary reaches the stream's
/// steps, on StreamingRecognize and Recognize; empty takes the server's; one
/// the dictionary lacks is INVALID_ARGUMENT naming it.
#[tokio::test(flavor = "multi_thread")]
async fn a_riva_language_code_reaches_its_stream_and_one_the_dictionary_lacks_is_refused() {
    let (server, _dir) = start_prompted("zh-TW", vec![]).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let pcm = tone_then_silence(1.0);
    for (code, prompt) in [("de-DE", 9), ("ja", 10), ("zh", 4), ("auto", 101), ("", 5)] {
        let asked = |c: &mut RecognitionConfig| {
            c.language_code = code.into();
            c.enable_automatic_punctuation = true;
        };
        let got = stream(&mut c, config(asked), &pcm).await.unwrap();
        at_prompt(&finals(&got).join(" "), prompt, code);
        let r = c
            .recognize(RecognizeRequest {
                config: Some(RecognitionConfig {
                    encoding: AudioEncoding::LinearPcm.into(),
                    sample_rate_hertz: 16_000,
                    language_code: code.into(),
                    enable_automatic_punctuation: true,
                    ..Default::default()
                }),
                audio: pcm.clone(),
                id: None,
            })
            .await
            .unwrap()
            .into_inner();
        at_prompt(
            &r.results[0].alternatives[0].transcript,
            prompt,
            &format!("Recognize {code}"),
        );
    }
    refused(
        stream(&mut c, config(|c| c.language_code = "xx-YY".into()), &pcm).await,
        Code::InvalidArgument,
        "language_code",
    );
    server.drain().await;
}

/// With prompts the config lists each loaded lookahead at each of the
/// dictionary's full locales.
#[tokio::test(flavor = "multi_thread")]
async fn the_config_lists_the_lookaheads_times_the_full_locales() {
    let (server, _dir) = start_prompted("auto", vec![80, 320]).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let got = c
        .get_riva_speech_recognition_config(RivaSpeechRecognitionConfigRequest::default())
        .await
        .unwrap()
        .into_inner();
    let listed: Vec<(&str, &str)> = got
        .model_config
        .iter()
        .map(|m| {
            (
                m.model_name.as_str(),
                m.parameters["language_code"].as_str(),
            )
        })
        .collect();
    let locales = ["de-DE", "ja-JP", "zh-CN", "zh-TW"];
    let want: Vec<(&str, &str)> = ["voxasr-80", "voxasr-320"]
        .into_iter()
        .flat_map(|m| locales.iter().map(move |l| (m, *l)))
        .collect();
    assert_eq!(listed, want);
    server.drain().await;
}

/// The synthetic prompted release under `auto`, its fake writing `placed`:
/// 16 to 18 are letters and 12 the tag `<de-DE>`.
async fn start_tagged(placed: Vec<Option<i32>>) -> (Server, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(voxasr_server::Precision::Fp16);
    o.language = Some("auto".into());
    let voxasr_server::Device::Fake(device) = &mut o.device else {
        unreachable!("the tests' options run the fake")
    };
    device.script = Some(voxasr_engine::fake::Script::Placed(placed));
    (Server::start(o).await.unwrap(), dir)
}

/// A streamed final reports the tag the model wrote in its utterance; the
/// next utterance's, without one, reports none. A file reports the last tag
/// written anywhere in it, here mid-file and none at its end.
#[tokio::test(flavor = "multi_thread")]
async fn a_riva_final_reports_its_own_tag_and_a_file_the_last_in_it() {
    let mut placed = vec![Some(16), Some(17), Some(12)];
    placed.extend(std::iter::repeat_n(None, 40));
    placed.push(Some(18));
    placed.extend(std::iter::repeat_n(None, 60));
    let (server, _dir) = start_tagged(placed).await;
    let mut c = client(server.grpc_addr().unwrap()).await;
    let pcm = tone_then_silence(4.0);
    let got = stream(&mut c, config(|c| c.language_code = "auto".into()), &pcm)
        .await
        .unwrap();
    let finals: Vec<_> = results(&got)
        .into_iter()
        .filter(|r| r.is_final && !r.alternatives[0].transcript.is_empty())
        .map(|r| {
            (
                r.alternatives[0].transcript.clone(),
                r.alternatives[0].language_code.clone(),
            )
        })
        .collect();
    assert_eq!(
        finals,
        [
            ("efgh".to_owned(), vec!["de-DE".to_owned()]),
            ("ij".to_owned(), vec![]),
        ]
    );
    let r = c
        .recognize(RecognizeRequest {
            config: Some(RecognitionConfig {
                encoding: AudioEncoding::LinearPcm.into(),
                sample_rate_hertz: 16_000,
                language_code: "auto".into(),
                ..Default::default()
            }),
            audio: pcm,
            id: None,
        })
        .await
        .unwrap()
        .into_inner();
    let file: Vec<_> = r
        .results
        .iter()
        .map(|r| {
            (
                r.alternatives[0].transcript.clone(),
                r.alternatives[0].language_code.clone(),
            )
        })
        .collect();
    assert_eq!(file, [("efghij".to_owned(), vec!["de-DE".to_owned()])]);
    server.drain().await;
}
