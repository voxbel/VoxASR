//! The Riva lane's figures and messages, exact: on a paused clock, over
//! in-memory streams, against the fake Riva server (tests/fake_riva), as
//! tests/scripted.rs holds the `/v1` lane's.

mod fake_riva;

use std::time::Duration;

use fake_riva::{Fake, SCRIPT, Script};
use futures_util::StreamExt;
use serde_json::json;
use tokio::io::DuplexStream;
use tonic::Code;
use voxasr_audio::Encoding;
use voxasr_engine::framing::Framing;
use voxasr_loadgen::{Config, Listen, Report, Riva, run_over};
use voxasr_riva::AudioEncoding;
use voxasr_riva::asr::EndpointingConfig;

/// `streams` Riva streams of 3 s with no ramp.
fn config(streams: usize) -> Config {
    let tone: Vec<f32> = (0..16_000)
        .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
        .collect();
    Config {
        listen: Listen::Riva,
        addr: "127.0.0.1:1".parse().unwrap(),
        query: String::new(),
        streams,
        duration: Duration::from_secs(3),
        ramp: Duration::ZERO,
        churn: None,
        finalize: None,
        mass_close: None,
        clips: vec![tone],
        telephony: false,
        chunk: Duration::from_millis(20),
        riva: Riva::default(),
        framing: Framing::new(25, 25, 16, 2).unwrap(),
        hop: 160,
        win: 400,
        seed: 7,
    }
}

/// `streams` streams of 3 s with no ramp against the fake on `script`, the
/// config as `set` leaves it.
async fn scripted(streams: usize, script: Script, set: impl FnOnce(&mut Config)) -> (Report, Fake) {
    scripted_after(Duration::ZERO, streams, script, set).await
}

/// As `scripted`, each stream's connect taking `wait`.
async fn scripted_after(
    wait: Duration,
    streams: usize,
    script: Script,
    set: impl FnOnce(&mut Config),
) -> (Report, Fake) {
    let mut config = config(streams);
    set(&mut config);
    let fake = Fake::new(script);
    let server = fake.clone();
    let report = run_over(config, move || {
        let ours = connected(&server);
        async move {
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
            }
            Ok(ours)
        }
    })
    .await;
    (report, fake)
}

/// One connection to `fake`, served over an in-memory stream.
fn connected(fake: &Fake) -> DuplexStream {
    let (ours, theirs) = tokio::io::duplex(1 << 16);
    let incoming = futures_util::stream::iter([Ok::<_, std::io::Error>(theirs)])
        .chain(futures_util::stream::pending());
    let service = fake.service();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(incoming)
            .await
    });
    ours
}

/// 1 s of tone at real time in 20 ms messages, linear16 at 16 kHz, through
/// the WER harness's kept finals against the fake on `script`.
async fn results(script: Script) -> Vec<serde_json::Value> {
    let tone: Vec<u8> = (0..16_000)
        .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect();
    voxasr_loadgen::riva::results_over(
        "127.0.0.1:1".parse().unwrap(),
        connected(&Fake::new(script)),
        &Riva::default(),
        Encoding::Linear16,
        16_000,
        &tone,
        640,
        Duration::from_millis(20),
    )
    .await
    .unwrap()
}

/// A kept final's arrival in whole ms from the start of the sending.
fn arrived_ms(v: &serde_json::Value) -> f64 {
    (v["arrived_s"].as_f64().expect("arrived_s") * 1e3).round()
}

/// A stream sends to its lane's end, which the run sets before the connect:
/// riva_fake's run (four streams of 2 s over a 300 ms ramp) with each
/// connect taking a chunk's time, as a loaded host's can, sends a chunk less
/// a stream, and its words are those of the audio sent.
#[tokio::test(start_paused = true)]
async fn a_connect_taking_a_chunks_time_sends_a_chunk_less_and_its_words_follow() {
    for (ms, messages, words) in [(19, 100, 40), (20, 99, 36)] {
        let (r, fake) = scripted_after(Duration::from_millis(ms), 4, SCRIPT, |c| {
            c.duration = Duration::from_secs(2);
            c.ramp = Duration::from_millis(300);
        })
        .await;
        assert_eq!((r.calls, r.refused, r.broken), (4, 0, 0), "{ms} ms: {r:?}");
        let sent = fake.sent();
        assert!(
            sent.iter().all(|s| s.audio.len() == messages),
            "{ms} ms: {messages} chunks a stream: {sent:?}"
        );
        assert_eq!(r.words, words, "{ms} ms: {r:?}");
        assert_eq!(
            r.words,
            sent.iter().map(|s| s.words(&SCRIPT)).sum::<usize>(),
            "{ms} ms: the script's words for the audio sent"
        );
    }
}

/// Each word's latency is the script's answer: the first interim holding
/// it, from the send of the chunk holding its end, as its final gives the
/// end. A cut segment's last word keeps its first showing.
#[tokio::test(start_paused = true)]
async fn a_words_latency_runs_from_the_send_of_its_end_to_its_first_showing() {
    for cut in [false, true] {
        let (r, _) = scripted(2, Script { cut, ..SCRIPT }, |_| {}).await;
        assert_eq!(
            (r.calls, r.refused, r.broken),
            (2, 0, 0),
            "cut {cut}: {r:?}"
        );
        assert_eq!(
            r.words, 30,
            "three seconds at a word each 200 ms, two streams: {r:?}"
        );
        assert_eq!(
            (r.word_p50_ms, r.word_max_ms),
            (30.0, 30.0),
            "cut {cut}: each word an interim's 30 ms after its end: {r:?}"
        );
        assert_eq!(
            (r.word_p95_last_quarter_ms, r.word_p95_after_ramp_ms),
            (30.0, 30.0),
            "cut {cut}: {r:?}"
        );
        assert_eq!(r.windows, 0, "Riva gives no windows: {r:?}");
    }
}

/// Words without a letter or digit, a server's punctuation or an empty word
/// left by its removal, are no words: on interims and finals alike they
/// neither count nor take a word's showing, so each word keeps its latency.
#[tokio::test(start_paused = true)]
async fn words_without_a_letter_or_digit_neither_count_nor_move_a_words_latency() {
    for lead in [&[","][..], &[""], &["", "."]] {
        let (r, _) = scripted(2, Script { lead, ..SCRIPT }, |_| {}).await;
        assert_eq!((r.calls, r.broken), (2, 0), "{lead:?}: {r:?}");
        assert_eq!(r.words, 30, "{lead:?}: the script's words only: {r:?}");
        assert_eq!(
            (r.word_p50_ms, r.word_max_ms),
            (30.0, 30.0),
            "{lead:?}: each word an interim's 30 ms after its end: {r:?}"
        );
    }
}

/// A word of digits alone, a number or a year, is a word: it counts and
/// keeps its latency.
#[tokio::test(start_paused = true)]
async fn a_word_of_digits_alone_counts_and_keeps_its_latency() {
    let (r, _) = scripted(
        2,
        Script {
            digits: true,
            lead: &[","],
            ..SCRIPT
        },
        |_| {},
    )
    .await;
    assert_eq!((r.calls, r.broken), (2, 0), "{r:?}");
    assert_eq!(r.words, 30, "every word: {r:?}");
    assert_eq!(
        (r.word_p50_ms, r.word_max_ms),
        (30.0, 30.0),
        "each word an interim's 30 ms after its end: {r:?}"
    );
}

/// A final without a word list, from a server that sends no word times,
/// times none of its words but still takes their showings. With every final
/// but the last bare, the last segment's words keep their own latency.
#[tokio::test(start_paused = true)]
async fn a_final_without_word_times_takes_its_words_showings() {
    let (r, _) = scripted(
        2,
        Script {
            bare_finals: 3,
            ..SCRIPT
        },
        |_| {},
    )
    .await;
    assert_eq!((r.calls, r.broken), (2, 0), "{r:?}");
    assert_eq!(
        r.words,
        2 * 3,
        "the last segment's three words alone timed: {r:?}"
    );
    assert_eq!(
        (r.word_p50_ms, r.word_max_ms),
        (30.0, 30.0),
        "each an interim's 30 ms after its end: {r:?}"
    );
}

/// The proto's order: the config first, alone, then audio alone, each
/// message a chunk of the encoding the config names, to the run's end, and
/// then the client's end of the stream.
#[tokio::test(start_paused = true)]
async fn the_config_goes_first_then_a_chunk_of_audio_a_message_to_the_streams_end() {
    let riva = Riva {
        language_code: "en-GB".into(),
        model: "a-model".into(),
        stop_ms: None,
        punctuation: false,
    };
    for (telephony, ms, encoding, rate, bytes, messages) in [
        (false, 20, AudioEncoding::LinearPcm, 16_000, 640, 150),
        (true, 20, AudioEncoding::Mulaw, 8_000, 160, 150),
        (false, 160, AudioEncoding::LinearPcm, 16_000, 5120, 19),
    ] {
        let (r, fake) = scripted(1, SCRIPT, |c| {
            c.telephony = telephony;
            c.chunk = Duration::from_millis(ms);
            c.riva = riva.clone();
        })
        .await;
        assert_eq!((r.calls, r.broken), (1, 0), "{r:?}");
        let sent = fake.sent();
        assert_eq!(sent.len(), 1, "{sent:?}");
        let s = &sent[0];
        assert_eq!(s.out_of_order, 0, "{s:?}");
        assert!(s.ended, "the client ends its side: {s:?}");
        assert_eq!(
            s.audio,
            vec![bytes; messages],
            "{ms} ms, telephony {telephony}"
        );
        let streaming = s.config.as_ref().expect("a config");
        assert!(streaming.interim_results, "{streaming:?}");
        let c = streaming.config.as_ref().expect("a recognition config");
        assert_eq!(c.encoding(), encoding, "{c:?}");
        assert_eq!(c.sample_rate_hertz, rate, "{c:?}");
        assert_eq!(
            (c.language_code.as_str(), c.model.as_str()),
            ("en-GB", "a-model")
        );
        assert_eq!(c.max_alternatives, 1, "{c:?}");
        assert_eq!(c.audio_channel_count, 1, "{c:?}");
        assert!(c.enable_word_time_offsets, "word times on finals: {c:?}");
        assert!(
            c.verbatim_transcripts,
            "no inverse text normalisation: {c:?}"
        );
        assert!(!c.enable_automatic_punctuation, "{c:?}");
        assert!(
            c.endpointing_config.is_none(),
            "the server's endpointing: {c:?}"
        );
    }
}

/// A run with a stop asks for it as a Riva client does: the stream's
/// `endpointing_config` holds its `stop_history` and nothing else, so the
/// server keeps its own thresholds.
#[tokio::test(start_paused = true)]
async fn a_runs_stop_goes_as_riva_stop_history_alone() {
    let (r, fake) = scripted(1, SCRIPT, |c| c.riva.stop_ms = Some(320)).await;
    assert_eq!((r.calls, r.broken), (1, 0), "{r:?}");
    let sent = fake.sent();
    let c = sent[0].config.as_ref().unwrap().config.as_ref().unwrap();
    assert_eq!(
        c.endpointing_config,
        Some(EndpointingConfig {
            stop_history: Some(320),
            ..Default::default()
        }),
        "{c:?}"
    );
}

/// A server at its limit answers RESOURCE_EXHAUSTED and a draining one
/// UNAVAILABLE: before any answer, either is a refusal.
#[tokio::test(start_paused = true)]
async fn a_stream_refused_at_its_open_is_refused_and_no_call() {
    for code in [Code::ResourceExhausted, Code::Unavailable] {
        let (r, _) = scripted(
            3,
            Script {
                refuse: Some(code),
                ..SCRIPT
            },
            |_| {},
        )
        .await;
        assert!(
            r.refused >= 3,
            "{code:?}: each lane's every try refused: {r:?}"
        );
        assert_eq!((r.calls, r.broken, r.words), (0, 0, 0), "{code:?}: {r:?}");
    }
}

/// A refusal's code after the server has answered breaks the call: a call
/// is refused only before any answer.
#[tokio::test(start_paused = true)]
async fn a_refusals_code_after_answers_breaks_the_call() {
    for code in [Code::ResourceExhausted, Code::Unavailable] {
        let script = Script {
            fail_after: Some((2, code)),
            ..SCRIPT
        };
        let (r, _) = scripted(1, script, |c| c.duration = Duration::from_secs(1)).await;
        assert_eq!(r.refused, 0, "{code:?}: {r:?}");
        // Each call's second word at 0.4 s ends it, its first word's interim
        // come; the lane's last call, 0.2 s long, ends normally.
        let cut = format!("grpc {code:?}: scripted, with audio still to send");
        assert_eq!(
            r.broken_by,
            [(cut, 2)].into_iter().collect(),
            "{code:?}: {r:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_status_mid_stream_breaks_the_call_by_its_code_and_message() {
    let script = Script {
        fail_after: Some((1, Code::Internal)),
        ..SCRIPT
    };
    let (r, _) = scripted(2, script, |c| c.duration = Duration::from_secs(1)).await;
    assert_eq!(r.broken, r.calls, "{r:?}");
    assert!(r.calls >= 2, "{r:?}");
    assert_eq!(r.refused, 0, "{r:?}");
    // A call the status cut short says so; a lane's last, its audio all sent
    // when the status came at its end, does not.
    let cut = "grpc Internal: scripted, with audio still to send";
    assert!(r.broken_by.get(cut).is_some_and(|&n| n >= 2), "{r:?}");
    assert!(
        r.broken_by
            .keys()
            .all(|k| k == cut || k == "grpc Internal: scripted"),
        "{r:?}"
    );
}

/// A server that ends a stream with OK before the client's end breaks the
/// call: its audio was not all heard.
#[tokio::test(start_paused = true)]
async fn a_stream_the_server_ends_early_breaks_the_call() {
    let script = Script {
        end_after: Some(2),
        ..SCRIPT
    };
    let (r, _) = scripted(1, script, |c| c.duration = Duration::from_secs(1)).await;
    let early = "grpc Ok, with audio still to send";
    assert!(r.broken >= 2, "{r:?}");
    assert_eq!(
        r.broken_by,
        [(early.to_owned(), r.broken)].into_iter().collect(),
        "{r:?}"
    );
}

/// A call that ends at once, its connection gone before the handshake,
/// waits before its lane's next, as tests/scripted.rs holds for `/v1`.
#[tokio::test(start_paused = true)]
async fn a_call_that_ends_at_once_waits_before_its_lanes_next() {
    let connects = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = connects.clone();
    let r = run_over(config(1), move || {
        // A lane that spins stops here, well short of the memory it takes.
        let n = counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        assert!(n < 1000, "the lane connects without waiting");
        let (ours, theirs) = tokio::io::duplex(64);
        drop(theirs);
        std::future::ready(Ok(ours))
    })
    .await;
    let n = connects.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        n <= 16,
        "{n} connects in 3 s, one each 200 ms at most: {r:?}"
    );
    assert_eq!(
        r.broken_by.keys().collect::<Vec<_>>(),
        ["handshake failed"],
        "{r:?}"
    );
}

/// `voxasr-wer stream --results` over Riva keeps each final whole, one value
/// a final and no interim: its transcript, its words with their times in
/// seconds of the stream's audio, and its arrival from the start of the
/// sending, as `/v1`'s. w3 ends at 800 ms, the message completing it goes at
/// 780 ms, and its final comes an interim's 30 ms and a final's 50 ms later;
/// w4's final comes 50 ms after the stream's end, at the last message's
/// 980 ms.
#[tokio::test(start_paused = true)]
async fn results_keep_each_final_with_its_words_and_arrival_and_no_interim() {
    let finals = results(SCRIPT).await;
    assert_eq!(
        finals.len(),
        2,
        "two finals and none of the five interims: {finals:?}"
    );
    for v in &finals {
        let mut keys: Vec<_> = v.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["arrived_s", "transcript", "words"], "{v}");
    }
    assert_eq!(finals[0]["transcript"], "w0 w1 w2 w3");
    assert_eq!(
        finals[0]["words"],
        json!([
            {"word": "w0", "start": 0.0, "end": 0.2},
            {"word": "w1", "start": 0.2, "end": 0.4},
            {"word": "w2", "start": 0.4, "end": 0.6},
            {"word": "w3", "start": 0.6, "end": 0.8},
        ])
    );
    assert_eq!(finals[1]["transcript"], "w4");
    assert_eq!(
        finals[1]["words"],
        json!([{"word": "w4", "start": 0.8, "end": 1.0}])
    );
    assert_eq!(
        finals.iter().map(arrived_ms).collect::<Vec<_>>(),
        [860.0, 1030.0],
        "{finals:?}"
    );
}

/// A final's words are kept as the server sent them: a word without a
/// letter or digit, which no count takes, stays in its place.
#[tokio::test(start_paused = true)]
async fn results_keep_a_finals_punctuation_words() {
    let finals = results(Script {
        lead: &[","],
        ..SCRIPT
    })
    .await;
    assert_eq!(finals.len(), 2, "{finals:?}");
    assert_eq!(finals[0]["transcript"], ", w0 w1 w2 w3");
    assert_eq!(
        finals[0]["words"][0],
        json!({"word": ",", "start": 0.0, "end": 0.0})
    );
    assert_eq!(finals[0]["words"].as_array().unwrap().len(), 5);
    assert_eq!(
        finals[1]["words"],
        json!([
            {"word": ",", "start": 0.8, "end": 0.8},
            {"word": "w4", "start": 0.8, "end": 1.0},
        ])
    );
}

/// A final the server sent without its word list is kept, with an empty list,
/// its transcript and its arrival.
#[tokio::test(start_paused = true)]
async fn results_keep_a_final_without_words_with_an_empty_list() {
    let finals = results(Script {
        bare_finals: 1,
        ..SCRIPT
    })
    .await;
    assert_eq!(finals.len(), 2, "{finals:?}");
    assert_eq!(finals[0]["transcript"], "w0 w1 w2 w3");
    assert_eq!(finals[0]["words"], json!([]), "{}", finals[0]);
    assert_eq!(
        finals[1]["words"],
        json!([{"word": "w4", "start": 0.8, "end": 1.0}])
    );
    assert_eq!(
        finals.iter().map(arrived_ms).collect::<Vec<_>>(),
        [860.0, 1030.0],
        "{finals:?}"
    );
}
