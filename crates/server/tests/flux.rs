//! `/v2/listen` on the fake engine over a real socket: Deepgram Flux's messages,
//! the turn state, and what Flux's clients rely on.
#![cfg(feature = "fake")]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::net::TcpStream;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::Response;
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use voxasr_server::{
    Device, FakeDevice, FakeIsolator, Floors, Holds, Options, Scorer, Server, Source, TurnOptions,
    Vad,
};

type Ws = WebSocketStream<TcpStream>;

const RATE: u32 = 16_000;
/// The client sends 20 ms of audio every 20 ms, as a live client does.
const CHUNK_MS: u64 = 20;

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
        grpc: None,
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
        turns: TurnOptions {
            pause: Duration::from_millis(160),
            rescore: Duration::from_millis(320),
            idle_timeout: Duration::from_secs(60),
            scorer: Scorer::Silence,
            vad: Some(Vad::Level),
            gate: None,
        },
    }
}

async fn start(edit: impl FnOnce(&mut Options)) -> (Server, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    edit(&mut o);
    (Server::start(o).await.unwrap(), dir)
}

async fn connect(
    addr: SocketAddr,
    query: &str,
) -> Result<(Ws, Response<Option<Vec<u8>>>), WsError> {
    connect_with(addr, query, &[]).await
}

async fn connect_with(
    addr: SocketAddr,
    query: &str,
    headers: &[(&'static str, &str)],
) -> Result<(Ws, Response<Option<Vec<u8>>>), WsError> {
    let mut req = format!("ws://127.0.0.1:{}/v2/listen?{query}", addr.port())
        .into_client_request()
        .unwrap();
    for (k, v) in headers {
        req.headers_mut().insert(
            *k,
            tokio_tungstenite::tungstenite::http::HeaderValue::from_str(v).unwrap(),
        );
    }
    tokio_tungstenite::client_async(req, TcpStream::connect(addr).await.unwrap()).await
}

const BASE: &str = "model=flux-general-en&encoding=linear16&sample_rate=16000";

/// Tone and silence in turn, each `(sound, ms)`, as linear16.
fn audio(parts: &[(bool, u64)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(sound, ms) in parts {
        let n = (RATE as u64 * ms / 1000) as usize;
        for i in 0..n {
            let x = if sound {
                0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / RATE as f32).sin()
            } else {
                0.0
            };
            out.extend(((x * 32767.0) as i16).to_le_bytes());
        }
    }
    out
}

/// Sends `bytes` in real time, reading what comes meanwhile into `got`.
async fn stream(ws: &mut Ws, bytes: &[u8], got: &mut Vec<Value>) {
    let per_chunk = (RATE as u64 * 2 * CHUNK_MS / 1000) as usize;
    let start = tokio::time::Instant::now();
    for (k, c) in bytes.chunks(per_chunk).enumerate() {
        ws.send(Message::Binary(c.to_vec().into())).await.unwrap();
        let due = start + Duration::from_millis(CHUNK_MS * (k as u64 + 1));
        while let Ok(Some(Ok(m))) = tokio::time::timeout_at(due, ws.next()).await {
            if let Message::Text(t) = m {
                got.push(serde_json::from_str(&t).unwrap());
            }
        }
    }
}

/// A 440 Hz tone at each gain in turn, `(gain, ms)`, as linear16.
fn tones(parts: &[(f32, u64)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(gain, ms) in parts {
        let n = (RATE as u64 * ms / 1000) as usize;
        for i in 0..n {
            let x = gain * (i as f32 * 440.0 * std::f32::consts::TAU / RATE as f32).sin();
            out.extend(((x * 32767.0) as i16).to_le_bytes());
        }
    }
    out
}

/// What comes for `wait` with nothing sent.
async fn read_for(ws: &mut Ws, wait: Duration, got: &mut Vec<Value>) {
    let due = tokio::time::Instant::now() + wait;
    while let Ok(Some(Ok(m))) = tokio::time::timeout_at(due, ws.next()).await {
        if let Message::Text(t) = m {
            got.push(serde_json::from_str(&t).unwrap());
        }
    }
}

/// Every text message until the close, and the close frame.
async fn until_close(ws: &mut Ws, got: &mut Vec<Value>) -> Option<Option<(u16, String)>> {
    loop {
        match tokio::time::timeout(Duration::from_secs(20), ws.next()).await {
            Err(_) => panic!("nothing for 20 s after {got:#?}"),
            Ok(Some(Ok(Message::Text(t)))) => got.push(serde_json::from_str(&t).unwrap()),
            Ok(Some(Ok(Message::Close(c)))) => {
                return Some(c.map(|c| (u16::from(c.code), c.reason.to_string())));
            }
            Ok(Some(Ok(_))) => {}
            Ok(Some(Err(_))) | Ok(None) => return None,
        }
    }
}

async fn text(ws: &mut Ws, t: &str) {
    ws.send(Message::Text(t.into())).await.unwrap();
}

fn kind(v: &Value) -> &str {
    v["type"].as_str().unwrap_or_default()
}

fn event(v: &Value) -> &str {
    v["event"].as_str().unwrap_or_default()
}

/// The turn events, `Update` left out, with their transcripts.
fn turns(got: &[Value]) -> Vec<(String, String)> {
    got.iter()
        .filter(|v| kind(v) == "TurnInfo" && event(v) != "Update")
        .map(|v| {
            (
                event(v).to_owned(),
                v["transcript"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

/// Flux's required `TurnInfo` fields, as the Rust SDK deserialises them.
fn assert_turn_info(v: &Value, request_id: &str) {
    for field in [
        "type",
        "request_id",
        "sequence_id",
        "event",
        "turn_index",
        "audio_window_start",
        "audio_window_end",
        "transcript",
        "words",
        "end_of_turn_confidence",
    ] {
        assert!(v.get(field).is_some(), "{field} missing: {v}");
    }
    assert_eq!(v["request_id"], request_id, "{v}");
    assert!(
        v["sequence_id"]
            .as_u64()
            .is_some_and(|s| s <= u64::from(u32::MAX)),
        "{v}"
    );
    assert!(v["turn_index"].as_u64().is_some(), "{v}");
    let (start, end) = (
        v["audio_window_start"].as_f64().unwrap(),
        v["audio_window_end"].as_f64().unwrap(),
    );
    assert!(0.0 <= start && start <= end, "{v}");
    let p = v["end_of_turn_confidence"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&p), "{v}");
    for w in v["words"].as_array().unwrap() {
        assert!(w["word"].as_str().is_some(), "{v}");
        let (ws, we) = (w["start"].as_f64().unwrap(), w["end"].as_f64().unwrap());
        assert!(
            start <= ws && we <= end,
            "LiveKit times words by the window: {v}"
        );
        assert!(
            w["confidence"].as_f64().is_some(),
            "LiveKit indexes word[\"confidence\"]: {v}"
        );
        let (ws, we) = (w["start"].as_f64().unwrap(), w["end"].as_f64().unwrap());
        assert!(ws <= we, "{v}");
    }
    assert_eq!(
        v.get("trigger").is_some(),
        event(v) == "EndOfTurn",
        "trigger on every EndOfTurn and nothing else: {v}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn connected_comes_first_with_the_request_id_of_the_upgrade() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, response) = connect(server.addr(), BASE).await.unwrap();
    let header = response.headers()["dg-request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let mut got = Vec::new();
    read_for(&mut ws, Duration::from_millis(300), &mut got).await;
    let first = got.first().expect("Connected");
    assert_eq!(kind(first), "Connected", "{got:#?}");
    assert_eq!(first["sequence_id"], 0);
    assert_eq!(first["request_id"], header.as_str());
    assert!(
        uuid::Uuid::parse_str(&header).is_ok(),
        "the Rust SDK reads a UUID: {header}"
    );
}

/// A turn, a pause past `eot_timeout_ms`, and a second turn: the silence
/// scorer ends each at the timeout.
#[tokio::test(flavor = "multi_thread")]
async fn the_silence_scorer_ends_a_turn_at_the_timeout_and_every_message_is_whole() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, response) = connect(server.addr(), &format!("{BASE}&eot_timeout_ms=600"))
        .await
        .unwrap();
    let request_id = response.headers()["dg-request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let mut got = Vec::new();
    stream(
        &mut ws,
        &audio(&[
            (false, 500),
            (true, 1000),
            (false, 1200),
            (true, 600),
            (false, 1200),
        ]),
        &mut got,
    )
    .await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let close = until_close(&mut ws, &mut got).await;
    let ctx = format!("{got:#?}");

    for (i, v) in got.iter().enumerate() {
        assert_eq!(
            v["sequence_id"], i as u64,
            "every message counted from 0: {ctx}"
        );
    }
    for v in got.iter().filter(|v| kind(v) == "TurnInfo") {
        assert_turn_info(v, &request_id);
    }
    let events = turns(&got);
    let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(
        names,
        ["StartOfTurn", "EndOfTurn", "StartOfTurn", "EndOfTurn"],
        "{ctx}"
    );
    assert!(
        events.iter().all(|(_, t)| !t.is_empty()),
        "StartOfTurn is never empty: {ctx}"
    );
    let ends: Vec<&Value> = got.iter().filter(|v| event(v) == "EndOfTurn").collect();
    for end in &ends {
        assert_eq!(end["trigger"], "timeout", "{ctx}");
        assert_eq!(end["end_of_turn_confidence"], 0.0, "{ctx}");
        let last_word = end["words"].as_array().unwrap().last().unwrap()["end"]
            .as_f64()
            .unwrap();
        let pause = end["audio_window_end"].as_f64().unwrap() - last_word;
        assert!(
            pause >= 0.6,
            "the timeout counts 600 ms of pause: {pause} in {end}"
        );
    }
    assert_eq!(ends[0]["turn_index"], 0, "{ctx}");
    let second = got
        .iter()
        .filter(|v| event(v) == "StartOfTurn")
        .nth(1)
        .unwrap();
    assert_eq!(
        second["turn_index"], 1,
        "turn_index goes up by one after EndOfTurn: {ctx}"
    );
    assert_eq!(
        close,
        Some(None),
        "after CloseStream the close carries no status: {ctx}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn updates_come_every_quarter_second_of_audio_and_are_empty_before_a_turn() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(false, 1000), (true, 1000)]), &mut got).await;
    read_for(&mut ws, Duration::from_millis(300), &mut got).await;
    let updates: Vec<&Value> = got.iter().filter(|v| event(v) == "Update").collect();
    assert!(
        (7..=9).contains(&updates.len()),
        "about one every 250 ms of 2 s: {}: {got:#?}",
        updates.len()
    );
    let started = got.iter().position(|v| event(v) == "StartOfTurn").unwrap();
    assert!(
        got[..started]
            .iter()
            .filter(|v| event(v) == "Update")
            .all(|v| v["transcript"] == "" && v["words"].as_array().unwrap().is_empty()),
        "{got:#?}"
    );
    assert!(updates.len() >= 3 && got[started..].iter().any(|v| event(v) == "Update"));
}

/// The fake scorer: the probability is half the pause in seconds, 0.3 at
/// 600 ms and 0.7 at 1,400 ms. Scores come at 160 ms of pause and every
/// 320 ms after: eager (0.3) at the 800 ms score, the end (0.7) at 1,440.
fn rising(o: &mut Options) {
    o.turns.scorer = Scorer::FakePause;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_model_ends_a_turn_and_an_eager_end_comes_first_with_the_same_text() {
    let (server, _dir) = start(rising).await;
    let q = format!("{BASE}&eager_eot_threshold=0.3&eot_threshold=0.7");
    let (mut ws, _) = connect(server.addr(), &q).await.unwrap();
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(true, 1000), (false, 2000)]), &mut got).await;
    let events = turns(&got);
    let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert_eq!(
        names,
        ["StartOfTurn", "EagerEndOfTurn", "EndOfTurn"],
        "{got:#?}"
    );
    assert_eq!(
        events[1].1, events[2].1,
        "the end's text is the eager text: {got:#?}"
    );
    let end = got.iter().find(|v| event(v) == "EndOfTurn").unwrap();
    assert_eq!(end["trigger"], "model");
    assert!(
        end["end_of_turn_confidence"].as_f64().unwrap() >= 0.7,
        "{end}"
    );
    let eager = got.iter().find(|v| event(v) == "EagerEndOfTurn").unwrap();
    let p = eager["end_of_turn_confidence"].as_f64().unwrap();
    assert!((0.3..0.7).contains(&p), "{eager}");
}

/// `eot_timeout_ms` is the client's silence (Flux): an eager end's finish pads
/// the stream, and the padding does not count. Red first: the timeout came
/// after 1.068 s of the client's audio.
#[tokio::test(flavor = "multi_thread")]
async fn the_timeout_counts_the_clients_silence_not_a_finishs_padding() {
    let (server, _dir) = start(rising).await;
    let q = format!("{BASE}&eager_eot_threshold=0.3&eot_threshold=0.9&eot_timeout_ms=1800");
    let (mut ws, _) = connect(server.addr(), &q).await.unwrap();
    let mut got = Vec::new();
    // The scorer scores a pause of p ms as p / 2000, so the eager end is the
    // ask at 880 ms, which a loaded scorer answers inside the 920 ms left to
    // the timeout, and every ask before the timeout scores under 0.9.
    // The audio stops 2.3 s into the silence: the timeout, the lookahead,
    // and a window for the grid a finish's padding shifts the windows
    // after it onto. A turn ended later in the client's audio never ends. The
    // timeout is reported where the steps have reached once the detector,
    // which answers a tick behind them, has heard it, so under load
    // audio sent past it moves the end with the load.
    stream(&mut ws, &audio(&[(true, 1000), (false, 2300)]), &mut got).await;
    let due = tokio::time::Instant::now() + Duration::from_secs(20);
    while !got.iter().any(|v| event(v) == "EndOfTurn") {
        match tokio::time::timeout_at(due, ws.next()).await {
            Ok(Some(Ok(Message::Text(t)))) => got.push(serde_json::from_str(&t).unwrap()),
            Ok(Some(Ok(_))) => {}
            _ => break,
        }
    }
    let names: Vec<String> = turns(&got).into_iter().map(|(e, _)| e).collect();
    assert_eq!(
        names,
        ["StartOfTurn", "EagerEndOfTurn", "EndOfTurn"],
        "{got:#?}"
    );
    let end = got.iter().find(|v| event(v) == "EndOfTurn").unwrap();
    assert_eq!(end["trigger"], "timeout", "{end}");
    // The client's speech is its first second; the model's last piece, a
    // mark, lands on the frame that holds that second's end, which ends at
    // 1.285 s: the pause runs from there.
    let silence = end["audio_window_end"].as_f64().unwrap() - 1.0;
    assert!(
        (2.085..=2.3).contains(&silence),
        "the timeout 1.8 s after the last piece, at 1.285 s: {silence} after the speech in {end}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn no_eager_event_comes_unless_its_threshold_is_set() {
    let (server, _dir) = start(rising).await;
    let (mut ws, _) = connect(server.addr(), &format!("{BASE}&eot_threshold=0.7"))
        .await
        .unwrap();
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(true, 1000), (false, 2000)]), &mut got).await;
    let names: Vec<String> = turns(&got).into_iter().map(|(e, _)| e).collect();
    assert_eq!(names, ["StartOfTurn", "EndOfTurn"], "{got:#?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn speech_after_an_eager_end_resumes_the_turn_before_any_new_text() {
    let (server, _dir) = start(rising).await;
    let q = format!("{BASE}&eager_eot_threshold=0.3&eot_threshold=0.7");
    let (mut ws, _) = connect(server.addr(), &q).await.unwrap();
    let mut got = Vec::new();
    stream(
        &mut ws,
        &audio(&[(true, 1000), (false, 1300), (true, 1000), (false, 2000)]),
        &mut got,
    )
    .await;
    let names: Vec<String> = turns(&got).into_iter().map(|(e, _)| e).collect();
    assert_eq!(
        names,
        [
            "StartOfTurn",
            "EagerEndOfTurn",
            "TurnResumed",
            "EagerEndOfTurn",
            "EndOfTurn"
        ],
        "{got:#?}"
    );
    let eager = got
        .iter()
        .position(|v| event(v) == "EagerEndOfTurn")
        .unwrap();
    let resumed = got.iter().position(|v| event(v) == "TurnResumed").unwrap();
    let eager_text = got[eager]["transcript"].as_str().unwrap();
    assert!(
        got[eager..resumed]
            .iter()
            .filter(|v| kind(v) == "TurnInfo")
            .all(|v| v["transcript"] == eager_text),
        "TurnResumed comes before any change to the transcript: {got:#?}"
    );
    let end = got.iter().position(|v| event(v) == "EndOfTurn").unwrap();
    assert!(
        got[..=end]
            .iter()
            .all(|v| v["turn_index"].as_u64().unwrap_or(0) == 0),
        "one turn up to its end: {got:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn force_end_turn_ends_the_turn_on_what_was_sent_with_its_last_word() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(true, 1000)]), &mut got).await;
    text(&mut ws, r#"{"type":"ForceEndTurn"}"#).await;
    read_for(&mut ws, Duration::from_millis(500), &mut got).await;
    let end = got
        .iter()
        .find(|v| event(v) == "EndOfTurn")
        .unwrap_or_else(|| panic!("{got:#?}"));
    assert_eq!(end["trigger"], "manual");
    assert!(
        end["transcript"].as_str().unwrap().ends_with('?'),
        "a finish ran first, so the turn keeps its last piece: {end}"
    );
    text(&mut ws, r#"{"type":"ForceEndTurn"}"#).await;
    read_for(&mut ws, Duration::from_millis(300), &mut got).await;
    let warning = got.last().unwrap();
    assert_eq!(kind(warning), "Warning", "{got:#?}");
    assert_eq!(warning["code"], "FORCE_END_TURN_NO_ACTIVE_TURN");
}

#[tokio::test(flavor = "multi_thread")]
async fn configure_answers_with_the_whole_configuration_and_a_bad_value_changes_nothing() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let mut got = Vec::new();
    text(
        &mut ws,
        r#"{"type":"Configure","thresholds":{"eot_threshold":0.8}}"#,
    )
    .await;
    read_for(&mut ws, Duration::from_millis(300), &mut got).await;
    let ok = got
        .iter()
        .find(|v| kind(v) == "ConfigureSuccess")
        .unwrap_or_else(|| panic!("{got:#?}"));
    assert_eq!(ok["thresholds"]["eot_threshold"], 0.8);
    assert_eq!(ok["thresholds"]["eot_timeout_ms"], 5000);
    assert!(
        ok["thresholds"].get("eager_eot_threshold").is_some(),
        "{ok}"
    );
    assert!(ok["keyterms"].is_array(), "{ok}");
    assert!(ok["request_id"].as_str().is_some() && ok["sequence_id"].as_u64().is_some());

    got.clear();
    text(
        &mut ws,
        r#"{"type":"Configure","thresholds":{"eager_eot_threshold":0.9}}"#,
    )
    .await;
    text(
        &mut ws,
        r#"{"type":"Configure","thresholds":{"eot_timeout_ms":10}}"#,
    )
    .await;
    text(&mut ws, r#"{"type":"Configure","keyterms":["refund"]}"#).await;
    read_for(&mut ws, Duration::from_millis(300), &mut got).await;
    let kinds: Vec<&str> = got.iter().map(kind).collect();
    assert_eq!(
        kinds,
        ["ConfigureFailure", "ConfigureFailure", "ConfigureSuccess"],
        "eager above eot, and a timeout below 500 ms, change nothing: {got:#?}"
    );
    assert_eq!(
        got[2]["thresholds"]["eot_threshold"], 0.8,
        "the old settings stay: {got:#?}"
    );
    assert_eq!(got[2]["keyterms"], serde_json::json!(["refund"]));
}

/// No turn's transcript or word opens with punctuation alone (the engine's
/// `Text::has_letter`): at 560 ms the fake's "?" after a tone comes after the
/// turn's end, and is dropped.
#[tokio::test(flavor = "multi_thread")]
async fn no_transcript_or_word_opens_with_punctuation_alone() {
    let (server, _dir) = start(|o| o.lookaheads = vec![560]).await;
    let (mut ws, _) = connect(server.addr(), &format!("{BASE}&eot_timeout_ms=600"))
        .await
        .unwrap();
    let mut got = Vec::new();
    let parts = [(true, 1000), (false, 2000), (true, 1000), (false, 3000)];
    stream(&mut ws, &audio(&parts), &mut got).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    until_close(&mut ws, &mut got).await;
    let ctx = format!("{got:#?}");
    let ends = turns(&got)
        .into_iter()
        .filter(|(e, t)| e == "EndOfTurn" && t.contains(char::is_alphanumeric))
        .count();
    assert_eq!(ends, 2, "a turn for each tone: {ctx}");
    for v in got.iter().filter(|v| kind(v) == "TurnInfo") {
        let t = v["transcript"].as_str().unwrap();
        assert!(
            t.is_empty() || t.starts_with(char::is_alphanumeric),
            "{t:?}: {ctx}"
        );
        for w in v["words"].as_array().unwrap() {
            let w = w["word"].as_str().unwrap();
            assert!(w.chars().any(char::is_alphanumeric), "{w:?}: {ctx}");
        }
    }
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn keep_alive_is_ignored_and_an_unknown_message_is_an_error_then_a_policy_close() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let mut got = Vec::new();
    text(&mut ws, r#"{"type":"KeepAlive"}"#).await;
    read_for(&mut ws, Duration::from_millis(200), &mut got).await;
    assert_eq!(
        got.iter().map(kind).collect::<Vec<_>>(),
        ["Connected"],
        "{got:#?}"
    );
    text(&mut ws, r#"{"type":"Finalize"}"#).await;
    let close = until_close(&mut ws, &mut got).await;
    let error = got.last().unwrap();
    assert_eq!(kind(error), "Error", "{got:#?}");
    assert_eq!(error["code"], "UNPARSABLE_CLIENT_MESSAGE");
    assert!(
        error.get("request_id").is_none(),
        "Flux's Error carries no request_id: {error}"
    );
    assert_eq!(close.flatten().map(|(c, _)| c), Some(1008));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_silent_stream_closes_1011_at_the_idle_limit() {
    let (server, _dir) = start(|o| o.turns.idle_timeout = Duration::from_millis(500)).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let mut got = Vec::new();
    let close = until_close(&mut ws, &mut got).await;
    assert_eq!(close.flatten().map(|(c, _)| c), Some(1011));
}

#[tokio::test(flavor = "multi_thread")]
async fn what_cannot_be_served_is_refused_at_the_upgrade_with_400() {
    let (server, _dir) = start(|_| {}).await;
    for query in [
        format!("{BASE}&eager_eot_threshold=0.8&eot_threshold=0.7"),
        format!("{BASE}&eot_threshold=0.2"),
        format!("{BASE}&eot_timeout_ms=100"),
        "model=flux-general-en&encoding=opus&sample_rate=16000".to_owned(),
        "model=flux-general-en&encoding=linear32&sample_rate=16000".to_owned(),
        format!("{BASE}&eot_threshold=high"),
    ] {
        match connect(server.addr(), &query).await {
            Err(WsError::Http(r)) => {
                assert_eq!(r.status(), 400, "{query}");
                assert!(r.headers().contains_key("dg-request-id"), "{query}");
            }
            other => panic!("{query}: {:?}", other.map(|_| ())),
        }
    }
}

/// The Python SDK sends booleans as `True`; LiveKit always sends
/// `mip_opt_out`; Flux's other extras are accepted and ignored.
#[tokio::test(flavor = "multi_thread")]
async fn the_sdks_query_values_are_accepted() {
    let (server, _dir) = start(|_| {}).await;
    let q = format!(
        "{BASE}&mip_opt_out=True&profanity_filter=False&numerals=true&keyterm=refund&keyterm=order\
         &tag=a&language_hint=en&redact=numbers&redact_usage=false&eot_timeout_ms=7000"
    );
    let (mut ws, _) = connect(server.addr(), &q).await.unwrap();
    let mut got = Vec::new();
    read_for(&mut ws, Duration::from_millis(200), &mut got).await;
    assert_eq!(kind(&got[0]), "Connected");
}

#[tokio::test(flavor = "multi_thread")]
async fn mulaw_at_8_khz_is_served() {
    let (server, _dir) = start(|_| {}).await;
    let q = "model=flux-general-en&encoding=mulaw&sample_rate=8000&eot_timeout_ms=600";
    let (mut ws, _) = connect(server.addr(), q).await.unwrap();
    let mut got = Vec::new();
    let pcm = audio(&[(true, 1000), (false, 1500)]);
    // Every other 16 kHz sample, to the nearest mu-law code.
    let mulaw: Vec<u8> = pcm
        .chunks(4)
        .map(|s| {
            let want = i32::from(i16::from_le_bytes([s[0], s[1]]));
            (0..=255u8)
                .min_by_key(|&c| (i32::from(voxasr_audio::g711::MULAW[c as usize]) - want).abs())
                .unwrap()
        })
        .collect();
    ws.send(Message::Binary(mulaw.into())).await.unwrap();
    read_for(&mut ws, Duration::from_millis(2500), &mut got).await;
    let names: Vec<String> = turns(&got).into_iter().map(|(e, _)| e).collect();
    assert_eq!(names, ["StartOfTurn", "EndOfTurn"], "{got:#?}");
}

/// Flux has no `KeepAlive`: pings keep a stream open, answered (LiveKit pings
/// after 2 s idle, the Go SDK every 60 s).
#[tokio::test(flavor = "multi_thread")]
async fn pings_are_answered_and_keep_a_stream_open() {
    let (server, _dir) = start(|o| o.turns.idle_timeout = Duration::from_millis(500)).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let mut pongs = 0;
    for _ in 0..6 {
        ws.send(Message::Ping(b"x".to_vec().into())).await.unwrap();
        let due = tokio::time::Instant::now() + Duration::from_millis(200);
        while let Ok(Some(m)) = tokio::time::timeout_at(due, ws.next()).await {
            match m.unwrap() {
                Message::Pong(_) => pongs += 1,
                Message::Close(c) => panic!("closed at a ping after {pongs} pongs: {c:?}"),
                _ => {}
            }
        }
    }
    assert_eq!(pongs, 6);
    let mut got = Vec::new();
    let close = until_close(&mut ws, &mut got).await;
    assert_eq!(
        close.flatten().map(|(c, _)| c),
        Some(1011),
        "the idle limit once the pings stop"
    );
}

/// A pong the client sends unasked is no ping (RFC 6455 section 5.5.3): a
/// stream sent pongs alone is idle, and closes at the idle limit while they
/// keep coming.
#[tokio::test(flavor = "multi_thread")]
async fn pongs_alone_do_not_keep_a_stream_open() {
    let (server, _dir) = start(|o| o.turns.idle_timeout = Duration::from_millis(400)).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let t0 = std::time::Instant::now();
    let close = loop {
        ws.send(Message::Pong(b"x".to_vec().into())).await.unwrap();
        let due = tokio::time::Instant::now() + Duration::from_millis(100);
        match tokio::time::timeout_at(due, ws.next()).await {
            Ok(Some(Ok(Message::Close(c)))) => break c.map(|c| u16::from(c.code)),
            Ok(Some(Ok(_))) | Err(_) => {}
            Ok(other) => panic!("{other:?}"),
        }
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "pongs kept the stream open"
        );
    };
    assert_eq!(close, Some(1011), "the idle limit");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_servers_keys_guard_v2_as_they_do_v1() {
    let (server, _dir) = start(|o| o.api_keys = vec!["secret".into()]).await;
    match connect(server.addr(), BASE).await {
        Err(WsError::Http(r)) => assert_eq!(r.status(), 401),
        other => panic!("{:?}", other.map(|_| ())),
    }
    let (mut ws, _) = connect_with(server.addr(), BASE, &[("authorization", "Token secret")])
        .await
        .unwrap();
    let mut got = Vec::new();
    read_for(&mut ws, Duration::from_millis(200), &mut got).await;
    assert_eq!(kind(&got[0]), "Connected");
}

/// Audio and messages keep a stream open as pings do.
#[tokio::test(flavor = "multi_thread")]
async fn audio_and_messages_keep_a_stream_open() {
    let (server, _dir) = start(|o| o.turns.idle_timeout = Duration::from_millis(500)).await;
    for message in [
        Message::Binary(audio(&[(false, 20)]).into()),
        Message::Text(r#"{"type":"KeepAlive"}"#.into()),
    ] {
        let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
        for _ in 0..6 {
            ws.send(message.clone()).await.unwrap();
            let due = tokio::time::Instant::now() + Duration::from_millis(200);
            while let Ok(Some(m)) = tokio::time::timeout_at(due, ws.next()).await {
                if let Message::Close(c) = m.unwrap() {
                    panic!("closed with {message:?} every 200 ms: {c:?}");
                }
            }
        }
        let mut got = Vec::new();
        let close = until_close(&mut ws, &mut got).await;
        assert_eq!(close.flatten().map(|(c, _)| c), Some(1011));
    }
}

/// A drain closes a /v2 stream as `CloseStream` does (`Server::drain`).
#[tokio::test(flavor = "multi_thread")]
async fn a_drain_closes_a_stream_as_close_stream_does() {
    let (server, _dir) = start(|o| o.drain_timeout = Duration::from_millis(300)).await;
    let (mut ws, _) = connect(server.addr(), BASE).await.unwrap();
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(true, 500)]), &mut got).await;
    let drained = tokio::spawn(server.drain());
    let close = until_close(&mut ws, &mut got).await;
    assert_eq!(close, Some(None), "{got:#?}");
    assert_eq!(
        event(got.last().unwrap()),
        "Update",
        "the close's last Update: {got:#?}"
    );
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .unwrap()
        .unwrap();
}

/// `--turn-scorer smart-turn` on ONNX Runtime's CPU provider, with a graph of Smart Turn's shape
/// (crates/turn's `tiny_turn.onnx`: the sigmoid of the features' mean, about 0.48 here) standing in
/// for the model: its score makes the eager end, which the silence scorer's 0 never does. Needs
/// ORT_DYLIB_PATH.
#[tokio::test(flavor = "multi_thread")]
async fn the_smart_turn_scorers_score_makes_the_eager_end() {
    let ort_dylib = std::env::var("ORT_DYLIB_PATH")
        .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library this test runs on");
    let (server, _dir) = start(|o| {
        o.turns.scorer = Scorer::SmartTurn {
            model: concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../turn/tests/fixtures/tiny_turn.onnx"
            )
            .into(),
            ort_dylib: Some(ort_dylib.into()),
        }
    })
    .await;
    let q = format!("{BASE}&eager_eot_threshold=0.3&eot_threshold=0.9&eot_timeout_ms=5000");
    let (mut ws, _) = connect(server.addr(), &q).await.unwrap();
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(true, 1000), (false, 1000)]), &mut got).await;
    let eager = got
        .iter()
        .find(|v| event(v) == "EagerEndOfTurn")
        .unwrap_or_else(|| panic!("no EagerEndOfTurn: {got:#?}"));
    let p = eager["end_of_turn_confidence"].as_f64().unwrap();
    assert!((0.3..0.9).contains(&p), "{eager}");
}

/// A smart-turn model that cannot be read stops the start with what is wrong.
#[tokio::test(flavor = "multi_thread")]
async fn a_smart_turn_model_that_cannot_be_read_stops_the_start() {
    let ort_dylib = std::env::var("ORT_DYLIB_PATH")
        .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library this test runs on");
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.turns.scorer = Scorer::SmartTurn {
        model: dir.path().join("missing.onnx"),
        ort_dylib: Some(ort_dylib.into()),
    };
    let err = match Server::start(o).await {
        Ok(_) => panic!("started with no model"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("smart-turn") && err.contains("missing.onnx"),
        "{err}"
    );
}

/// A pause is the detector's silence while no token has come. A tone too quiet for the fake
/// backend's tokens is speech to the fake detector, which hears speech in any frame that is not
/// digital silence: no turn ends in it, and the timeout counts from the digital silence after it.
#[tokio::test(flavor = "multi_thread")]
async fn a_pause_the_detector_hears_as_speech_ends_no_turn() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), &format!("{BASE}&eot_timeout_ms=1000"))
        .await
        .unwrap();
    let mut got = Vec::new();
    stream(
        &mut ws,
        &tones(&[(0.3, 1000), (0.001, 2000), (0.0, 1600)]),
        &mut got,
    )
    .await;
    let ctx = format!("{got:#?}");
    let ends: Vec<&Value> = got.iter().filter(|v| event(v) == "EndOfTurn").collect();
    assert_eq!(ends.len(), 1, "{ctx}");
    assert_eq!(ends[0]["trigger"], "timeout", "{ctx}");
    let at = ends[0]["audio_window_end"].as_f64().unwrap();
    assert!(
        (3.9..4.6).contains(&at),
        "the timeout 1 s into the digital silence from 3 s, not into the quiet tone from 1 s: {at} {ctx}"
    );
}

/// Under the level gate a voice 50 dB below
/// the caller is silence for the pause, once its level over the last 512 ms
/// is under the margin, 15 frames of 32 ms in: so the timeout runs from just
/// after the caller's end, where with no gate it runs from the quieter
/// voice's. The voice is one the fake recogniser hears as silence: the gate
/// leaves the recogniser alone, and a pause also waits out its tokens.
#[tokio::test(flavor = "multi_thread")]
async fn the_level_gate_lets_the_pause_run_under_a_quieter_voice() {
    let rule = voxasr_engine::voice::GateRule {
        margin_db: 10.0,
        percentile: 90.0,
        window_ms: 5_000,
    };
    for (gate, silent_from) in [(None, 3.0), (Some(rule), 1.0 + 15.0 * 0.032)] {
        let (server, _dir) = start(|o| o.turns.gate = gate).await;
        let (mut ws, _) = connect(server.addr(), &format!("{BASE}&eot_timeout_ms=1000"))
            .await
            .unwrap();
        let mut got = Vec::new();
        stream(
            &mut ws,
            &tones(&[(0.3, 1000), (0.001, 2000), (0.0, 1600)]),
            &mut got,
        )
        .await;
        let ctx = format!("{gate:?}: {got:#?}");
        let ends: Vec<&Value> = got.iter().filter(|v| event(v) == "EndOfTurn").collect();
        assert_eq!(ends.len(), 1, "{ctx}");
        assert_eq!(ends[0]["trigger"], "timeout", "{ctx}");
        let at = ends[0]["audio_window_end"].as_f64().unwrap();
        assert!(
            (silent_from + 0.9..silent_from + 1.6).contains(&at),
            "the timeout 1 s into the silence from {silent_from} s: {at} {ctx}"
        );
    }
}

/// /v2's pause needs the detector: a server started without one refuses /v2 and says why.
#[tokio::test(flavor = "multi_thread")]
async fn a_server_without_a_voice_detector_refuses_v2() {
    let (server, _dir) = start(|o| o.turns.vad = None).await;
    let err = connect(server.addr(), BASE).await.expect_err("refused");
    let WsError::Http(response) = err else {
        panic!("{err}")
    };
    assert_eq!(response.status(), 503);
    let body = String::from_utf8(response.body().clone().unwrap_or_default()).unwrap();
    assert!(body.contains("--turn-vad"), "{body}");
}

/// Beside the fake backend the turn models run on ONNX Runtime, so a turn model with no ONNX Runtime
/// library stops the start, naming the flag; the options parse without it, as a cuda start needs none.
#[tokio::test(flavor = "multi_thread")]
async fn a_turn_model_beside_the_fake_backend_with_no_onnx_runtime_stops_the_start_naming_the_flag()
{
    let model = || {
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../turn/tests/fixtures/tiny_vad.onnx"
        ))
    };
    for (what, set) in [
        (
            "--turn-scorer smart-turn",
            Box::new(move |o: &mut voxasr_server::Options| {
                o.turns.scorer = Scorer::SmartTurn {
                    model: model(),
                    ort_dylib: None,
                }
            }) as Box<dyn Fn(&mut voxasr_server::Options)>,
        ),
        (
            "--turn-vad",
            Box::new(move |o: &mut voxasr_server::Options| {
                o.turns.vad = Some(Vad::Silero {
                    model: model(),
                    ort_dylib: None,
                })
            }),
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        voxasr_server::fake::write_package(dir.path()).unwrap();
        let mut o = options(dir.path());
        set(&mut o);
        let err = match Server::start(o).await {
            Ok(_) => panic!("{what}: started with no ONNX Runtime"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("--ort-dylib or ORT_DYLIB_PATH") && err.contains(what),
            "{what}: {err}"
        );
    }
}

/// A detector model that cannot be read stops the start with what is wrong.
#[tokio::test(flavor = "multi_thread")]
async fn a_voice_detector_that_cannot_be_read_stops_the_start() {
    let ort_dylib = std::env::var("ORT_DYLIB_PATH")
        .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library this test runs on");
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.turns.vad = Some(Vad::Silero {
        model: dir.path().join("missing.onnx"),
        ort_dylib: Some(ort_dylib.into()),
    });
    let err = match Server::start(o).await {
        Ok(_) => panic!("started with no model"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("voice detector") && err.contains("missing.onnx"),
        "{err}"
    );
}

/// `--turn-vad` on ONNX Runtime's CPU provider, with a graph of Silero's tensors standing in for the model
/// (crates/turn's `tiny_vad.onnx`, whose output counts a stream's frames, so it hears speech from a
/// stream's second frame on): no turn ends at the timeout, as the fake backend's token gap alone would
/// end it. Needs ORT_DYLIB_PATH.
#[tokio::test(flavor = "multi_thread")]
async fn the_silero_detector_holds_a_turn_it_hears_as_speech() {
    let ort_dylib = std::env::var("ORT_DYLIB_PATH")
        .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library this test runs on");
    let (server, _dir) = start(|o| {
        o.turns.vad = Some(Vad::Silero {
            model: concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../turn/tests/fixtures/tiny_vad.onnx"
            )
            .into(),
            ort_dylib: Some(ort_dylib.into()),
        })
    })
    .await;
    let (mut ws, _) = connect(server.addr(), &format!("{BASE}&eot_timeout_ms=1000"))
        .await
        .unwrap();
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(true, 1000), (false, 1600)]), &mut got).await;
    let names: Vec<String> = turns(&got).into_iter().map(|(e, _)| e).collect();
    assert_eq!(names, ["StartOfTurn"], "{got:#?}");
}

/// The detector is /v2's own precondition, checked before the warmth and
/// counted `unavailable`: a server without one says so while it warms, and
/// counts no warming refusal.
#[tokio::test(flavor = "multi_thread")]
async fn without_a_voice_detector_v2_is_refused_before_the_warmth_and_counted_unavailable() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.turns.vad = None;
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let err = connect(starting.addr(), BASE).await.expect_err("refused");
    let WsError::Http(response) = err else {
        panic!("{err}")
    };
    assert_eq!(response.status(), 503);
    let body = String::from_utf8(response.body().clone().unwrap_or_default()).unwrap();
    assert!(
        body.contains("--turn-vad"),
        "the detector's refusal, not the warmth's: {body}"
    );
    let server = starting.ready().await.unwrap();
    let mut tcp = TcpStream::connect(server.addr()).await.unwrap();
    tokio::io::AsyncWriteExt::write_all(
        &mut tcp,
        b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await
    .unwrap();
    let mut raw = String::new();
    tokio::io::AsyncReadExt::read_to_string(&mut tcp, &mut raw)
        .await
        .unwrap();
    assert!(
        raw.contains(r#"voxasr_refused_connects_total{reason="unavailable"} 1"#),
        "{raw}"
    );
    assert!(
        !raw.contains(r#"voxasr_refused_connects_total{reason="warming_up"} 1"#),
        "{raw}"
    );
    server.drain().await;
}

/// A connect refused for want of room is a 503, counted `full` once
/// (`connect`).
#[tokio::test(flavor = "multi_thread")]
async fn a_connect_refused_for_want_of_room_is_counted_full_once() {
    let (server, _dir) = start(|o| o.max_streams = Some(1)).await;
    let (_held, _) = connect(server.addr(), BASE).await.unwrap();
    let err = connect(server.addr(), BASE).await.expect_err("refused");
    let WsError::Http(response) = err else {
        panic!("{err}")
    };
    assert_eq!(response.status(), 503);
    let mut tcp = TcpStream::connect(server.addr()).await.unwrap();
    tokio::io::AsyncWriteExt::write_all(
        &mut tcp,
        b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await
    .unwrap();
    let mut raw = String::new();
    tokio::io::AsyncReadExt::read_to_string(&mut tcp, &mut raw)
        .await
        .unwrap();
    assert!(
        raw.contains(r#"voxasr_refused_connects_total{reason="full"} 1"#),
        "{raw}"
    );
}

/// `/metrics`' text.
async fn metrics_text(addr: SocketAddr) -> String {
    let mut tcp = TcpStream::connect(addr).await.unwrap();
    tokio::io::AsyncWriteExt::write_all(
        &mut tcp,
        b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await
    .unwrap();
    let mut raw = String::new();
    tokio::io::AsyncReadExt::read_to_string(&mut tcp, &mut raw)
        .await
        .unwrap();
    raw
}

/// The isolator for `streams` streams beside the fake backend, `fake` in place of the cuda one, its weights a
/// small file in `dir`, outside the package's, with a pin of its own.
fn isolating(o: &mut Options, dir: &std::path::Path, streams: usize, fake: FakeIsolator) {
    use sha2::Digest;
    let weights = dir.join("weights.safetensors");
    std::fs::write(&weights, b"the isolator's weights").unwrap();
    o.isolator.streams = streams;
    o.isolator.pin.bytes = std::fs::metadata(&weights).unwrap().len();
    o.isolator.pin.sha256 = sha2::Sha256::digest(std::fs::read(&weights).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    o.isolator.weights = Some(weights);
    let Device::Fake(device) = &mut o.device else {
        panic!("the fake backend")
    };
    device.isolator = fake;
}

async fn start_isolating(streams: usize, fake: FakeIsolator) -> (Server, [tempfile::TempDir; 2]) {
    let (dir, weights) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    isolating(&mut o, weights.path(), streams, fake);
    (Server::start(o).await.unwrap(), [dir, weights])
}

/// The 400 for a bad parameter, its body.
async fn refused_400(addr: SocketAddr, query: &str) -> String {
    match connect(addr, query).await {
        Err(WsError::Http(r)) => {
            assert_eq!(r.status(), 400, "{query}");
            String::from_utf8(r.body().clone().unwrap_or_default()).unwrap()
        }
        other => panic!("{query}: {:?}", other.map(|_| ())),
    }
}

/// With no isolator, `isolate=true` is a bad parameter naming the flag, counted `bad_request`; nothing about the
/// isolator is read at start, not even a weights file that is not there.
#[tokio::test(flavor = "multi_thread")]
async fn isolate_true_without_an_isolator_is_a_bad_parameter_naming_the_flag() {
    let (server, _dir) = start(|o| {
        o.isolator.weights = Some("/nonexistent/isolator.safetensors".into());
    })
    .await;
    let body = refused_400(server.addr(), &format!("{BASE}&isolate=true")).await;
    assert!(body.contains("--isolator-streams"), "{body}");
    let raw = metrics_text(server.addr()).await;
    assert!(
        raw.contains(r#"voxasr_refused_connects_total{reason="bad_request"} 1"#),
        "{raw}"
    );
    let (_ws, response) = connect(server.addr(), &format!("{BASE}&isolate=false"))
        .await
        .unwrap();
    assert!(!response.headers().contains_key("voxasr-isolate"));
}

/// An isolated stream's 101 carries `voxasr-isolate: on`, and its detector hears the isolator's audio: here
/// silence, so the pause runs from the end of the tokens, where a stream that is not isolated hears the quiet
/// tone as speech and carries no header.
#[tokio::test(flavor = "multi_thread")]
async fn an_isolated_streams_detector_hears_the_isolator_and_its_upgrade_says_so() {
    let silent = FakeIsolator {
        scale: 0.0,
        ..Default::default()
    };
    let (server, _dir) = start_isolating(2, silent).await;
    for (isolate, from) in [(true, 1.0), (false, 3.0)] {
        let query = format!("{BASE}&eot_timeout_ms=1000&isolate={isolate}");
        let (mut ws, response) = connect(server.addr(), &query).await.unwrap();
        assert_eq!(
            response
                .headers()
                .get("voxasr-isolate")
                .map(|v| v.to_str().unwrap()),
            isolate.then_some("on"),
            "{query}"
        );
        let mut got = Vec::new();
        stream(
            &mut ws,
            &tones(&[(0.3, 1000), (0.001, 2000), (0.0, 1600)]),
            &mut got,
        )
        .await;
        let ctx = format!("{query}: {got:#?}");
        let ends: Vec<&Value> = got.iter().filter(|v| event(v) == "EndOfTurn").collect();
        assert_eq!(ends.len(), 1, "{ctx}");
        let at = ends[0]["audio_window_end"].as_f64().unwrap();
        assert!(
            (from + 0.9..from + 1.7).contains(&at),
            "the timeout 1 s into what the detector hears as silence from {from} s: {at} {ctx}"
        );
        drop(ws);
    }
}

/// Past the isolator's streams `isolate=true` is refused for room, counted `isolator_full`; a stream that is not
/// isolated still comes in, and the gauge counts the isolated one.
#[tokio::test(flavor = "multi_thread")]
async fn past_the_isolators_streams_isolate_true_is_refused_for_room() {
    let (server, _dir) = start_isolating(1, FakeIsolator::default()).await;
    let (_held, _) = connect(server.addr(), &format!("{BASE}&isolate=true"))
        .await
        .unwrap();
    let err = connect(server.addr(), &format!("{BASE}&isolate=true"))
        .await
        .expect_err("refused");
    let WsError::Http(response) = err else {
        panic!("{err}")
    };
    assert_eq!(response.status(), 503);
    let (_plain, _) = connect(server.addr(), BASE).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let raw = metrics_text(server.addr()).await;
    assert!(
        raw.contains(r#"voxasr_refused_connects_total{reason="isolator_full"} 1"#),
        "{raw}"
    );
    assert!(raw.contains("voxasr_isolated_streams 1\n"), "{raw}");
    assert!(raw.contains("voxasr_isolator_step_seconds_count"), "{raw}");
}

/// A stream ending at the isolator's streams leaves its row to the next: that stream's 101 carries the header and
/// no stream falls back for want of a row.
#[tokio::test(flavor = "multi_thread")]
async fn at_the_isolators_streams_an_ended_streams_row_takes_the_next() {
    let (server, _dir) = start_isolating(1, FakeIsolator::default()).await;
    let query = format!("{BASE}&isolate=true");
    let (mut first, _) = connect(server.addr(), &query).await.unwrap();
    let mut got = Vec::new();
    stream(&mut first, &audio(&[(true, 300)]), &mut got).await;
    text(&mut first, r#"{"type":"CloseStream"}"#).await;
    until_close(&mut first, &mut got).await;
    // The count falls when the engine reaps the stream, a tick or two after its close.
    let mut tries = 0;
    let (mut next, response) = loop {
        match connect(server.addr(), &query).await {
            Ok(admitted) => break admitted,
            Err(WsError::Http(r)) if r.status() == 503 && tries < 50 => {
                tries += 1;
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Err(e) => panic!("{e}"),
        }
    };
    assert_eq!(response.headers()["voxasr-isolate"], "on");
    let mut got = Vec::new();
    stream(&mut next, &audio(&[(true, 600), (false, 200)]), &mut got).await;
    let raw = metrics_text(server.addr()).await;
    assert!(!raw.contains("voxasr_isolator_fallbacks_total"), "{raw}");
    assert!(raw.contains("voxasr_isolated_streams 1\n"), "{raw}");
}

/// An isolator whose thread ends: its stream falls back to the client's audio and carries on, the fall back is
/// counted with its cause, the isolated count is 0, and the next `isolate=true` is a bad parameter.
#[tokio::test(flavor = "multi_thread")]
async fn after_the_isolators_thread_ends_isolate_true_is_a_bad_parameter() {
    let ending = FakeIsolator {
        end_at: Some(5),
        ..Default::default()
    };
    let (server, _dir) = start_isolating(2, ending).await;
    let (mut ws, response) = connect(server.addr(), &format!("{BASE}&isolate=true"))
        .await
        .unwrap();
    assert_eq!(response.headers()["voxasr-isolate"], "on");
    let mut got = Vec::new();
    stream(&mut ws, &audio(&[(true, 600), (false, 400)]), &mut got).await;
    assert!(
        got.iter().any(|v| event(v) == "StartOfTurn"),
        "the stream carries on with the client's audio: {got:#?}"
    );
    let body = refused_400(server.addr(), &format!("{BASE}&isolate=true")).await;
    assert!(body.contains("--isolator-streams"), "{body}");
    let raw = metrics_text(server.addr()).await;
    assert!(
        raw.contains(r#"voxasr_isolator_fallbacks_total{cause="thread_lost"} 1"#),
        "{raw}"
    );
    assert!(raw.contains("voxasr_isolated_streams 0\n"), "{raw}");
    assert!(
        raw.contains(r#"voxasr_refused_connects_total{reason="bad_request"} 1"#),
        "{raw}"
    );
}

/// A start whose isolator time at its streams, with the host's fixed part, does not fit the tick is refused,
/// naming the most that fit; with the tick rule off as well.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_whose_isolator_does_not_fit_the_tick_is_refused_naming_the_most_that_fit() {
    // 1 ms a stream and the host's 0.32 ms: 19 fit a 20 ms tick.
    let slow = FakeIsolator {
        stream_cost: Duration::from_millis(1),
        ..Default::default()
    };
    for tick_rule in [true, false] {
        let (dir, weights) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        voxasr_server::fake::write_package(dir.path()).unwrap();
        let mut o = options(dir.path());
        o.tick_rule = tick_rule;
        isolating(&mut o, weights.path(), 20, slow.clone());
        let err = Server::start(o).await.err().expect("refused").to_string();
        assert!(
            err.starts_with("the isolator: --isolator-streams 20:")
                && err.ends_with("at most 19 fit"),
            "{tick_rule}: {err}"
        );
        let mut o = options(dir.path());
        o.tick_rule = tick_rule;
        isolating(&mut o, weights.path(), 19, slow.clone());
        Server::start(o).await.unwrap().drain().await;
    }
}

/// The isolator's curve reaches the tick rule: with a recogniser step of 10 ms a row, linear from none, and 6 ms an
/// isolated stream, two isolated streams fit the 20 ms tick (0.32 + 2.5 + 12 ms) and a third is refused for the
/// tick (0.32 + 3.75 + 18 ms), under a cap of 3 that a start at the isolator's time alone allows.
#[tokio::test(flavor = "multi_thread")]
async fn the_isolators_time_counts_in_the_tick_rule() {
    let (dir, weights) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    let slow = FakeIsolator {
        stream_cost: Duration::from_millis(6),
        ..Default::default()
    };
    isolating(&mut o, weights.path(), 3, slow);
    let Device::Fake(device) = &mut o.device else {
        panic!("the fake backend")
    };
    device.step_cost = Duration::from_millis(10);
    let server = Server::start(o).await.unwrap();
    let query = format!("{BASE}&isolate=true");
    let (_first, _) = connect(server.addr(), &query).await.unwrap();
    let (_second, _) = connect(server.addr(), &query).await.unwrap();
    let err = connect(server.addr(), &query).await.expect_err("refused");
    let WsError::Http(response) = err else {
        panic!("{err}")
    };
    assert_eq!(response.status(), 503);
    let raw = metrics_text(server.addr()).await;
    assert!(
        raw.contains(r#"voxasr_refused_connects_total{reason="tick"} 1"#),
        "{raw}"
    );
}
