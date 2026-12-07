//! OpenAI Realtime transcription on the fake backend over a real socket. The
//! fake emits one token per 80 ms encoder frame with sound, cycling through
//! "hello world.", and none on silence.
#![cfg(feature = "fake")]

use std::net::SocketAddr;
use std::time::Duration;

use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{HeaderValue, Response};
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use voxasr_server::{Device, FakeDevice, Floors, Holds, Options, Precision, Server, Source};

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;
type Connected = Result<(Ws, Response<Option<Vec<u8>>>), WsError>;

async fn start(edit: impl FnOnce(&mut Options)) -> (Server, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    edit(&mut o);
    (Server::start(o).await.unwrap(), dir)
}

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
        turns: Default::default(),
    }
}

async fn connect(addr: SocketAddr, query: &str, headers: &[(&'static str, &str)]) -> Connected {
    let mut req = format!("ws://127.0.0.1:{}/v1/realtime?{query}", addr.port())
        .into_client_request()
        .unwrap();
    for (k, v) in headers {
        req.headers_mut()
            .insert(*k, HeaderValue::from_str(v).unwrap());
    }
    tokio_tungstenite::connect_async(req).await
}

fn refused(r: Connected) -> (u16, Value) {
    match r {
        Err(WsError::Http(resp)) => (
            resp.status().as_u16(),
            serde_json::from_slice(resp.body().as_deref().unwrap_or(b"null")).unwrap(),
        ),
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("upgraded"),
    }
}

async fn next(ws: &mut Ws) -> Value {
    loop {
        match tokio::time::timeout(Duration::from_secs(20), ws.next()).await {
            Ok(Some(Ok(Message::Text(t)))) => return serde_json::from_str(&t).unwrap(),
            Ok(Some(Ok(Message::Ping(_) | Message::Pong(_)))) => {}
            other => panic!("not an event: {other:?}"),
        }
    }
}

/// Every event up to and including the first of `kind`.
async fn until(ws: &mut Ws, kind: &str) -> Vec<Value> {
    let mut got = Vec::new();
    loop {
        let e = next(ws).await;
        let done = e["type"] == kind;
        got.push(e);
        if done {
            return got;
        }
    }
}

async fn until_close(ws: &mut Ws) -> (Vec<Value>, Option<(u16, String)>) {
    let mut got = Vec::new();
    loop {
        match tokio::time::timeout(Duration::from_secs(20), ws.next()).await {
            Err(_) => panic!("nothing for 20 s after {got:?}"),
            Ok(Some(Ok(Message::Text(t)))) => got.push(serde_json::from_str(&t).unwrap()),
            Ok(Some(Ok(Message::Close(c)))) => {
                return (got, c.map(|c| (u16::from(c.code), c.reason.to_string())));
            }
            Ok(Some(Ok(_))) => {}
            Ok(Some(Err(e))) => panic!("{e} after {got:?}"),
            Ok(None) => return (got, None),
        }
    }
}

async fn send(ws: &mut Ws, v: Value) {
    ws.send(Message::Text(v.to_string().into())).await.unwrap();
}

/// `seconds` of a 440 Hz tone at 24 kHz PCM16, then `silence` seconds of silence.
fn pcm24(seconds: f32, silence: f32) -> Vec<u8> {
    let tone = (0..(24_000.0 * seconds) as usize).map(|i| {
        (0.3 * 32767.0 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24_000.0).sin()) as i16
    });
    let quiet = std::iter::repeat_n(0i16, (24_000.0 * silence) as usize);
    tone.chain(quiet).flat_map(i16::to_le_bytes).collect()
}

/// `pcm` in 50 ms appends, as LiveKit sends them.
async fn append(ws: &mut Ws, pcm: &[u8]) {
    for chunk in pcm.chunks(2400) {
        let audio = base64::engine::general_purpose::STANDARD.encode(chunk);
        send(
            ws,
            json!({"type": "input_audio_buffer.append", "audio": audio}),
        )
        .await;
    }
}

/// LiveKit 1.8.10's update for a server-VAD model.
fn livekit_update(model: &str) -> Value {
    json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "format": {"rate": 24000, "type": "audio/pcm"},
        "transcription": {"model": model, "language": "en"},
        "turn_detection": {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 600,
                           "silence_duration_ms": 350}}}}})
}

async fn get(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut tcp = TcpStream::connect(addr).await.unwrap();
    tcp.write_all(
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .unwrap();
    let mut raw = Vec::new();
    tcp.read_to_end(&mut raw).await.unwrap();
    let raw = String::from_utf8(raw).unwrap();
    let status = raw.split(' ').nth(1).unwrap().parse().unwrap();
    (status, raw.split_once("\r\n\r\n").unwrap().1.to_owned())
}

const Q: &str = "intent=transcription&model=gpt-4o-mini-transcribe";

#[tokio::test(flavor = "multi_thread")]
async fn a_session_runs_from_created_to_completed_under_one_item_id() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), Q, &[("authorization", "Bearer anything")])
        .await
        .unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    append(&mut ws, &pcm24(1.0, 1.0)).await;
    let got = until(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await;
    let kinds: Vec<&str> = got.iter().map(|e| e["type"].as_str().unwrap()).collect();
    let at = |k: &str| {
        kinds
            .iter()
            .position(|x| *x == k)
            .unwrap_or_else(|| panic!("no {k}: {kinds:?}"))
    };
    assert!(
        at("input_audio_buffer.speech_started")
            < at("conversation.item.input_audio_transcription.delta")
    );
    assert!(at("input_audio_buffer.speech_stopped") < at("input_audio_buffer.committed"));
    let completed = got.last().unwrap();
    assert!(
        !completed["transcript"].as_str().unwrap().is_empty(),
        "{completed}"
    );
    assert!(
        got.iter()
            .filter(|e| e.get("item_id").is_some())
            .all(|e| e["item_id"] == completed["item_id"]),
        "{got:?}"
    );
    ws.close(None).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn any_key_is_accepted_unless_keys_are_configured() {
    let (server, _dir) = start(|_| {}).await;
    let (_, resp) = connect(server.addr(), Q, &[]).await.unwrap();
    assert!(
        resp.headers().get("sec-websocket-protocol").is_none(),
        "none offered, none answered"
    );
    let (server, _dir) = start(|o| o.api_keys = vec!["k1".into()]).await;
    let a = server.addr();
    let (status, body) = refused(connect(a, Q, &[]).await);
    assert_eq!(status, 401);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(
        refused(connect(a, Q, &[("authorization", "Bearer k2")]).await).0,
        401
    );
    connect(a, Q, &[("authorization", "Bearer k1")])
        .await
        .unwrap();
    let (_, resp) = connect(
        a,
        Q,
        &[(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.k1",
        )],
    )
    .await
    .unwrap();
    assert_eq!(resp.headers()["sec-websocket-protocol"], "realtime");
    let wrong = connect(
        a,
        Q,
        &[(
            "sec-websocket-protocol",
            "realtime, openai-insecure-api-key.k2",
        )],
    )
    .await;
    assert_eq!(refused(wrong).0, 401);
}

#[tokio::test(flavor = "multi_thread")]
async fn what_cannot_be_served_is_refused_at_the_upgrade() {
    let (server, _dir) = start(|o| o.max_streams = Some(1)).await;
    let a = server.addr();
    let (status, body) = refused(connect(a, "model=gpt-4o-mini-transcribe", &[]).await);
    assert_eq!(status, 400);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("intent=transcription")
    );
    assert_eq!(
        refused(connect(a, "intent=transcription&lookahead_ms=560", &[]).await).0,
        400
    );
    let _held = connect(a, Q, &[]).await.unwrap();
    let (status, body) = refused(connect(a, Q, &[]).await);
    assert_eq!(status, 503);
    assert_eq!(body["error"]["type"], "server_error");
    assert!(
        get(a, "/metrics")
            .await
            .1
            .contains("voxasr_refused_connects_total{reason=\"full\"} 1")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_first_update_naming_another_lookahead_moves_the_stream_there() {
    let (server, _dir) = start(|o| o.lookaheads = vec![160, 560]).await;
    let a = server.addr();
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    send(&mut ws, livekit_update("voxasr-560")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    append(&mut ws, &pcm24(1.0, 1.5)).await;
    until(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await;
    let metrics = get(a, "/metrics").await.1;
    assert!(
        metrics.contains("voxasr_streams{lookahead_ms=\"560\"} 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("voxasr_streams{lookahead_ms=\"160\"} 0"),
        "{metrics}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn another_lookahead_once_audio_is_in_is_counted_and_not_an_error() {
    let (server, _dir) = start(|o| o.lookaheads = vec![160, 560]).await;
    let a = server.addr();
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    next(&mut ws).await;
    append(&mut ws, &pcm24(0.2, 0.0)).await;
    send(&mut ws, livekit_update("voxasr-560")).await;
    let reply = until(&mut ws, "session.updated").await;
    assert!(reply.iter().all(|e| e["type"] != "error"), "{reply:?}");
    let metrics = get(a, "/metrics").await.1;
    assert!(
        metrics.contains("voxasr_realtime_lookahead_ignored_total 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains("voxasr_streams{lookahead_ms=\"160\"} 1"),
        "{metrics}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drain_completes_the_open_item_and_closes_normally() {
    let (server, _dir) = start(|o| o.drain_timeout = Duration::from_millis(300)).await;
    let a = server.addr();
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    next(&mut ws).await;
    append(&mut ws, &pcm24(1.0, 0.0)).await;
    until(&mut ws, "conversation.item.input_audio_transcription.delta").await;
    let drained = tokio::spawn(server.drain());
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    assert!(
        got.iter()
            .any(|e| e["type"] == "conversation.item.input_audio_transcription.completed"),
        "{got:?}"
    );
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .unwrap()
        .unwrap();
}

/// `Server::drain`'s lame-duck period: a session opened within it runs to its
/// completed item, one still open when it ends drains like any other, and
/// one opened after it is refused with OpenAI's error body.
#[tokio::test(flavor = "multi_thread")]
async fn a_lame_duck_period_serves_a_new_session_then_refuses() {
    let lame_duck = Duration::from_millis(1500);
    let (server, _dir) = start(|o| {
        o.lame_duck = lame_duck;
        o.drain_timeout = Duration::from_millis(5000);
    })
    .await;
    let a = server.addr();
    let started = std::time::Instant::now();
    let drained = tokio::spawn(server.drain());
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(get(a, "/ready").await.0, 503);

    let (mut ws, _) = connect(a, Q, &[])
        .await
        .expect("a connect within the lame-duck period is taken");
    let (mut held, _) = connect(a, Q, &[])
        .await
        .expect("a connect within the lame-duck period is taken");
    assert!(started.elapsed() < lame_duck, "taken within the period");
    assert_eq!(next(&mut held).await["type"], "session.created");
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    append(&mut ws, &pcm24(0.3, 0.6)).await;

    tokio::time::sleep(lame_duck.saturating_sub(started.elapsed()) + Duration::from_millis(100))
        .await;
    let (status, body) = refused(connect(a, Q, &[]).await);
    assert_eq!(status, 503);
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("draining"),
        "{body}"
    );

    let got = until(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await;
    assert!(got.iter().all(|e| e["type"] != "error"), "{got:?}");
    assert!(
        !got.last().unwrap()["transcript"]
            .as_str()
            .unwrap()
            .is_empty(),
        "{got:?}"
    );
    ws.close(None).await.unwrap();
    let (got, close) = until_close(&mut held).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn an_idle_session_is_finished_and_closed_normally() {
    let (server, _dir) = start(|o| o.idle_timeout = Duration::from_millis(400)).await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    next(&mut ws).await;
    let (_, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reopen_at_capacity_takes_the_slot_its_own_stream_gives_up() {
    let (server, _dir) = start(|o| {
        o.lookaheads = vec![160, 560];
        o.max_streams = Some(1);
    })
    .await;
    let a = server.addr();
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    send(&mut ws, livekit_update("voxasr-560")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    append(&mut ws, &pcm24(1.0, 1.5)).await;
    let got = until(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await;
    assert!(got.iter().all(|e| e["type"] != "error"), "{got:?}");
    let metrics = get(a, "/metrics").await.1;
    assert!(
        metrics.contains("voxasr_streams{lookahead_ms=\"560\"} 1"),
        "{metrics}"
    );
    assert!(!metrics.contains("reason=\"full\""), "{metrics}");
}

/// A 16 kHz WAV of a tone then as much silence, posted whole to the file
/// endpoint; the socket stays open, its answer unread, while the file runs.
async fn a_file_running(addr: SocketAddr, seconds: f32) -> TcpStream {
    let n = (16_000.0 * seconds) as usize;
    let mut pcm: Vec<u8> = (0..n)
        .flat_map(|i| {
            ((0.3 * 32767.0 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
                as i16)
                .to_le_bytes()
        })
        .collect();
    pcm.extend(vec![0u8; 2 * n]);
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + pcm.len() as u32).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(16_000u32.to_le_bytes());
    wav.extend(32_000u32.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((pcm.len() as u32).to_le_bytes());
    wav.extend(pcm);
    let boundary = "voxasr-test-boundary";
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nx\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    )
    .into_bytes();
    body.extend(wav);
    body.extend(format!("\r\n--{boundary}--\r\n").as_bytes());
    let head = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    let mut tcp = TcpStream::connect(addr).await.unwrap();
    tcp.write_all(head.as_bytes()).await.unwrap();
    tcp.write_all(&body).await.unwrap();
    tcp
}

/// A reopen refused for want of room is tried again for a few ticks and
/// counted once, on its last try (`connect::reopen`): a file fills the 560 ms
/// group (its 28 a window capped at the group's 8), so a session moving
/// there is refused, as group_full, once.
#[tokio::test(flavor = "multi_thread")]
async fn a_reopen_refused_for_want_of_room_is_counted_once() {
    let (server, _dir) = start(|o| {
        o.lookaheads = vec![160, 560];
        o.max_streams = Some(8);
    })
    .await;
    let a = server.addr();
    let _file = a_file_running(a, 30.0).await;
    let t0 = std::time::Instant::now();
    while !get(a, "/metrics")
        .await
        .1
        .contains(r#"voxasr_streams{lookahead_ms="560"} 1"#)
    {
        assert!(t0.elapsed() < Duration::from_secs(5), "the file never ran");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    send(&mut ws, livekit_update("voxasr-560")).await;
    let got = until(&mut ws, "error").await;
    let error = got.last().unwrap();
    assert!(
        error.to_string().contains("560 ms group is at capacity"),
        "{error}"
    );
    let metrics = get(a, "/metrics").await.1;
    let refusals: Vec<&str> = metrics
        .lines()
        .filter(|l| l.starts_with("voxasr_refused_connects_total{") && !l.ends_with(" 0"))
        .collect();
    assert_eq!(
        refusals,
        [r#"voxasr_refused_connects_total{reason="group_full"} 1"#],
        "{metrics}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_binary_frame_is_counted_and_the_session_goes_on() {
    let (server, _dir) = start(|_| {}).await;
    let a = server.addr();
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    // Pipecat's optional keepalive sends raw PCM this way.
    ws.send(Message::Binary(vec![0u8; 960].into()))
        .await
        .unwrap();
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    let metrics = get(a, "/metrics").await.1;
    assert!(
        metrics.contains("voxasr_realtime_binary_frames_total 1"),
        "{metrics}"
    );
}

/// Whether every `voxasr_lag_seconds` observation is at or under the bucket
/// bound `le`, as `/metrics` writes it, and there is at least one.
fn every_lag_at_or_under(metrics: &str, le: &str) -> bool {
    let sum = |prefix: &str| -> f64 {
        metrics
            .lines()
            .filter(|l| l.starts_with(prefix))
            .filter_map(|l| l.rsplit(' ').next()?.parse::<f64>().ok())
            .sum()
    };
    let count = sum("voxasr_lag_seconds_count");
    let under: f64 = metrics
        .lines()
        .filter(|l| {
            l.starts_with("voxasr_lag_seconds_bucket") && l.contains(&format!("le=\"{le}\""))
        })
        .filter_map(|l| l.rsplit(' ').next()?.parse::<f64>().ok())
        .sum();
    count > 0.0 && under == count
}

#[tokio::test(flavor = "multi_thread")]
async fn a_windows_lag_counts_from_its_audio_not_from_when_the_session_opened() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    // Open and silent for longer than any of its windows may take.
    tokio::time::sleep(Duration::from_secs(1)).await;
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    append(&mut ws, &pcm24(0.5, 1.0)).await;
    until(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await;
    let (_, metrics) = get(server.addr(), "/metrics").await;
    assert!(every_lag_at_or_under(&metrics, "0.32"), "{metrics}");
    ws.close(None).await.unwrap();
}

/// A window's lag counts from when the audio completing it came in, not from
/// when the session began to wait for it: a second's pause
/// before an append that completes windows by itself adds nothing to their
/// lag.
#[tokio::test(flavor = "multi_thread")]
async fn a_pause_between_appends_is_not_in_a_windows_lag() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    append(&mut ws, &pcm24(0.5, 0.0)).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    let audio = base64::engine::general_purpose::STANDARD.encode(pcm24(0.5, 1.0));
    send(
        &mut ws,
        json!({"type": "input_audio_buffer.append", "audio": audio}),
    )
    .await;
    until(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await;
    let (_, metrics) = get(server.addr(), "/metrics").await;
    assert!(every_lag_at_or_under(&metrics, "0.32"), "{metrics}");
    ws.close(None).await.unwrap();
}

/// A commit asked 160 ms after the speech completes the item
/// with the piece the model emits after the audio (the fake's trailing
/// "?"), and the next item does not begin with it.
#[tokio::test(flavor = "multi_thread")]
async fn a_commit_completes_with_the_piece_emitted_after_the_audio() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(
        &mut ws,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
            "format": {"rate": 24000, "type": "audio/pcm"},
            "transcription": {"model": "gpt-4o-mini-transcribe"}, "turn_detection": null}}}}),
    )
    .await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    let completed = "conversation.item.input_audio_transcription.completed";
    append(&mut ws, &pcm24(1.0, 0.16)).await;
    send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let first = until(&mut ws, completed).await.last().unwrap().clone();
    let text = |e: &Value| e["transcript"].as_str().unwrap().to_owned();
    assert!(text(&first).ends_with('?'), "{first}");
    append(&mut ws, &pcm24(0.0, 0.64)).await;
    append(&mut ws, &pcm24(1.0, 0.16)).await;
    send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let second = until(&mut ws, completed).await.last().unwrap().clone();
    assert!(
        !text(&second).is_empty() && !text(&second).starts_with('?'),
        "{second}"
    );
    ws.close(None).await.unwrap();
}

/// With a hold of four windows (`floors::Holds`) and the next tone inside it, the
/// first item's speech_stopped and completed go out before the second's
/// speech_started, and the transcripts are the hold 0's.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_final_goes_out_before_the_next_items_speech_started() {
    let completed = "conversation.item.input_audio_transcription.completed";
    let mut want = None;
    for hold in [0, 4] {
        let (server, _dir) = start(|o| o.word_hold = Holds::Every(hold)).await;
        let (mut ws, _) = connect(server.addr(), Q, &[("authorization", "Bearer anything")])
            .await
            .unwrap();
        assert_eq!(next(&mut ws).await["type"], "session.created");
        send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
        assert_eq!(next(&mut ws).await["type"], "session.updated");
        append(&mut ws, &[pcm24(1.0, 1.0), pcm24(1.0, 2.0)].concat()).await;
        let mut got = until(&mut ws, completed).await;
        got.extend(until(&mut ws, completed).await);
        let kinds: Vec<&str> = got.iter().map(|e| e["type"].as_str().unwrap()).collect();
        let nth = |k: &str, n: usize| {
            kinds
                .iter()
                .enumerate()
                .filter(|(_, x)| **x == k)
                .nth(n)
                .map(|(i, _)| i)
                .unwrap_or_else(|| panic!("hold {hold}: no {k} {n}: {kinds:?}"))
        };
        assert!(
            nth("input_audio_buffer.speech_stopped", 0) < nth(completed, 0),
            "hold {hold}: {kinds:?}"
        );
        assert!(
            nth(completed, 0) < nth("input_audio_buffer.speech_started", 1),
            "hold {hold}: {kinds:?}"
        );
        let transcripts: Vec<_> = got
            .iter()
            .filter(|e| e["type"] == completed)
            .map(|e| e["transcript"].clone())
            .collect();
        match &want {
            None => want = Some(transcripts),
            Some(w) => assert_eq!(&transcripts, w, "hold {hold}: the transcripts of hold 0"),
        }
        server.drain().await;
    }
}

/// The splitting package at 80 ms gives a sound's first token "hello" and
/// its end "."; after a 20 ms sound, a 640 ms pause ends "hello." by the
/// ratio rule's 350 ms stop on the frame before the next sound's "lo". At
/// hold 0 the first item completes as "hello."; a hold of one window
/// withdraws that end: both sounds are one item, every delta before its
/// completed under its id, and one speech_stopped before it.
#[tokio::test(flavor = "multi_thread")]
async fn a_withdrawn_end_gives_one_item_its_deltas_growing_through_it() {
    let completed = "conversation.item.input_audio_transcription.completed";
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
        let (mut ws, _) = connect(server.addr(), Q, &[("authorization", "Bearer anything")])
            .await
            .unwrap();
        assert_eq!(next(&mut ws).await["type"], "session.created");
        send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
        assert_eq!(next(&mut ws).await["type"], "session.updated");
        let pause = [&pcm24(0.5, 0.0)[..960], &pcm24(0.0, 0.64)].concat();
        append(&mut ws, &[pause, pcm24(0.5, 2.0)].concat()).await;
        let got = until(&mut ws, completed).await;
        let done = got.last().unwrap();
        let first = done["transcript"].as_str().unwrap().to_owned();
        if hold == 0 {
            assert_eq!(first, "hello.", "{got:?}");
            server.drain().await;
            continue;
        }
        assert!(
            first.starts_with("hello.lo "),
            "one item for the sound: {first:?}"
        );
        let item = done["item_id"].clone();
        let kinds: Vec<&str> = got.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds
                .iter()
                .filter(|k| **k == "input_audio_buffer.speech_stopped")
                .count(),
            1,
            "{kinds:?}"
        );
        for e in got
            .iter()
            .filter(|e| e["type"] == "conversation.item.input_audio_transcription.delta")
        {
            assert_eq!(e["item_id"], item, "every delta the one item's: {e}");
        }
        server.drain().await;
    }
}

/// A session moved into another group by its first update keeps the word hold
/// there: at 80 ms, reached from the 160 ms default, a hold of one window makes
/// the splitting package's sound one item.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_moved_to_another_lookahead_holds_its_words_there() {
    let completed = "conversation.item.input_audio_transcription.completed";
    let (server, _dir) = start(|o| {
        let Source::Dir(d) = &o.model else {
            unreachable!("a package folder")
        };
        voxasr_server::fake::write_splitting_package(d).unwrap();
        o.lookaheads = vec![160, 80];
        o.word_hold = Holds::Every(1);
    })
    .await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(&mut ws, livekit_update("voxasr-80")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    append(&mut ws, &pcm24(0.5, 2.0)).await;
    let got = until(&mut ws, completed).await;
    let first = got.last().unwrap()["transcript"].as_str().unwrap();
    assert!(
        first.starts_with("hellolo "),
        "one item for the sound at 80 ms: {first:?}"
    );
    let metrics = get(server.addr(), "/metrics").await.1;
    assert!(
        metrics.contains("voxasr_streams{lookahead_ms=\"80\"} 1"),
        "{metrics}"
    );
    server.drain().await;
}

/// No transcript opens with punctuation alone (the engine's
/// `Text::has_letter`): at 560 ms the fake's "?" after a tone comes after its
/// item completes, and is dropped: no item's deltas or transcript start with
/// it, and no item holds it alone.
#[tokio::test(flavor = "multi_thread")]
async fn no_transcript_opens_with_punctuation_alone() {
    let (server, _dir) = start(|o| {
        o.lookaheads = vec![560];
        o.idle_timeout = Duration::from_millis(1500);
    })
    .await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(&mut ws, livekit_update("voxasr-560")).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    // Each tone and its two seconds of silence: the "?" comes in the
    // second window without sound.
    append(&mut ws, &[pcm24(1.0, 2.0), pcm24(1.0, 2.0)].concat()).await;
    let (got, _) = until_close(&mut ws).await;
    let ctx = format!("{got:#?}");
    let completed: Vec<&str> = got
        .iter()
        .filter(|e| e["type"] == "conversation.item.input_audio_transcription.completed")
        .map(|e| e["transcript"].as_str().unwrap())
        .filter(|t| !t.is_empty())
        .collect();
    assert_eq!(
        completed
            .iter()
            .filter(|t| t.contains(char::is_alphanumeric))
            .count(),
        2,
        "an item for each tone: {ctx}"
    );
    let mut items: Vec<(String, String)> = Vec::new();
    for e in got
        .iter()
        .filter(|e| e["type"] == "conversation.item.input_audio_transcription.delta")
    {
        let id = e["item_id"].as_str().unwrap();
        let delta = e["delta"].as_str().unwrap();
        match items.iter_mut().find(|(i, _)| i == id) {
            Some((_, text)) => text.push_str(delta),
            None => items.push((id.to_owned(), delta.to_owned())),
        }
    }
    for t in completed
        .iter()
        .copied()
        .chain(items.iter().map(|(_, t)| t.as_str()))
    {
        assert!(
            t.trim_start().starts_with(char::is_alphanumeric),
            "{t:?}: {ctx}"
        );
    }
    assert_eq!(
        got.iter()
            .filter(|e| e["type"] == "input_audio_buffer.speech_started")
            .count(),
        2,
        "one speech start for each tone: {ctx}"
    );
    server.drain().await;
}

/// OpenAI's binary frames are counted and dropped, not activity (a
/// `drive::Protocol` hook): a client sending only binary frames, every 100 ms,
/// is idle, and its session ends by the 400 ms idle timeout while the frames
/// keep coming.
#[tokio::test(flavor = "multi_thread")]
async fn binary_frames_do_not_keep_an_idle_session_open() {
    let (server, _dir) = start(|o| o.idle_timeout = Duration::from_millis(400)).await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    let t0 = std::time::Instant::now();
    let mut closed = None;
    for _ in 0..30 {
        if ws
            .send(Message::Binary(vec![0u8; 320].into()))
            .await
            .is_err()
        {
            closed = Some(t0.elapsed());
            break;
        }
        if let Ok(Some(Ok(Message::Close(_))) | None | Some(Err(_))) =
            tokio::time::timeout(Duration::from_millis(100), ws.next()).await
        {
            closed = Some(t0.elapsed());
            break;
        }
    }
    let closed = closed.expect("the session ended while binary frames kept coming");
    assert!(
        closed < Duration::from_millis(1_500),
        "ended by the idle timeout, not the frames: {closed:?}"
    );
    server.drain().await;
}

/// A ping is not activity on a Realtime session (a `drive::Protocol` hook): a
/// client sending only pings, every 100 ms, is ended by the 400 ms idle timeout
/// while they keep coming.
#[tokio::test(flavor = "multi_thread")]
async fn pings_alone_do_not_keep_an_idle_session_open() {
    let (server, _dir) = start(|o| o.idle_timeout = Duration::from_millis(400)).await;
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    let t0 = std::time::Instant::now();
    let close = 'pings: {
        for _ in 0..15 {
            if ws.send(Message::Ping(b"x".to_vec().into())).await.is_err() {
                break 'pings None;
            }
            let due = tokio::time::Instant::now() + Duration::from_millis(100);
            while let Ok(Some(m)) = tokio::time::timeout_at(due, ws.next()).await {
                match m {
                    Ok(Message::Close(c)) => {
                        break 'pings c.map(|c| (u16::from(c.code), c.reason.to_string()));
                    }
                    Err(_) => break 'pings None,
                    Ok(_) => {}
                }
            }
        }
        panic!("still open after 1.5 s of pings every 100 ms");
    };
    assert_eq!(
        close,
        Some((1000, String::new())),
        "closed at {:?}",
        t0.elapsed()
    );
    server.drain().await;
}

/// The drain, not the idle timeout, ends a session (`Server::drain`): with the
/// idle timeout a minute off, a drain completes the open item and closes
/// normally at the drain timeout.
#[tokio::test(flavor = "multi_thread")]
async fn a_drain_ends_a_session_whose_idle_timeout_is_a_minute_off() {
    let (server, _dir) = start(|o| {
        o.drain_timeout = Duration::from_millis(300);
        o.idle_timeout = Duration::from_secs(60);
    })
    .await;
    let a = server.addr();
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    send(&mut ws, livekit_update("gpt-4o-mini-transcribe")).await;
    next(&mut ws).await;
    append(&mut ws, &pcm24(1.0, 0.0)).await;
    until(&mut ws, "conversation.item.input_audio_transcription.delta").await;
    let t0 = std::time::Instant::now();
    let drained = tokio::spawn(server.drain());
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "closed at the drain timeout: {:?}",
        t0.elapsed()
    );
    assert!(
        got.iter()
            .any(|e| e["type"] == "conversation.item.input_audio_transcription.completed"),
        "{got:?}"
    );
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .unwrap()
        .unwrap();
}

/// A first update naming a lookahead the server has not loaded is answered
/// by the session's error, with no refusal counted, and the session is
/// counted once throughout (`connect`).
#[tokio::test(flavor = "multi_thread")]
async fn an_update_to_a_lookahead_not_loaded_is_the_sessions_error_with_no_refusal_counted() {
    let (server, _dir) = start(|o| o.lookaheads = vec![160]).await;
    let a = server.addr();
    let (mut ws, _) = connect(a, Q, &[]).await.unwrap();
    next(&mut ws).await;
    let during = get(a, "/metrics").await.1;
    assert!(
        during.contains(r#"voxasr_sessions{protocol="realtime"} 1"#),
        "{during}"
    );
    send(&mut ws, livekit_update("voxasr-560")).await;
    let (got, close) = until_close(&mut ws).await;
    let error = got
        .iter()
        .find(|e| e["type"] == "error")
        .unwrap_or_else(|| panic!("the session's error: {got:?}"));
    assert!(
        error["error"]["message"].as_str().unwrap().contains("560"),
        "{error}"
    );
    assert_eq!(close.map(|c| c.0), Some(1000), "{got:?}");
    let after = get(a, "/metrics").await.1;
    assert!(
        !after
            .lines()
            .any(|l| l.starts_with("voxasr_refused_connects_total{") && !l.ends_with(" 0")),
        "no refusal counted: {after}"
    );
    assert!(
        after.contains(r#"voxasr_sessions{protocol="realtime"} 0"#),
        "{after}"
    );
    server.drain().await;
}

/// /metrics once it holds `line`, within 2 s.
async fn gauge_reads(a: SocketAddr, line: &str) -> String {
    let mut metrics = String::new();
    for _ in 0..100 {
        metrics = get(a, "/metrics").await.1;
        if metrics.contains(line) {
            return metrics;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("no {line} within 2 s: {metrics}");
}

/// A release of other sizes takes its own lookaheads: during the start any
/// lookahead is the warming-up 503, then 320 ms is served by `lookahead_ms` and
/// by the model's name, and 160 ms is refused naming the release's set.
#[tokio::test(flavor = "multi_thread")]
async fn a_release_of_other_sizes_takes_its_own_lookaheads() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_release_of(dir.path(), &voxasr_model::synthetic::OTHER);
    let mut o = options(dir.path());
    o.precision = Some(Precision::Fp16);
    // 80 ms first, so neither ask for 320 ms takes the default.
    o.lookaheads = vec![80, 320];
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let (status, body) = refused(
        connect(
            starting.addr(),
            "intent=transcription&lookahead_ms=100",
            &[],
        )
        .await,
    );
    assert_eq!(status, 503, "{body}");
    let server = starting.ready().await.unwrap();
    let a = server.addr();
    for q in [
        "intent=transcription&lookahead_ms=320",
        "intent=transcription&model=voxasr-320",
    ] {
        let (mut ws, _) = connect(a, q, &[]).await.unwrap();
        assert_eq!(next(&mut ws).await["type"], "session.created", "{q}");
        append(&mut ws, &pcm24(0.2, 0.0)).await;
        let metrics = gauge_reads(a, "voxasr_streams{lookahead_ms=\"320\"} 1").await;
        assert!(
            metrics.contains("voxasr_streams{lookahead_ms=\"80\"} 0"),
            "{q}: {metrics}"
        );
        drop(ws);
        // The next ask must open its own 320 ms stream, not see this one.
        gauge_reads(a, "voxasr_streams{lookahead_ms=\"320\"} 0").await;
    }
    let (status, body) = refused(connect(a, "intent=transcription&lookahead_ms=160", &[]).await);
    assert_eq!(status, 400, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("is not one of 80, 320 or 560"),
        "{body}"
    );
    server.drain().await;
}

/// The piece the scripted backend emits for a stream at `prompt` on the
/// synthetic prompted release.
fn prompted_piece(prompt: u32) -> String {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let model = voxasr_model::release::Release::open(dir.path(), &voxasr_model::synthetic::BUILT)
        .unwrap()
        .model;
    voxasr_server::fake::prompted_piece(&model, prompt)
}

/// A second of tone committed: the item's transcript.
async fn committed(ws: &mut Ws) -> Value {
    append(ws, &pcm24(1.0, 0.2)).await;
    send(ws, json!({"type": "input_audio_buffer.commit"})).await;
    until(ws, "conversation.item.input_audio_transcription.completed")
        .await
        .pop()
        .unwrap()
}

fn language_update(language: Value) -> Value {
    json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "transcription": {"model": "gpt-4o-transcribe", "language": language},
        "turn_detection": null}}}})
}

/// The session's language through the release's dictionary reaches the
/// stream's steps, a later update's from the next audio on; one the
/// dictionary lacks is the session's error and changes nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_realtime_sessions_language_reaches_its_stream_and_a_later_one_the_next_audio() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(Precision::Fp16);
    o.language = Some("zh-TW".into());
    let server = Server::start(o).await.unwrap();
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    let only = |completed: &Value, prompt: u32, what: &str| {
        let piece = prompted_piece(prompt);
        let t = completed["transcript"].as_str().unwrap();
        assert!(
            !t.is_empty()
                && t.split_whitespace()
                    .collect::<String>()
                    .replace(&piece, "")
                    .is_empty(),
            "{what}: prompt {prompt}'s {piece:?} over and over: {t:?}"
        );
    };
    send(&mut ws, language_update(json!("de"))).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    only(&committed(&mut ws).await, 9, "de");
    send(&mut ws, language_update(json!("ja"))).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    only(&committed(&mut ws).await, 10, "then ja");
    send(&mut ws, language_update(json!("xx"))).await;
    let e = next(&mut ws).await;
    assert_eq!(
        (e["type"].as_str(), e["error"]["param"].as_str()),
        (
            Some("error"),
            Some("session.audio.input.transcription.language")
        ),
        "{e}"
    );
    only(&committed(&mut ws).await, 10, "after the refused xx");
    send(&mut ws, language_update(Value::Null)).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    only(&committed(&mut ws).await, 5, "null, the server's zh-TW");
    ws.close(None).await.unwrap();
    server.drain().await;
}

/// A first update naming another lookahead and a language reopens the
/// stream there at that language.
#[tokio::test(flavor = "multi_thread")]
async fn a_session_moved_to_another_lookahead_keeps_its_language() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(Precision::Fp16);
    o.lookaheads = vec![80, 320];
    let server = Server::start(o).await.unwrap();
    let (mut ws, _) = connect(server.addr(), "intent=transcription", &[])
        .await
        .unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(
        &mut ws,
        json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
            "transcription": {"model": "voxasr-320", "language": "de"}, "turn_detection": null}}}}),
    )
    .await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    let completed = committed(&mut ws).await;
    let piece = prompted_piece(9);
    let t = completed["transcript"].as_str().unwrap();
    assert!(
        !t.is_empty()
            && t.split_whitespace()
                .collect::<String>()
                .replace(&piece, "")
                .is_empty(),
        "de's {piece:?} over and over: {t:?}"
    );
    gauge_reads(server.addr(), "voxasr_streams{lookahead_ms=\"320\"} 1").await;
    ws.close(None).await.unwrap();
    server.drain().await;
}

/// One update between two windows of one utterance: its completed event is
/// under `auto` as its last window was, so `languages` is absent after auto
/// to de-DE and present after de-DE to auto (the fake detects nothing, so
/// it is empty).
#[tokio::test(flavor = "multi_thread")]
async fn an_update_inside_an_utterance_puts_it_under_auto_as_its_last_window_ran() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(Precision::Fp16);
    let server = Server::start(o).await.unwrap();
    for (before, after, want) in [
        (Value::Null, json!("de-DE"), None),
        (json!("de-DE"), Value::Null, Some(json!([]))),
    ] {
        let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
        assert_eq!(next(&mut ws).await["type"], "session.created");
        send(&mut ws, language_update(before.clone())).await;
        assert_eq!(next(&mut ws).await["type"], "session.updated");
        append(&mut ws, &pcm24(0.6, 0.0)).await;
        until(&mut ws, "conversation.item.input_audio_transcription.delta").await;
        send(&mut ws, language_update(after.clone())).await;
        let completed = committed(&mut ws).await;
        assert_eq!(
            completed.get("languages"),
            want.as_ref(),
            "{before} then {after}: {completed}"
        );
        ws.close(None).await.unwrap();
    }
    server.drain().await;
}

/// Each commit under `auto` is an utterance: its completed event reports the
/// tag the model wrote in it, and the next, without one, reports none.
#[tokio::test(flavor = "multi_thread")]
async fn a_realtime_item_reports_its_own_tag_and_no_earlier_one() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(Precision::Fp16);
    // 16 to 18 are letters and 12 the tag `<de-DE>`; frames count from the
    // stream's start, so 18 falls in the second commit's audio.
    let mut placed = vec![Some(16), Some(17), Some(12)];
    placed.extend(std::iter::repeat_n(None, 40));
    placed.push(Some(18));
    placed.extend(std::iter::repeat_n(None, 60));
    let Device::Fake(device) = &mut o.device else {
        unreachable!("the tests' options run the fake")
    };
    device.script = Some(voxasr_engine::fake::Script::Placed(placed));
    let server = Server::start(o).await.unwrap();
    let (mut ws, _) = connect(server.addr(), Q, &[]).await.unwrap();
    assert_eq!(next(&mut ws).await["type"], "session.created");
    send(&mut ws, language_update(Value::Null)).await;
    assert_eq!(next(&mut ws).await["type"], "session.updated");
    let first = committed(&mut ws).await;
    append(&mut ws, &pcm24(2.0, 0.5)).await;
    send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
    let second = until(
        &mut ws,
        "conversation.item.input_audio_transcription.completed",
    )
    .await
    .pop()
    .unwrap();
    assert_eq!(
        first.get("languages"),
        Some(&json!([{"code": "de"}])),
        "{first}"
    );
    assert_eq!(second.get("languages"), Some(&json!([])), "{second}");
    ws.close(None).await.unwrap();
    server.drain().await;
}
