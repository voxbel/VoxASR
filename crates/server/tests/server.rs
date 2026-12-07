//! The server on the fake backend over a real socket.
#![cfg(feature = "fake")]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{HeaderValue, Response};
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use voxasr_server::{
    Bound, Cuda, Device, FakeDevice, Floors, Holds, Options, Precision, Scorer, Server, Source, Vad,
};

#[path = "common/hub.rs"]
mod fake_hub;

trait Io: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Io for T {}
type Ws = WebSocketStream<Box<dyn Io>>;
type Connected = Result<(Ws, Response<Option<Vec<u8>>>), WsError>;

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

async fn start(edit: impl FnOnce(&mut Options)) -> (Server, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    edit(&mut o);
    (Server::start(o).await.unwrap(), dir)
}

/// A self-signed certificate for localhost, its PEM files in `dir`, and a
/// client that trusts it.
fn certificate(
    dir: &std::path::Path,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    Arc<rustls::ClientConfig>,
) {
    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    let (c, k) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&c, cert.pem()).unwrap();
    std::fs::write(&k, signing_key.serialize_pem()).unwrap();
    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert.der().clone()).unwrap();
    let client = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    (c, k, Arc::new(client))
}

async fn connect(
    addr: SocketAddr,
    query: &str,
    headers: &[(&'static str, &str)],
    tls: Option<&Arc<rustls::ClientConfig>>,
) -> Connected {
    let scheme = if tls.is_some() { "wss" } else { "ws" };
    let mut req = format!("{scheme}://localhost:{}/v1/listen?{query}", addr.port())
        .into_client_request()
        .unwrap();
    for (k, v) in headers {
        req.headers_mut()
            .insert(*k, HeaderValue::from_str(v).unwrap());
    }
    let tcp = TcpStream::connect(addr).await.unwrap();
    let io: Box<dyn Io> = match tls {
        Some(config) => {
            let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            Box::new(
                tokio_rustls::TlsConnector::from(config.clone())
                    .connect(name, tcp)
                    .await
                    .unwrap(),
            )
        }
        None => Box::new(tcp),
    };
    tokio_tungstenite::client_async(req, io).await
}

/// `seconds` of a 440 Hz tone, then as long of silence, at `rate`.
fn tone_then_silence(rate: u32, seconds: f32) -> Vec<f32> {
    let n = (rate as f32 * seconds) as usize;
    (0..2 * n)
        .map(|i| {
            if i < n {
                0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin()
            } else {
                0.0
            }
        })
        .collect()
}

fn encode(samples: &[f32], encoding: &str) -> Vec<u8> {
    match encoding {
        "linear16" => samples
            .iter()
            .flat_map(|x| ((x * 32767.0) as i16).to_le_bytes())
            .collect(),
        "mulaw" => samples
            .iter()
            .map(|x| {
                let want = (x * 32767.0) as i32;
                (0..=255u8)
                    .min_by_key(|&c| {
                        (i32::from(voxasr_audio::g711::MULAW[c as usize]) - want).abs()
                    })
                    .unwrap()
            })
            .collect(),
        other => panic!("{other}"),
    }
}

/// Every text message until the close, and the close.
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

async fn send_audio(ws: &mut Ws, bytes: &[u8], chunk: usize) {
    for c in bytes.chunks(chunk) {
        ws.send(Message::Binary(c.to_vec().into())).await.unwrap();
    }
}

async fn text(ws: &mut Ws, t: &str) {
    ws.send(Message::Text(t.into())).await.unwrap();
}

fn kind(v: &Value) -> &str {
    v["type"].as_str().unwrap()
}

fn transcript(v: &Value) -> &str {
    v["channel"]["alternatives"][0]["transcript"]
        .as_str()
        .unwrap()
}

/// Streams a second of tone and two of silence, then Finalize and
/// CloseStream, and checks what Deepgram clients rely on.
async fn a_full_stream(
    addr: SocketAddr,
    encoding: &str,
    rate: u32,
    tls: Option<&Arc<rustls::ClientConfig>>,
) {
    let q = format!("encoding={encoding}&sample_rate={rate}&interim_results=true&model=nova-3");
    let (mut ws, response) = connect(addr, &q, &[("authorization", "Token anything")], tls)
        .await
        .unwrap();
    let request_id = response.headers()["dg-request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    // The second second of silence holds the default 800 ms end after the
    // fake's trailing piece.
    let mut pcm = tone_then_silence(rate, 1.0);
    pcm.extend(vec![0.0; rate as usize]);
    let audio = encode(&pcm, encoding);
    let per_20ms = audio.len() / 150;
    send_audio(&mut ws, &audio, per_20ms).await;
    text(&mut ws, r#"{"type":"Finalize"}"#).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    let ctx = format!("{encoding} at {rate}: {got:#?}");
    assert_eq!(close, Some((1000, String::new())), "{ctx}");
    let results: Vec<&Value> = got.iter().filter(|v| kind(v) == "Results").collect();
    assert!(
        results
            .iter()
            .all(|r| r["metadata"]["request_id"] == request_id.as_str()),
        "{ctx}"
    );
    assert!(
        results
            .iter()
            .any(|r| r["is_final"] == false && transcript(r).starts_with("hello")),
        "an interim: {ctx}"
    );
    let ended = results
        .iter()
        .find(|r| r["speech_final"] == true)
        .unwrap_or_else(|| panic!("an endpoint: {ctx}"));
    assert!(transcript(ended).starts_with("hello world."), "{ctx}");
    let words = ended["channel"]["alternatives"][0]["words"]
        .as_array()
        .unwrap();
    assert_eq!(words[0]["word"], "hello", "{ctx}");
    assert_eq!(words[1]["punctuated_word"], "world.", "{ctx}");
    // The fake's trailing "?" ends two silent windows after the second of
    // tone, as a model's end punctuation comes after the speech.
    assert_eq!(words.last().unwrap()["punctuated_word"], "world?", "{ctx}");
    assert!(
        words.last().unwrap()["end"].as_f64().unwrap() <= 1.3,
        "{ctx}"
    );
    assert!(results.iter().any(|r| r["from_finalize"] == true), "{ctx}");
    let meta = got.last().unwrap();
    assert_eq!(kind(meta), "Metadata", "{ctx}");
    assert_eq!(meta["request_id"], request_id.as_str());
    assert_eq!(meta["duration"], 3.0, "{ctx}");
    assert_eq!(meta["channels"], 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn streams_over_ws_at_each_rate_and_encoding_reach_a_normal_close() {
    let (server, _dir) = start(|_| {}).await;
    for (encoding, rate) in [("linear16", 16_000), ("linear16", 48_000), ("mulaw", 8000)] {
        a_full_stream(server.addr(), encoding, rate, None).await;
    }
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn wss_serves_the_same_stream() {
    let dir = tempfile::tempdir().unwrap();
    let (cert, key, client) = certificate(dir.path());
    let (server, _pkg) = start(|o| o.tls = Some((cert, key))).await;
    a_full_stream(server.addr(), "linear16", 16_000, Some(&client)).await;
    // Plain HTTP on the TLS port gets nowhere.
    assert!(get(server.addr(), "/health").await.is_none());
    server.drain().await;
}

fn refused(r: Connected) -> (u16, String, Value) {
    match r {
        Err(WsError::Http(resp)) => {
            let body: Value =
                serde_json::from_slice(resp.body().as_deref().unwrap_or(b"null")).unwrap();
            let dg_error = resp
                .headers()
                .get("dg-error")
                .map(|v| v.to_str().unwrap().to_owned())
                .unwrap_or_default();
            (resp.status().as_u16(), dg_error, body)
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("upgraded"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn what_cannot_be_served_is_refused_at_the_upgrade() {
    let (server, _dir) = start(|o| o.max_streams = Some(1)).await;
    let a = server.addr();
    for (q, why) in [
        ("encoding=linear16&sample_rate=96000", "96000"),
        (
            "encoding=linear16&sample_rate=16000&channels=2",
            "one channel",
        ),
        ("sample_rate=16000", "encoding is required"),
    ] {
        let (status, dg_error, body) = refused(connect(a, q, &[], None).await);
        assert_eq!(status, 400, "{q}");
        assert!(dg_error.contains(why), "{q}: {dg_error}");
        assert_eq!(body["err_msg"].as_str(), Some(dg_error.as_str()));
        assert!(body["request_id"].as_str().is_some_and(|r| r.len() == 36));
    }
    let (_held, _) = connect(a, "encoding=linear16&sample_rate=16000", &[], None)
        .await
        .unwrap();
    let (status, _, body) =
        refused(connect(a, "encoding=linear16&sample_rate=16000", &[], None).await);
    assert_eq!(
        (status, body["err_code"].as_str()),
        (503, Some("SERVICE_UNAVAILABLE"))
    );
    let metrics = get(a, "/metrics").await.unwrap().1;
    assert!(
        metrics.contains(r#"voxasr_refused_connects_total{reason="full"} 1"#),
        "{metrics}"
    );
    assert!(metrics.contains(r#"voxasr_refused_connects_total{reason="bad_request"} 3"#));
    drop(_held);
    server.drain().await;
}

/// A lookahead the server has not loaded, of the ones the model has, is the
/// client's mistake: a 400, counted once as a bad request.
#[tokio::test(flavor = "multi_thread")]
async fn a_lookahead_not_loaded_is_refused_and_counted_as_a_bad_request_once() {
    let (server, _dir) = start(|_| {}).await;
    let a = server.addr();
    let (status, dg_error, _) = refused(
        connect(
            a,
            "encoding=linear16&sample_rate=16000&model=voxasr-560",
            &[],
            None,
        )
        .await,
    );
    assert_eq!(status, 400, "{dg_error}");
    assert!(
        dg_error.contains("560 ms lookahead is not loaded here; this server runs 160 ms"),
        "{dg_error}"
    );
    let metrics = get(a, "/metrics").await.unwrap().1;
    let refusals: Vec<&str> = metrics
        .lines()
        .filter(|l| l.starts_with("voxasr_refused_connects_total{") && !l.ends_with(" 0"))
        .collect();
    assert_eq!(
        refusals,
        [r#"voxasr_refused_connects_total{reason="bad_request"} 1"#],
        "{metrics}"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn any_key_is_accepted_unless_keys_are_configured() {
    let q = "encoding=linear16&sample_rate=16000";
    let (open, _d1) = start(|_| {}).await;
    for h in [
        vec![],
        vec![("authorization", "Token whatever")],
        vec![("authorization", "Bearer x.y.z")],
    ] {
        connect(open.addr(), q, &h, None).await.unwrap();
    }
    let (ws, r) = connect(
        open.addr(),
        q,
        &[("sec-websocket-protocol", "token, whatever")],
        None,
    )
    .await
    .unwrap();
    assert_eq!(r.headers()["sec-websocket-protocol"], "token");
    drop(ws);

    let (closed, _d2) = start(|o| o.api_keys = vec!["k1".into(), "k2".into()]).await;
    for h in [
        vec![],
        vec![("authorization", "Token k3")],
        vec![("authorization", "Basic k1")],
        vec![("sec-websocket-protocol", "token, k3")],
    ] {
        let (status, _, body) = refused(connect(closed.addr(), q, &h, None).await);
        assert_eq!(
            (status, body["err_code"].as_str()),
            (401, Some("INVALID_AUTH")),
            "{h:?}"
        );
    }
    for h in [
        vec![("authorization", "Token k1")],
        vec![("authorization", "bearer k2")],
        vec![("sec-websocket-protocol", "token, k1")],
    ] {
        connect(closed.addr(), q, &h, None).await.unwrap();
    }
    open.drain().await;
    closed.drain().await;
}

/// A GET over plain HTTP: the status and body, or None if the server hung up.
async fn get(addr: SocketAddr, path: &str) -> Option<(u16, String)> {
    let mut tcp = TcpStream::connect(addr).await.ok()?;
    tcp.write_all(
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .ok()?;
    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), tcp.read_to_end(&mut raw))
        .await
        .ok()?
        .ok()?;
    let raw = String::from_utf8(raw).ok()?;
    let status = raw.split(' ').nth(1)?.parse().ok()?;
    let body = raw.split_once("\r\n\r\n")?.1.to_owned();
    Some((status, body))
}

/// The cuda backend's card is read when the server binds, before its
/// package: a device no host has is refused there, with no package to open,
/// whether the host has a CUDA driver or not.
#[tokio::test(flavor = "multi_thread")]
async fn the_cuda_backends_card_is_read_before_the_package() {
    let dir = tempfile::tempdir().unwrap();
    let mut o = options(dir.path());
    o.model = Source::Dir(dir.path().join("no-package"));
    o.device = Device::Cuda(Cuda {
        device: 64,
        cuda_include: Some(dir.path().into()),
        cubin_cache: dir.path().into(),
    });
    let e = Server::bind(o)
        .await
        .err()
        .expect("refused at bind")
        .to_string();
    assert!(e.contains("CUDA"), "{e}");
    assert!(
        !e.contains("no-package"),
        "the card before the package: {e}"
    );
}

/// No transcript or word opens with punctuation alone (the engine's
/// `Text::has_letter`): at 560 ms the fake's "?" after a tone comes after the
/// endpoint's final, and is dropped, punctuated or not.
#[tokio::test(flavor = "multi_thread")]
async fn no_transcript_or_word_opens_with_punctuation_alone() {
    let (server, _dir) = start(|o| o.lookaheads = vec![560]).await;
    for punctuate in [true, false] {
        let q = format!(
            "encoding=linear16&sample_rate=16000&model=voxasr-560&endpointing=10&vad_events=true&punctuate={punctuate}"
        );
        let (mut ws, _) = connect(server.addr(), &q, &[], None).await.unwrap();
        // Each tone and its two seconds of silence: the "?" comes in the
        // second window without sound.
        let tone = [tone_then_silence(16_000, 1.0), vec![0.0; 16_000]].concat();
        let audio = encode(&[&tone[..], &tone[..]].concat(), "linear16");
        send_audio(&mut ws, &audio, 640).await;
        text(&mut ws, r#"{"type":"CloseStream"}"#).await;
        let (got, _) = until_close(&mut ws).await;
        let ctx = format!("punctuate={punctuate}: {got:#?}");
        let finals: Vec<&Value> = got
            .iter()
            .filter(|v| kind(v) == "Results" && v["is_final"] == true)
            .collect();
        assert!(
            finals.iter().filter(|r| !transcript(r).is_empty()).count() >= 2,
            "a final for each tone: {ctx}"
        );
        for r in got.iter().filter(|v| kind(v) == "Results") {
            let t = transcript(r);
            assert!(
                t.is_empty() || t.starts_with(char::is_alphanumeric),
                "{t:?}: {ctx}"
            );
            for w in r["channel"]["alternatives"][0]["words"].as_array().unwrap() {
                for field in ["word", "punctuated_word"] {
                    let s = w[field].as_str().unwrap_or("x");
                    assert!(s.chars().any(char::is_alphanumeric), "{field} {s:?}: {ctx}");
                }
            }
        }
        assert_eq!(
            got.iter().filter(|v| kind(v) == "SpeechStarted").count(),
            2,
            "one speech start for each tone: {ctx}"
        );
    }
    server.drain().await;
}

/// Each loaded lookahead needs its endpointing floor and its word hold
/// (`floors`): one missing is refused at bind, naming the lookahead.
#[tokio::test(flavor = "multi_thread")]
async fn a_lookahead_without_its_floor_or_hold_is_refused_at_bind() {
    let refused = |set: fn(&mut Options)| async move {
        let dir = tempfile::tempdir().unwrap();
        let mut o = options(dir.path());
        o.lookaheads = vec![80, 160];
        set(&mut o);
        Server::bind(o)
            .await
            .err()
            .expect("refused at bind")
            .to_string()
    };
    let e = refused(|o| o.word_hold = Holds::parse("80:1").unwrap()).await;
    assert!(e.contains("no word hold for the 160 ms lookahead"), "{e}");
    let e = refused(|o| o.min_endpointing = Some(Floors::parse("80:480").unwrap())).await;
    assert!(
        e.contains("no endpointing floor for the 160 ms lookahead"),
        "{e}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_state_rows_hold_the_spare_rows() {
    // 40 streams, a quarter more unless told, and the engine's 2.
    for (spare, rows) in [(None, 52), (Some(0.25), 52), (Some(0.0), 42)] {
        let (server, _dir) = start(|o| {
            o.max_streams = Some(40);
            o.spare_rows = spare;
        })
        .await;
        let m = get(server.addr(), "/metrics").await.unwrap().1;
        assert!(
            m.contains(&format!("\nvoxasr_state_rows {rows}\n")),
            "--spare-rows {spare:?}: {m}"
        );
    }
}

/// A fake device whose step takes 2 ms and 2 ms a row, built for 1,000
/// streams without --max-streams.
fn costly() -> FakeDevice {
    FakeDevice {
        step_cost: Duration::from_millis(2),
        row_cost: Duration::from_millis(2),
        fit: 1000,
        ..Default::default()
    }
}

/// The most live streams of a group of `window` alone the tick rule takes at a
/// 20 ms tick on 2 cores, counted one by one from `admission::Budget`'s rule:
/// a + b N + c R plus the step at R rows within the tick, R the rows N streams
/// step a tick, at most the top. The step is the fake's 2 ms and 2 ms a row at
/// one row and every 64 rows to the top of 256, linear between, from zero at
/// zero; the rows at most the top less its root, 240.
fn rule_takes(window_ms: f64) -> usize {
    let (a, b, c) = (0.32, 0.0183 / 2.0, 0.222 / 2.0);
    let step = |rows: f64| {
        let at = |r: f64| 2.0 + 2.0 * r;
        if rows <= 1.0 {
            at(1.0) * rows
        } else {
            at(rows)
        }
    };
    let fits = |n: usize| {
        let rows = n as f64 * 20.0 / window_ms;
        rows <= 240.0 && a + b * n as f64 + c * rows + step(rows) <= 20.0
    };
    let mut n = 0;
    while fits(n + 1) {
        n += 1;
    }
    n
}

/// Connects of the 160 ms lookahead until one is refused: those held and the
/// refusal's status and the reason /metrics counts.
async fn connect_until_refused(server: &Server) -> (Vec<Ws>, u16, String) {
    let a = server.addr();
    let mut held = Vec::new();
    loop {
        match connect(
            a,
            "encoding=linear16&sample_rate=16000&lookahead_ms=160",
            &[],
            None,
        )
        .await
        {
            Ok((ws, _)) => held.push(ws),
            Err(e) => {
                let (status, _, _) = refused(Err(e));
                let m = get(a, "/metrics").await.unwrap().1;
                let reason = m
                    .lines()
                    .find(|l| l.starts_with("voxasr_refused_connects_total{") && !l.ends_with(" 0"))
                    .unwrap_or_default()
                    .to_owned();
                return (held, status, reason);
            }
        }
        assert!(held.len() <= 2000, "no refusal");
    }
}

/// The gauges' lines once the engine has ticked with its budget.
async fn tick_gauges(addr: SocketAddr) -> Vec<String> {
    for _ in 0..50 {
        let m = get(addr, "/metrics").await.unwrap().1;
        let lines: Vec<String> = m
            .lines()
            .filter(|l| l.starts_with("voxasr_tick_scale ") || l.starts_with("voxasr_tick_admits{"))
            .map(str::to_owned)
            .collect();
        if !lines.is_empty() {
            return lines;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    Vec::new()
}

/// With no --max-streams the slots are what the tick rule
/// admits in the cheapest group alone, from the curve timed at start; past
/// the rule in a dearer group a connect is refused for the tick, and the
/// gauges give what the start was sized by.
#[tokio::test(flavor = "multi_thread")]
async fn a_server_without_max_streams_takes_what_the_tick_rule_admits() {
    let (server, _dir) = start(|o| {
        o.max_streams = None;
        o.lookaheads = vec![160, 1120];
        o.cores = 2;
        o.device = Device::Fake(costly());
    })
    .await;
    let (at_160, at_1120) = (rule_takes(160.0), rule_takes(1120.0));
    assert!(at_160 < at_1120 && at_1120 < 1000, "{at_160} and {at_1120}");
    let sizing = server.sizing().clone();
    assert_eq!((sizing.streams, sizing.bound), (at_1120, Bound::Tick));
    let rule = sizing.rule.as_ref().expect("the rule is on");
    assert_eq!(rule.cores, 2);
    let tops: Vec<(u32, usize)> = rule.curves.iter().map(|(ms, c)| (*ms, c.top)).collect();
    assert_eq!(tops, [(160, 256), (1120, 256)]);
    let mut gauges = tick_gauges(server.addr()).await;
    gauges.sort();
    assert_eq!(
        gauges,
        [
            format!(r#"voxasr_tick_admits{{lookahead_ms="1120"}} {at_1120}"#),
            format!(r#"voxasr_tick_admits{{lookahead_ms="160"}} {at_160}"#),
            "voxasr_tick_scale 1".to_owned(),
        ]
    );
    let (held, status, reason) = connect_until_refused(&server).await;
    assert_eq!(held.len(), at_160);
    assert_eq!(status, 503);
    assert_eq!(reason, r#"voxasr_refused_connects_total{reason="tick"} 1"#);
    drop(held);
    server.drain().await;
}

/// One lookahead and no --max-streams: the slots are the rule's count, and
/// the connect past it is refused for the tick, not as full.
#[tokio::test(flavor = "multi_thread")]
async fn one_lookahead_at_its_count_refuses_for_the_tick() {
    let (server, _dir) = start(|o| {
        o.max_streams = None;
        o.lookaheads = vec![160];
        o.cores = 2;
        o.device = Device::Fake(costly());
    })
    .await;
    let at_160 = rule_takes(160.0);
    assert_eq!(
        (server.sizing().streams, server.sizing().bound),
        (at_160, Bound::Tick)
    );
    let (held, status, reason) = connect_until_refused(&server).await;
    assert_eq!((held.len(), status), (at_160, 503));
    assert_eq!(reason, r#"voxasr_refused_connects_total{reason="tick"} 1"#);
    drop(held);
    server.drain().await;
}

/// A free step and one lookahead: the top binds, and the rule admits its
/// top of 16 rows less the root, 12 rows, 96 streams of 160 ms at a 20 ms
/// tick.
#[tokio::test(flavor = "multi_thread")]
async fn one_lookahead_whose_top_binds_takes_the_top_less_its_root() {
    let (server, _dir) = start(|o| {
        o.max_streams = None;
        o.max_step_rows = Some(16);
        o.lookaheads = vec![160];
        o.cores = 2;
        o.device = Device::Fake(FakeDevice {
            fit: 1000,
            ..Default::default()
        });
    })
    .await;
    assert_eq!(
        (server.sizing().streams, server.sizing().bound),
        (96, Bound::Tick)
    );
    let (held, status, reason) = connect_until_refused(&server).await;
    assert_eq!((held.len(), status), (96, 503));
    assert_eq!(reason, r#"voxasr_refused_connects_total{reason="tick"} 1"#);
    drop(held);
    server.drain().await;
}

/// A row dearer than the tick: one stream's eighth of a row a tick costs
/// 125 ms, so the rule admits no stream, and the start is refused, naming
/// why, rather than coming up with no slots.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_whose_rule_admits_no_stream_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.max_streams = None;
    o.device = Device::Fake(FakeDevice {
        row_cost: Duration::from_secs(1),
        ..Default::default()
    });
    let e = match Server::start(o).await {
        Ok(_) => panic!("started with a 1 s row at a 20 ms tick"),
        Err(e) => e.to_string(),
    };
    assert!(
        e.contains("the tick rule admits no stream") && e.contains("give a longer --tick-ms"),
        "{e}"
    );
}

/// With zero costs the rule admits more than the backend was built for:
/// the slots are the build bound. --max-streams caps the slots, and the rule
/// still refuses under it.
#[tokio::test(flavor = "multi_thread")]
async fn the_build_bound_or_max_streams_caps_the_rule() {
    let (server, _dir) = start(|o| {
        o.max_streams = None;
        o.device = Device::Fake(FakeDevice {
            fit: 48,
            ..Default::default()
        });
    })
    .await;
    assert_eq!(
        (server.sizing().streams, server.sizing().bound),
        (48, Bound::Memory)
    );
    server.drain().await;

    let (server, _dir) = start(|o| o.max_streams = Some(4)).await;
    assert_eq!(
        (server.sizing().streams, server.sizing().bound),
        (4, Bound::MaxStreams)
    );
    server.drain().await;

    let at_160 = rule_takes(160.0);
    let (server, _dir) = start(|o| {
        o.max_streams = Some(at_160 + 20);
        o.cores = 2;
        o.device = Device::Fake(costly());
    })
    .await;
    assert_eq!(server.sizing().streams, at_160 + 20);
    let (held, status, reason) = connect_until_refused(&server).await;
    assert_eq!((held.len(), status), (at_160, 503));
    assert_eq!(reason, r#"voxasr_refused_connects_total{reason="tick"} 1"#);
    drop(held);
    server.drain().await;
}

/// --no-tick-rule: admission counts the slots alone, the build bound without
/// --max-streams, past what the rule would take; no gauge, and the start
/// line says the rule is off.
#[tokio::test(flavor = "multi_thread")]
async fn with_no_tick_rule_the_slots_alone_admit() {
    let at_160 = rule_takes(160.0);
    let (server, _dir) = start(|o| {
        o.max_streams = None;
        o.tick_rule = false;
        o.cores = 2;
        o.device = Device::Fake(FakeDevice {
            fit: at_160 + 10,
            ..costly()
        });
    })
    .await;
    let sizing = server.sizing().clone();
    assert_eq!(
        (sizing.streams, sizing.bound, &sizing.rule),
        (at_160 + 10, Bound::Memory, &None)
    );
    assert!(
        sizing.to_string().ends_with("the tick rule is off"),
        "{sizing}"
    );
    let (held, status, reason) = connect_until_refused(&server).await;
    assert_eq!((held.len(), status), (at_160 + 10, 503));
    assert_eq!(reason, r#"voxasr_refused_connects_total{reason="full"} 1"#);
    assert_eq!(tick_gauges(server.addr()).await, Vec::<String>::new());
    drop(held);
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_state_rows_hold_no_row_for_finishes() {
    // No spares, a finish taking no row of its own: the streams' rows and the engine's 2.
    for (max_streams, rows) in [(40, 42), (800, 802)] {
        let (server, _dir) = start(|o| {
            o.max_streams = Some(max_streams);
            o.spare_rows = Some(0.0);
        })
        .await;
        let m = get(server.addr(), "/metrics").await.unwrap().1;
        assert!(
            m.contains(&format!("\nvoxasr_state_rows {rows}\n")),
            "--max-streams {max_streams}: {m}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn health_readiness_and_metrics() {
    let (server, _dir) = start(|_| {}).await;
    let a = server.addr();
    assert_eq!(get(a, "/health").await.unwrap().0, 200);
    assert_eq!(get(a, "/ready").await.unwrap(), (200, "ready".into()));
    a_full_stream(a, "linear16", 16_000, None).await;
    // The gauges move at the end of the engine's tick, which can come after
    // the client has its close.
    let mut m = String::new();
    for _ in 0..40 {
        let (status, text) = get(a, "/metrics").await.unwrap();
        assert_eq!(status, 200);
        m = text;
        if m.contains(r#"voxasr_streams{lookahead_ms="160"} 0"#) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    for series in [
        r#"voxasr_streams{lookahead_ms="160"} 0"#,
        "voxasr_finishes_running 0",
        "voxasr_finish_ticks_count 1",
        r#"voxasr_step_seconds_count{batch="1",lookahead_ms="160"}"#,
        r#"voxasr_lag_seconds_count{lookahead_ms="160"}"#,
        "voxasr_saturated_frames_total 0",
        r#"voxasr_tokens_total{lookahead_ms="160"}"#,
        "voxasr_backend_failures_total 0",
        r#"voxasr_step_rows_total{lookahead_ms="160"}"#,
        r#"voxasr_step_members_total{lookahead_ms="160"}"#,
        r#"voxasr_step_row_copies_total{lookahead_ms="160"}"#,
    ] {
        assert!(m.contains(series), "{series} in\n{m}");
    }
    server.drain().await;
}

/// Each tick's time is in `/metrics`, and the host's part of it: the tick less
/// its steps' time as `voxasr_step_seconds` measures it. Each is one histogram,
/// labelled by its buckets alone, observed once a tick, and over the ticks the
/// host's part and the steps add up to the tick. A scrape can fall between a
/// tick's steps and the tick itself, so it is read until one is whole.
#[tokio::test(flavor = "multi_thread")]
async fn each_ticks_time_and_the_hosts_part_are_in_the_metrics_and_add_up() {
    let (server, _dir) = start(|_| {}).await;
    let a = server.addr();
    a_full_stream(a, "linear16", 16_000, None).await;
    let value = |m: &str, name: &str| -> Option<f64> {
        m.lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
    };
    let mut last = String::new();
    let mut whole = None;
    for _ in 0..40 {
        let m = get(a, "/metrics").await.unwrap().1;
        let steps: f64 = m
            .lines()
            .filter(|l| l.starts_with("voxasr_step_seconds_sum{"))
            .filter_map(|l| l.rsplit(' ').next()?.parse::<f64>().ok())
            .sum();
        let counts = (
            value(&m, "voxasr_tick_seconds_count"),
            value(&m, "voxasr_tick_host_seconds_count"),
        );
        let sums = (
            value(&m, "voxasr_tick_seconds_sum"),
            value(&m, "voxasr_tick_host_seconds_sum"),
        );
        if let ((Some(ticks), Some(hosts)), (Some(tick), Some(host))) = (counts, sums)
            && ticks == hosts
            && ticks > 0.0
            && steps > 0.0
            && (tick - host - steps).abs() <= 1e-9 * tick.max(1e-3)
        {
            whole = Some(m);
            break;
        }
        last = m;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let m = whole.unwrap_or_else(|| {
        panic!("no scrape where the ticks are the host's part and the steps:\n{last}")
    });
    for name in ["voxasr_tick_seconds", "voxasr_tick_host_seconds"] {
        assert!(
            m.contains(&format!("# TYPE {name} histogram\n")),
            "{name} in\n{m}"
        );
        for line in m
            .lines()
            .filter(|l| l.starts_with(name) && !l.starts_with(&format!("{name}_count")))
        {
            let rest = &line[name.len()..];
            let labels = rest
                .split_once('{')
                .map(|(_, l)| l.split_once('}').unwrap().0);
            match labels {
                Some(l) => assert!(
                    rest.starts_with("_bucket{") && l.starts_with("le=") && !l.contains(','),
                    "{line}"
                ),
                None => assert!(rest.starts_with("_sum "), "{line}"),
            }
        }
    }
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drain_refuses_connects_then_closes_live_streams_normally() {
    let (server, _dir) = start(|o| o.drain_timeout = Duration::from_millis(500)).await;
    let a = server.addr();
    let q = "encoding=linear16&sample_rate=16000";
    let (mut ws, _) = connect(a, q, &[], None).await.unwrap();
    let audio = encode(&tone_then_silence(16_000, 0.5)[..8000], "linear16");
    send_audio(&mut ws, &audio, 640).await;
    let started = std::time::Instant::now();
    let drained = tokio::spawn(server.drain());
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(get(a, "/ready").await.unwrap().0, 503);
    let (status, _, body) = refused(connect(a, q, &[], None).await);
    assert_eq!(status, 503);
    assert!(body["err_msg"].as_str().unwrap().contains("draining"));
    let (got, close) = until_close(&mut ws).await;
    assert!(started.elapsed() >= Duration::from_millis(500));
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    let last_results = got.iter().rfind(|v| kind(v) == "Results").unwrap();
    assert_eq!(last_results["is_final"], true);
    assert_eq!(kind(got.last().unwrap()), "Metadata");
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .unwrap()
        .unwrap();
}

/// `Server::drain`'s lame-duck period: readiness fails at once, connects made
/// within it are served to their normal end, one still open when it ends drains
/// like any other, and one made after it is refused.
#[tokio::test(flavor = "multi_thread")]
async fn a_lame_duck_period_serves_new_streams_then_refuses_and_drains_them() {
    let (lame_duck, drain_timeout) = (Duration::from_millis(1500), Duration::from_millis(800));
    let (server, _dir) = start(|o| {
        o.lame_duck = lame_duck;
        o.drain_timeout = drain_timeout;
    })
    .await;
    let a = server.addr();
    let q = "encoding=linear16&sample_rate=16000";
    let audio = encode(&tone_then_silence(16_000, 0.3), "linear16");
    let started = std::time::Instant::now();
    let drained = tokio::spawn(server.drain());
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(get(a, "/ready").await.unwrap().0, 503);

    let (mut ws, _) = connect(a, q, &[], None)
        .await
        .expect("a connect within the lame-duck period is taken");
    send_audio(&mut ws, &audio, 640).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    let finals: Vec<&Value> = got
        .iter()
        .filter(|v| kind(v) == "Results" && v["is_final"] == true)
        .collect();
    assert!(finals.iter().any(|v| !transcript(v).is_empty()), "{got:?}");
    assert!(started.elapsed() < lame_duck, "served within the period");

    let (mut held, _) = connect(a, q, &[], None)
        .await
        .expect("a connect within the lame-duck period is taken");
    send_audio(&mut held, &audio[..audio.len() / 2], 640).await;

    tokio::time::sleep(lame_duck.saturating_sub(started.elapsed()) + Duration::from_millis(100))
        .await;
    let (status, _, body) = refused(connect(a, q, &[], None).await);
    assert_eq!(status, 503);
    assert!(
        body["err_msg"].as_str().unwrap().contains("draining"),
        "{body}"
    );

    let (got, close) = until_close(&mut held).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    assert_eq!(kind(got.last().unwrap()), "Metadata", "{got:?}");
    assert!(
        started.elapsed() >= lame_duck + drain_timeout,
        "held until the drain timeout after the period: {:?}",
        started.elapsed()
    );
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_silent_client_is_closed_and_keepalive_holds_it_open() {
    let (server, _dir) = start(|o| o.idle_timeout = Duration::from_millis(300)).await;
    let q = "encoding=linear16&sample_rate=16000";
    let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1011, "NET-0001".into())), "{got:?}");

    let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
    for _ in 0..6 {
        tokio::time::sleep(Duration::from_millis(100)).await;
        text(&mut ws, r#"{"type":"KeepAlive"}"#).await;
    }
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    assert!(got.iter().all(|v| kind(v) != "Error"));
    server.drain().await;
}

/// A ping is not activity on `/v1/listen` (a `drive::Protocol` hook): a client
/// sending only pings, every 100 ms, is closed by the 300 ms idle timeout while
/// they keep coming.
#[tokio::test(flavor = "multi_thread")]
async fn pings_alone_do_not_keep_a_silent_client_open() {
    let (server, _dir) = start(|o| o.idle_timeout = Duration::from_millis(300)).await;
    let q = "encoding=linear16&sample_rate=16000";
    let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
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
        Some((1011, "NET-0001".into())),
        "closed at {:?}",
        t0.elapsed()
    );
    server.drain().await;
}

/// The binary names its global allocator on its ready line: jemalloc in
/// the default build, the system's without default features.
#[tokio::test(flavor = "multi_thread")]
async fn the_binary_names_its_allocator_on_its_ready_line() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
        .args([
            "serve",
            "--fake",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--grpc-port",
            "0",
        ])
        .arg("--model")
        .arg(dir.path())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut lines = tokio::io::BufReader::new(child.stderr.take().unwrap());
    let ready = loop {
        let mut line = String::new();
        let n = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::io::AsyncBufReadExt::read_line(&mut lines, &mut line),
        )
        .await
        .expect("a log line")
        .unwrap();
        assert!(n > 0, "the server exited before it was ready");
        if line.contains(" ready addr=") {
            break line;
        }
    };
    let want = if cfg!(feature = "jemalloc") {
        r#"allocator="jemalloc""#
    } else {
        r#"allocator="system""#
    };
    assert!(ready.contains(want), "{want} not in {ready:?}");
    child.kill().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn sigterm_drains_the_binary_and_it_exits_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
        .args([
            "serve",
            "--fake",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--grpc-port",
            "0",
            "--drain-timeout-ms",
            "300",
        ])
        .arg("--model")
        .arg(dir.path())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut lines = tokio::io::BufReader::new(child.stderr.take().unwrap());
    let mut log = Vec::new();
    let addr: SocketAddr = loop {
        let mut line = String::new();
        let n = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::io::AsyncBufReadExt::read_line(&mut lines, &mut line),
        )
        .await
        .expect("a log line")
        .unwrap();
        assert!(n > 0, "the server exited before listening");
        if line.contains(" ready ")
            && let Some(rest) = line.split("addr=").nth(1)
        {
            break rest.split_whitespace().next().unwrap().parse().unwrap();
        }
        log.push(line);
    };
    // 160 ms windows at the default 20 ms tick, in a group of the default 64.
    assert!(
        log.iter().any(|l| l.contains("files run")
            && l.contains("lookahead_ms=160")
            && l.contains("file_cost=8")
            && l.contains("capacity=64")),
        "{log:?}"
    );
    let (mut ws, _) = connect(addr, "encoding=linear16&sample_rate=16000", &[], None)
        .await
        .unwrap();
    send_audio(
        &mut ws,
        &encode(&tone_then_silence(16_000, 0.25), "linear16"),
        640,
    )
    .await;
    let pid = child.id().unwrap().to_string();
    assert!(
        std::process::Command::new("kill")
            .args(["-TERM", &pid])
            .status()
            .unwrap()
            .success()
    );
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    assert_eq!(kind(got.last().unwrap()), "Metadata");
    let status = tokio::time::timeout(Duration::from_secs(15), child.wait())
        .await
        .expect("exits after the drain")
        .unwrap();
    assert!(status.success(), "{status}");
}

/// The lookahead a stream got, by the model its results name.
async fn lookahead_named(addr: SocketAddr, query: &str) -> String {
    let q = format!("encoding=linear16&sample_rate=16000&{query}");
    let (mut ws, _) = connect(addr, &q, &[], None).await.unwrap();
    send_audio(
        &mut ws,
        &encode(&tone_then_silence(16_000, 0.5), "linear16"),
        640,
    )
    .await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    let names: Vec<&str> = got
        .iter()
        .filter(|v| kind(v) == "Results")
        .map(|r| r["metadata"]["model_info"]["name"].as_str().unwrap())
        .collect();
    assert!(names.windows(2).all(|w| w[0] == w[1]), "{names:?}");
    let meta = got.last().unwrap();
    let uuid = meta["models"][0].as_str().unwrap();
    assert_eq!(meta["model_info"][uuid]["name"].as_str(), Some(names[0]));
    names[0].to_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_picks_its_lookahead_by_model_or_lookahead_ms() {
    let (server, _dir) = start(|o| o.lookaheads = vec![160, 560]).await;
    let a = server.addr();
    for (query, want) in [
        ("model=voxasr-560", "voxasr-560"),
        ("lookahead_ms=560", "voxasr-560"),
        ("model=voxasr-160", "voxasr-160"),
        ("model=nova-3", "voxasr-160"),
        ("", "voxasr-160"),
    ] {
        assert_eq!(lookahead_named(a, query).await, want, "{query}");
    }
    // Held open, the stream counts in its group.
    let (ws, _) = connect(
        a,
        "encoding=linear16&sample_rate=16000&model=voxasr-560",
        &[],
        None,
    )
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let m = get(a, "/metrics").await.unwrap().1;
    assert!(m.contains(r#"voxasr_streams{lookahead_ms="560"} 1"#), "{m}");
    assert!(m.contains(r#"voxasr_streams{lookahead_ms="160"} 0"#), "{m}");
    drop(ws);
    server.drain().await;

    // The first --lookahead is the default.
    let (server, _dir) = start(|o| o.lookaheads = vec![560, 160]).await;
    assert_eq!(
        lookahead_named(server.addr(), "model=nova-3").await,
        "voxasr-560"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_lookahead_the_server_has_not_loaded_is_refused_at_connect() {
    let (server, _dir) = start(|o| o.lookaheads = vec![160, 560]).await;
    let a = server.addr();
    for (query, why) in [
        ("model=voxasr-1120", "1120"),
        ("lookahead_ms=80", "80"),
        ("lookahead_ms=100", "lookahead_ms"),
        ("model=voxasr-160&lookahead_ms=560", "different lookaheads"),
    ] {
        let q = format!("encoding=linear16&sample_rate=16000&{query}");
        let (status, dg_error, body) = refused(connect(a, &q, &[], None).await);
        assert_eq!(status, 400, "{query}");
        assert!(dg_error.contains(why), "{query}: {dg_error}");
        assert_eq!(body["err_code"], "Bad Request");
    }
    server.drain().await;

    // Without --lookahead the server loads 160 alone.
    let (server, _dir) = start(|_| {}).await;
    assert_eq!(lookahead_named(server.addr(), "").await, "voxasr-160");
    let q = "encoding=linear16&sample_rate=16000&model=voxasr-560";
    let (status, dg_error, _) = refused(connect(server.addr(), q, &[], None).await);
    assert_eq!(status, 400);
    assert!(
        dg_error.contains("560") && dg_error.contains("160"),
        "{dg_error}"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_faster_than_real_time_gets_one_utterance_end_after_the_speech() {
    let (server, _dir) = start(|_| {}).await;
    let q = "encoding=linear16&sample_rate=16000&interim_results=true&utterance_end_ms=1000&endpointing=false";
    let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
    // A second of tone, 0.3 s off, a second of tone, two of silence, sent
    // as fast as the socket takes it.
    let tone = &tone_then_silence(16_000, 1.0)[..16_000];
    let mut audio = tone.to_vec();
    audio.extend(vec![0.0; 4800]);
    audio.extend_from_slice(tone);
    audio.extend(vec![0.0; 32_000]);
    send_audio(&mut ws, &encode(&audio, "linear16"), 640).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    let ends: Vec<f64> = got
        .iter()
        .filter(|v| kind(v) == "UtteranceEnd")
        .map(|v| v["last_word_end"].as_f64().unwrap())
        .collect();
    let last_word = got
        .iter()
        .filter(|v| kind(v) == "Results")
        .filter_map(|r| {
            r["channel"]["alternatives"][0]["words"]
                .as_array()?
                .last()
                .cloned()
        })
        .map(|w| w["end"].as_f64().unwrap())
        .fold(0.0, f64::max);
    assert!(last_word > 2.0, "{got:?}");
    assert_eq!(ends, [last_word], "{got:?}");
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn health_answers_while_the_engines_warm_and_readiness_and_connects_wait() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let a = starting.addr();
    assert_eq!(get(a, "/health").await.unwrap().0, 200);
    assert_eq!(get(a, "/ready").await.unwrap(), (503, "not ready".into()));
    let (status, _, body) =
        refused(connect(a, "encoding=linear16&sample_rate=16000", &[], None).await);
    assert_eq!(status, 503);
    assert!(
        body["err_msg"].as_str().unwrap().contains("warming up"),
        "{body}"
    );
    let server = starting.ready().await.unwrap();
    assert_eq!(get(a, "/ready").await.unwrap().0, 200);
    connect(a, "encoding=linear16&sample_rate=16000", &[], None)
        .await
        .unwrap();
    let m = get(a, "/metrics").await.unwrap().1;
    assert!(
        m.contains(r#"voxasr_refused_connects_total{reason="warming_up"} 1"#),
        "{m}"
    );
    let warm: f64 = m
        .lines()
        .find_map(|l| l.strip_prefix(r#"voxasr_startup_seconds{phase="warm_up"} "#))
        .unwrap()
        .parse()
        .unwrap();
    assert!(warm >= 0.6, "{m}");
    assert!(
        m.contains(r#"voxasr_startup_seconds{phase="package"}"#),
        "{m}"
    );
    server.drain().await;
}

/// A fresh server's first runs of the scorer and the detector take seconds on a card, and a stream that came
/// first waited them out: the server runs both at the batch sizes it will see before it is ready.
#[tokio::test(flavor = "multi_thread")]
async fn the_turn_models_warm_at_their_batch_sizes_before_readiness() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    let warming = voxasr_server::fake::Warming::held();
    o.turns.scorer = Scorer::Scripted(warming.clone());
    o.turns.vad = Some(Vad::Scripted(warming.clone()));
    let starting = Server::bind(o).await.unwrap();
    let a = starting.addr();
    assert!(warming.started(Duration::from_secs(10)), "no warm-up began");
    assert_eq!(get(a, "/ready").await.unwrap(), (503, "not ready".into()));
    // The scorer warms before the backend is built, so the card's free
    // memory the slab is sized from leaves it out: no state rows yet.
    let m = get(a, "/metrics").await.unwrap().1;
    assert!(m.contains("\nvoxasr_state_rows 0\n"), "{m}");
    warming.release();
    let server = starting.ready().await.unwrap();
    assert_eq!(
        warming.calls(),
        [("scorer", vec![1, 2, 4]), ("detector", vec![1, 2, 4])]
    );
    assert_eq!(get(a, "/ready").await.unwrap().0, 200);
    server.drain().await;
}

/// The scorer warms before the backend is built, while the slots are not
/// known: at `--max-streams` up to its batch of 256, or 256 without it. The
/// voice detector runs every due frame at once and warms after, at the slots.
#[tokio::test(flavor = "multi_thread")]
async fn the_scorer_warms_before_the_backend_is_built_and_the_detector_after_at_the_slots() {
    let upto = |n: usize| -> Vec<usize> {
        let mut v: Vec<usize> = (0..).map(|k| 1 << k).take_while(|&b| b < n).collect();
        v.push(n);
        v
    };
    for (given, scorer_at) in [(None, 256), (Some(100), 100), (Some(300), 256)] {
        let warming = voxasr_server::fake::Warming::default();
        let (server, _dir) = start(|o| {
            o.max_streams = given;
            o.device = Device::Fake(FakeDevice {
                fit: 300,
                built: Some(warming.clone()),
                ..Default::default()
            });
            o.turns.scorer = Scorer::Scripted(warming.clone());
            o.turns.vad = Some(Vad::Scripted(warming.clone()));
        })
        .await;
        let slots = server.sizing().streams;
        assert_eq!(slots, given.unwrap_or(300), "--max-streams {given:?}");
        let calls = warming.calls();
        let order: Vec<&str> = calls.iter().map(|(what, _)| *what).collect();
        assert_eq!(
            order,
            ["scorer", "backend", "detector"],
            "--max-streams {given:?}"
        );
        assert_eq!(
            calls[0].1,
            upto(scorer_at),
            "scorer, --max-streams {given:?}"
        );
        assert_eq!(calls[2].1, upto(slots), "detector, --max-streams {given:?}");
        server.drain().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_turn_model_that_fails_to_warm_fails_startup_and_never_readies() {
    for model in ["scorer", "detector"] {
        let dir = tempfile::tempdir().unwrap();
        voxasr_server::fake::write_package(dir.path()).unwrap();
        let mut o = options(dir.path());
        let warming = voxasr_server::fake::Warming::failing(model);
        o.turns.scorer = Scorer::Scripted(warming.clone());
        o.turns.vad = Some(Vad::Scripted(warming.clone()));
        let starting = Server::bind(o).await.unwrap();
        let a = starting.addr();
        let e = starting.ready().await.err().expect("a failed warm-up");
        assert!(
            e.to_string().contains("warming the turn models") && e.to_string().contains(model),
            "{model}: {e}"
        );
        assert!(
            get(a, "/ready")
                .await
                .is_none_or(|(status, _)| status != 200),
            "{model}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_package_that_does_not_open_fails_startup_and_never_readies() {
    let dir = tempfile::tempdir().unwrap();
    let starting = Server::bind(options(&dir.path().join("missing")))
        .await
        .unwrap();
    let a = starting.addr();
    let e = starting.ready().await.err().expect("no package");
    assert!(e.to_string().contains("manifest.json"), "{e}");
    assert!(
        get(a, "/ready")
            .await
            .is_none_or(|(status, _)| status != 200)
    );
}

/// The fake package over https at `/pkg`, on a certificate for 127.0.0.1
/// written to `dir`; the URL and the requests served so far.
async fn package_over_https(
    dir: &std::path::Path,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    std::path::PathBuf,
) {
    package_over_https_slowly(dir, Duration::ZERO).await
}

/// As `package_over_https`, each response `delay` late.
async fn package_over_https_slowly(
    dir: &std::path::Path,
    delay: Duration,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    std::path::PathBuf,
) {
    use axum::extract::{Path as UrlPath, State};
    let pkg = dir.join("served");
    std::fs::create_dir(&pkg).unwrap();
    voxasr_server::fake::write_package(&pkg).unwrap();
    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
    let (c, k) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&c, cert.pem()).unwrap();
    std::fs::write(&k, signing_key.serialize_pem()).unwrap();
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let state = (pkg, hits.clone());
    let app = axum::Router::new()
        .route(
            "/pkg/{*name}",
            axum::routing::get(
                move |UrlPath(name): UrlPath<String>,
                      State((pkg, hits)): State<(
                    std::path::PathBuf,
                    Arc<std::sync::atomic::AtomicUsize>,
                )>| async move {
                    hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    tokio::time::sleep(delay).await;
                    std::fs::read(pkg.join(name)).map_err(|_| axum::http::StatusCode::NOT_FOUND)
                },
            ),
        )
        .with_state(state);
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = tcp.local_addr().unwrap().port();
    let config = voxasr_server::tls::config(&c, &k).unwrap();
    tokio::spawn(axum::serve(voxasr_server::tls::Listener::new(tcp, config), app).into_future());
    (format!("https://127.0.0.1:{port}/pkg"), hits, c)
}

/// The fake package over https at `/pkg`, on a certificate for 127.0.0.1
/// written to `dir`, every file but the manifest sent 64 bytes every 100
/// ms, or with `stall` 64 bytes and then nothing: the URL, those files'
/// bytes sent so far, and the certificate.
async fn package_over_https_trickled(
    dir: &std::path::Path,
    stall: bool,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    std::path::PathBuf,
) {
    use axum::extract::{Path as UrlPath, State};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let pkg = dir.join("served");
    std::fs::create_dir(&pkg).unwrap();
    voxasr_server::fake::write_package(&pkg).unwrap();
    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
    let (c, k) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&c, cert.pem()).unwrap();
    std::fs::write(&k, signing_key.serialize_pem()).unwrap();
    let sent = Arc::new(AtomicUsize::new(0));
    let app = axum::Router::new()
        .route(
            "/pkg/{*name}",
            axum::routing::get(
                move |UrlPath(name): UrlPath<String>,
                      State((pkg, sent)): State<(std::path::PathBuf, Arc<AtomicUsize>)>| async move {
                    let Ok(bytes) = std::fs::read(pkg.join(&name)) else {
                        return Err(axum::http::StatusCode::NOT_FOUND);
                    };
                    if name == "manifest.json" {
                        return Ok::<_, axum::http::StatusCode>(axum::body::Body::from(bytes));
                    }
                    let chunks: Vec<Vec<u8>> = bytes.chunks(64).map(<[u8]>::to_vec).collect();
                    // The stall is inside one file of many chunks, after its first.
                    let stalls = stall && name == STALLED;
                    let stream = futures_util::stream::unfold(
                        (chunks.into_iter(), sent, 0usize),
                        move |(mut rest, sent, k)| async move {
                            let chunk = rest.next()?;
                            if stalls && k > 0 {
                                std::future::pending::<()>().await;
                            }
                            tokio::time::sleep(Duration::from_millis(100)).await;
                            sent.fetch_add(chunk.len(), Ordering::SeqCst);
                            Some((Ok::<_, std::io::Error>(chunk), (rest, sent, k + 1)))
                        },
                    );
                    Ok(axum::body::Body::from_stream(stream))
                },
            ),
        )
        .with_state((pkg, sent.clone()));
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = tcp.local_addr().unwrap().port();
    let config = voxasr_server::tls::config(&c, &k).unwrap();
    tokio::spawn(axum::serve(voxasr_server::tls::Listener::new(tcp, config), app).into_future());
    (format!("https://127.0.0.1:{port}/pkg"), sent, c)
}

/// `voxasr serve --fake` with `args` and `envs`, its log gathered.
fn spawn_logged(
    args: &[&std::ffi::OsStr],
    envs: &[(&str, &std::ffi::OsStr)],
) -> (tokio::process::Child, Arc<std::sync::Mutex<String>>) {
    let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"));
    cmd.args([
        "serve",
        "--fake",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--grpc-port",
        "0",
    ])
    .args(args)
    .stderr(std::process::Stdio::piped())
    .kill_on_drop(true);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().unwrap();
    let log = Arc::new(std::sync::Mutex::new(String::new()));
    let mut lines = tokio::io::BufReader::new(child.stderr.take().unwrap());
    let into = log.clone();
    tokio::spawn(async move {
        let mut line = String::new();
        while tokio::io::AsyncBufReadExt::read_line(&mut lines, &mut line)
            .await
            .unwrap_or(0)
            > 0
        {
            into.lock().unwrap().push_str(&line);
            line.clear();
        }
    });
    (child, log)
}

/// Waits for `fetching` to pass zero, then sends SIGTERM: how long the
/// binary took to exit after it, and whether it exited well.
async fn sigterm_mid_fetch(
    mut child: tokio::process::Child,
    log: &std::sync::Mutex<String>,
    fetching: &std::sync::atomic::AtomicUsize,
) -> (Duration, std::process::ExitStatus) {
    let t0 = std::time::Instant::now();
    while fetching.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "no file began:\n{}",
            log.lock().unwrap()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let pid = child.id().unwrap().to_string();
    let t0 = std::time::Instant::now();
    assert!(
        std::process::Command::new("kill")
            .args(["-TERM", &pid])
            .status()
            .unwrap()
            .success()
    );
    let status = tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .unwrap_or_else(|_| panic!("still running 5 s after SIGTERM:\n{}", log.lock().unwrap()))
        .unwrap();
    (t0.elapsed(), status)
}

/// The binary on the fake backend with `args`, its address once ready.
async fn spawn_binary(
    args: &[&std::ffi::OsStr],
    envs: &[(&str, &std::path::Path)],
) -> (tokio::process::Child, SocketAddr) {
    let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"));
    cmd.args([
        "serve",
        "--fake",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--grpc-port",
        "0",
        "--drain-timeout-ms",
        "300",
    ])
    .args(args)
    .stderr(std::process::Stdio::piped())
    .kill_on_drop(true);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().unwrap();
    let mut lines = tokio::io::BufReader::new(child.stderr.take().unwrap());
    let mut log = String::new();
    let addr = loop {
        let mut line = String::new();
        let n = tokio::time::timeout(
            Duration::from_secs(30),
            tokio::io::AsyncBufReadExt::read_line(&mut lines, &mut line),
        )
        .await
        .expect("a log line")
        .unwrap();
        assert!(n > 0, "the server exited before it was ready:\n{log}");
        log.push_str(&line);
        if line.contains(" ready ")
            && let Some(rest) = line.split("addr=").nth(1)
        {
            break rest.split_whitespace().next().unwrap().parse().unwrap();
        }
    };
    // Keep reading, or a full pipe stalls the server's logging.
    tokio::spawn(async move {
        let mut sink = String::new();
        while tokio::io::AsyncBufReadExt::read_line(&mut lines, &mut sink)
            .await
            .unwrap_or(0)
            > 0
        {
            sink.clear();
        }
    });
    (child, addr)
}

async fn terminate(mut child: tokio::process::Child) {
    let pid = child.id().unwrap().to_string();
    assert!(
        std::process::Command::new("kill")
            .args(["-TERM", &pid])
            .status()
            .unwrap()
            .success()
    );
    let status = tokio::time::timeout(Duration::from_secs(15), child.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(status.success(), "{status}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_binary_fetches_its_package_over_https_into_the_cache_once() {
    let dir = tempfile::tempdir().unwrap();
    let (url, hits, cert) = package_over_https(dir.path()).await;
    let cache = dir.path().join("cache");
    let args = [
        std::ffi::OsStr::new("--model"),
        std::ffi::OsStr::new(&url),
        std::ffi::OsStr::new("--cache"),
        cache.as_os_str(),
    ];
    let (child, addr) = spawn_binary(&args, &[("SSL_CERT_FILE", &cert)]).await;
    let files = std::fs::read_dir(dir.path().join("served"))
        .unwrap()
        .count();
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), files);
    assert_eq!(lookahead_named(addr, "").await, "voxasr-160");
    let packages: Vec<_> = std::fs::read_dir(cache.join("packages")).unwrap().collect();
    assert_eq!(packages.len(), 1);
    terminate(child).await;

    // The next start finds it in the cache: one request, for the manifest.
    let (child, _) = spawn_binary(&args, &[("SSL_CERT_FILE", &cert)]).await;
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), files + 1);
    terminate(child).await;

    // Without the certificate trusted, nothing is fetched and the server exits.
    let other = dir.path().join("other-cache");
    let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
        .args([
            "serve",
            "--fake",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--grpc-port",
            "0",
            "--model",
            &url,
        ])
        .arg("--cache")
        .arg(&other)
        .output()
        .await
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("fetching the package"));
    assert!(!other.join("packages").exists());
}

/// The fetch stops at its next read, and leaves no part behind; a read
/// that never returns is not waited for.
#[tokio::test(flavor = "multi_thread")]
async fn sigterm_during_a_package_fetch_ends_it_within_a_second() {
    for stall in [false, true] {
        sigterm_during_a_package_fetch(stall).await;
    }
}

async fn sigterm_during_a_package_fetch(stall: bool) {
    let dir = tempfile::tempdir().unwrap();
    let (url, sent, cert) = package_over_https_trickled(dir.path(), stall).await;
    let cache = dir.path().join("cache");
    let (child, log) = spawn_logged(
        &[
            std::ffi::OsStr::new("--model"),
            std::ffi::OsStr::new(&url),
            std::ffi::OsStr::new("--cache"),
            cache.as_os_str(),
        ],
        &[("SSL_CERT_FILE", cert.as_os_str())],
    );
    if stall {
        // Once the stalled file's part holds its first chunk, the client's
        // next read is the one that never returns.
        let t0 = std::time::Instant::now();
        // A part is named by the SHA-256 of its file's name.
        let stalled: String = <sha2::Sha256 as sha2::Digest>::digest(STALLED.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        loop {
            let written = walk(&cache).into_iter().any(|p| {
                let name = p.file_name().unwrap().to_string_lossy().into_owned();
                name.starts_with(&stalled)
                    && name.ends_with(".part")
                    && std::fs::metadata(&p).is_ok_and(|m| m.len() >= 64)
            });
            if written {
                break;
            }
            assert!(
                t0.elapsed() < Duration::from_secs(30),
                "nothing written:\n{}",
                log.lock().unwrap()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    let (took, status) = sigterm_mid_fetch(child, &log, &sent).await;
    eprintln!("stall {stall}: exited {took:?} after SIGTERM");
    assert!(
        took < Duration::from_secs(1),
        "stall {stall}: {took:?}:\n{}",
        log.lock().unwrap()
    );
    assert!(status.success(), "stall {stall}: {status}");
    if !stall {
        let parts: Vec<_> = walk(&cache)
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "part"))
            .collect();
        assert!(parts.is_empty(), "{parts:?}");
    }
}

/// The synthetic release as `acme/asr` on a local Hugging Face, gated
/// behind `TOKEN`, its weights sent 4 KiB every `trickle`.
async fn release_hub(dir: &std::path::Path, trickle: Option<Duration>) -> fake_hub::Hub {
    let written = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_release(written.path());
    let read = |f: &str| std::fs::read(written.path().join(f)).unwrap();
    let files = std::collections::BTreeMap::from([
        (
            "config.json".into(),
            fake_hub::File::plain(&read("config.json")),
        ),
        (
            "processor_config.json".into(),
            fake_hub::File::plain(&read("processor_config.json")),
        ),
        (
            "tokenizer.json".into(),
            fake_hub::File::plain(&read("tokenizer.json")),
        ),
        (
            "model.safetensors".into(),
            fake_hub::File::lfs(read("model.safetensors")),
        ),
    ]);
    let repo = fake_hub::Repo {
        branches: std::collections::BTreeMap::from([("main".into(), COMMIT.into())]),
        commits: std::collections::BTreeMap::from([(COMMIT.into(), files)]),
        gated: true,
        ..Default::default()
    };
    let behaviour = fake_hub::Behaviour {
        trickle,
        ..Default::default()
    };
    fake_hub::serve(
        dir,
        std::collections::BTreeMap::from([("acme/asr".into(), repo)]),
        Some(TOKEN),
        behaviour,
    )
    .await
}

const COMMIT: &str = "3333333333333333333333333333333333333333";
const TOKEN: &str = "hf_voxasrbinarytesttoken42";

fn release_env(hub: &fake_hub::Hub) -> [(&'static str, std::ffi::OsString); 3] {
    [
        ("SSL_CERT_FILE", hub.cert_pem.clone().into_os_string()),
        ("HF_ENDPOINT", hub.endpoint.clone().into()),
        ("HF_TOKEN", TOKEN.into()),
    ]
}

/// `--model <owner>/<name>` fetches from `HF_ENDPOINT` with `HF_TOKEN`
/// into the cache and serves it, the token in no line.
#[tokio::test(flavor = "multi_thread")]
async fn the_binary_serves_a_release_fetched_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let hub = release_hub(dir.path(), None).await;
    let cache = dir.path().join("cache");
    let env = release_env(&hub);
    let envs: Vec<_> = env.iter().map(|(k, v)| (*k, v.as_os_str())).collect();
    let (child, log) = spawn_logged(
        &[
            std::ffi::OsStr::new("--model"),
            std::ffi::OsStr::new("acme/asr"),
            std::ffi::OsStr::new("--cache"),
            cache.as_os_str(),
        ],
        &envs,
    );
    let t0 = std::time::Instant::now();
    let addr: SocketAddr = loop {
        let text = log.lock().unwrap().clone();
        if let Some(rest) = text
            .lines()
            .find(|l| l.contains(" ready addr="))
            .and_then(|l| l.split("addr=").nth(1))
        {
            break rest.split_whitespace().next().unwrap().parse().unwrap();
        }
        assert!(t0.elapsed() < Duration::from_secs(30), "not ready:\n{text}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(get(addr, "/ready").await.unwrap().0, 200);
    let by_name = model_info(addr).await;
    assert_eq!(
        by_name.1,
        format!("acme/asr@{COMMIT}"),
        "the model info's arch"
    );
    let text = log.lock().unwrap().clone();
    let dir_in = cache.join("models/acme/asr").join(COMMIT);
    assert!(dir_in.join("release.json").is_file());
    assert!(
        text.contains(COMMIT) && text.contains("from Hugging Face"),
        "{text}"
    );
    assert!(
        text.contains(&format!("model=acme/asr@{COMMIT}")),
        "the model ready line names it: {text}"
    );
    assert!(!text.contains(TOKEN), "{text}");
    let bearer = format!("Bearer {TOKEN}");
    let seen = hub.seen();
    assert!(seen.iter().any(|r| r.host == "cdn"));
    for r in &seen {
        let want = (r.host == "hub").then_some(bearer.as_str());
        assert_eq!(r.authorization.as_deref(), want, "{r:?}");
    }
    terminate(child).await;
    // The fetched folder, served as a folder, is the same model to clients.
    let args = [
        std::ffi::OsStr::new("--model"),
        dir_in.as_os_str(),
        std::ffi::OsStr::new("--cache"),
        cache.as_os_str(),
    ];
    let (child, addr) = spawn_binary(&args, &[]).await;
    assert_eq!(model_info(addr).await, by_name);
    terminate(child).await;
}

/// A stream's closing Metadata: its model's uuid and arch.
async fn model_info(addr: SocketAddr) -> (String, String) {
    let (mut ws, _) = connect(addr, "encoding=linear16&sample_rate=16000", &[], None)
        .await
        .unwrap();
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, _) = until_close(&mut ws).await;
    let meta = got.last().unwrap();
    assert_eq!(kind(meta), "Metadata", "{got:?}");
    let uuid = meta["models"][0].as_str().unwrap().to_owned();
    let arch = meta["model_info"][&uuid]["arch"]
        .as_str()
        .unwrap()
        .to_owned();
    (uuid, arch)
}

#[tokio::test(flavor = "multi_thread")]
async fn sigterm_during_a_release_fetch_ends_it_within_a_second() {
    let dir = tempfile::tempdir().unwrap();
    let hub = release_hub(dir.path(), Some(Duration::from_millis(50))).await;
    let cache = dir.path().join("cache");
    let env = release_env(&hub);
    let envs: Vec<_> = env.iter().map(|(k, v)| (*k, v.as_os_str())).collect();
    let (child, log) = spawn_logged(
        &[
            std::ffi::OsStr::new("--model"),
            std::ffi::OsStr::new("acme/asr"),
            std::ffi::OsStr::new("--cache"),
            cache.as_os_str(),
        ],
        &envs,
    );
    let t0 = std::time::Instant::now();
    while hub.sent() == 0 {
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "{}",
            log.lock().unwrap()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let sent = std::sync::atomic::AtomicUsize::new(hub.sent());
    let (took, status) = sigterm_mid_fetch(child, &log, &sent).await;
    eprintln!("exited {took:?} after SIGTERM");
    assert!(
        took < Duration::from_secs(1),
        "{took:?}:\n{}",
        log.lock().unwrap()
    );
    assert!(status.success(), "{status}");
    let part = cache
        .join("models/acme/asr")
        .join(COMMIT)
        .join("model.safetensors.part");
    assert!(part.is_file(), "kept for the next start to resume");
}

/// Every file under `dir`.
fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        match p.is_dir() {
            true => out.extend(walk(&p)),
            false => out.push(p),
        }
    }
    out
}

/// Endpoint finals for a stream of tone, a 0.4 s gap, tone, then 1.5 s of
/// silence, at `lookahead_ms`, asking for `endpointing`.
async fn endpoints(addr: SocketAddr, lookahead_ms: u32, endpointing: &str) -> usize {
    let q = format!(
        "encoding=linear16&sample_rate=16000&model=voxasr-{lookahead_ms}&endpointing={endpointing}"
    );
    let (mut ws, _) = connect(addr, &q, &[], None).await.unwrap();
    let tone = &tone_then_silence(16_000, 0.5)[..8000];
    let mut audio = tone.to_vec();
    audio.extend(vec![0.0; 6400]);
    audio.extend_from_slice(tone);
    audio.extend(vec![0.0; 24_000]);
    send_audio(&mut ws, &encode(&audio, "linear16"), 640).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    got.iter()
        .filter(|v| kind(v) == "Results" && v["speech_final"] == true)
        .count()
}

/// `speech_final` on each final holding words, for a second of tone then
/// `silence` seconds of silence and CloseStream, at the default stop.
async fn speech_finals_before_a_close(addr: SocketAddr, silence: f32) -> Vec<bool> {
    let (mut ws, _) = connect(
        addr,
        "encoding=linear16&sample_rate=16000&model=nova-3",
        &[],
        None,
    )
    .await
    .unwrap();
    let mut audio = tone_then_silence(16_000, 1.0)[..16_000].to_vec();
    audio.extend(vec![0.0; (16_000.0 * silence) as usize]);
    send_audio(&mut ws, &encode(&audio, "linear16"), 640).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:?}");
    got.iter()
        .filter(|v| kind(v) == "Results" && v["is_final"] == true && !transcript(v).is_empty())
        .map(|v| v["speech_final"] == true)
        .collect()
}

/// A close's padding completes no stop: silence shorter than
/// the 800 ms default ends the speech with the close, not an endpoint.
#[tokio::test(flavor = "multi_thread")]
async fn a_close_inside_the_stop_sends_no_speech_final() {
    let (server, _d) = start(|_| {}).await;
    assert_eq!(
        speech_finals_before_a_close(server.addr(), 0.7).await,
        [false],
        "0.7 s of silence holds no 800 ms stop"
    );
    assert_eq!(
        speech_finals_before_a_close(server.addr(), 1.2).await,
        [true],
        "1.2 s of silence holds it: an endpoint, then an empty close"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn endpointing_below_a_lookaheads_floor_is_raised_to_it_and_off_stays_off() {
    // The 0.4 s gap is under 160 ms's floor; 80 ms has none.
    let (each, _d1) = start(|o| {
        o.lookaheads = vec![160, 80];
        o.min_endpointing = Some(Floors::parse("160:640,80:0").unwrap());
    })
    .await;
    assert_eq!(
        endpoints(each.addr(), 160, "10").await,
        1,
        "the gap is under the 160 ms floor"
    );
    assert_eq!(
        endpoints(each.addr(), 160, "800").await,
        1,
        "a request above the floor holds"
    );
    assert_eq!(endpoints(each.addr(), 160, "false").await, 0);
    let free = endpoints(each.addr(), 80, "10").await;
    assert!(
        free > 1,
        "no floor at 80 ms: the gap ends an utterance, {free} endpoints"
    );
    each.drain().await;
    let (every, _d2) = start(|o| {
        o.lookaheads = vec![160, 80];
        o.min_endpointing = Some(Floors::parse("640").unwrap());
    })
    .await;
    assert_eq!(endpoints(every.addr(), 160, "10").await, 1);
    let floored = endpoints(every.addr(), 80, "10").await;
    assert!(
        floored < free,
        "one number floors 80 ms too: {floored} endpoints, against {free} with none"
    );
    every.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_loaded_lookahead_without_a_floor_is_refused_at_start() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.lookaheads = vec![160, 560];
    o.min_endpointing = Some(Floors::parse("160:320").unwrap());
    let e = Server::start(o)
        .await
        .err()
        .expect("a lookahead with no floor");
    assert!(e.to_string().contains("560 ms"), "{e}");
}

#[tokio::test(flavor = "multi_thread")]
async fn two_servers_starting_together_on_one_cache_fetch_the_package_once() {
    let dir = tempfile::tempdir().unwrap();
    let (url, hits, cert) = package_over_https_slowly(dir.path(), Duration::from_millis(300)).await;
    let cache = dir.path().join("cache");
    let args = [
        std::ffi::OsStr::new("--model"),
        std::ffi::OsStr::new(&url),
        std::ffi::OsStr::new("--cache"),
        cache.as_os_str(),
    ];
    let envs = [("SSL_CERT_FILE", cert.as_path())];
    let ((a, a_addr), (b, b_addr)) =
        tokio::join!(spawn_binary(&args, &envs), spawn_binary(&args, &envs));
    // One fetched every file; the other found them under its lock and asked
    // for the manifest alone.
    let files = std::fs::read_dir(dir.path().join("served"))
        .unwrap()
        .count();
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), files + 1);
    assert_eq!(lookahead_named(a_addr, "").await, "voxasr-160");
    assert_eq!(lookahead_named(b_addr, "").await, "voxasr-160");
    terminate(a).await;
    terminate(b).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cache_lock_held_too_long_fails_startup_with_the_reason() {
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    // Another server, stuck mid-startup.
    let held = std::fs::File::create(cache.join(".lock")).unwrap();
    held.lock().unwrap();
    let mut o = options(dir.path());
    o.model = Source::Url("https://127.0.0.1:9/pkg".into());
    o.cache = cache.clone();
    o.cache_lock_timeout = Duration::from_secs(1);
    let starting = Server::bind(o).await.unwrap();
    let t0 = std::time::Instant::now();
    let e = tokio::time::timeout(Duration::from_secs(10), starting.ready())
        .await
        .expect("the wait gives up after its timeout")
        .err()
        .expect("the lock is held");
    assert!(t0.elapsed() >= Duration::from_secs(1));
    let why = e.to_string();
    assert!(
        why.contains(&cache.join(".lock").display().to_string()) && why.contains("1 s"),
        "{why}"
    );
    drop(held);
}

/// `voxasr serve --model /nonexistent` with `args` on a port of its own,
/// reading nothing from the environment: whether it exited well, and what
/// it wrote to stderr.
async fn serve(args: &[&str]) -> (bool, String) {
    let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
        .args(["serve", "--model", "/nonexistent", "--host", "127.0.0.1"])
        .args([
            "--port",
            "0",
            "--grpc-port",
            "0",
            "--cache",
            "/nonexistent-cache",
        ])
        .args(args)
        .env_clear()
        .env("RUST_LOG", "info")
        .output()
        .await
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// With no card the cuda backend runs on (no CUDA device 64 on any host, with a
/// driver or without), the start is refused naming why, before the package is
/// opened, and names no CPU path.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_with_no_usable_card_is_refused_naming_why() {
    let (ok, err) = serve(&["--cuda-device", "64", "--cuda-include", "/inc"]).await;
    assert!(!ok, "{err}");
    assert!(err.contains("no card the cuda backend runs on"), "{err}");
    assert!(
        !err.contains("/nonexistent"),
        "refused before the package: {err}"
    );
    for gone in ["--device", "backend=\"cpu\"", "ONNX Runtime on the CPU"] {
        assert!(!err.contains(gone), "{gone:?} in {err}");
    }
}

/// `/metrics` names the backend the server runs.
#[tokio::test(flavor = "multi_thread")]
async fn the_metrics_name_the_backend_in_use() {
    let (server, _dir) = start(|_| {}).await;
    let m = get(server.addr(), "/metrics").await.unwrap().1;
    assert!(m.contains("\nvoxasr_backend{backend=\"fake\"} 1\n"), "{m}");
    let help = m
        .lines()
        .find(|l| l.starts_with("# HELP voxasr_backend "))
        .expect("the backend's help");
    assert!(
        help.contains("cuda") && !help.contains("cpu") && !help.contains("--device"),
        "{help}"
    );
    server.drain().await;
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
async fn a_windows_lag_counts_from_its_audio_not_from_when_the_stream_opened() {
    let (server, _dir) = start(|_| {}).await;
    let (mut ws, _) = connect(
        server.addr(),
        "encoding=linear16&sample_rate=16000",
        &[],
        None,
    )
    .await
    .unwrap();
    // Open and silent for longer than any of its windows may take.
    tokio::time::sleep(Duration::from_secs(1)).await;
    send_audio(
        &mut ws,
        &encode(&tone_then_silence(16_000, 0.5), "linear16"),
        640,
    )
    .await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (_, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())));
    let (_, metrics) = get(server.addr(), "/metrics").await.unwrap();
    assert!(every_lag_at_or_under(&metrics, "0.32"), "{metrics}");
    server.drain().await;
}

/// The fake package, its files as `edit` leaves them, served at 160 ms alone.
async fn start_at_160(
    edit: impl FnOnce(&std::path::Path),
) -> (Result<Server, String>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    edit(dir.path());
    let mut o = options(dir.path());
    o.lookaheads = vec![160];
    (Server::start(o).await.map_err(|e| e.to_string()), dir)
}

fn flip(dir: &std::path::Path, name: &str) {
    let path = dir.join(name);
    let mut b = std::fs::read(&path).unwrap();
    b[0] ^= 1;
    std::fs::write(&path, b).unwrap();
}

/// At each start the server checks the files it will read, and
/// only those. A 160 ms start reads no 560 ms graph.
#[tokio::test(flavor = "multi_thread")]
async fn a_corrupt_file_the_start_does_not_read_does_not_stop_it() {
    let (server, _dir) = start_at_160(|d| flip(d, "fake-encoder-560.onnx")).await;
    let server = server.expect("a 160 ms start reads no 560 ms graph");
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_corrupt_file_the_start_reads_is_refused_and_named() {
    let (server, _dir) = start_at_160(|d| flip(d, "fake-encoder-160.onnx")).await;
    let e = server.err().expect("a corrupt graph the start reads");
    assert!(
        e.contains("fake-encoder-160.onnx does not match its SHA-256"),
        "{e}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_listed_file_the_start_reads_is_refused_when_missing() {
    let (server, _dir) =
        start_at_160(|d| std::fs::remove_file(d.join("fake-greedy-160.onnx")).unwrap()).await;
    let e = server.err().expect("a missing graph the start reads");
    assert!(e.contains("fake-greedy-160.onnx"), "{e}");
}

/// The fake package with `edit` applied to its manifest, started with `o`'s
/// changes, and its /metrics.
async fn precision_start(
    manifest: impl FnOnce(&mut serde_json::Value),
    o: impl FnOnce(&mut Options),
) -> Result<String, String> {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let path = dir.path().join("manifest.json");
    let mut m: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    manifest(&mut m);
    std::fs::write(&path, serde_json::to_vec(&m).unwrap()).unwrap();
    let mut options = options(dir.path());
    options.lookaheads = vec![160];
    o(&mut options);
    let server = Server::start(options).await.map_err(|e| e.to_string())?;
    let metrics = get(server.addr(), "/metrics").await.unwrap().1;
    server.drain().await;
    Ok(metrics)
}

fn precision_line(asked: &str, package: &str, running: &str) -> String {
    format!(
        "\nvoxasr_precision{{asked=\"{asked}\",package=\"{package}\",running=\"{running}\"}} 1\n"
    )
}

/// Auto runs the package's own precision, and /metrics says which it asked for,
/// the package's and the one running.
#[tokio::test(flavor = "multi_thread")]
async fn auto_runs_the_packages_precision_and_metrics_say_so() {
    let m = precision_start(|_| {}, |_| {}).await.unwrap();
    assert!(m.contains(&precision_line("auto", "fp8", "fp8")), "{m}");
    let m = precision_start(|m| m["precision"] = "fp16".into(), |_| {})
        .await
        .unwrap();
    assert!(m.contains(&precision_line("auto", "fp16", "fp16")), "{m}");
}

/// A backend that runs no FP8, under auto on an FP8 package, runs fp16.
#[tokio::test(flavor = "multi_thread")]
async fn auto_on_a_backend_without_fp8_runs_fp16_and_metrics_say_so() {
    let without_fp8 = |o: &mut Options| {
        o.device = Device::Fake(FakeDevice {
            warm_up: Duration::ZERO,
            fp8: false,
            ..Default::default()
        })
    };
    let m = precision_start(|_| {}, without_fp8).await.unwrap();
    assert!(m.contains(&precision_line("auto", "fp8", "fp16")), "{m}");
    let e = precision_start(
        |_| {},
        |o| {
            without_fp8(o);
            o.precision = Some(Precision::Fp8);
        },
    )
    .await
    .unwrap_err();
    assert!(e.contains("--precision fp16"), "{e}");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_explicit_precision_runs_as_asked() {
    let m = precision_start(|_| {}, |o| o.precision = Some(Precision::Fp16))
        .await
        .unwrap();
    assert!(m.contains(&precision_line("fp16", "fp8", "fp16")), "{m}");
}

/// A manifest that names no precision is refused under auto, naming the
/// field and the flag; an explicit precision runs it.
#[tokio::test(flavor = "multi_thread")]
async fn a_manifest_without_a_precision_is_refused_under_auto_and_runs_as_asked() {
    let none = |m: &mut serde_json::Value| {
        m.as_object_mut()
            .unwrap()
            .remove("precision")
            .expect("the fake's manifest names one");
    };
    let e = precision_start(none, |_| {}).await.unwrap_err();
    for part in ["manifest.json", "precision", "--precision fp8"] {
        assert!(e.contains(part), "{part:?} in {e}");
    }
    let m = precision_start(none, |o| o.precision = Some(Precision::Fp8))
        .await
        .unwrap();
    assert!(m.contains(&precision_line("fp8", "none", "fp8")), "{m}");
}

/// A `Finalize` asked 160 ms after the speech answers with the
/// piece the model emits after the audio (the fake's trailing "?"), the next
/// utterance does not begin with it, and the times stay in the client's
/// audio: the answer ends at the audio received, the next words where the
/// client sent them.
#[tokio::test(flavor = "multi_thread")]
async fn a_finalize_answers_with_the_piece_emitted_after_the_audio() {
    let (server, _dir) = start(|_| {}).await;
    let q = "encoding=linear16&sample_rate=16000&interim_results=false&model=nova-3";
    let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
    // A second of tone and 160 ms of silence, then the Finalize; then 640 ms
    // of silence and the tone again, and the close.
    let tone = &tone_then_silence(16_000, 1.0)[..16_000];
    let mut first = tone.to_vec();
    first.extend(vec![0.0; 2_560]);
    send_audio(&mut ws, &encode(&first, "linear16"), 640).await;
    text(&mut ws, r#"{"type":"Finalize"}"#).await;
    let mut second = vec![0.0; 10_240];
    second.extend_from_slice(tone);
    send_audio(&mut ws, &encode(&second, "linear16"), 640).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:#?}");
    let finals: Vec<&Value> = got
        .iter()
        .filter(|v| kind(v) == "Results" && v["is_final"] == true && !transcript(v).is_empty())
        .collect();
    let answer = finals
        .iter()
        .find(|r| r["from_finalize"] == true)
        .unwrap_or_else(|| panic!("a Finalize answer: {got:#?}"));
    assert!(transcript(answer).ends_with('?'), "the answer: {answer:#}");
    let next = finals
        .iter()
        .find(|r| r["from_finalize"] != true)
        .unwrap_or_else(|| panic!("the next utterance: {got:#?}"));
    assert!(!transcript(next).starts_with('?'), "the next: {next:#}");
    // The answer ends where the audio received at the ask did, 1.16 s.
    let words = |r: &Value| {
        r["channel"]["alternatives"][0]["words"]
            .as_array()
            .unwrap()
            .clone()
    };
    let last = words(answer).last().unwrap().clone();
    assert!(last["end"].as_f64().unwrap() <= 1.16, "{last:#}");
    assert_eq!(
        answer["start"].as_f64().unwrap() + answer["duration"].as_f64().unwrap(),
        1.16
    );
    // The second tone starts at 1.8 s of the client's audio (the fake's
    // first piece comes a frame early, on its lookahead); with the padding
    // left in, about half a second later.
    let first_next = words(next)[0]["start"].as_f64().unwrap();
    assert!((1.7..2.0).contains(&first_next), "{next:#}");
    server.drain().await;
}

/// A final held five windows, 800 ms at 160 ms, would go out after the
/// UtteranceEnd its last word brings 1 s on; the UtteranceEnd, counted from
/// that word, waits behind it. The held final is speech_final.
#[tokio::test(flavor = "multi_thread")]
async fn an_utterance_end_does_not_overtake_a_held_final() {
    for hold in [0, 5] {
        let (server, _dir) = start(|o| o.word_hold = Holds::Every(hold)).await;
        let q = "encoding=linear16&sample_rate=16000&interim_results=true&utterance_end_ms=1000&endpointing=300";
        let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
        let mut audio = tone_then_silence(16_000, 1.0)[..16_000].to_vec();
        audio.extend(vec![0.0; 48_000]);
        send_audio(&mut ws, &encode(&audio, "linear16"), 640).await;
        text(&mut ws, r#"{"type":"CloseStream"}"#).await;
        let (got, _) = until_close(&mut ws).await;
        let kinds: Vec<_> = got.iter().map(kind).collect();
        let speech_final = got
            .iter()
            .position(|v| v["speech_final"] == true)
            .unwrap_or_else(|| panic!("hold {hold}: no speech_final: {kinds:?}"));
        let end = got
            .iter()
            .position(|v| kind(v) == "UtteranceEnd")
            .unwrap_or_else(|| panic!("hold {hold}: no UtteranceEnd: {kinds:?}"));
        assert!(speech_final < end, "hold {hold}: {kinds:?}");
        server.drain().await;
    }
}

/// The splitting package at 80 ms gives a sound's first token "hello" and
/// its end "."; after a 20 ms sound, a 320 ms pause fills the ratio rule's
/// start window and ends "hello." on the frame before the next sound's "lo".
/// At hold 0 the first speech_final is "hello."; a hold of one window
/// withdraws that end: one speech_final for both sounds, every interim
/// before it a prefix of it.
#[tokio::test(flavor = "multi_thread")]
async fn a_withdrawn_end_gives_one_speech_final_its_interims_growing_through_it() {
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
        let q = "encoding=linear16&sample_rate=16000&model=voxasr-80&interim_results=true&endpointing=80";
        let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
        let tone = tone_then_silence(16_000, 1.0);
        let mut audio = tone[..320].to_vec();
        audio.extend(vec![0.0; 5_120]);
        audio.extend_from_slice(&tone[..8_000]);
        audio.extend(vec![0.0; 48_000]);
        send_audio(&mut ws, &encode(&audio, "linear16"), 640).await;
        text(&mut ws, r#"{"type":"CloseStream"}"#).await;
        let (got, _) = until_close(&mut ws).await;
        let transcript = |v: &serde_json::Value| {
            v["channel"]["alternatives"][0]["transcript"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };
        let results: Vec<_> = got.iter().filter(|v| kind(v) == "Results").collect();
        let finals: Vec<_> = results
            .iter()
            .filter(|v| v["speech_final"] == true)
            .map(|v| transcript(v))
            .collect();
        if hold == 0 {
            assert_eq!(finals[0], "hello.", "{finals:?}");
            assert!(finals[1].starts_with("lo "), "the word split: {finals:?}");
            server.drain().await;
            continue;
        }
        assert_eq!(finals.len(), 1, "one speech_final: {finals:?}");
        assert!(finals[0].starts_with("hello.lo "), "{finals:?}");
        let end = results
            .iter()
            .position(|v| v["speech_final"] == true)
            .unwrap();
        for v in &results[..end] {
            assert!(
                finals[0].starts_with(&transcript(v)),
                "an interim of the one utterance: {:?} then {:?}",
                transcript(v),
                finals[0]
            );
        }
        server.drain().await;
    }
}

/// A WebSocket protocol reads its query between the key and the warmth: a bad
/// query while warming is a 400, not the warmth's 503. The lookahead set is the
/// release's, known once it is read, so a number is checked against it after
/// the warmth: any is a 503 while warming.
#[tokio::test(flavor = "multi_thread")]
async fn a_bad_query_while_warming_is_a_400() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let a = starting.addr();
    for (q, what) in [
        ("encoding=opus&sample_rate=16000", "encoding"),
        (
            "encoding=linear16&sample_rate=16000&lookahead_ms=abc",
            "lookahead_ms",
        ),
    ] {
        let (status, dg_error, _) = refused(connect(a, q, &[], None).await);
        assert_eq!(status, 400, "{q}: {dg_error}");
        assert!(dg_error.contains(what), "{q}: {dg_error}");
    }
    for ms in [100, 320] {
        let q = format!("encoding=linear16&sample_rate=16000&lookahead_ms={ms}");
        let (status, dg_error, _) = refused(connect(a, &q, &[], None).await);
        assert_eq!(status, 503, "{q}: {dg_error}");
        assert!(dg_error.contains("warming up"), "{q}: {dg_error}");
    }
    let server = starting.ready().await.unwrap();
    let q = "encoding=linear16&sample_rate=16000&lookahead_ms=100";
    let (status, dg_error, _) = refused(connect(server.addr(), q, &[], None).await);
    assert_eq!(status, 400, "{dg_error}");
    assert!(dg_error.contains("lookahead_ms"), "{dg_error}");
    server.drain().await;
}

/// The synthetic release of other sizes in
/// `dir`: 560, 80 and 320 ms, its default 320 ms. In fp16, so it starts
/// without calibration.
fn other_release(dir: &std::path::Path) -> Options {
    voxasr_model::synthetic::write_release_of(dir, &voxasr_model::synthetic::OTHER);
    let mut o = options(dir);
    o.precision = Some(Precision::Fp16);
    o
}

/// The model name a stream's `Metadata` gives, which names its lookahead.
async fn served_model(addr: SocketAddr, query: &str) -> String {
    let (mut ws, _) = connect(addr, query, &[], None).await.unwrap();
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, _) = until_close(&mut ws).await;
    let meta = got
        .iter()
        .find(|v| kind(v) == "Metadata")
        .expect("Metadata");
    let uuid = meta["models"][0].as_str().unwrap();
    meta["model_info"][uuid]["name"]
        .as_str()
        .unwrap()
        .to_owned()
}

/// A release of other sizes is served end to end: a Deepgram stream at its
/// 320 ms lookahead gives results and a normal close, and without
/// `--lookahead` the server loads the release's default, 320 ms, neither
/// the first it lists (560) nor the smallest (80).
#[tokio::test(flavor = "multi_thread")]
async fn a_release_of_other_sizes_streams_at_320_ms_its_default() {
    let dir = tempfile::tempdir().unwrap();
    let server = Server::start(other_release(dir.path())).await.unwrap();
    let q = "encoding=linear16&sample_rate=16000&lookahead_ms=320";
    let (mut ws, _) = connect(server.addr(), q, &[], None).await.unwrap();
    let mut pcm = tone_then_silence(16_000, 1.0);
    pcm.extend(vec![0.0; 16_000]);
    let audio = encode(&pcm, "linear16");
    send_audio(&mut ws, &audio, audio.len() / 150).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{got:#?}");
    let results: Vec<&Value> = got.iter().filter(|v| kind(v) == "Results").collect();
    assert!(
        results
            .iter()
            .any(|r| r["is_final"] == true && !transcript(r).is_empty()),
        "a final with words: {got:#?}"
    );
    assert!(
        results
            .iter()
            .all(|r| r["metadata"]["model_info"]["name"] == "voxasr-320"),
        "{got:#?}"
    );
    let base = "encoding=linear16&sample_rate=16000";
    assert_eq!(served_model(server.addr(), base).await, "voxasr-320");
    let (status, _, body) = refused(
        connect(
            server.addr(),
            &format!("{base}&model=voxasr-560"),
            &[],
            None,
        )
        .await,
    );
    assert_eq!(status, 400, "560 ms is listed but not loaded: {body}");
    assert!(
        body["err_msg"].as_str().unwrap().contains("not loaded"),
        "{body}"
    );
    server.drain().await;
}

/// The release's lookaheads are known only once it is read: during the
/// start a connect asking for one is refused as warming up, not as a bad
/// lookahead.
#[tokio::test(flavor = "multi_thread")]
async fn a_connect_during_the_start_at_320_ms_is_refused_as_warming_up() {
    let dir = tempfile::tempdir().unwrap();
    let mut o = other_release(dir.path());
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let q = "encoding=linear16&sample_rate=16000&lookahead_ms=320";
    let (status, _, body) = refused(connect(starting.addr(), q, &[], None).await);
    assert_eq!(status, 503, "{body}");
    assert!(
        body["err_msg"].as_str().unwrap().contains("warming up"),
        "{body}"
    );
    let server = starting.ready().await.unwrap();
    let (status, _, body) = refused(
        connect(
            server.addr(),
            "encoding=linear16&sample_rate=16000&lookahead_ms=160",
            &[],
            None,
        )
        .await,
    );
    assert_eq!(status, 400, "{body}");
    assert!(
        body["err_msg"]
            .as_str()
            .unwrap()
            .contains("is not one of 80, 320 or 560"),
        "{body}"
    );
    server.drain().await;
}

/// A floor spec that is given and misses the loaded lookahead, here the
/// release's default, ends the start once the release is read, naming it.
#[tokio::test(flavor = "multi_thread")]
async fn a_floor_spec_without_the_releases_default_ends_the_start() {
    let dir = tempfile::tempdir().unwrap();
    let mut o = other_release(dir.path());
    o.min_endpointing = Some(Floors::parse("80:480,560:400").unwrap());
    let starting = Server::bind(o).await.expect("not refused at bind");
    let e = starting.ready().await.err().expect("refused").to_string();
    assert!(
        e.contains("no endpointing floor for the 320 ms lookahead"),
        "{e}"
    );
}

/// `--lookahead` names one of the release's lookaheads: 160 ms, which this
/// release does not list, is refused at start naming the release's set.
#[tokio::test(flavor = "multi_thread")]
async fn a_lookahead_the_release_lacks_is_refused_naming_its_set() {
    let dir = tempfile::tempdir().unwrap();
    let mut o = other_release(dir.path());
    o.lookaheads = vec![160];
    o.min_endpointing = None;
    let starting = Server::bind(o).await.unwrap();
    let e = starting.ready().await.err().expect("refused").to_string();
    assert_eq!(
        e,
        "--lookahead 160: the model runs the 80, 320 and 560 ms lookaheads, any of them"
    );
}

/// The synthetic prompted release's model.
fn prompted_model() -> voxasr_model::Model {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    voxasr_model::release::Release::open(dir.path(), &voxasr_model::synthetic::BUILT)
        .unwrap()
        .model
}

fn prompted_release(dir: &std::path::Path) -> Options {
    voxasr_model::synthetic::write_prompted(dir);
    let mut o = options(dir);
    o.precision = Some(Precision::Fp16);
    o
}

/// A release with language prompts streams at one language given at start, or
/// at its default; `--language` the release cannot take ends the start once the
/// release is read, naming it.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_takes_a_language_its_release_gives_and_refuses_one_it_does_not() {
    for language in [Some("de-DE"), None] {
        let dir = tempfile::tempdir().unwrap();
        let mut o = prompted_release(dir.path());
        o.language = language.map(str::to_owned);
        let server = Server::start(o).await.unwrap();
        let (mut ws, _) = connect(
            server.addr(),
            "encoding=linear16&sample_rate=16000",
            &[],
            None,
        )
        .await
        .unwrap();
        let audio = encode(&tone_then_silence(16_000, 1.0), "linear16");
        send_audio(&mut ws, &audio, audio.len() / 50).await;
        text(&mut ws, r#"{"type":"CloseStream"}"#).await;
        let (got, close) = until_close(&mut ws).await;
        assert_eq!(close, Some((1000, String::new())), "{language:?}: {got:#?}");
        // The scripted backend emits a piece its member's prompt picks:
        // de-DE's 9, or the release's default, auto's 101.
        let model =
            voxasr_model::release::Release::open(dir.path(), &voxasr_model::synthetic::BUILT)
                .unwrap()
                .model;
        let prompt = if language.is_some() { 9 } else { 101 };
        let piece = voxasr_server::fake::prompted_piece(&model, prompt);
        let text: String = got
            .iter()
            .filter(|v| kind(v) == "Results" && v["is_final"] == true)
            .map(|v| transcript(v).to_owned())
            .collect();
        assert!(
            !text.is_empty()
                && text
                    .split_whitespace()
                    .collect::<String>()
                    .replace(&piece, "")
                    .is_empty(),
            "{language:?}: every final is {piece:?} over and over: {text:?}"
        );
        server.drain().await;
    }
    assert_ne!(
        voxasr_server::fake::prompted_piece(&prompted_model(), 9),
        voxasr_server::fake::prompted_piece(&prompted_model(), 101),
        "the two prompts' pieces differ"
    );
    let refused = |dir: &std::path::Path, english: bool, language: &str| {
        let mut o = if english {
            other_release(dir)
        } else {
            prompted_release(dir)
        };
        o.language = Some(language.into());
        o
    };
    for (english, language, want) in [
        (
            false,
            "xx",
            "--language xx: the model's prompt dictionary gives no prompt for it",
        ),
        (
            true,
            "de-DE",
            "--language de-DE: the model has no language prompts, so it takes no language",
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let starting = Server::bind(refused(dir.path(), english, language))
            .await
            .expect("not refused at bind");
        let e = starting.ready().await.err().expect("refused").to_string();
        assert_eq!(e, want);
    }
}

/// The finals' text of a `/v1/listen` stream of a second of tone at `query`.
async fn deepgram_finals(addr: SocketAddr, query: &str) -> String {
    let (mut ws, _) = connect(
        addr,
        &format!("encoding=linear16&sample_rate=16000{query}"),
        &[],
        None,
    )
    .await
    .unwrap();
    let audio = encode(&tone_then_silence(16_000, 1.0), "linear16");
    send_audio(&mut ws, &audio, audio.len() / 50).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, close) = until_close(&mut ws).await;
    assert_eq!(close, Some((1000, String::new())), "{query}: {got:#?}");
    got.iter()
        .filter(|v| kind(v) == "Results" && v["is_final"] == true)
        .map(|v| transcript(v).to_owned())
        .collect()
}

/// `text` is the prompt's piece over and over, so the stream stepped at it.
fn stepped_at(text: &str, prompt: u32, what: &str) {
    let piece = voxasr_server::fake::prompted_piece(&prompted_model(), prompt);
    assert!(
        !text.is_empty()
            && text
                .split_whitespace()
                .collect::<String>()
                .replace(&piece, "")
                .is_empty(),
        "{what}: every final is prompt {prompt}'s {piece:?} over and over: {text:?}"
    );
}

/// Deepgram's `language` is each stream's own, looked up in the release's
/// dictionary, `multi` as `auto`; none takes the server's (`--language`); one
/// the dictionary lacks is a 400 naming it.
#[tokio::test(flavor = "multi_thread")]
async fn a_deepgram_stream_takes_its_own_language() {
    let dir = tempfile::tempdir().unwrap();
    let mut o = prompted_release(dir.path());
    o.language = Some("zh-TW".into());
    let server = Server::start(o).await.unwrap();
    let a = server.addr();
    for (query, prompt) in [
        ("&language=de-DE", 9),
        ("&language=de", 9),
        ("&language=ja", 10),
        ("&language=zh", 4),
        ("&language=multi", 101),
        ("", 5),
    ] {
        stepped_at(&deepgram_finals(a, query).await, prompt, query);
    }
    let (status, dg_error, body) = refused(
        connect(
            a,
            "encoding=linear16&sample_rate=16000&language=xx-YY",
            &[],
            None,
        )
        .await,
    );
    assert_eq!(status, 400);
    assert_eq!(
        dg_error,
        r#"language "xx-YY" is not a language this model serves"#
    );
    assert_eq!(body["err_msg"].as_str(), Some(dg_error.as_str()));
    server.drain().await;
}

/// On a release without prompts a stream's language is accepted and ignored.
#[tokio::test(flavor = "multi_thread")]
async fn on_the_english_release_a_deepgram_language_is_ignored() {
    let (server, _dir) = start(|_| {}).await;
    for q in ["&language=en-US", "&language=xx-YY", "&language=multi"] {
        assert!(!deepgram_finals(server.addr(), q).await.is_empty(), "{q}");
    }
    server.drain().await;
}

/// Waits until the log of `child` holds `line`, then sends it `signal`: how
/// long it took to exit after the signal, and how it exited.
async fn signal_at(
    mut child: tokio::process::Child,
    log: &std::sync::Mutex<String>,
    line: &str,
    signal: &str,
) -> (Duration, std::process::ExitStatus) {
    let t0 = std::time::Instant::now();
    while !log.lock().unwrap().contains(line) {
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "no {line:?} line:\n{}",
            log.lock().unwrap()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let pid = child.id().unwrap().to_string();
    let t0 = std::time::Instant::now();
    assert!(
        std::process::Command::new("kill")
            .args([signal, &pid])
            .status()
            .unwrap()
            .success()
    );
    let status = tokio::time::timeout(Duration::from_secs(10), child.wait())
        .await
        .unwrap_or_else(|_| {
            panic!(
                "still running 10 s after {signal}:\n{}",
                log.lock().unwrap()
            )
        })
        .unwrap();
    (t0.elapsed(), status)
}

/// `Starting::stop`: a SIGTERM or a Ctrl-C while the backend builds waits for the
/// build's end, drops the backend, and exits 0 within 5 s.
#[tokio::test(flavor = "multi_thread")]
async fn a_signal_while_the_backend_builds_ends_start_up_with_0() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    for signal in ["-TERM", "-INT"] {
        let (child, log) = spawn_logged(
            &[
                std::ffi::OsStr::new("--model"),
                dir.path().as_os_str(),
                std::ffi::OsStr::new("--fake-build-ms"),
                std::ffi::OsStr::new("1500"),
            ],
            &[],
        );
        let (took, status) = signal_at(child, &log, "building the backend", signal).await;
        let log = log.lock().unwrap();
        eprintln!("{signal}: exited {took:?} after it");
        assert_eq!(status.code(), Some(0), "{signal}: {status}:\n{log}");
        assert!(took < Duration::from_secs(5), "{signal}: {took:?}:\n{log}");
        assert!(
            log.contains("the backend dropped") && log.contains("start-up stopped"),
            "{signal}:\n{log}"
        );
        assert!(!log.contains("abandoned"), "{signal}:\n{log}");
        assert!(!log.contains(" ready addr="), "{signal}:\n{log}");
    }
}

/// A start-up error raised on the engine's thread exits 1 with its
/// message.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_up_error_on_the_engine_thread_exits_1_with_its_message() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let missing = dir.path().join("missing");
    let out = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
        .args([
            "serve",
            "--fake",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--grpc-port",
            "0",
        ])
        .arg("--model")
        .arg(dir.path())
        .arg("--turn-vad")
        .arg(missing.join("silero_vad.onnx"))
        .arg("--ort-dylib")
        .arg(missing.join("libonnxruntime.so"))
        .output();
    let out = tokio::time::timeout(Duration::from_secs(30), out)
        .await
        .expect("exits")
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{}:\n{log}", out.status);
    // The engine's thread opens the turn models, after the model is read.
    let ready = log.find("model ready").expect(&log);
    let error = log.find(" ERROR ").expect(&log);
    assert!(ready < error, "{log}");
    assert!(log[error..].contains("the turn models"), "{log}");
}

/// `Starting::stop`: a build that reaches no stop point within the bound is
/// abandoned; the process exits 0 at the bound and says so.
#[tokio::test(flavor = "multi_thread")]
async fn a_build_past_the_bound_is_abandoned_and_the_exit_is_still_0() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let (child, log) = spawn_logged(
        &[
            std::ffi::OsStr::new("--model"),
            dir.path().as_os_str(),
            std::ffi::OsStr::new("--fake-build-ms"),
            std::ffi::OsStr::new("60000"),
        ],
        &[("VOXASR_STARTUP_STOP_MS", std::ffi::OsStr::new("300"))],
    );
    let (took, status) = signal_at(child, &log, "building the backend", "-TERM").await;
    let log = log.lock().unwrap();
    eprintln!("exited {took:?} after SIGTERM");
    assert_eq!(status.code(), Some(0), "{status}:\n{log}");
    assert!(
        took >= Duration::from_millis(300) && took < Duration::from_secs(2),
        "{took:?}:\n{log}"
    );
    assert!(
        log.contains("start-up abandoned") && log.contains(r#"stage="the engine""#),
        "{log}"
    );
    assert!(!log.contains("the backend dropped"), "{log}");
}

/// The file a stalled package fetch stops inside: many chunks long.
const STALLED: &str = "mel_fb.bin";

/// `Starting::stop` at the default bound: a build that reaches no stop point is
/// abandoned, and the exit still comes within 5 s of the SIGTERM.
#[tokio::test(flavor = "multi_thread")]
async fn a_build_abandoned_at_the_default_bound_exits_within_5_s() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let (child, log) = spawn_logged(
        &[
            std::ffi::OsStr::new("--model"),
            dir.path().as_os_str(),
            std::ffi::OsStr::new("--fake-build-ms"),
            std::ffi::OsStr::new("60000"),
        ],
        &[],
    );
    let (took, status) = signal_at(child, &log, "building the backend", "-TERM").await;
    let log = log.lock().unwrap();
    eprintln!("exited {took:?} after SIGTERM");
    assert_eq!(status.code(), Some(0), "{status}:\n{log}");
    assert!(
        took >= Duration::from_secs(4) && took < Duration::from_secs(5),
        "{took:?}:\n{log}"
    );
    assert!(log.contains("start-up abandoned"), "{log}");
}

/// A stop that comes once start-up has ended, before `ready` has seen it,
/// stops the engine it started: its backend, which holds the card, is dropped
/// before the stop returns.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_once_start_up_has_ended_stops_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let built = voxasr_server::fake::Warming::default();
    let mut o = options(dir.path());
    let Device::Fake(device) = &mut o.device else {
        unreachable!("the tests' options run the fake")
    };
    device.built = Some(built.clone());
    let starting = Server::bind(o).await.unwrap();
    // The engine sets this after its last look at the stop, just before it says it runs.
    let t0 = std::time::Instant::now();
    loop {
        let m = get(starting.addr(), "/metrics").await.map(|r| r.1);
        if m.is_some_and(|m| m.contains(r#"voxasr_startup_seconds{phase="turn_models"}"#)) {
            break;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(20),
            "start-up did not end"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let stopped = starting.stop(Duration::from_secs(4)).await;
    assert_eq!(stopped, voxasr_server::Stopped::Clean);
    let calls = built.calls();
    assert!(
        calls.iter().any(|(what, _)| *what == "backend dropped"),
        "the backend was not dropped when the stop returned: {calls:?}"
    );
}

/// `Starting::stop`: a Ctrl-C from the start of start-up ends it, as a SIGTERM
/// does.
#[tokio::test(flavor = "multi_thread")]
async fn a_sigint_at_start_ups_first_line_ends_it_with_0() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    for run in 0..10 {
        let (child, log) = spawn_logged(
            &[
                std::ffi::OsStr::new("--model"),
                dir.path().as_os_str(),
                std::ffi::OsStr::new("--fake-build-ms"),
                std::ffi::OsStr::new("1500"),
            ],
            &[],
        );
        let (took, status) = signal_at(child, &log, " the backend ", "-INT").await;
        let log = log.lock().unwrap();
        assert_eq!(status.code(), Some(0), "run {run}: {status}:\n{log}");
        assert!(took < Duration::from_secs(5), "run {run}: {took:?}:\n{log}");
        assert!(
            log.contains("signal before ready") && !log.contains(" ready addr="),
            "run {run}:\n{log}"
        );
    }
}

/// `Starting::stop`: a stop while start-up waits for another server's lock on the
/// cache ends the wait.
#[tokio::test(flavor = "multi_thread")]
async fn a_sigterm_while_waiting_for_the_cache_lock_ends_start_up() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _, cert) = package_over_https(dir.path()).await;
    let cache = dir.path().join("cache");
    std::fs::create_dir_all(&cache).unwrap();
    let held = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(cache.join(".lock"))
        .unwrap();
    held.lock().unwrap();
    let (child, log) = spawn_logged(
        &[
            std::ffi::OsStr::new("--model"),
            std::ffi::OsStr::new(&url),
            std::ffi::OsStr::new("--cache"),
            cache.as_os_str(),
        ],
        &[("SSL_CERT_FILE", cert.as_os_str())],
    );
    let (took, status) = signal_at(
        child,
        &log,
        "waiting for another server's startup on the cache",
        "-TERM",
    )
    .await;
    let log = log.lock().unwrap();
    assert_eq!(status.code(), Some(0), "{status}:\n{log}");
    assert!(took < Duration::from_secs(2), "{took:?}:\n{log}");
    assert!(
        log.contains("start-up stopped") && !log.contains("abandoned"),
        "{log}"
    );
    drop(held);
}

/// `--version` after a subcommand prints the version as it does before one,
/// under clap's name for the subcommand, so the image's `voxasr serve`
/// entrypoint takes it.
#[test]
fn every_subcommand_takes_version() {
    for (args, name) in [
        (&["--version"][..], "voxasr"),
        (&["serve", "--version"], "voxasr-serve"),
        (&["calibrate", "--version"], "voxasr-calibrate"),
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
            .args(args)
            .env_clear()
            .output()
            .unwrap();
        assert_eq!(
            (
                out.status.code(),
                String::from_utf8_lossy(&out.stdout).into_owned()
            ),
            (Some(0), format!("{name} {}\n", env!("CARGO_PKG_VERSION"))),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// The synthetic prompted release under `auto`, its fake writing `placed`,
/// one token or none on each encoder frame: 16 to 18 are letters, 1 a word
/// start and 12 the tag `<de-DE>` (`voxasr_model::synthetic::TAGS`).
fn tagged_release(dir: &std::path::Path, placed: Vec<Option<i32>>) -> Options {
    let mut o = prompted_release(dir);
    let Device::Fake(device) = &mut o.device else {
        unreachable!("the tests' options run the fake")
    };
    device.script = Some(voxasr_engine::fake::Script::Placed(placed));
    o
}

/// `tokens` on consecutive frames, then `blanks` frames without one.
fn then_blanks(tokens: &[i32], blanks: usize) -> Vec<Option<i32>> {
    let mut placed: Vec<_> = tokens.iter().map(|&t| Some(t)).collect();
    placed.extend(std::iter::repeat_n(None, blanks));
    placed
}

/// `language=multi`'s Results with `is_final`: whether each ends speech, its
/// transcript and its `languages`.
async fn multi_finals(addr: SocketAddr) -> Vec<(bool, String, Value)> {
    let (mut ws, _) = connect(
        addr,
        "encoding=linear16&sample_rate=16000&language=multi",
        &[],
        None,
    )
    .await
    .unwrap();
    let audio = encode(&tone_then_silence(16_000, 4.0), "linear16");
    send_audio(&mut ws, &audio, audio.len() / 80).await;
    text(&mut ws, r#"{"type":"CloseStream"}"#).await;
    let (got, _) = until_close(&mut ws).await;
    got.iter()
        .filter(|v| kind(v) == "Results" && v["is_final"] == true && !transcript(v).is_empty())
        .map(|v| {
            (
                v["speech_final"] == true,
                transcript(v).to_owned(),
                v["channel"]["alternatives"][0]["languages"].clone(),
            )
        })
        .collect()
}

/// Under `language=multi` an utterance's final reports the tag the model
/// wrote in it; the next utterance, without one, reports none.
#[tokio::test(flavor = "multi_thread")]
async fn a_deepgram_final_reports_its_own_utterances_tag_and_no_earlier_one() {
    let dir = tempfile::tempdir().unwrap();
    let mut placed = then_blanks(&[16, 17, 12], 40);
    placed.extend(then_blanks(&[18], 60));
    let server = Server::start(tagged_release(dir.path(), placed))
        .await
        .unwrap();
    let finals = multi_finals(server.addr()).await;
    assert_eq!(
        finals,
        [
            (true, "efgh".to_owned(), serde_json::json!(["de"])),
            (true, "ij".to_owned(), Value::Null),
        ]
    );
    server.drain().await;
}

/// A segment final reports no language; the utterance's final reports a tag
/// the model wrote in a segment before it.
#[tokio::test(flavor = "multi_thread")]
async fn a_deepgram_segment_final_reports_none_and_its_utterances_final_the_tag_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut tokens = vec![16, 12];
    tokens.extend([17; 20]);
    tokens.extend([1, 18]);
    let mut o = tagged_release(dir.path(), then_blanks(&tokens, 60));
    o.segment = Duration::from_secs(1);
    let server = Server::start(o).await.unwrap();
    let finals = multi_finals(server.addr()).await;
    let ends: Vec<_> = finals.iter().map(|(end, _, l)| (*end, l.clone())).collect();
    assert_eq!(
        ends,
        [(false, Value::Null), (true, serde_json::json!(["de"]))],
        "{finals:?}"
    );
    server.drain().await;
}

/// At `--isolator-streams 0` the start asks Hugging Face for nothing. Above 0 it asks for the pinned weights, and a
/// hub without them refuses the start, naming the repository, its commit and the file.
#[tokio::test(flavor = "multi_thread")]
async fn the_binary_asks_for_the_isolators_weights_only_with_isolator_streams() {
    let dir = tempfile::tempdir().unwrap();
    let hub = release_hub(dir.path(), None).await;
    let package = dir.path().join("package");
    std::fs::create_dir(&package).unwrap();
    voxasr_server::fake::write_package(&package).unwrap();
    let cache = dir.path().join("cache");
    let endpoint = std::path::PathBuf::from(&hub.endpoint);
    let envs = [
        ("SSL_CERT_FILE", hub.cert_pem.as_path()),
        ("HF_ENDPOINT", endpoint.as_path()),
    ];
    let args = [
        std::ffi::OsStr::new("--model"),
        package.as_os_str(),
        std::ffi::OsStr::new("--cache"),
        cache.as_os_str(),
        std::ffi::OsStr::new("--isolator-streams"),
        std::ffi::OsStr::new("0"),
    ];
    let (child, _) = spawn_binary(&args, &envs).await;
    terminate(child).await;
    assert!(hub.seen().is_empty(), "{:?}", hub.seen());

    let pin = voxasr_server::isolator::pin();
    let out = tokio::time::timeout(
        Duration::from_secs(30),
        tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
            .args([
                "serve",
                "--fake",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--grpc-port",
                "0",
                "--isolator-streams",
                "1",
            ])
            .args(&args[..4])
            .envs(envs)
            .output(),
    )
    .await
    .unwrap()
    .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    let named = format!("inworld/voice-isolator@{} {}", pin.commit, pin.file);
    assert!(stderr.contains(&named), "{stderr}");
    let asked = format!(
        "/inworld/voice-isolator/resolve/{}/{}",
        pin.commit, pin.file
    );
    assert!(
        hub.seen().iter().any(|r| r.path == asked),
        "{:?}",
        hub.seen()
    );
}
