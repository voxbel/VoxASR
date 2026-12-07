//! OpenAI file transcription on the fake backend over a real socket. The fake
//! emits one token per 80 ms encoder frame with sound, cycling through "hello
//! world.", and none on silence.
#![cfg(feature = "fake")]

use std::net::SocketAddr;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use voxasr_server::{Device, FakeDevice, Floors, Holds, Options, Server, Source};

fn options(dir: &std::path::Path) -> Options {
    Options {
        model: Source::Dir(dir.to_owned()),
        cache: dir.join("cache"),
        lookaheads: vec![],
        // A file costs its group a row a tick, 8 streams at 160 ms, and a
        // refused one holds them until the engine's next tick.
        max_streams: Some(64),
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

/// A mono 16-bit WAV: `seconds` of a 440 Hz tone, then as long of silence.
fn wav(rate: u32, seconds: f32) -> Vec<u8> {
    let n = (rate as f32 * seconds) as usize;
    let mut pcm: Vec<u8> = (0..n)
        .flat_map(|i| {
            ((0.3 * 32767.0 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin())
                as i16)
                .to_le_bytes()
        })
        .collect();
    pcm.extend(vec![0u8; 2 * n]);
    let mut f = b"RIFF".to_vec();
    f.extend((36 + pcm.len() as u32).to_le_bytes());
    f.extend(b"WAVEfmt ");
    f.extend(16u32.to_le_bytes());
    f.extend(1u16.to_le_bytes());
    f.extend(1u16.to_le_bytes());
    f.extend(rate.to_le_bytes());
    f.extend((rate * 2).to_le_bytes());
    f.extend(2u16.to_le_bytes());
    f.extend(16u16.to_le_bytes());
    f.extend(b"data");
    f.extend((pcm.len() as u32).to_le_bytes());
    f.extend(pcm);
    f
}

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }
}

/// A multipart body: `fields`, then the file with its filename and type
/// when given.
fn form(fields: &[(&str, &str)], file: Option<(&str, &str, &[u8])>) -> Vec<u8> {
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend(
            format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    if let Some((name, kind, bytes)) = file {
        body.extend(
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\nContent-Type: {kind}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend(bytes);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

const BOUNDARY: &str = "voxasr-test-boundary";
const FORM: &str = "multipart/form-data; boundary=voxasr-test-boundary";

/// A multipart POST to /v1/audio/transcriptions.
async fn post(
    addr: SocketAddr,
    fields: &[(&str, &str)],
    file: Option<(&str, &str, &[u8])>,
    auth: Option<&str>,
) -> Reply {
    let body = form(fields, file);
    let n = body.len();
    send(addr, FORM, &body, n, auth).await
}

/// `body` announced whole but only its first `sent` bytes sent, the socket
/// left open; the reply as it comes.
async fn send(addr: SocketAddr, kind: &str, body: &[u8], sent: usize, auth: Option<&str>) -> Reply {
    let mut head = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(a) = auth {
        head.push_str(&format!("Authorization: {a}\r\n"));
    }
    head.push_str("\r\n");
    let mut tcp = TcpStream::connect(addr).await.unwrap();
    tcp.write_all(head.as_bytes()).await.unwrap();
    // A refusal can come before the body is all sent.
    let _ = tcp.write_all(&body[..sent]).await;
    let mut raw = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let wait = Duration::from_secs(if sent < body.len() { 5 } else { 30 });
        match tokio::time::timeout(wait, tcp.read(&mut buf))
            .await
            .expect("a reply in time")
        {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            // A reset after the reply: the server closed with body unread.
            Err(e) if !raw.is_empty() => {
                eprintln!("after {} bytes: {e}", raw.len());
                break;
            }
            Err(e) => panic!("{e}"),
        }
        if !raw.is_empty() && sent < body.len() && complete(&raw) {
            break;
        }
    }
    let raw = String::from_utf8(raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    let mut lines = head.lines();
    let status = lines
        .next()
        .unwrap()
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect();
    let chunked = headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.contains("chunked"));
    let body = if chunked {
        dechunk(body)
    } else {
        body.to_owned()
    };
    Reply {
        status,
        headers,
        body,
    }
}

/// A reply with a Content-Length has all of its body.
fn complete(raw: &[u8]) -> bool {
    let raw = String::from_utf8_lossy(raw);
    let Some((head, body)) = raw.split_once("\r\n\r\n") else {
        return false;
    };
    head.lines()
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse::<usize>().ok())
        .is_some_and(|n| body.len() >= n)
}

fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((size, rest)) = s.split_once("\r\n") {
        let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        s = &rest[n + 2..];
    }
    out
}

fn wav_file(bytes: &[u8]) -> Option<(&'static str, &'static str, &[u8])> {
    Some(("audio.wav", "audio/wav", bytes))
}

#[tokio::test(flavor = "multi_thread")]
async fn json_text_and_verbose_json_give_the_transcript() {
    let (server, _dir) =
        start(|o| o.min_endpointing = Some(Floors::Every(Duration::from_millis(480)))).await;
    let a = server.addr();
    let audio = wav(24_000, 1.0);
    let r = post(
        a,
        &[
            ("model", "gpt-4o-mini-transcribe"),
            ("response_format", "json"),
        ],
        wav_file(&audio),
        None,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.header("content-type").unwrap().ends_with("json"));
    let text = r.json()["text"].as_str().unwrap().to_owned();
    assert!(text.starts_with("hello world."), "{text}");
    assert!((r.json()["usage"]["seconds"].as_f64().unwrap() - 2.0).abs() < 0.05);
    let r = post(
        a,
        &[("model", "gpt-transcribe"), ("language", "en")],
        wav_file(&audio),
        None,
    )
    .await;
    assert_eq!(
        r.json()["text"],
        text.as_str(),
        "Pipecat sends no response_format: json"
    );
    let r = post(
        a,
        &[("model", "x"), ("response_format", "text")],
        wav_file(&audio),
        None,
    )
    .await;
    assert_eq!(r.body, text);
    let r = post(
        a,
        &[
            ("model", "whisper-1"),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
        ],
        wav_file(&audio),
        None,
    )
    .await;
    let v = r.json();
    assert_eq!(v["text"], text.as_str());
    assert_eq!(
        (
            v["segments"].as_array().unwrap().len(),
            v["words"].as_array().unwrap().len() > 1
        ),
        (1, true),
        "one run of words, each closer to the next than the floor: {v}"
    );
    assert!(
        !v["segments"].as_array().unwrap().is_empty() && !v["words"].as_array().unwrap().is_empty(),
        "{v}"
    );
    assert_eq!(v["language"], "en");
}

/// A file's text and words never open with punctuation alone (the engine's
/// `Text::has_letter`): the package's fake opens the file's stream with ".",
/// which goes.
#[tokio::test(flavor = "multi_thread")]
async fn a_files_text_and_words_open_with_no_punctuation_alone() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_punctuation_first_package(dir.path()).unwrap();
    let server = Server::start(options(dir.path())).await.unwrap();
    let audio = wav(24_000, 1.0);
    let mut wrong = Vec::new();
    for format in ["json", "verbose_json"] {
        let r = post(
            server.addr(),
            &[
                ("model", "whisper-1"),
                ("response_format", format),
                ("timestamp_granularities[]", "word"),
            ],
            wav_file(&audio),
            None,
        )
        .await;
        assert_eq!(r.status, 200, "{format}: {}", r.body);
        let v = r.json();
        if !v["text"].as_str().unwrap().starts_with("hello") {
            wrong.push(format!("{format}: text {}", v["text"]));
        }
        for w in v["words"].as_array().into_iter().flatten() {
            if !w["word"]
                .as_str()
                .unwrap()
                .chars()
                .any(char::is_alphanumeric)
            {
                wrong.push(format!("{format}: word {w} in {v}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn raw_audio_is_taken_as_its_part_type_says() {
    let (server, _dir) = start(|_| {}).await;
    let a = server.addr();
    let wav = wav(16_000, 1.0);
    let pcm = &wav[44..];
    let r = post(
        a,
        &[("model", "x")],
        Some(("a.pcm", "audio/pcm;rate=16000", pcm)),
        None,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(
        r.json()["text"]
            .as_str()
            .unwrap()
            .starts_with("hello world."),
        "{}",
        r.body
    );
    assert!((r.json()["usage"]["seconds"].as_f64().unwrap() - 2.0).abs() < 0.05);
    // A mu-law byte per sample at 8 kHz: 2 s of silence is 16,000 bytes.
    let r = post(
        a,
        &[("model", "x")],
        Some(("a.ulaw", "audio/pcmu", &[0xff; 16_000])),
        None,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!((r.json()["usage"]["seconds"].as_f64().unwrap() - 2.0).abs() < 0.05);
    let r = post(
        a,
        &[("model", "x")],
        Some(("a.pcm", "application/octet-stream", pcm)),
        None,
    )
    .await;
    assert_eq!(r.status, 400, "unlabelled bytes are not guessed at");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_runs_in_the_largest_loaded_lookahead() {
    // A file at 560 ms costs 28 streams.
    let (server, _dir) = start(|o| {
        o.lookaheads = vec![160, 560];
        o.max_streams = Some(32);
    })
    .await;
    let a = server.addr();
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 1.0)), None).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let metrics = get(a, "/metrics").await;
    let count = |name: &str, ms: u32| {
        metrics
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{name}{{lookahead_ms=\"{ms}\"}} ")))
            .map_or(0, |n| n.parse::<u64>().unwrap())
    };
    assert!(
        count("voxasr_tokens_total", 560) > 0 && count("voxasr_tokens_total", 160) == 0,
        "{metrics}"
    );
    assert_eq!(
        count("voxasr_lag_seconds_count", 560),
        0,
        "a file reports no lag: {metrics}"
    );
}

async fn get(addr: SocketAddr, path: &str) -> String {
    let mut tcp = TcpStream::connect(addr).await.unwrap();
    tcp.write_all(
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .unwrap();
    let mut raw = Vec::new();
    tcp.read_to_end(&mut raw).await.unwrap();
    String::from_utf8(raw).unwrap()
}

/// A mono 16-bit WAV of `samples` of a 440 Hz tone, sound to its last sample.
fn tone_wav(rate: u32, samples: usize) -> Vec<u8> {
    let mut f = wav(rate, 0.0);
    let pcm: Vec<u8> = (0..samples)
        .flat_map(|i| {
            ((0.3 * 32767.0 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin())
                as i16)
                .to_le_bytes()
        })
        .collect();
    f[4..8].copy_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    f[40..44].copy_from_slice(&(pcm.len() as u32).to_le_bytes());
    f.extend(pcm);
    f
}

/// The text a `/v1/listen` close gives for `pcm`, endpointing off.
async fn listen_close(addr: SocketAddr, rate: u32, pcm: &[u8]) -> String {
    let url =
        format!("ws://{addr}/v1/listen?encoding=linear16&sample_rate={rate}&endpointing=false");
    let (mut ws, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    ws.send(Message::Binary(pcm.to_vec().into())).await.unwrap();
    ws.send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
        .await
        .unwrap();
    let mut finals = Vec::new();
    while let Some(m) = tokio::time::timeout(Duration::from_secs(20), ws.next())
        .await
        .unwrap()
    {
        match m.unwrap() {
            Message::Text(t) => {
                let v: Value = serde_json::from_str(&t).unwrap();
                let text = v["channel"]["alternatives"][0]["transcript"]
                    .as_str()
                    .unwrap_or("");
                if v["type"] == "Results" && v["is_final"] == true && !text.is_empty() {
                    finals.push(text.to_owned());
                }
            }
            Message::Close(_) => break,
            _ => {}
        }
    }
    finals.join(" ")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_gives_the_text_a_listen_close_gives_for_the_same_audio() {
    let (server, _dir) = start(|_| {}).await;
    let a = server.addr();
    // Lengths about an 80 ms frame boundary at 16 kHz, at rates whose
    // resampler owes samples at the end.
    for rate in [48_000u32, 44_100, 22_050] {
        for at_16k in [7_640usize, 7_660, 7_672, 7_679, 7_680, 7_681, 7_688] {
            let samples = at_16k * rate as usize / 16_000;
            let file = tone_wav(rate, samples);
            let listen = listen_close(a, rate, &file[44..]).await;
            let r = post(a, &[("model", "x")], wav_file(&file), None).await;
            assert_eq!(r.status, 200, "{}", r.body);
            assert_eq!(
                r.json()["text"],
                listen.as_str(),
                "{samples} samples at {rate} Hz"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn stream_true_sends_deltas_then_done() {
    let (server, _dir) = start(|_| {}).await;
    let r = post(
        server.addr(),
        &[("model", "x"), ("stream", "true")],
        wav_file(&wav(16_000, 1.0)),
        None,
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(
        r.header("content-type")
            .unwrap()
            .starts_with("text/event-stream")
    );
    let blocks: Vec<&str> = r.body.split("\n\n").filter(|b| !b.is_empty()).collect();
    assert_eq!(blocks.last(), Some(&"data: [DONE]"), "{blocks:?}");
    let events: Vec<Value> = blocks[..blocks.len() - 1]
        .iter()
        .map(|b| serde_json::from_str(b.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    let done = events.last().unwrap();
    assert_eq!(done["type"], "transcript.text.done");
    assert!(
        events[..events.len() - 1]
            .iter()
            .all(|e| e["type"] == "transcript.text.delta"),
        "{events:?}"
    );
    let joined: String = events[..events.len() - 1]
        .iter()
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert!(
        !joined.is_empty() && done["text"].as_str().unwrap().starts_with("hello world."),
        "{events:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn what_it_cannot_take_is_refused_with_openais_error_body() {
    let (server, _dir) = start(|o| o.max_file_bytes = 64 << 10).await;
    let a = server.addr();
    let r = post(
        a,
        &[("model", "x")],
        Some(("a.mp3", "audio/mpeg", b"ID3\x03\x00\x00\x00\x00\x00\x00")),
        None,
    )
    .await;
    assert_eq!(r.status, 400);
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("a WAV file"),
        "{}",
        r.body
    );
    let r = post(
        a,
        &[("model", "x"), ("response_format", "srt")],
        wav_file(&wav(16_000, 0.5)),
        None,
    )
    .await;
    assert_eq!(
        (r.status, r.json()["error"]["param"].as_str()),
        (400, Some("response_format"))
    );
    let r = post(a, &[("model", "x")], None, None).await;
    assert_eq!(
        (r.status, r.json()["error"]["param"].as_str()),
        (400, Some("file"))
    );
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no file"),
        "{}",
        r.body
    );
    // Past the limit but well short of the whole: the refusal must not wait
    // for the rest.
    let big = form(&[("model", "x")], wav_file(&wav(16_000, 4.0)));
    let r = send(a, FORM, &big, 100 << 10, None).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (413, Some("file_too_large")),
        "{}",
        r.body
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_of_the_limit_is_taken_and_a_byte_more_refused() {
    let one_second = tone_wav(16_000, 16_000);
    let (server, _dir) = start(|o| o.max_file_bytes = one_second.len()).await;
    let a = server.addr();
    let r = post(a, &[("model", "x")], wav_file(&one_second), None).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let mut over = one_second.clone();
    over.push(0);
    let r = post(a, &[("model", "x")], wav_file(&over), None).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (413, Some("file_too_large"))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_body_that_is_no_good_form_is_refused_with_openais_error_body() {
    let (server, _dir) = start(|o| o.max_file_bytes = 64 << 10).await;
    let a = server.addr();
    let whole = form(&[("model", "x")], wav_file(&wav(16_000, 0.25)));
    // The closing boundary cut off.
    let cut = &whole[..whole.len() - 10];
    let r = send(a, FORM, cut, cut.len(), None).await;
    assert_eq!(
        (r.status, r.json()["error"]["type"].as_str()),
        (400, Some("invalid_request_error")),
        "{}",
        r.body
    );
    let r = send(a, "application/json", b"{}", 2, None).await;
    assert_eq!(
        (r.status, r.json()["error"]["type"].as_str()),
        (400, Some("invalid_request_error")),
        "{}",
        r.body
    );
    // A field past what the body may carry beside its file.
    let long = "x".repeat(1_200_000);
    let big = form(&[("prompt", &long)], wav_file(&wav(16_000, 0.25)));
    let r = send(a, FORM, &big, big.len(), None).await;
    assert_eq!(
        (r.status, r.json()["error"]["code"].as_str()),
        (413, Some("request_too_large")),
        "{}",
        r.body
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_without_room_for_its_speed_up_is_told_to_retry_and_runs_once_there_is() {
    // 160 ms windows ticked every 20 ms: a file costs 8 of the group's 8.
    let (server, _dir) = start(|o| o.max_streams = Some(8)).await;
    let a = server.addr();
    let listen = format!("ws://{a}/v1/listen?encoding=linear16&sample_rate=16000");
    let held = tokio_tungstenite::connect_async(&listen).await.unwrap();
    // The refusal comes before the upload, so a full server buffers nothing.
    let upload = form(&[("model", "x")], wav_file(&wav(16_000, 4.0)));
    let r = send(a, FORM, &upload, 1000, None).await;
    assert_eq!((r.status, r.header("retry-after")), (503, Some("1")));
    assert_eq!(r.json()["error"]["type"], "server_error");
    let also = tokio_tungstenite::connect_async(&listen)
        .await
        .expect("a live connect still fits");
    drop((held, also));
    tokio::time::sleep(Duration::from_millis(200)).await;
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 0.5)), None).await;
    assert_eq!(r.status, 200, "the group has room again: {}", r.body);
}

/// A file refused for want of room in its group is counted `group_full`,
/// once (`connect`).
#[tokio::test(flavor = "multi_thread")]
async fn a_file_refused_for_want_of_room_is_counted_once() {
    // 160 ms windows ticked every 20 ms: a file costs 8 of the group's 8.
    let (server, _dir) = start(|o| o.max_streams = Some(8)).await;
    let a = server.addr();
    let listen = format!("ws://{a}/v1/listen?encoding=linear16&sample_rate=16000");
    let _held = tokio_tungstenite::connect_async(&listen).await.unwrap();
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 1.0)), None).await;
    assert_eq!(r.status, 503, "{}", r.body);
    let m = get(a, "/metrics").await;
    assert!(
        m.contains(r#"voxasr_refused_connects_total{reason="group_full"} 1"#),
        "{m}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_files_cost_follows_the_servers_tick() {
    // 160 ms windows ticked every 40 ms: a file costs 4 of the group's 8.
    let (server, _dir) = start(|o| {
        o.max_streams = Some(8);
        o.tick = Duration::from_millis(40);
    })
    .await;
    let a = server.addr();
    let listen = format!("ws://{a}/v1/listen?encoding=linear16&sample_rate=16000");
    let mut held = Vec::new();
    for _ in 0..4 {
        held.push(tokio_tungstenite::connect_async(&listen).await.unwrap());
    }
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 0.5)), None).await;
    assert_eq!(r.status, 200, "{}", r.body);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_smaller_than_a_files_cost_runs_one_file_at_a_time() {
    // A file's 8 at 160 ms, capped at the group's 4.
    let (server, _dir) = start(|o| o.max_streams = Some(4)).await;
    let a = server.addr();
    let first = tokio::spawn(async move {
        post(a, &[("model", "x")], wav_file(&wav(16_000, 10.0)), None).await
    });
    tokio::time::sleep(Duration::from_millis(500)).await;
    let upload = form(&[("model", "x")], wav_file(&wav(16_000, 4.0)));
    let r = send(a, FORM, &upload, 1000, None).await;
    assert_eq!(
        (r.status, r.header("retry-after")),
        (503, Some("1")),
        "{}",
        r.body
    );
    assert_eq!(first.await.unwrap().status, 200);
    tokio::time::sleep(Duration::from_millis(200)).await;
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 0.5)), None).await;
    assert_eq!(r.status, 200, "the first has ended: {}", r.body);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_upload_that_stalls_past_the_idle_timeout_is_refused_and_frees_its_slot() {
    let (server, _dir) = start(|o| {
        o.max_streams = Some(8);
        o.idle_timeout = Duration::from_millis(300);
    })
    .await;
    let a = server.addr();
    let upload = form(&[("model", "x")], wav_file(&wav(16_000, 4.0)));
    let r = send(a, FORM, &upload, 1000, None).await;
    assert_eq!(r.status, 408, "{}", r.body);
    // The stalled file held all 8 of the group's streams.
    assert_eq!(r.json()["error"]["type"], "invalid_request_error");
    tokio::time::sleep(Duration::from_millis(200)).await;
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 0.5)), None).await;
    assert_eq!(r.status, 200, "the slot is free again: {}", r.body);
}

/// `Server::drain`'s lame-duck period: a file posted within it is transcribed;
/// one posted after it, while a stream still drains, is told to retry.
#[tokio::test(flavor = "multi_thread")]
async fn a_lame_duck_period_serves_a_new_file_then_refuses_with_a_retry() {
    let lame_duck = Duration::from_millis(1500);
    let (server, _dir) = start(|o| {
        o.lame_duck = lame_duck;
        o.drain_timeout = Duration::from_millis(2000);
    })
    .await;
    let a = server.addr();
    let started = std::time::Instant::now();
    let drained = tokio::spawn(server.drain());
    tokio::time::sleep(Duration::from_millis(100)).await;
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 0.5)), None).await;
    assert_eq!(
        r.status, 200,
        "a file within the lame-duck period: {}",
        r.body
    );
    assert!(!r.json()["text"].as_str().unwrap().is_empty(), "{}", r.body);

    // A stream taken within the period, open past it, keeps the server draining.
    let url = format!("ws://{a}/v1/listen?encoding=linear16&sample_rate=16000");
    let (mut held, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    held.send(Message::Binary(vec![0; 3200].into()))
        .await
        .unwrap();
    assert!(started.elapsed() < lame_duck, "taken within the period");

    tokio::time::sleep(lame_duck.saturating_sub(started.elapsed()) + Duration::from_millis(100))
        .await;
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 0.5)), None).await;
    assert_eq!(
        (r.status, r.header("retry-after")),
        (503, Some("1")),
        "{}",
        r.body
    );
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("draining"),
        "{}",
        r.body
    );
    while let Some(m) = tokio::time::timeout(Duration::from_secs(10), held.next())
        .await
        .unwrap()
    {
        if matches!(m.unwrap(), Message::Close(_)) {
            break;
        }
    }
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drain_refuses_new_files_and_ends_running_ones_with_a_retry() {
    // Three files at 8 streams each.
    let (server, _dir) = start(|o| {
        o.drain_timeout = Duration::from_millis(400);
        o.max_streams = Some(32);
    })
    .await;
    let a = server.addr();
    // A minute of audio: several seconds at the fake's pace.
    let long = wav(16_000, 30.0);
    let whole = tokio::spawn({
        let long = long.clone();
        async move { post(a, &[("model", "x")], wav_file(&long), None).await }
    });
    let streamed = tokio::spawn(async move {
        post(
            a,
            &[("model", "x"), ("stream", "true")],
            wav_file(&long),
            None,
        )
        .await
    });
    // An upload under way, its slot taken, the rest of its body not yet sent.
    let uploading = tokio::spawn(async move {
        let upload = form(&[("model", "x")], wav_file(&wav(16_000, 4.0)));
        send(a, FORM, &upload, 1000, None).await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let drained = tokio::spawn(server.drain());
    tokio::time::sleep(Duration::from_millis(100)).await;
    let r = post(a, &[("model", "x")], wav_file(&wav(16_000, 0.5)), None).await;
    assert_eq!((r.status, r.header("retry-after")), (503, Some("1")));
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("draining"),
        "{}",
        r.body
    );
    let r = whole.await.unwrap();
    assert_eq!(
        (r.status, r.header("retry-after")),
        (503, Some("1")),
        "{}",
        r.body
    );
    let r = uploading.await.unwrap();
    assert_eq!(
        (r.status, r.header("retry-after")),
        (503, Some("1")),
        "{}",
        r.body
    );
    assert!(
        r.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("shutting down"),
        "{}",
        r.body
    );
    let r = streamed.await.unwrap();
    assert_eq!(r.status, 200);
    let last = r.body.trim_end().rsplit("\n\n").next().unwrap();
    let last: Value = serde_json::from_str(last.strip_prefix("data: ").unwrap()).unwrap();
    assert!(
        last["error"]["message"]
            .as_str()
            .unwrap()
            .contains("shutting down"),
        "{}",
        r.body
    );
    tokio::time::timeout(Duration::from_secs(5), drained)
        .await
        .expect("the drain ends once the files have")
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_key_is_needed_only_when_keys_are_configured() {
    let (server, _dir) = start(|o| o.api_keys = vec!["k1".into()]).await;
    let a = server.addr();
    let audio = wav(16_000, 0.5);
    assert_eq!(
        post(a, &[("model", "x")], wav_file(&audio), None)
            .await
            .status,
        401
    );
    assert_eq!(
        post(a, &[("model", "x")], wav_file(&audio), Some("Bearer k2"))
            .await
            .status,
        401
    );
    assert_eq!(
        post(a, &[("model", "x")], wav_file(&audio), Some("Bearer k1"))
            .await
            .status,
        200
    );
}

/// A request that is not multipart is answered 400 after the warmth and before
/// admission: a server too full for a file answers it 400, not 503, and a
/// warming one 503.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_that_is_not_multipart_is_a_400_even_on_a_full_server() {
    // 160 ms windows ticked every 20 ms: a file costs 8 of the group's 8.
    let (server, _dir) = start(|o| o.max_streams = Some(8)).await;
    let a = server.addr();
    let listen = format!("ws://{a}/v1/listen?encoding=linear16&sample_rate=16000");
    let _held = tokio_tungstenite::connect_async(&listen).await.unwrap();
    let upload = form(&[("model", "x")], wav_file(&wav(16_000, 0.25)));
    let full = send(a, FORM, &upload, upload.len(), None).await;
    assert_eq!(full.status, 503, "a file does not fit: {}", full.body);
    let r = send(a, "application/json", b"{}", 2, None).await;
    assert_eq!(r.status, 400, "{}", r.body);
    assert_eq!(
        r.json()["error"]["type"],
        "invalid_request_error",
        "{}",
        r.body
    );
    server.drain().await;

    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut o = options(dir.path());
    o.device = Device::Fake(FakeDevice {
        warm_up: Duration::from_millis(600),
        fp8: true,
        ..Default::default()
    });
    let starting = Server::bind(o).await.unwrap();
    let r = send(starting.addr(), "application/json", b"{}", 2, None).await;
    assert_eq!(r.status, 503, "the warmth first: {}", r.body);
    let server = starting.ready().await.unwrap();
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

/// A file's `language`, or `languages[]`, through the release's dictionary
/// reaches its stream's steps; none takes the server's; one the dictionary
/// lacks is a 400 naming the field.
#[tokio::test(flavor = "multi_thread")]
async fn a_files_language_reaches_its_stream_and_one_the_dictionary_lacks_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(voxasr_server::Precision::Fp16);
    o.language = Some("zh-TW".into());
    let server = Server::start(o).await.unwrap();
    let a = server.addr();
    let audio = wav(16_000, 1.0);
    for (fields, prompt) in [
        (&[("language", "de")][..], 9),
        (&[("language", "ja")], 10),
        (&[("languages[]", "zh")], 4),
        (&[("languages[]", "de"), ("languages[]", "ja")], 101),
        (&[], 5),
    ] {
        let r = post(a, fields, wav_file(&audio), None).await;
        assert_eq!(r.status, 200, "{fields:?}: {}", r.body);
        let text = r.json()["text"].as_str().unwrap().to_owned();
        let piece = prompted_piece(prompt);
        assert!(
            !text.is_empty()
                && text
                    .split_whitespace()
                    .collect::<String>()
                    .replace(&piece, "")
                    .is_empty(),
            "{fields:?}: prompt {prompt}'s {piece:?} over and over: {text:?}"
        );
    }
    for (fields, param) in [
        (&[("language", "xx")][..], "language"),
        (&[("languages[]", "de"), ("languages[]", "xx")], "languages"),
    ] {
        let r = post(a, fields, wav_file(&audio), None).await;
        assert_eq!(
            (r.status, r.json()["error"]["param"].as_str()),
            (400, Some(param)),
            "{fields:?}: {}",
            r.body
        );
    }
    server.drain().await;
    // An empty file steps no window: the language it asked decides, on a
    // server at auto.
    let mut o = options(dir.path());
    o.precision = Some(voxasr_server::Precision::Fp16);
    let server = Server::start(o).await.unwrap();
    let a = server.addr();
    let empty = wav(16_000, 0.0);
    for (language, want_code, want_languages) in [
        (Some("de"), "de", None),
        (None, "", Some(serde_json::json!([]))),
    ] {
        let mut fields = vec![("response_format", "verbose_json")];
        fields.extend(language.map(|l| ("language", l)));
        let r = post(a, &fields, wav_file(&empty), None).await;
        assert_eq!(r.status, 200, "{fields:?}: {}", r.body);
        assert_eq!(r.json()["language"], want_code, "{fields:?}: {}", r.body);
        fields[0].1 = "json";
        let r = post(a, &fields, wav_file(&empty), None).await;
        assert_eq!(r.status, 200, "{fields:?}: {}", r.body);
        assert_eq!(
            r.json().get("languages").cloned(),
            want_languages,
            "{fields:?}: {}",
            r.body
        );
    }
    server.drain().await;
}

/// A file reports the last tag the model wrote anywhere in it: here the tag
/// is mid-file and its end has none. `verbose_json`'s `language` and `json`'s
/// `languages` both carry it.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_reports_the_last_tag_written_anywhere_in_it() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_prompted(dir.path());
    let mut o = options(dir.path());
    o.precision = Some(voxasr_server::Precision::Fp16);
    // 16 to 18 are letters and 12 the tag `<de-DE>`.
    let mut placed = vec![Some(16), Some(17), Some(12)];
    placed.extend(std::iter::repeat_n(None, 20));
    placed.push(Some(18));
    let voxasr_server::Device::Fake(device) = &mut o.device else {
        unreachable!("the tests' options run the fake")
    };
    device.script = Some(voxasr_engine::fake::Script::Placed(placed));
    let server = Server::start(o).await.unwrap();
    let audio = wav(16_000, 3.0);
    let r = post(
        server.addr(),
        &[("response_format", "verbose_json")],
        wav_file(&audio),
        None,
    )
    .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        (r.json()["text"].as_str(), r.json()["language"].as_str()),
        (Some("efghij"), Some("de")),
        "{}",
        r.body
    );
    let r = post(server.addr(), &[], wav_file(&audio), None).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(
        r.json().get("languages"),
        Some(&serde_json::json!([{"code": "de"}])),
        "{}",
        r.body
    );
    server.drain().await;
}
