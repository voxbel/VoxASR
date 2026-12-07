//! One utterance through the server on the fake backend, as the WER harness
//! streams it.

use std::time::Duration;

use futures_util::StreamExt;
use voxasr_audio::Encoding;
use voxasr_loadgen::finishes::stream_finalizing;
use voxasr_loadgen::spill::finalize_at;
use voxasr_loadgen::wer::{
    Endpointing, hold, listen, normalise, probe_connect, transcribe, transcribe_realtime,
};
use voxasr_server::{Device, FakeDevice, Floors, Holds, Options, Server, Source};

async fn server() -> (Server, tempfile::TempDir) {
    server_idle(Duration::from_secs(10)).await
}

/// A Realtime stream ends at the server's idle timeout.
async fn server_idle(idle_timeout: Duration) -> (Server, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let server = Server::start(Options {
        model: Source::Dir(dir.path().to_owned()),
        cache: dir.path().join("cache"),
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
        idle_timeout,
        lame_duck: Duration::ZERO,
        drain_timeout: Duration::from_secs(1),
        segment: Duration::from_secs(60),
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
    })
    .await
    .unwrap();
    (server, dir)
}

/// A second of tone, 1.2 s of silence, a second of tone: the fake emits a
/// token on every frame with sound.
fn speech() -> Vec<f32> {
    let tone = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
            .collect()
    };
    [tone(16_000), vec![0.0; 19_200], tone(16_000)].concat()
}

fn non_empty(finals: Vec<String>) -> Vec<String> {
    finals
        .into_iter()
        .filter(|f| !f.trim().is_empty())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_utterance_comes_back_as_its_finals_in_order() {
    let (server, _dir) = server().await;
    let x = speech();
    let linear16: Vec<u8> = x
        .iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect();
    let q = |rest: &str| {
        format!("encoding=linear16&sample_rate=16000&model=voxasr-160&interim_results=false&{rest}")
    };
    let off = non_empty(
        transcribe(
            server.addr(),
            &q("endpointing=false"),
            &linear16,
            640,
            Duration::ZERO,
        )
        .await
        .unwrap(),
    );
    assert_eq!(
        off.len(),
        1,
        "endpointing off: one final at the close: {off:?}"
    );
    let on = non_empty(
        transcribe(
            server.addr(),
            &q("endpointing=300"),
            &linear16,
            640,
            Duration::ZERO,
        )
        .await
        .unwrap(),
    );
    assert_eq!(on.len(), 2, "an endpoint in the silence: {on:?}");
    assert_eq!(normalise(&on.join(" ")), normalise(&off[0]));

    let mulaw: Vec<u8> = x
        .iter()
        .step_by(2)
        .map(|s| voxasr_loadgen::mulaw(*s))
        .collect();
    let telephony = non_empty(
        transcribe(
            server.addr(),
            "encoding=mulaw&sample_rate=8000&model=voxasr-160&interim_results=false&endpointing=false",
            &mulaw,
            160,
            Duration::from_millis(20),
        )
        .await
        .unwrap(),
    );
    assert_eq!(telephony.len(), 1, "{telephony:?}");
    server.drain().await;
}

/// `listen` keeps each final `Results` whole: their transcripts are
/// `transcribe`'s finals, each word carries its times in order, and each
/// names the lookahead's model and the package.
#[tokio::test(flavor = "multi_thread")]
async fn listen_keeps_each_final_whole() {
    let (server, _dir) = server().await;
    let linear16: Vec<u8> = speech()
        .iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect();
    let q = "encoding=linear16&sample_rate=16000&model=voxasr-160&interim_results=false&endpointing=300";
    let results = listen(server.addr(), q, &linear16, 640, Duration::ZERO)
        .await
        .unwrap();
    let finals = transcribe(server.addr(), q, &linear16, 640, Duration::ZERO)
        .await
        .unwrap();
    let transcripts: Vec<String> = results
        .iter()
        .map(|r| {
            r["channel"]["alternatives"][0]["transcript"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(transcripts, finals);
    assert_eq!(non_empty(transcripts).len(), 2, "{results:#?}");
    let mut last_end = 0.0;
    for r in &results {
        assert_eq!(
            (&r["type"], &r["is_final"]),
            (&"Results".into(), &true.into())
        );
        let info = &r["metadata"]["model_info"];
        assert_eq!(info["name"], "voxasr-160");
        let version = info["version"].as_str().unwrap();
        assert!(
            version.len() == 12 && version.chars().all(|c| c.is_ascii_hexdigit()),
            "the package's manifest SHA-256, 12 hex: {version}"
        );
        let words = r["channel"]["alternatives"][0]["words"].as_array().unwrap();
        let transcript = r["channel"]["alternatives"][0]["transcript"]
            .as_str()
            .unwrap();
        assert_eq!(words.is_empty(), transcript.trim().is_empty(), "{r}");
        for w in words {
            let (start, end) = (w["start"].as_f64().unwrap(), w["end"].as_f64().unwrap());
            assert!(last_end <= start && start <= end, "{w} after {last_end}");
            last_end = end;
        }
    }
    server.drain().await;
}

/// `voxasr-wer stream --results`: each line keeps its finals and, beside
/// them, the `Results` they came from.
#[tokio::test(flavor = "multi_thread")]
async fn stream_with_results_writes_each_final_whole() {
    let (server, dir) = server().await;
    let linear16: Vec<u8> = speech()
        .iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect();
    std::fs::write(dir.path().join("a.s16"), &linear16).unwrap();
    let manifest = dir.path().join("manifest.jsonl");
    let line = serde_json::json!({"id": "a", "set": "s", "text": "", "s16": "a.s16", "ulaw": "a.s16",
                                  "samples": linear16.len() / 2});
    std::fs::write(&manifest, format!("{line}\n")).unwrap();
    let out = dir.path().join("hyp.jsonl");
    let run = |results: bool| {
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"));
        c.args([
            "stream",
            "--addr",
            &server.addr().to_string(),
            "--audio",
            "linear16",
        ])
        .args([
            "--lookahead-ms",
            "160",
            "--endpointing",
            "300",
            "--manifest",
        ])
        .arg(&manifest)
        .arg("--out")
        .arg(&out);
        if results {
            c.arg("--results");
        }
        let status = c.status().unwrap();
        assert!(status.success(), "{status}");
        let text = std::fs::read_to_string(&out).unwrap();
        serde_json::from_str::<serde_json::Value>(text.trim()).unwrap()
    };
    let (with, without) = (run(true), run(false));
    assert_eq!(with["finals"], without["finals"]);
    assert!(without.get("results").is_none(), "{without}");
    let results = with["results"].as_array().unwrap();
    let transcripts: Vec<_> = results
        .iter()
        .map(|r| r["channel"]["alternatives"][0]["transcript"].clone())
        .collect();
    assert_eq!(serde_json::Value::from(transcripts), with["finals"]);
    assert!(
        results
            .iter()
            .any(|r| !r["channel"]["alternatives"][0]["words"]
                .as_array()
                .unwrap()
                .is_empty()),
        "{with}"
    );
    server.drain().await;
}

/// Realtime sends no `Results`, so `--results` with it is refused before any
/// stream starts.
#[test]
fn stream_refuses_results_on_realtime() {
    let dir = tempfile::tempdir().unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
        .args([
            "stream",
            "--addr",
            "127.0.0.1:1",
            "--audio",
            "linear16",
            "--lookahead-ms",
            "160",
        ])
        .args(["--protocol", "realtime", "--results", "--manifest"])
        .arg(dir.path().join("absent.jsonl"))
        .arg("--out")
        .arg(dir.path().join("hyp.jsonl"))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(
        stderr.contains("--results needs --protocol listen"),
        "{stderr}"
    );
}

/// Only Riva has a punctuation switch, so `--punctuation` with any other
/// protocol is refused before any stream starts.
#[test]
fn stream_refuses_punctuation_but_on_riva() {
    let dir = tempfile::tempdir().unwrap();
    for protocol in ["listen", "realtime"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
            .args([
                "stream",
                "--addr",
                "127.0.0.1:1",
                "--audio",
                "linear16",
                "--lookahead-ms",
                "160",
            ])
            .args(["--protocol", protocol, "--punctuation", "--manifest"])
            .arg(dir.path().join("absent.jsonl"))
            .arg("--out")
            .arg(dir.path().join("hyp.jsonl"))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{protocol}: {stderr}");
        assert!(
            stderr.contains("--punctuation needs --protocol riva"),
            "{protocol}: {stderr}"
        );
    }
}

fn linear16(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect()
}

const HOLD_Q: &str =
    "encoding=linear16&sample_rate=16000&model=voxasr-160&interim_results=false&endpointing=300";

/// `hold` sends its audio again from the start until told to stop, then
/// closes the stream itself: a normal close, its finals, no error.
#[tokio::test(flavor = "multi_thread")]
async fn hold_streams_until_told_then_closes_the_stream_itself() {
    let (server, _dir) = server().await;
    let audio = linear16(&speech());
    let pass = audio.len() as f64 / 32_000.0;
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let later = stop.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs_f64(pass + 1.0)).await;
        later.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    let held = hold(
        server.addr(),
        HOLD_Q,
        &audio,
        640,
        Duration::from_millis(20),
        || stop.load(std::sync::atomic::Ordering::SeqCst),
        Duration::from_secs(30),
        Duration::from_secs(10),
    )
    .await
    .unwrap();
    assert!(held.ok(), "{held:?}");
    assert!(held.closed_by_client, "{held:?}");
    assert_eq!(held.close, Some((1000, String::new())), "{held:?}");
    assert!(
        held.seconds >= pass + 1.0,
        "streamed past one pass of its audio: {held:?}"
    );
    assert!(held.seconds < pass + 4.0, "closed once told: {held:?}");
    assert!(
        held.finals.iter().all(|(_, t)| !t.is_empty()),
        "only finals with words count: {held:?}"
    );
    // The second pass's first burst runs on from the first pass's last.
    assert!(held.finals.len() >= 2, "a final for each burst: {held:?}");
    assert!(held.errors.is_empty(), "{held:?}");
    server.drain().await;
}

/// Silence gives finals without words, and those do not count: a hold that
/// heard nothing is not ok.
#[tokio::test(flavor = "multi_thread")]
async fn hold_counts_only_finals_with_words() {
    let (server, _dir) = server().await;
    let silence = vec![0u8; 32_000];
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let later = stop.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(1500)).await;
        later.store(true, std::sync::atomic::Ordering::SeqCst);
    });
    let held = hold(
        server.addr(),
        HOLD_Q,
        &silence,
        640,
        Duration::from_millis(20),
        || stop.load(std::sync::atomic::Ordering::SeqCst),
        Duration::from_secs(30),
        Duration::from_secs(10),
    )
    .await
    .unwrap();
    assert!(held.closed_by_client, "{held:?}");
    assert_eq!(held.close, Some((1000, String::new())), "{held:?}");
    assert!(held.finals.is_empty(), "{held:?}");
    assert!(!held.ok(), "{held:?}");
    server.drain().await;
}

/// A server that never answers CloseStream: the hold gives up after its
/// close wait and says so, rather than waiting for ever.
#[tokio::test(flavor = "multi_thread")]
async fn hold_gives_up_on_a_close_that_never_comes() {
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    tokio::spawn(async move {
        let (socket, _) = tcp.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(socket).await.unwrap();
        while let Some(Ok(_)) = ws.next().await {}
    });
    let started = std::time::Instant::now();
    let held = hold(
        addr,
        HOLD_Q,
        &[0; 3200],
        640,
        Duration::from_millis(20),
        || true,
        Duration::from_secs(30),
        Duration::from_millis(800),
    )
    .await
    .unwrap();
    assert!(!held.ok(), "{held:?}");
    assert!(held.closed_by_client, "it asked: {held:?}");
    assert_eq!(held.close, None, "{held:?}");
    assert!(
        held.errors.iter().any(|e| e.contains("no close")),
        "{held:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(5), "{held:?}");
}

/// A close the server makes, here its drain's, is not the stream's own.
#[tokio::test(flavor = "multi_thread")]
async fn hold_marks_a_close_it_did_not_ask_for() {
    let (server, _dir) = server().await;
    let addr = server.addr();
    let audio = linear16(&speech());
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(500)).await;
        server.drain().await;
    });
    let held = hold(
        addr,
        HOLD_Q,
        &audio,
        640,
        Duration::from_millis(20),
        || false,
        Duration::from_secs(30),
        Duration::from_secs(10),
    )
    .await
    .unwrap();
    assert!(!held.closed_by_client, "{held:?}");
    assert!(!held.ok(), "{held:?}");
    // A client still sending can see the server's close as a reset.
    assert!(
        held.close.is_some() || !held.errors.is_empty(),
        "the drain ended it: {held:?}"
    );
    assert!(
        held.seconds < 10.0,
        "ended by the drain, not by max: {held:?}"
    );
}

/// `voxasr-wer hold`: closes when the `--until` file appears and writes
/// what it saw; exit 0 for its own normal close with finals.
#[tokio::test(flavor = "multi_thread")]
async fn hold_on_the_command_line_closes_when_its_file_appears() {
    let (server, dir) = server().await;
    let audio = dir.path().join("clip.s16");
    std::fs::write(&audio, linear16(&speech())).unwrap();
    let (until, out) = (dir.path().join("close-now"), dir.path().join("held.json"));
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
        .args([
            "hold",
            "--addr",
            &server.addr().to_string(),
            "--max-seconds",
            "30",
        ])
        .arg("--audio")
        .arg(&audio)
        .arg("--until")
        .arg(&until)
        .arg("--out")
        .arg(&out)
        .spawn()
        .unwrap();
    tokio::time::sleep(Duration::from_secs(4)).await;
    std::fs::write(&until, "").unwrap();
    let status = tokio::time::timeout(
        Duration::from_secs(20),
        tokio::task::spawn_blocking(move || child.wait()),
    )
    .await
    .unwrap()
    .unwrap()
    .unwrap();
    let held: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert!(status.success(), "{status} {held}");
    assert_eq!(held["ok"], true, "{held}");
    assert_eq!(held["closed_by_client"], true, "{held}");
    let seconds = held["seconds"].as_f64().unwrap();
    assert!(
        (4.0..12.0).contains(&seconds),
        "closed once the file appeared: {held}"
    );
    server.drain().await;
}

/// `probe_connect`: an upgrade, CloseStream at once, the server's normal close.
#[tokio::test(flavor = "multi_thread")]
async fn a_probe_connect_gets_101_and_a_normal_close() {
    let (server, _dir) = server().await;
    let p = probe_connect(server.addr(), HOLD_Q, Duration::from_secs(5)).await;
    assert_eq!((p.status, p.close), (Some(101), Some(1000)), "{p:?}");
    assert!(p.ok(), "{p:?}");
    server.drain().await;
}

/// A refused upgrade is recorded with its status and is not ok.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_probe_records_its_status() {
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (mut socket, _) = tcp.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = socket.read(&mut buf).await;
        let _ = socket
            .write_all(b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\n\r\n")
            .await;
    });
    let p = probe_connect(addr, HOLD_Q, Duration::from_secs(5)).await;
    assert_eq!((p.status, p.close), (Some(503), None), "{p:?}");
    assert!(!p.ok(), "{p:?}");
}

/// A server that upgrades and never closes: the probe gives up after its
/// timeout and says so.
#[tokio::test(flavor = "multi_thread")]
async fn a_probe_without_a_close_is_an_error() {
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    tokio::spawn(async move {
        let (socket, _) = tcp.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(socket).await.unwrap();
        while let Some(Ok(_)) = ws.next().await {}
    });
    let started = std::time::Instant::now();
    let p = probe_connect(addr, HOLD_Q, Duration::from_millis(500)).await;
    assert_eq!((p.status, p.close), (Some(101), None), "{p:?}");
    assert!(
        p.error.as_deref().unwrap_or("").contains("no close"),
        "{p:?}"
    );
    assert!(!p.ok(), "{p:?}");
    assert!(started.elapsed() < Duration::from_secs(3), "{p:?}");
}

/// `voxasr-wer probe`: a connect every `--every-ms` until the `--until` file
/// appears, one JSON line each; exit 0 when every one was ok.
#[tokio::test(flavor = "multi_thread")]
async fn probe_on_the_command_line_connects_until_its_file_appears() {
    let (server, dir) = server().await;
    let (until, out) = (dir.path().join("stop"), dir.path().join("probes.jsonl"));
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
        .args([
            "probe",
            "--addr",
            &server.addr().to_string(),
            "--every-ms",
            "200",
        ])
        .arg("--until")
        .arg(&until)
        .arg("--out")
        .arg(&out)
        .spawn()
        .unwrap();
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    std::fs::write(&until, "").unwrap();
    let status = tokio::time::timeout(
        Duration::from_secs(20),
        tokio::task::spawn_blocking(move || child.wait()),
    )
    .await
    .unwrap()
    .unwrap()
    .unwrap();
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(status.success(), "{status} {lines:?}");
    assert!(lines.len() >= 4, "{lines:?}");
    assert!(
        lines
            .iter()
            .all(|l| l["status"] == 101 && l["close"] == 1000 && l["at"].is_string()),
        "{lines:?}"
    );
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_connect_is_an_error() {
    let (server, _dir) = server().await;
    let got = transcribe(
        server.addr(),
        "encoding=linear16&sample_rate=12345",
        &[0; 640],
        640,
        Duration::ZERO,
    )
    .await;
    assert!(got.is_err(), "{got:?}");
    server.drain().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn realtime_gives_the_finals_listen_gives_for_the_same_bytes() {
    let (server, _dir) = server_idle(Duration::from_millis(500)).await;
    let x = speech();
    let linear16: Vec<u8> = x
        .iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect();
    let mulaw: Vec<u8> = x
        .iter()
        .step_by(2)
        .map(|s| voxasr_loadgen::mulaw(*s))
        .collect();
    for (encoding, rate, name, bytes, chunk) in [
        (Encoding::Linear16, 16_000, "linear16", &linear16, 640),
        (Encoding::Mulaw, 8_000, "mulaw", &mulaw, 160),
    ] {
        for endpointing in [Endpointing::Off, Endpointing::Ms(300)] {
            let q = format!(
                "encoding={name}&sample_rate={rate}&model=voxasr-160&interim_results=false{}",
                endpointing.listen_param()
            );
            let listen = non_empty(
                transcribe(server.addr(), &q, bytes, chunk, Duration::ZERO)
                    .await
                    .unwrap(),
            );
            let realtime = non_empty(
                transcribe_realtime(
                    server.addr(),
                    160,
                    encoding,
                    rate,
                    endpointing,
                    bytes,
                    chunk,
                    Duration::ZERO,
                )
                .await
                .unwrap(),
            );
            assert!(!listen.is_empty());
            assert_eq!(realtime, listen, "{name}, endpointing {endpointing:?}");
        }
    }
    server.drain().await;
}

const LINEAR16_INTERIM_NO_ENDPOINTING: &str = "encoding=linear16&sample_rate=16000&channels=1&model=voxasr-160&interim_results=true&endpointing=false";

fn speech_linear16() -> Vec<u8> {
    speech()
        .iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect()
}

/// The first tone and 160 ms after it, then `Finalize`: the answer is
/// every final up to the one that says `from_finalize`, and the session
/// then closes on CloseStream.
#[tokio::test]
async fn a_finalize_after_a_cut_is_answered_and_the_session_closes() {
    let (server, _dir) = server().await;
    let bytes = speech_linear16();
    let cut = (16_000 + 2_560) * 2;
    let mut cuts = Vec::new();
    for trail in [0, 320] {
        let f = finalize_at(
            server.addr(),
            LINEAR16_INTERIM_NO_ENDPOINTING,
            &bytes[..cut],
            trail,
            640,
            Duration::ZERO,
            Duration::from_secs(20),
        )
        .await
        .unwrap();
        assert!(!f.answer.trim().is_empty(), "trail {trail}: {f:?}");
        cuts.push(f.cut_s);
    }
    // The server cut at the audio it had: the clip's 1.16 s, then 320 ms of zeros more.
    assert!((cuts[0] - 1.16).abs() < 0.021, "{cuts:?}");
    assert!((cuts[1] - cuts[0] - 0.32).abs() < 0.021, "{cuts:?}");
    server.drain().await;
}

#[tokio::test]
async fn spill_on_the_command_line_finalizes_after_each_cut_at_each_trail() {
    let (server, dir) = server().await;
    let bytes = speech_linear16();
    std::fs::write(dir.path().join("tone.s16"), &bytes).unwrap();
    let manifest = dir.path().join("manifest.jsonl");
    std::fs::write(
        &manifest,
        serde_json::json!({"id": "tone", "set": "fake", "text": "", "s16": "tone.s16", "ulaw": "tone.s16",
            "samples": bytes.len() / 2})
        .to_string()
            + "\n",
    )
    .unwrap();
    let out = dir.path().join("spill.jsonl");
    let addr = server.addr().to_string();
    let run = tokio::task::spawn_blocking(move || {
        std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
            .args([
                "spill",
                "--addr",
                &addr,
                "--trail-ms",
                "0,320",
                "--pace",
                "8",
            ])
            .arg("--manifest")
            .arg(&manifest)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap()
    });
    let output = tokio::time::timeout(Duration::from_secs(60), run)
        .await
        .unwrap()
        .unwrap();
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(dir.path().join("spill.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let summaries: Vec<serde_json::Value> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let at = |trail: u64| -> Vec<u64> {
        lines
            .iter()
            .filter(|l| l["trail_ms"] == trail)
            .map(|l| l["word_index"].as_u64().unwrap())
            .collect()
    };
    // The first tone's last word, before the 1.2 s silence, and the last word.
    assert_eq!(at(0).len(), 2, "{lines:#?}");
    assert_eq!(at(0), at(320), "{lines:#?}");
    assert!(
        lines
            .iter()
            .all(|l| l.get("error").is_none() && l["answer"].is_string()),
        "{lines:#?}"
    );
    assert_eq!(
        summaries
            .iter()
            .map(|s| (s["trail_ms"].as_u64().unwrap(), s["cuts"].as_u64().unwrap()))
            .collect::<Vec<_>>(),
        vec![(0, 2), (320, 2)],
        "{summaries:?}"
    );
    assert!(
        lines.iter().all(|l| l.get("skipped").is_none()),
        "{lines:#?}"
    );
    // Each session's audio ran to 160 ms past where the word's sound ended:
    // the first tone's at 1 s, the second's at 3.2 s.
    for l in &lines {
        let past = l["cut_s"].as_f64().unwrap() - l["speech_end_s"].as_f64().unwrap();
        assert!((past - 0.16).abs() < 1e-4, "{l}");
    }
    let ends: Vec<f64> = lines
        .iter()
        .filter(|l| l["trail_ms"] == 0)
        .map(|l| l["speech_end_s"].as_f64().unwrap())
        .collect();
    assert_eq!(ends, vec![1.0, 3.2], "{lines:#?}");
    let any_lost = lines.iter().any(|l| l["lost"] == true);
    assert_eq!(output.status.success(), !any_lost, "{lines:#?}");
    server.drain().await;
}

/// A `Finalize` 160 ms into the first tone's silence, then the rest of the
/// clip, in chunks that do not divide the place: the server cuts there,
/// answers in order and gives the same words as a session with no
/// `Finalize`.
#[tokio::test]
async fn a_session_finalizing_mid_stream_answers_in_order_and_keeps_every_word() {
    let (server, _dir) = server().await;
    let bytes = speech_linear16();
    let at = (16_000 + 2_560) * 2;
    let timeout = Duration::from_secs(20);
    let finalized = stream_finalizing(
        server.addr(),
        LINEAR16_INTERIM_NO_ENDPOINTING,
        &bytes,
        &[at],
        1_000,
        Duration::ZERO,
        timeout,
    )
    .await
    .unwrap();
    let whole = stream_finalizing(
        server.addr(),
        LINEAR16_INTERIM_NO_ENDPOINTING,
        &bytes,
        &[],
        640,
        Duration::ZERO,
        timeout,
    )
    .await
    .unwrap();
    let answers: Vec<usize> = finalized
        .iter()
        .enumerate()
        .filter(|(_, f)| f.from_finalize)
        .map(|(k, _)| k)
        .collect();
    assert_eq!(answers.len(), 1, "{finalized:#?}");
    assert!(
        (finalized[answers[0]].end_s - 1.16).abs() < 1e-3,
        "{finalized:#?}"
    );
    assert!(whole.iter().all(|f| !f.from_finalize), "{whole:#?}");
    let text = |finals: &[voxasr_loadgen::finishes::Final]| -> Vec<String> {
        normalise(
            &finals
                .iter()
                .map(|f| f.transcript.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        )
    };
    assert!(
        !text(&finalized[..=answers[0]]).is_empty(),
        "{finalized:#?}"
    );
    assert!(
        !text(&finalized[answers[0] + 1..]).is_empty(),
        "{finalized:#?}"
    );
    assert_eq!(text(&finalized), text(&whole));
    server.drain().await;
}

#[tokio::test]
async fn finishes_on_the_command_line_finalizes_into_each_pause_and_sums_up() {
    let (server, dir) = server().await;
    let bytes = speech_linear16();
    std::fs::write(dir.path().join("tone.s16"), &bytes).unwrap();
    let manifest = dir.path().join("manifest.jsonl");
    std::fs::write(
        &manifest,
        serde_json::json!({"id": "tone", "set": "fake", "text": "hello world", "s16": "tone.s16",
            "ulaw": "tone.s16", "samples": bytes.len() / 2})
        .to_string()
            + "\n",
    )
    .unwrap();
    let out = dir.path().join("finishes.jsonl");
    let addr = server.addr().to_string();
    let run = tokio::task::spawn_blocking(move || {
        std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
            .args(["finishes", "--addr", &addr, "--concurrency", "2"])
            .arg("--manifest")
            .arg(&manifest)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap()
    });
    let output = tokio::time::timeout(Duration::from_secs(60), run)
        .await
        .unwrap()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(dir.path().join("finishes.jsonl"))
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 1, "{lines:#?}");
    let cuts = lines[0]["cuts"].as_array().unwrap();
    // The 1.2 s silence after the first tone, which ends at 1 s.
    assert_eq!(cuts.len(), 1, "{lines:#?}");
    assert!(
        (cuts[0]["finalize_s"].as_f64().unwrap() - 1.16).abs() < 1e-9,
        "{lines:#?}"
    );
    assert_eq!(cuts[0]["held_back"], 0, "{lines:#?}");
    assert_eq!(
        cuts[0]["edits_finalized"], cuts[0]["edits_whole"],
        "{lines:#?}"
    );
    let summary: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim()).unwrap();
    assert_eq!(
        (
            &summary["clips"],
            &summary["cuts"],
            &summary["answered"],
            &summary["failed"]
        ),
        (&1.into(), &1.into(), &1.into(), &0.into()),
        "{summary}"
    );
    assert_eq!(summary["wer_finalized"], summary["wer_whole"], "{summary}");
    // The clip's one silence is 1.2 s: a 1.3 s minimum finalizes nowhere,
    // and one shorter than the wait is refused.
    for (min_pause, ok, cuts) in [("1300", true, Some(0)), ("100", false, None)] {
        let (addr, manifest, out) = (
            server.addr().to_string(),
            dir.path().join("manifest.jsonl"),
            dir.path().join("finishes-min.jsonl"),
        );
        let output = tokio::task::spawn_blocking(move || {
            std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
                .args(["finishes", "--addr", &addr, "--min-pause-ms", min_pause])
                .arg("--manifest")
                .arg(&manifest)
                .arg("--out")
                .arg(&out)
                .output()
                .unwrap()
        })
        .await
        .unwrap();
        assert_eq!(output.status.success(), ok, "{min_pause}: {output:?}");
        if let Some(cuts) = cuts {
            let summary: serde_json::Value =
                serde_json::from_str(String::from_utf8_lossy(&output.stdout).trim()).unwrap();
            assert_eq!(summary["cuts"], cuts, "{summary}");
        }
    }
    server.drain().await;
}
