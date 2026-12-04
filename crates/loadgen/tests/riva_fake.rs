//! The Riva lane, the WER harness's Riva path and both binaries' Riva flags
//! against the fake Riva server (tests/fake_riva) over real sockets in
//! wall-clock time: counts, how calls end, and relations between figures,
//! which a loaded host cannot move. The figures themselves are held exact in
//! tests/riva_scripted.rs.

mod fake_riva;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use fake_riva::{Fake, SCRIPT};
use voxasr_audio::Encoding;
use voxasr_engine::framing::Framing;
use voxasr_loadgen::{Config, Listen, Riva, run};

async fn serve() -> (SocketAddr, Fake) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let fake = Fake::new(SCRIPT);
    let incoming = futures_util::stream::unfold(listener, |l| async move {
        Some((l.accept().await.map(|(s, _)| s), l))
    });
    let service = fake.service();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(incoming)
            .await
    });
    (addr, fake)
}

fn tone(seconds: f32) -> Vec<f32> {
    (0..(seconds * 16_000.0) as usize)
        .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
        .collect()
}

fn linear16(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn streams_at_real_time_time_their_words_and_end_normally() {
    for telephony in [false, true] {
        let (addr, fake) = serve().await;
        let config = Config {
            listen: Listen::Riva,
            addr,
            query: String::new(),
            streams: 4,
            duration: Duration::from_secs(2),
            ramp: Duration::from_millis(300),
            churn: None,
            finalize: None,
            mass_close: None,
            clips: vec![tone(1.0)],
            telephony,
            chunk: Duration::from_millis(20),
            riva: Riva::default(),
            framing: Framing::new(25, 25, 16, 2).unwrap(),
            hop: 160,
            win: 400,
            seed: 7,
        };
        let r = run(config).await;
        assert_eq!((r.calls, r.refused, r.broken), (4, 0, 0), "{r:?}");
        let sent = fake.sent();
        // Each stream sends to its lane's end, set before its connect, so a
        // loaded host's slow connect sends less audio: about two seconds a
        // stream, a word each 200 ms of what it sent.
        assert_eq!(
            r.words,
            sent.iter().map(|s| s.words(&SCRIPT)).sum::<usize>(),
            "{r:?} {sent:?}"
        );
        assert!(r.words > 0, "{r:?}");
        assert!(
            r.word_p50_ms >= 30.0,
            "the script's 30 ms at the least: {r:?}"
        );
        assert!(
            r.word_p50_ms <= r.word_p95_ms
                && r.word_p95_ms <= r.word_p99_ms
                && r.word_p99_ms <= r.word_max_ms,
            "{r:?}"
        );
        assert_eq!(r.windows, 0, "{r:?}");
        assert_eq!(sent.len(), 4, "{sent:?}");
        assert!(
            sent.iter().all(|s| s.ended && s.out_of_order == 0),
            "{sent:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_utterance_comes_back_as_its_finals_in_order() {
    let (addr, _fake) = serve().await;
    let x = tone(1.0);
    let mulaw: Vec<u8> = x
        .iter()
        .step_by(2)
        .map(|s| voxasr_loadgen::mulaw(*s))
        .collect();
    for (encoding, rate, bytes, chunk) in [
        (Encoding::Linear16, 16_000, linear16(&x), 640),
        (Encoding::Mulaw, 8_000, mulaw, 160),
    ] {
        let finals = voxasr_loadgen::riva::transcribe(
            addr,
            &Riva::default(),
            encoding,
            rate,
            &bytes,
            chunk,
            Duration::ZERO,
        )
        .await
        .unwrap();
        // A word each 200 ms in segments of four, the last cut short by the end.
        assert_eq!(finals, ["w0 w1 w2 w3", "w4"], "{encoding:?}");
    }
}

/// A manifest of one utterance in `dir`, 1 s of tone, and the path of the
/// line `voxasr-wer stream` writes for it.
fn one_utterance(dir: &Path) -> (PathBuf, PathBuf) {
    std::fs::write(dir.join("u1.s16"), linear16(&tone(1.0))).unwrap();
    std::fs::write(dir.join("u1.ulaw"), vec![0xffu8; 8_000]).unwrap();
    let manifest = dir.join("manifest.jsonl");
    std::fs::write(
        &manifest,
        serde_json::json!({
            "id": "u1", "set": "test-clean", "text": "w0 w1 w2 w3 w4",
            "s16": "u1.s16", "ulaw": "u1.ulaw", "samples": 16_000,
        })
        .to_string()
            + "\n",
    )
    .unwrap();
    (manifest, dir.join("hyp.jsonl"))
}

/// `voxasr-wer stream --protocol riva` on `manifest` into `out`, with `extra`.
async fn wer_riva(
    addr: SocketAddr,
    manifest: &Path,
    out: &Path,
    extra: &'static [&'static str],
) -> std::process::Output {
    let (manifest, out) = (manifest.to_owned(), out.to_owned());
    tokio::task::spawn_blocking(move || {
        std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-wer"))
            .args(["stream", "--addr", &addr.to_string(), "--audio", "linear16"])
            .args([
                "--protocol",
                "riva",
                "--riva-model",
                "a-model",
                "--manifest",
            ])
            .arg(manifest)
            .arg("--out")
            .arg(out)
            .args(extra)
            .output()
            .unwrap()
    })
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn the_wer_harness_streams_a_manifest_through_riva() {
    let (addr, fake) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let (manifest, out) = one_utterance(dir.path());
    let done = wer_riva(addr, &manifest, &out, &[]).await;
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    let h: serde_json::Value =
        serde_json::from_str(std::fs::read_to_string(&out).unwrap().trim()).unwrap();
    assert_eq!(h["finals"], serde_json::json!(["w0 w1 w2 w3", "w4"]), "{h}");
    assert!(h.get("results").is_none(), "no results unasked: {h}");
    let sent = fake.sent();
    let c = sent[0].config.as_ref().unwrap().config.as_ref().unwrap();
    assert_eq!(c.model, "a-model", "{c:?}");
    assert!(c.endpointing_config.is_none(), "the server's own: {c:?}");
    assert!(!c.enable_automatic_punctuation, "unasked: {c:?}");
    // A stop goes as Riva's own stop_history.
    let stopped = wer_riva(addr, &manifest, &out, &["--endpointing", "320"]).await;
    assert!(
        stopped.status.success(),
        "{}",
        String::from_utf8_lossy(&stopped.stderr)
    );
    let sent = fake.sent();
    let c = sent[1].config.as_ref().unwrap().config.as_ref().unwrap();
    assert_eq!(
        c.endpointing_config.as_ref().and_then(|e| e.stop_history),
        Some(320),
        "{c:?}"
    );
}

/// `--punctuation` asks Riva for its punctuation model; the rest of the
/// config is as without it.
#[tokio::test(flavor = "multi_thread")]
async fn the_wer_harness_asks_riva_for_punctuation_with_punctuation() {
    let (addr, fake) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let (manifest, out) = one_utterance(dir.path());
    let done = wer_riva(addr, &manifest, &out, &["--punctuation"]).await;
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    let sent = fake.sent();
    let c = sent[0].config.as_ref().unwrap().config.as_ref().unwrap();
    assert!(c.enable_automatic_punctuation, "{c:?}");
    assert!(c.verbatim_transcripts, "{c:?}");
    assert!(c.enable_word_time_offsets, "{c:?}");
    assert!(c.endpointing_config.is_none(), "{c:?}");
}

/// `--results` keeps each final whole in the line's `results`, in order:
/// its transcript, its words with their times in seconds of the stream's
/// audio, and its arrival from the start of the sending, which at real time
/// is no sooner than its last word's audio and the fake's delays.
#[tokio::test(flavor = "multi_thread")]
async fn the_wer_harness_keeps_each_riva_final_whole_with_results() {
    let (addr, _fake) = serve().await;
    let dir = tempfile::tempdir().unwrap();
    let (manifest, out) = one_utterance(dir.path());
    let done = wer_riva(addr, &manifest, &out, &["--results", "--pace", "1"]).await;
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    let h: serde_json::Value =
        serde_json::from_str(std::fs::read_to_string(&out).unwrap().trim()).unwrap();
    assert_eq!(h["finals"], serde_json::json!(["w0 w1 w2 w3", "w4"]), "{h}");
    let results = h["results"].as_array().expect("results");
    let transcripts: Vec<_> = results.iter().map(|r| r["transcript"].clone()).collect();
    assert_eq!(transcripts, ["w0 w1 w2 w3", "w4"], "{h}");
    assert_eq!(
        results[0]["words"],
        serde_json::json!([
            {"word": "w0", "start": 0.0, "end": 0.2},
            {"word": "w1", "start": 0.2, "end": 0.4},
            {"word": "w2", "start": 0.4, "end": 0.6},
            {"word": "w3", "start": 0.6, "end": 0.8},
        ]),
        "{h}"
    );
    assert_eq!(
        results[1]["words"],
        serde_json::json!([{"word": "w4", "start": 0.8, "end": 1.0}]),
        "{h}"
    );
    let arrived: Vec<f64> = results
        .iter()
        .map(|r| r["arrived_s"].as_f64().expect("arrived_s"))
        .collect();
    // w3's last message goes at 780 ms, then the interim's 30 and the final's
    // 50; w4's final 50 ms after the stream's end at 980 ms.
    assert!(
        arrived[0] >= 0.86 && arrived[1] >= 1.03 && arrived[1] >= arrived[0],
        "{arrived:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_load_binary_streams_through_riva_with_its_model() {
    let (addr, fake) = serve().await;
    let clips = tempfile::tempdir().unwrap();
    std::fs::write(clips.path().join("a.s16"), linear16(&tone(1.0))).unwrap();
    let load = |extra: &'static [&'static str]| {
        let dir = clips.path().to_owned();
        tokio::task::spawn_blocking(move || {
            std::process::Command::new(env!("CARGO_BIN_EXE_voxasr-load"))
                .args([
                    "--addr",
                    &addr.to_string(),
                    "--streams",
                    "2",
                    "--seconds",
                    "1",
                ])
                .args([
                    "--ramp-seconds",
                    "0",
                    "--riva",
                    "--riva-model",
                    "a-model",
                    "--clips",
                ])
                .arg(dir)
                .args(extra)
                .output()
                .unwrap()
        })
    };
    let done = load(&[]).await.unwrap();
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    let r: serde_json::Value = serde_json::from_slice(&done.stdout).unwrap();
    assert_eq!(
        (r["calls"].as_u64(), r["broken"].as_u64()),
        (Some(2), Some(0)),
        "{r}"
    );
    let sent = fake.sent();
    // About a second a stream, a word each 200 ms of the audio it sent.
    assert_eq!(
        r["words"].as_u64(),
        Some(sent.iter().map(|s| s.words(&SCRIPT)).sum::<usize>() as u64),
        "{r} {sent:?}"
    );
    assert!(r["words"].as_u64() > Some(0), "{r}");
    assert!(
        sent.iter()
            .all(|s| s.config.as_ref().unwrap().config.as_ref().unwrap().model == "a-model"),
        "{sent:?}"
    );
    assert!(
        sent.iter().all(|s| !s
            .config
            .as_ref()
            .unwrap()
            .config
            .as_ref()
            .unwrap()
            .enable_automatic_punctuation),
        "voxasr-load asks for no punctuation: {sent:?}"
    );
    // Riva has no Finalize.
    let refused = load(&["--finalize-seconds", "1"]).await.unwrap();
    assert!(!refused.status.success());
}
