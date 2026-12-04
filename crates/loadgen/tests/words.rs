//! The `/v1` lane's word figures, exact, as tests/scripted.rs holds its
//! window figures: on a paused clock, over in-memory streams, against a
//! scripted Deepgram server whose interims show each word a set time after
//! the audio to its end came, and whose finals carry the words' times.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use tokio::io::DuplexStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use voxasr_engine::framing::Framing;
use voxasr_loadgen::{Config, Report, run_over};

const RATE: usize = 16_000;
/// Word `i` ends `(i + 1) * WORD_MS` into the stream's audio.
const WORD_MS: usize = 200;
/// An interim shows a word this long after its end's audio came.
const INTERIM: Duration = Duration::from_millis(30);
/// A segment's final comes this long after its last interim.
const FINAL_AFTER: Duration = Duration::from_millis(50);
const SEGMENT: usize = 4;

fn results(words: std::ops::Range<usize>, is_final: bool) -> Message {
    let transcript = words
        .clone()
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let words: Vec<_> = words
        .map(|i| {
            serde_json::json!({
                "word": format!("w{i}"),
                "start": (i * WORD_MS) as f64 / 1000.0,
                "end": ((i + 1) * WORD_MS) as f64 / 1000.0,
            })
        })
        .collect();
    Message::Text(
        serde_json::json!({
            "type": "Results",
            "start": 0.0,
            "is_final": is_final,
            "from_finalize": false,
            "channel": {"alternatives": [{"transcript": transcript, "words": words}]},
        })
        .to_string()
        .into(),
    )
}

/// One call's server. With `cut`, each segment's final leaves out its last
/// word, which opens the next segment, as VoxASR's cut of a long segment
/// does. Each binary message's length goes to `sizes`.
async fn serve(io: DuplexStream, cut: bool, sizes: Arc<Mutex<Vec<Vec<usize>>>>) {
    let Ok(ws) = tokio_tungstenite::accept_async(io).await else {
        return;
    };
    let index = {
        let mut s = sizes.lock().unwrap();
        s.push(Vec::new());
        s.len() - 1
    };
    let (mut tx, mut rx) = ws.split();
    let (out, mut outs) = tokio::sync::mpsc::unbounded_channel::<Message>();
    let writer = tokio::spawn(async move {
        while let Some(m) = outs.recv().await {
            let close = matches!(m, Message::Close(_));
            if tx.send(m).await.is_err() || close {
                break;
            }
        }
    });
    let later = |after: Duration, m: Message| {
        let out = out.clone();
        tokio::spawn(async move {
            tokio::time::sleep(after).await;
            let _ = out.send(m);
        });
    };
    let (mut samples, mut shown, mut open) = (0usize, 0usize, 0usize);
    while let Some(Ok(m)) = rx.next().await {
        match m {
            Message::Binary(b) => {
                sizes.lock().unwrap()[index].push(b.len());
                samples += b.len() / 2;
            }
            Message::Text(t) if t.contains("\"CloseStream\"") => {
                if open < shown {
                    later(FINAL_AFTER, results(open..shown, true));
                }
                let normal = CloseFrame {
                    code: CloseCode::Normal,
                    reason: "".into(),
                };
                later(FINAL_AFTER * 2, Message::Close(Some(normal)));
                break;
            }
            _ => {}
        }
        while samples >= (shown + 1) * WORD_MS * RATE / 1000 {
            shown += 1;
            later(INTERIM, results(open..shown, false));
            if shown - open == SEGMENT {
                let carried = if cut { shown - 1 } else { shown };
                later(INTERIM + FINAL_AFTER, results(open..carried, true));
                open = carried;
            }
        }
    }
    drop(out);
    let _ = writer.await;
}

/// `streams` streams of 3 s with no ramp, the config as `set` leaves it;
/// each call's message lengths.
async fn scripted(
    streams: usize,
    cut: bool,
    set: impl FnOnce(&mut Config),
) -> (Report, Vec<Vec<usize>>) {
    let tone: Vec<f32> = (0..16_000)
        .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
        .collect();
    let mut config = Config {
        listen: voxasr_loadgen::Listen::V1,
        addr: "127.0.0.1:1".parse().unwrap(),
        query: "model=voxasr-160".into(),
        streams,
        duration: Duration::from_secs(3),
        ramp: Duration::ZERO,
        churn: None,
        finalize: None,
        mass_close: None,
        clips: vec![tone],
        telephony: false,
        chunk: Duration::from_millis(20),
        riva: Default::default(),
        framing: Framing::new(25, 25, 16, 2).unwrap(),
        hop: 160,
        win: 400,
        seed: 7,
    };
    set(&mut config);
    let sizes: Arc<Mutex<Vec<Vec<usize>>>> = Arc::default();
    let theirs = sizes.clone();
    let report = run_over(config, move || {
        let (ours, server) = tokio::io::duplex(1 << 16);
        tokio::spawn(serve(server, cut, theirs.clone()));
        std::future::ready(Ok(ours))
    })
    .await;
    let sizes = sizes.lock().unwrap().clone();
    (report, sizes)
}

/// Each word's latency is the script's answer: its first showing, an
/// interim, from the send of the chunk holding its end, the final's time for
/// it, though the final comes later. A cut segment's last word, shown in its
/// interims and carried by the next segment's final, keeps its first showing.
#[tokio::test(start_paused = true)]
async fn a_words_latency_runs_from_the_send_of_its_end_to_its_first_showing() {
    for cut in [false, true] {
        let (r, _) = scripted(2, cut, |_| {}).await;
        assert_eq!((r.calls, r.broken), (2, 0), "cut {cut}: {r:?}");
        // Three seconds at a word each 200 ms, two streams.
        assert_eq!(r.words, 30, "cut {cut}: {r:?}");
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
    }
}

#[tokio::test(start_paused = true)]
async fn each_message_carries_a_chunks_audio_one_a_chunks_time_apart() {
    for (ms, bytes, messages) in [(20, 640, 150), (160, 5120, 19)] {
        let (r, sizes) = scripted(1, false, |c| c.chunk = Duration::from_millis(ms)).await;
        assert_eq!((r.calls, r.broken), (1, 0), "{ms} ms: {r:?}");
        assert_eq!(sizes, vec![vec![bytes; messages]], "{ms} ms chunks");
    }
}
