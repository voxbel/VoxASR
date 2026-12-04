//! The load generator's figures, exact: on a paused clock, over in-memory
//! streams, against a scripted Deepgram server that answers each window,
//! each Finalize and each CloseStream a set time after what completes it.
//! Virtual time moves only when every task waits on a timer, so no host
//! load reaches a figure (a paused clock over loopback TCP runs ahead of
//! the sockets, so these stay off TCP).

use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use tokio::io::DuplexStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::CloseFrame;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use voxasr_engine::framing::Framing;
use voxasr_loadgen::{Config, Report, run_over};

const HOP: usize = 160;
const WIN: usize = 400;
const RATE: f64 = 16_000.0;

/// How long after its cause the script answers: a window's Results after
/// the audio it needs, a Finalize's after the Finalize, the close after
/// CloseStream.
#[derive(Clone, Copy, Debug)]
struct Script {
    window: Duration,
    finalize: Duration,
    close: Duration,
}

const SCRIPT: Script = Script {
    window: Duration::from_millis(30),
    finalize: Duration::from_millis(40),
    close: Duration::from_millis(100),
};

fn framing() -> Framing {
    Framing::new(25, 25, 16, 2).unwrap()
}

/// Window `k`'s Results: one word ending where its last feature frame's hop
/// ends, which the load generator maps back to window `k`. The time is the
/// client's audio, as the server reports it: each finish's padding before it
/// taken out, and a time inside a padding at its start.
fn results(f: &Framing, k: usize, pads: &[(usize, usize)]) -> Message {
    let stream = (HOP * f.end(k)) as f64 - HOP as f64 / 2.0;
    let end = pads.iter().fold(stream, |end, &(at, samples)| {
        end - (stream - at as f64).clamp(0.0, samples as f64)
    });
    Message::Text(
        serde_json::json!({
            "type": "Results",
            "start": 0.0,
            "from_finalize": false,
            "channel": {"alternatives": [{"words": [{"end": end / RATE}]}]},
        })
        .to_string()
        .into(),
    )
}

fn finalized() -> Message {
    Message::Text(
        serde_json::json!({
            "type": "Results",
            "from_finalize": true,
            "channel": {"alternatives": [{"words": []}]},
        })
        .to_string()
        .into(),
    )
}

/// One call's server: each window's Results once the call has sent the
/// samples it needs, then the script's answers. A Finalize pads the stream
/// as the engine does (`Paddings`' rule): zeros to the end of the last window a
/// close would run.
async fn serve(io: DuplexStream, script: Script) {
    let Ok(ws) = tokio_tungstenite::accept_async(io).await else {
        return;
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
    let f = framing();
    let (mut samples, mut next) = (0usize, 0usize);
    let mut pads: Vec<(usize, usize)> = Vec::new();
    while let Some(Ok(m)) = rx.next().await {
        let more = match m {
            Message::Binary(b) => b.len() / 2,
            Message::Text(t) if t.contains("\"Finalize\"") => {
                let until = f.windows_to_close(f.cut(samples, HOP)).max(next);
                let pad = until.checked_sub(1).map_or(0, |last| {
                    f.samples_for(last, HOP, WIN).saturating_sub(samples)
                });
                pads.push((samples, pad));
                later(script.finalize, finalized());
                pad
            }
            Message::Text(t) if t.contains("\"CloseStream\"") => {
                let normal = CloseFrame {
                    code: CloseCode::Normal,
                    reason: "".into(),
                };
                later(script.close, Message::Close(Some(normal)));
                break;
            }
            _ => 0,
        };
        samples += more;
        while samples >= f.samples_for(next, HOP, WIN) {
            later(script.window, results(&f, next, &pads));
            next += 1;
        }
    }
    drop(out);
    let _ = writer.await;
}

/// `streams` streams of 3 s with no ramp against `script`, the config as
/// `set` leaves it.
async fn scripted(streams: usize, script: Script, set: impl FnOnce(&mut Config)) -> Report {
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
        framing: framing(),
        hop: HOP,
        win: WIN,
        seed: 7,
    };
    set(&mut config);
    run_over(config, move || {
        let (ours, theirs) = tokio::io::duplex(1 << 16);
        tokio::spawn(serve(theirs, script));
        std::future::ready(Ok(ours))
    })
    .await
}

/// A window's latency runs from the send of the chunk that completes its
/// audio, its emission from the chunk holding its first new sample: one
/// shift (160 ms, 8 chunks) earlier, and 12 chunks for the first window,
/// whose first sample is the stream's.
#[tokio::test(start_paused = true)]
async fn a_windows_latency_and_emission_are_the_scripts_answer_from_their_samples() {
    let r = scripted(4, SCRIPT, |_| {}).await;
    assert_eq!((r.calls, r.refused, r.broken), (4, 0, 0), "{r:?}");
    // 150 chunks a stream: windows 0 to 17, whose last chunk is 12 + 8k.
    assert_eq!(r.windows, 4 * 18, "{r:?}");
    assert_eq!(
        (r.p50_ms, r.p95_ms, r.p99_ms, r.max_ms),
        (30.0, 30.0, 30.0, 30.0),
        "{r:?}"
    );
    assert_eq!(
        (r.p95_after_ramp_ms, r.p95_last_quarter_ms),
        (30.0, 30.0),
        "{r:?}"
    );
    assert_eq!(
        (r.emission_p50_ms, r.emission_p95_ms, r.emission_p99_ms),
        (190.0, 190.0, 270.0),
        "{r:?}"
    );
}

/// Each Finalize's wait runs from its send to the Results answering it.
#[tokio::test(start_paused = true)]
async fn a_finalizes_wait_is_the_scripts_answer() {
    let r = scripted(4, SCRIPT, |c| c.finalize = Some(Duration::from_millis(500))).await;
    assert_eq!((r.calls, r.refused, r.broken), (4, 0, 0), "{r:?}");
    assert!(r.finalizes >= 8, "{r:?}");
    assert_eq!(r.finalized, r.finalizes, "every Finalize answered: {r:?}");
    assert_eq!(
        (r.finalize_p50_ms, r.finalize_p95_ms, r.finalize_max_ms),
        (40.0, 40.0, 40.0),
        "{r:?}"
    );
    // Every window's latency is the script's, a window the padding
    // completes counted from its Finalize; and the windows count as without,
    // a finish's last window, part audio and part padding, adding at most one.
    assert_eq!((r.p50_ms, r.max_ms), (30.0, 30.0), "{r:?}");
    assert!(
        (4 * 18..=4 * 18 + r.finalizes).contains(&r.windows),
        "{r:?}"
    );
}

/// The mass close falls half the run after the ramp, 1.5 s in; a closing
/// lane's last chunk goes 20 ms before it, with its CloseStream, so each
/// close takes the script's 100 ms and the drain 80. The four lanes left
/// running have one window each in it, window 8, whose Results comes at
/// 1.55 s.
#[tokio::test(start_paused = true)]
async fn a_mass_closes_closes_and_drain_are_the_scripts_answers() {
    let half = scripted(8, SCRIPT, |c| c.mass_close = Some(0.5)).await;
    assert_eq!(
        (half.calls, half.refused, half.broken),
        (8, 0, 0),
        "{half:?}"
    );
    assert_eq!(
        (half.mass_close_at_seconds, half.mass_closes),
        (1.5, 4),
        "{half:?}"
    );
    assert_eq!(
        (
            half.mass_close_p50_ms,
            half.mass_close_p95_ms,
            half.mass_close_max_ms
        ),
        (100.0, 100.0, 100.0),
        "{half:?}"
    );
    assert_eq!(half.mass_close_drain_ms, 80.0, "{half:?}");
    assert_eq!(
        (
            half.live_drain_windows,
            half.live_p95_drain_ms,
            half.live_max_drain_ms
        ),
        (4, 30.0, 30.0),
        "{half:?}"
    );
    assert_eq!(
        (half.live_p95_before_ms, half.live_p95_after_ms),
        (30.0, 30.0),
        "{half:?}"
    );
    // The rest run their 3 s: the last chunk at 2.98 s, closed 100 ms on.
    assert_eq!(half.seconds, 3.1, "{half:?}");
    let all = scripted(8, SCRIPT, |c| c.mass_close = Some(1.0)).await;
    assert_eq!(
        (all.calls, all.broken, all.mass_closes),
        (8, 0, 8),
        "{all:?}"
    );
    assert_eq!(
        (all.mass_close_max_ms, all.mass_close_drain_ms),
        (100.0, 80.0),
        "{all:?}"
    );
    // Every lane at once: the run ends with the closes, 1.58 s in.
    assert_eq!(all.seconds, 1.6, "{all:?}");
    assert_eq!(
        (all.live_drain_windows, all.live_p95_before_ms),
        (0, 0.0),
        "{all:?}"
    );
}

/// Each lane sends the run's whole length from its start, and the run ends
/// when its last lane's close does: no later than the ramp, the length and
/// the close, less the 20 ms its last chunk went before its end.
#[tokio::test(start_paused = true)]
async fn each_lane_sends_the_runs_length_and_the_run_ends_with_its_last_close() {
    let r = scripted(8, SCRIPT, |c| c.ramp = Duration::from_millis(1500)).await;
    assert_eq!((r.calls, r.refused, r.broken), (8, 0, 0), "{r:?}");
    assert_eq!(r.due_seconds, 4.5, "{r:?}");
    assert_eq!(r.windows, 8 * 18, "{r:?}");
    assert!(
        r.seconds > 3.0 && r.seconds <= 4.5 - 0.02 + 0.1 + 0.05,
        "{r:?}"
    );
    assert_eq!(r.max_ms, 30.0, "{r:?}");
}

/// A call that ends at once, its connection gone before the upgrade, waits
/// before its lane's next: a lane that connects again at once never yields
/// on a paused clock, and each connect holds its memory.
#[tokio::test(start_paused = true)]
async fn a_call_that_ends_at_once_waits_before_its_lanes_next() {
    let connects = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = connects.clone();
    let config = Config {
        listen: voxasr_loadgen::Listen::V1,
        addr: "127.0.0.1:1".parse().unwrap(),
        query: "model=voxasr-160".into(),
        streams: 1,
        duration: Duration::from_secs(3),
        ramp: Duration::ZERO,
        churn: None,
        finalize: None,
        mass_close: None,
        clips: vec![vec![0.0; 16_000]],
        telephony: false,
        chunk: Duration::from_millis(20),
        riva: Default::default(),
        framing: framing(),
        hop: HOP,
        win: WIN,
        seed: 7,
    };
    let r = run_over(config, move || {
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
        ["upgrade failed"],
        "{r:?}"
    );
}
