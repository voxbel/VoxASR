//! The load generator against the server on the fake backend, over real
//! sockets in wall-clock time. These hold what a loaded host cannot move:
//! counts, how calls end, and relations between figures from the same
//! events. The figures themselves are held exact in tests/scripted.rs.

use std::time::Duration;

use voxasr_engine::framing::Framing;
use voxasr_loadgen::{Config, Report, run};
use voxasr_server::{Device, FakeDevice, Floors, Holds, Options, Server, Source, Vad};

async fn against(max_streams: usize, streams: usize, telephony: bool) -> Report {
    ramped(max_streams, streams, telephony, Duration::from_millis(300)).await
}

async fn ramped(max_streams: usize, streams: usize, telephony: bool, ramp: Duration) -> Report {
    configured(max_streams, streams, |c| {
        c.telephony = telephony;
        c.ramp = ramp;
    })
    .await
}

/// `streams` streams of 3 s against a server of `max_streams`, the run's
/// config as `set` leaves it.
async fn configured(max_streams: usize, streams: usize, set: impl FnOnce(&mut Config)) -> Report {
    served(|_| {}, max_streams, streams, set).await
}

/// As `configured`, the server's options as `serve` leaves them.
async fn served(
    serve: impl FnOnce(&mut Options),
    max_streams: usize,
    streams: usize,
    set: impl FnOnce(&mut Config),
) -> Report {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let mut options = Options {
        model: Source::Dir(dir.path().to_owned()),
        cache: dir.path().join("cache"),
        lookaheads: vec![],
        max_streams: Some(max_streams),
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
        drain_timeout: Duration::from_secs(1),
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
    };
    serve(&mut options);
    let server = Server::start(options).await.unwrap();
    // A tone: the fake emits a token on every frame with sound.
    let tone: Vec<f32> = (0..16_000)
        .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
        .collect();
    let mut config = Config {
        listen: voxasr_loadgen::Listen::V1,
        addr: server.addr(),
        query: "model=voxasr-160".into(),
        streams,
        duration: Duration::from_secs(3),
        ramp: Duration::from_millis(300),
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
    let report = run(config).await;
    server.drain().await;
    report
}

#[tokio::test(flavor = "multi_thread")]
async fn streams_at_real_time_report_their_windows_with_a_median_under_one_window() {
    for telephony in [false, true] {
        let r = against(8, 4, telephony).await;
        assert_eq!((r.calls, r.refused, r.broken), (4, 0, 0), "{r:?}");
        // Three seconds at six windows a second, four streams, less the ramp.
        assert!(r.windows > 40, "{r:?}");
        // The server between the load generator and the engine: a session
        // or socket that holds a window's Results to the next window puts the
        // median a window (160 ms) late, past what load moves a median.
        assert!(r.p50_ms < 160.0, "a window's Results a window late: {r:?}");
        assert!(
            r.p50_ms <= r.p95_ms && r.p95_ms <= r.p99_ms && r.p99_ms <= r.max_ms,
            "{r:?}"
        );
        assert!(
            r.emission_p50_ms <= r.emission_p95_ms && r.emission_p95_ms <= r.emission_p99_ms,
            "{r:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn each_stream_sends_the_runs_whole_length_and_the_closes_fall_over_the_ramp() {
    // One stream and no ramp: the windows of a run's length.
    let alone = ramped(16, 1, false, Duration::ZERO).await;
    assert!(
        alone.windows > 15,
        "three seconds at six windows a second: {alone:?}"
    );
    let r = ramped(16, 8, false, Duration::from_millis(1500)).await;
    assert_eq!((r.calls, r.refused, r.broken), (8, 0, 0), "{r:?}");
    assert_eq!(r.due_seconds, 4.5, "{r:?}");
    // The run ends when its last lane does: of eight lanes one starts in the
    // ramp's later half, and stops the run's 3 s after that.
    assert!(r.seconds > 3.75, "{r:?}");
    // Stopped in one instant, a lane sends 3 s less its delay, six windows
    // fewer for each second of it. A window a stream is let off for timing.
    assert!(
        r.windows >= 8 * (alone.windows - 1),
        "{} windows a stream alone: {r:?}",
        alone.windows
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn connects_past_the_slots_are_counted_refused() {
    let r = against(2, 4, false).await;
    assert_eq!(r.calls, 2, "{r:?}");
    assert!(r.refused >= 2, "{r:?}");
    assert_eq!(r.broken, 0, "{r:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn finalizes_at_a_set_rate_are_each_answered_and_timed() {
    let r = configured(8, 4, |c| c.finalize = Some(Duration::from_millis(500))).await;
    assert_eq!((r.calls, r.refused, r.broken), (4, 0, 0), "{r:?}");
    // Four streams of about 3 s, a Finalize every half second on average.
    assert!(r.finalizes >= 8, "{r:?}");
    assert_eq!(r.finalized, r.finalizes, "every Finalize answered: {r:?}");
    assert!(r.finalize_p50_ms > 0.0, "{r:?}");
    assert!(
        r.finalize_p50_ms <= r.finalize_p95_ms && r.finalize_p95_ms <= r.finalize_max_ms,
        "{r:?}"
    );
    // The windows still count as without.
    assert!(r.windows > 40, "{r:?}");
    let none = configured(8, 4, |_| {}).await;
    assert_eq!((none.finalizes, none.finalized), (0, 0), "{none:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_mass_close_stops_its_share_and_times_each_close() {
    let at = 0.3 + 1.5;
    // Half the lanes close at once, half the run after the ramp; the rest run on.
    let half = configured(16, 8, |c| c.mass_close = Some(0.5)).await;
    assert_eq!(
        (half.calls, half.refused, half.broken),
        (8, 0, 0),
        "{half:?}"
    );
    assert_eq!(half.mass_close_at_seconds, at, "{half:?}");
    assert_eq!(half.mass_closes, 4, "{half:?}");
    assert!(half.mass_close_p50_ms > 0.0, "{half:?}");
    assert!(half.mass_close_p95_ms <= half.mass_close_max_ms, "{half:?}");
    assert!(
        half.live_p95_before_ms > 0.0 && half.live_p95_after_ms > 0.0,
        "{half:?}"
    );
    assert!(half.seconds > 3.0, "the rest run on: {half:?}");
    // The drain runs from the instant to the last close; a lane's CloseStream
    // goes with its last chunk, up to a chunk's 20 ms before the instant.
    assert!(
        half.mass_close_drain_ms + 20.1 >= half.mass_close_max_ms,
        "{half:?}"
    );
    assert!(half.live_p95_drain_ms <= half.live_max_drain_ms, "{half:?}");
    // The four lanes that run on emit a window every 160 ms each: the drain
    // holds those of its own length, not the 10 s after's.
    assert!(
        half.live_drain_windows as f64 <= 4.0 * (half.mass_close_drain_ms / 160.0 + 2.0),
        "{half:?}"
    );
    assert_eq!(
        half.live_drain_windows > 0,
        half.live_max_drain_ms > 0.0,
        "{half:?}"
    );
    // Every lane at once: the run ends there.
    let all = configured(16, 8, |c| c.mass_close = Some(1.0)).await;
    assert_eq!(
        (all.calls, all.broken, all.mass_closes),
        (8, 0, 8),
        "{all:?}"
    );
    assert_eq!(
        (all.live_p95_before_ms, all.live_p95_after_ms),
        (0.0, 0.0),
        "{all:?}"
    );
    assert_eq!(all.live_drain_windows, 0, "{all:?}");
    assert!(
        all.mass_close_drain_ms + 20.1 >= all.mass_close_max_ms,
        "{all:?}"
    );
    let none = configured(16, 8, |_| {}).await;
    assert_eq!(
        (none.mass_closes, none.mass_close_at_seconds),
        (0, 0.0),
        "{none:?}"
    );
    assert_eq!(none.mass_close_drain_ms, 0.0, "{none:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn broken_calls_are_counted_by_how_the_server_closed_them() {
    // An idle timeout under the 20 ms between a call's chunks: the server
    // closes every call, and each lane calls again until the run ends.
    let r = served(|o| o.idle_timeout = Duration::from_millis(5), 8, 4, |_| {}).await;
    assert!(r.broken > 4, "{r:?}");
    assert_eq!(r.broken_by.values().sum::<usize>(), r.broken, "{r:?}");
    assert!(
        r.broken_by.keys().all(|k| k.starts_with("1011 NET-0001")),
        "{r:?}"
    );
}

/// The capacity load with `/v2`: calls stream to `/v2/listen` with Flux's query, and a
/// `CloseStream` there closes with no status, which is a call ending as it should. Each word a `TurnInfo`
/// carries first has its latency from the audio to its end, and its emission from its start, which is no
/// sooner.
#[tokio::test(flavor = "multi_thread")]
async fn calls_on_v2_stream_and_close_as_flux_does() {
    let r = served(
        |o| o.turns.vad = Some(Vad::Level),
        8,
        4,
        |c| {
            c.listen = voxasr_loadgen::Listen::V2;
            c.query = "eot_threshold=0.7".into();
        },
    )
    .await;
    assert_eq!((r.calls, r.refused, r.broken), (4, 0, 0), "{r:?}");
    assert!(r.windows > 0, "no word's latency: {r:?}");
    assert!(
        r.p50_ms > 0.0 && r.p95_ms < 1_000.0 && r.emission_p50_ms >= r.p50_ms,
        "{r:?}"
    );
}
