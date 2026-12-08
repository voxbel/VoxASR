//! The isolator behind the engine's `Isolate` against the batch as `voxasr-cuda-check isolator-batch --sixteen
//! --graphs` runs it (src/isolator/check_batch.rs): the same model, pin, options and pushes give the same bits.

use std::path::PathBuf;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use voxasr_backend_cuda::isolator::batch::bucket;
use voxasr_backend_cuda::isolator::isolate::{self, DELAY16, Isolator, options};
use voxasr_backend_cuda::isolator::model::{Batch, Model, TICK16};
use voxasr_backend_cuda::isolator::run::Dev;
use voxasr_backend_cuda::isolator::weights::{Checkpoint, Weights};
use voxasr_engine::isolate::{Chunk, Isolate};

use super::{Lcg, device};

/// `VOXASR_ISOLATOR_CHECKPOINT`: the realtime checkpoint.
fn checkpoint() -> PathBuf {
    PathBuf::from(
        std::env::var("VOXASR_ISOLATOR_CHECKPOINT")
            .expect("VOXASR_ISOLATOR_CHECKPOINT: the realtime checkpoint"),
    )
}

/// A stream of the schedule: its 16 kHz input, the tick it joins and the tick it leaves, if it leaves before its
/// input ends.
#[derive(Clone)]
struct Planned {
    input: Vec<f32>,
    join: usize,
    leave: Option<usize>,
}

/// Noise under a few tones, louder in bursts, as stand-in speech: the comparison is of bits, not of quality.
fn audio(rng: &mut Lcg, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let burst = if (i / 4_000) % 3 == 0 { 0.6 } else { 0.1 };
            let noise = (rng.next() as f32 / u32::MAX as f32 - 0.5) * 0.05;
            burst
                * ((2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.3
                    + (2.0 * std::f32::consts::PI * 1_330.0 * t).sin() * 0.1)
                + noise
        })
        .collect()
}

/// Eight streams of `seconds` and a little more each, the eighth joining on tick `last`, one leaving on tick 90.
fn schedule(seconds: usize, last: usize) -> Vec<Planned> {
    let mut rng = Lcg(5);
    (0..8)
        .map(|i| Planned {
            input: audio(&mut rng, 16_000 * seconds + 1_000 * i),
            join: [0, 0, 3, 7, 7, 12, 20, last][i],
            leave: (i == 4).then_some(90),
        })
        .collect()
}

/// isolator-batch's loop at 16 kHz from graphs, a model pinned for `capacity` streams: each stream pushes a
/// tick's samples a tick from its join until its input ends or its leave, then leaves after that tick. Each
/// stream's release.
fn reference(ctx: &Arc<CudaContext>, capacity: usize, plans: &[Planned]) -> Vec<Vec<f32>> {
    let weights = Weights::of(&Checkpoint::open(&checkpoint()).unwrap());
    let module = voxasr_backend_cuda::module(
        ctx,
        "isolator.cu",
        "",
        voxasr_backend_cuda::ISOLATOR_CU,
        None,
    )
    .unwrap();
    let model = Model::new(
        Dev::new(ctx.new_stream().unwrap(), &module).unwrap(),
        &weights,
        options(),
        capacity,
    )
    .unwrap();
    let mut batch = Batch::new(&model, capacity).unwrap();
    batch.graphed();
    batch.sixteen(&model).unwrap();
    let mut rows: Vec<Option<usize>> = vec![None; plans.len()];
    let mut done = vec![false; plans.len()];
    let mut pushed = vec![0; plans.len()];
    let mut released = vec![Vec::new(); plans.len()];
    let mut tick = 0;
    while done.iter().any(|d| !d) {
        for (i, p) in plans.iter().enumerate() {
            if p.join == tick && rows[i].is_none() && !done[i] {
                rows[i] = Some(batch.join(&model).unwrap());
            }
        }
        let (mut pushes, mut who) = (Vec::new(), Vec::new());
        for (i, p) in plans.iter().enumerate() {
            let Some(row) = rows[i] else { continue };
            if pushed[i] >= p.input.len() || p.leave.is_some_and(|l| tick >= l) {
                continue;
            }
            let end = (pushed[i] + TICK16).min(p.input.len());
            pushes.push((row, &p.input[pushed[i]..end]));
            who.push(i);
            pushed[i] = end;
        }
        if !pushes.is_empty() {
            for (k, o) in who.iter().zip(batch.tick(&model, &pushes).unwrap()) {
                released[*k].extend(o);
            }
        }
        for (i, p) in plans.iter().enumerate() {
            let Some(row) = rows[i] else { continue };
            if pushed[i] >= p.input.len() || p.leave.is_some_and(|l| tick + 1 >= l) {
                batch.leave(row).unwrap();
                rows[i] = None;
                done[i] = true;
            }
        }
        tick += 1;
    }
    released
}

/// The same schedule through the trait, as the engine's isolator thread drives it: a stream is opened on its
/// join tick, hands `hand(i, tick)` samples a tick (its input's next, until it ends or its leave), and is named
/// ended on the tick after the isolator has pushed its last sample. On a tick it holds `capacity` streams, one
/// more is refused. Each stream's release, and the most any stream handing a tick's samples a tick lagged.
fn through_trait(
    ctx: &Arc<CudaContext>,
    capacity: usize,
    plans: &[Planned],
    hand: impl Fn(usize, usize) -> usize,
) -> (Vec<Vec<f32>>, usize) {
    let iso = Isolator::open(&checkpoint(), ctx, options(), capacity).unwrap();
    let (released, lag, _) = serve(iso, capacity, plans, hand);
    (released, lag)
}

/// `through_trait` on a given isolator, which it returns.
fn serve(
    mut iso: Isolator,
    capacity: usize,
    plans: &[Planned],
    hand: impl Fn(usize, usize) -> usize,
) -> (Vec<Vec<f32>>, usize, Isolator) {
    let n = plans.len();
    let (mut handed, mut queued, mut released) = (vec![0; n], vec![0; n], vec![Vec::new(); n]);
    let (mut open, mut ended, mut done) = (vec![false; n], Vec::new(), vec![false; n]);
    let mut lag = 0;
    let mut tick = 0;
    while done.iter().any(|d| !d) {
        iso.end(&ended);
        ended.clear();
        let mut new = Vec::new();
        for (i, p) in plans.iter().enumerate() {
            if p.join == tick && !open[i] && !done[i] {
                assert!(iso.open(i as u64), "stream {i} refused");
                open[i] = true;
            }
            if !open[i] {
                continue;
            }
            if open.iter().filter(|&&o| o).count() == capacity {
                assert!(
                    !iso.open(u64::MAX),
                    "tick {tick}: a stream past the capacity taken"
                );
            }
            let last = p
                .leave
                .map_or(p.input.len(), |l| p.input.len().min(TICK16 * (l - p.join)));
            let end = (handed[i] + hand(i, tick)).min(last);
            if end > handed[i] {
                new.push(Chunk {
                    stream: i as u64,
                    samples: p.input[handed[i]..end].to_vec(),
                });
                queued[i] += end - handed[i];
                handed[i] = end;
            }
        }
        let out = iso.isolate(&new).unwrap();
        for c in out {
            released[c.stream as usize].extend(c.samples);
        }
        for (i, p) in plans.iter().enumerate() {
            if !open[i] {
                continue;
            }
            queued[i] -= queued[i].min(TICK16);
            let last = p
                .leave
                .map_or(p.input.len(), |l| p.input.len().min(TICK16 * (l - p.join)));
            if handed[i] == last && queued[i] == 0 {
                ended.push(i as u64);
                open[i] = false;
                done[i] = true;
            } else if hand(i, tick) == TICK16 {
                lag = lag.max(handed[i] - released[i].len());
            }
        }
        tick += 1;
    }
    iso.end(&ended);
    assert_eq!(iso.held(), 0);
    (released, lag, iso)
}

/// Each stream's release equals the batch run's bit for bit over the samples both released, and ends at most one
/// step of 4 frames (2 ticks' samples) from it: a stream whose last push falls on the other parity from the batch
/// run's ends before or after its last step.
fn same_bits_to_its_end(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(!w.is_empty(), "stream {i} released nothing");
        let n = g.len().min(w.len());
        if let Some(k) = (0..n).find(|&k| g[k].to_bits() != w[k].to_bits()) {
            panic!("stream {i} {what}: sample {k} of {n} differs from the batch run's");
        }
        assert!(
            g.len().abs_diff(w.len()) <= 2 * TICK16,
            "stream {i} {what}: {} samples through the trait, {} through the batch",
            g.len(),
            w.len()
        );
    }
}

fn same_bits(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(!w.is_empty(), "stream {i} released nothing");
        assert!(
            g.len() == w.len() && g.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()),
            "stream {i} {what}: {} samples through the trait, {} through the batch",
            g.len(),
            w.len()
        );
    }
}

/// Every stream's release through the trait equals isolator-batch's on the same schedule, bit for bit; a stream
/// handing 640 samples on every second tick releases what it releases at a tick's a tick; and a real-time
/// stream's lag never passes the delay the type states.
#[test]
fn the_isolator_through_the_trait_releases_what_the_batch_run_releases() {
    let (ctx, _stream) = device();
    let plans = schedule(3, 30);
    let want = reference(&ctx, 8, &plans);
    let steady = |_: usize, _: usize| TICK16;
    let (got, lag) = through_trait(&ctx, 8, &plans, steady);
    same_bits(&got, &want, "at real time");
    assert!(lag <= DELAY16, "a lag of {lag} samples, past {DELAY16}");
    eprintln!("the most a real-time stream lagged: {lag} samples of {DELAY16}");
    let join = plans[2].join;
    let bursty = |i: usize, tick: usize| match (i, (tick - join.min(tick)) % 2) {
        (2, 0) => 2 * TICK16,
        (2, _) => 0,
        _ => TICK16,
    };
    let (burst, _) = through_trait(&ctx, 8, &plans, bursty);
    same_bits(&burst, &want, "beside a stream handing 640 a second tick");
}

/// A client's message that comes a tick late leaves its stream nothing waiting on that tick: it is stepped on
/// what it has, then catches up, and releases what isolator-batch releases at a tick's samples a tick. One gap on a
/// tick of each parity, so one falls on the stream's step tick at 4 frames a step.
#[test]
fn a_stream_with_nothing_waiting_on_its_step_tick_is_still_stepped() {
    let (ctx, _stream) = device();
    let plans = schedule(3, 30);
    let want = reference(&ctx, 8, &plans);
    let join = plans[2].join;
    let late = |i: usize, tick: usize| match (i, tick.saturating_sub(join)) {
        (2, 10 | 21) => 0,
        (2, 11 | 22) => 2 * TICK16,
        _ => TICK16,
    };
    let (got, _) = through_trait(&ctx, 8, &plans, late);
    same_bits_to_its_end(&got, &want, "with two late messages");
}

/// Seven rows for eight streams: the eighth joins after the stream leaving on tick 90 has ended, on its freed
/// row, and releases what isolator-batch releases; a stream past the seven is refused while they are held.
#[test]
fn an_ended_streams_row_takes_the_next_stream() {
    let (ctx, _stream) = device();
    let plans = schedule(3, 95);
    let want = reference(&ctx, 7, &plans);
    let (got, _) = through_trait(&ctx, 7, &plans, |_, _| TICK16);
    same_bits(&got, &want, "on seven rows");
}

/// The curve times each count at the 99th percentile of its ticks with every row in a crossfade (a key whose
/// lanes' bucket passes its members') and leaves every row free: the capacity's streams open after it, and one more does not.
#[test]
fn the_curve_times_each_count_in_a_crossfade_and_leaves_every_row_free() {
    let (ctx, _stream) = device();
    let capacity = 8;
    let mut iso = Isolator::open(&checkpoint(), &ctx, options(), capacity).unwrap();
    let t = std::time::Instant::now();
    let times = iso.curve(&[1, 4, 8]).unwrap();
    eprintln!(
        "the curve at 1, 4 and 8 streams: {times:?}, in {:?}",
        t.elapsed()
    );
    assert_eq!(times.len(), 3);
    assert!(times.iter().all(|t| !t.is_zero()), "{times:?}");
    let captured = iso.captured();
    assert!(
        captured.iter().any(|&(_, members, lanes)| lanes > members),
        "no crossfade timed: {captured:?}"
    );
    assert_eq!(iso.held(), 0);
    assert!((0..capacity as u64).all(|s| iso.open(s)));
    assert!(!iso.open(99));
    assert!(iso.curve(&[1]).is_err(), "timed with streams open");
}

/// A context with cudarc's event tracking on, as a fresh one has, would record events into the isolator's graph
/// captures and invalidate them: the isolator refuses it at open, before any capture, and opens on the context
/// `isolate::context` makes for it.
#[test]
fn an_isolator_on_a_context_that_tracks_events_is_refused_at_open() {
    let tracking = CudaContext::new(0).unwrap();
    assert!(tracking.is_event_tracking());
    let err = Isolator::open(&checkpoint(), &tracking, options(), 8)
        .err()
        .expect("refused at open")
        .to_string();
    assert!(err.contains("event tracking"), "{err}");
    let ctx = isolate::context(0).unwrap();
    let mut iso = Isolator::open(&checkpoint(), &ctx, options(), 8).unwrap();
    iso.warm(&[1, 8]).unwrap();
}

/// A checkpoint with one byte changed is refused, naming the file.
#[test]
fn a_changed_checkpoint_is_refused_naming_it() {
    let (ctx, _stream) = device();
    let mut bytes = std::fs::read(checkpoint()).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("changed.safetensors");
    std::fs::write(&path, &bytes).unwrap();
    let err = Isolator::open(&path, &ctx, options(), 1)
        .err()
        .expect("a changed checkpoint refused")
        .to_string();
    assert!(err.contains(&path.display().to_string()), "{err}");
}

/// After `warm` at each members' bucket up to the capacity, serving captures no graph: not at any batch size,
/// nor once streams are in a crossfade (a key whose lanes' bucket passes its members', which the same schedule
/// unwarmed shows it reaches). Warming joins no stream.
#[test]
fn after_warming_serving_captures_nothing() {
    let (ctx, _stream) = device();
    let capacity = 8;
    // Seven seconds: past frame 400, where each stream's first crossfade starts.
    let plans = schedule(7, 30);
    let cold = Isolator::open(&checkpoint(), &ctx, options(), capacity).unwrap();
    let (_, _, cold) = serve(cold, capacity, &plans, |_, _| TICK16);
    let served = cold.captured();
    assert!(
        served.iter().any(|&(_, members, lanes)| lanes > members),
        "the schedule reached no crossfade: {served:?}"
    );
    drop(cold);
    let mut iso = Isolator::open(&checkpoint(), &ctx, options(), capacity).unwrap();
    let mut sizes: Vec<usize> = (1..=capacity).map(|n| bucket(n, capacity)).collect();
    sizes.dedup();
    let t = std::time::Instant::now();
    iso.warm(&sizes).unwrap();
    let warmed = iso.captured();
    eprintln!(
        "warming captured {} graphs in {:?}",
        warmed.len(),
        t.elapsed()
    );
    assert_eq!(iso.held(), 0);
    for key in &served {
        assert!(
            warmed.contains(key),
            "{key:?} served but not warmed: {warmed:?}"
        );
    }
    let (_, _, iso) = serve(iso, capacity, &plans, |_, _| TICK16);
    assert_eq!(iso.captured(), warmed, "serving captured after warming");
}

/// A detector that keeps every frame it hears and hears silence.
#[derive(Clone, Default)]
struct Ear(Arc<std::sync::Mutex<Vec<voxasr_engine::voice::Frame>>>);

impl voxasr_engine::voice::Vad for Ear {
    fn speech(&mut self, frames: &[voxasr_engine::voice::Frame]) -> Vec<f32> {
        self.0.lock().unwrap().extend_from_slice(frames);
        vec![0.0; frames.len()]
    }

    fn forget(&mut self, _: &[u64]) {}
}

impl Ear {
    fn of(&self, stream: u64) -> Vec<f32> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .filter(|f| f.stream == stream)
            .flat_map(|f| f.audio.clone())
            .collect()
    }
}

/// The isolator, with the ended streams it is told of kept.
struct Told {
    inner: Isolator,
    ended: Arc<std::sync::Mutex<Vec<u64>>>,
}

impl Isolate for Told {
    fn delay(&self) -> usize {
        self.inner.delay()
    }
    fn open(&mut self, stream: u64) -> bool {
        self.inner.open(stream)
    }
    fn end(&mut self, streams: &[u64]) {
        self.ended.lock().unwrap().extend_from_slice(streams);
        self.inner.end(streams);
    }
    fn isolate(&mut self, new: &[Chunk]) -> Result<Vec<Chunk>, String> {
        self.inner.isolate(new)
    }
}

/// A sample as `Listening` keeps it and the detector hears it.
fn as_heard(x: f32) -> f32 {
    f32::from((x * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16) / 32_768.0
}

/// An engine on the fake recogniser with the isolator: three real-time isolated streams, one finishing
/// mid-stream, and one at twice real time. Each real-time stream's detector frames are isolator-batch's release
/// of its client audio as `Listening` keeps it, cut into whole frames, the one with a finish too; the fast one
/// falls back, its row freed once, and its ring holds the client's count.
#[test]
fn through_the_engine_the_detector_hears_the_batch_runs_release() {
    use std::time::Duration;
    use voxasr_engine::backend::{BackendSpec, GroupSpec};
    use voxasr_engine::clock::{Clock, ManualClock};
    use voxasr_engine::engine::{Config, Engine, Input, StreamConfig};
    use voxasr_engine::fake::{Fake, Script};
    use voxasr_engine::features;
    use voxasr_engine::framing::Framing;
    use voxasr_engine::scorer::{Ask, Scorer};
    use voxasr_engine::text::Text;

    #[derive(Clone, Default)]
    struct Asked(Arc<std::sync::Mutex<Vec<Ask>>>);
    impl Scorer for Asked {
        fn score(&mut self, asked: &[Ask]) -> Vec<f32> {
            self.0.lock().unwrap().extend_from_slice(asked);
            vec![0.0; asked.len()]
        }
    }

    let (ctx, _stream) = device();
    let mut rng = Lcg(11);
    let steady: Vec<Vec<f32>> = (0..3)
        .map(|i| audio(&mut rng, 16_000 * 4 + 700 * i))
        .collect();
    let fast = audio(&mut rng, 16_000 * 6);
    let finish_at = 100;
    let want = reference(
        &ctx,
        4,
        &steady
            .iter()
            .map(|a| Planned {
                input: a.clone(),
                join: 0,
                leave: None,
            })
            .collect::<Vec<_>>(),
    );

    let cfg = features::Config {
        n_fft: 512,
        win_length: 400,
        hop_length: 160,
        n_mels: 128,
        preemph: 0.97,
        log_guard: 5.960_464_5e-8,
    };
    let pieces = (0..1025).map(|i| format!("\u{2581}w{i}")).collect();
    let text = Text::new(pieces, &[".".into()]).unwrap();
    let mut config = Config::new(cfg, vec![0.0; 128 * 257], text);
    config.max_streams = 8;
    let spec = BackendSpec {
        rows: 11,
        max_span: 64,
        by_index: false,
        n_mels: 128,
        blank: 1024,
        symbols: 3,
        prompts: 0,
        groups: vec![GroupSpec {
            lookahead_ms: 160,
            framing: Framing::new(25, 25, 16, 2).unwrap(),
            max_step_rows: None,
        }],
    };
    let clock = Arc::new(ManualClock::new());
    let (mut engine, handle) =
        Engine::new(config, Fake::new(spec, Script::Hashed), clock.clone()).unwrap();
    let ear = Ear::default();
    let asked = Asked::default();
    let ended = Arc::new(std::sync::Mutex::new(Vec::new()));
    engine.set_vad(Box::new(ear.clone()));
    engine.set_scorer(Box::new(asked.clone()));
    engine.set_isolator(Box::new(Told {
        inner: Isolator::open(&checkpoint(), &ctx, options(), 4).unwrap(),
        ended: ended.clone(),
    }));
    let open = || {
        handle
            .open(StreamConfig {
                lookahead_ms: 160,
                endpointing_ms: None,
                background: false,
                turn_audio: true,
                isolate: true,
                word_hold_windows: 0,
                prompt: None,
            })
            .unwrap()
    };
    let mut sessions: Vec<_> = (0..4).map(|_| open()).collect();
    let ticks = 300;
    for t in 0..ticks {
        for (i, a) in steady.iter().enumerate() {
            let chunk = a
                .get(TICK16 * t..(TICK16 * (t + 1)).min(a.len()))
                .unwrap_or(&[]);
            if !chunk.is_empty() {
                let input = if i == 1 && t == finish_at {
                    Input::Finish {
                        tail: chunk.to_vec(),
                    }
                } else {
                    Input::Audio(chunk.to_vec())
                };
                sessions[i].input.try_send((clock.now(), input)).unwrap();
            }
        }
        let chunk = fast
            .get(2 * TICK16 * t..(2 * TICK16 * (t + 1)).min(fast.len()))
            .unwrap_or(&[]);
        if !chunk.is_empty() {
            sessions[3]
                .input
                .try_send((clock.now(), Input::Audio(chunk.to_vec())))
                .unwrap();
        }
        if t == ticks - 20 {
            sessions[3]
                .input
                .try_send((
                    clock.now(),
                    Input::Score {
                        id: 1,
                        pause_ms: 0,
                        from: 0,
                    },
                ))
                .unwrap();
        }
        engine.tick();
        clock.advance(Duration::from_millis(20));
        // A stream whose events go unread is ended.
        for s in &mut sessions {
            while s.events.try_recv().is_ok() {}
        }
    }
    for (i, (s, w)) in sessions.iter().zip(&want).enumerate() {
        let heard = ear.of(s.id);
        let kept: Vec<f32> = w.iter().map(|&x| as_heard(x)).collect();
        let whole = kept.len() / voxasr_engine::voice::FRAME * voxasr_engine::voice::FRAME;
        // Stepped every tick while it is open, a stream also releases frames its last audio made computable after
        // its last push, which the batch run, ending with that push, never steps.
        assert!(
            heard.len() >= whole && heard.len() - whole <= 2 * TICK16,
            "stream {i}: {} samples heard of the batch run's {whole}",
            heard.len()
        );
        assert!(
            heard
                .iter()
                .zip(&kept)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "stream {i}'s frames are not the batch run's release"
        );
    }
    let fast_id = sessions[3].id;
    assert_eq!(
        ended
            .lock()
            .unwrap()
            .iter()
            .filter(|&&id| id == fast_id)
            .count(),
        1
    );
    let asks = asked.0.lock().unwrap().clone();
    let ask = asks
        .iter()
        .find(|a| a.stream == fast_id)
        .expect("the fast stream's ask");
    assert_eq!(ask.audio.len(), fast.len());
}
