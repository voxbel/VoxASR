//! The engine with the fake backend. Among its checks: a stream's tokens are the same whether it runs
//! alone, batched, or while others join and leave.

use std::collections::HashSet;

use super::*;
use crate::admission::Curve;
use crate::backend::BackendSpec;
use crate::clock::ManualClock;
use crate::fake::{Fake, Script, StepLog};
use crate::features::tests::{fixture, model_config, nemo_fb};

const TICK: Duration = Duration::from_millis(20);
/// 20 ms at 16 kHz.
const PER_TICK: usize = 320;
const HOP: usize = 160;

/// The prototype's 160 ms export.
fn k2_160() -> Framing {
    Framing::new(25, 25, 16, 2).unwrap()
}

/// NeMo's padded first chunk at 80 ms.
fn nemo_80() -> Framing {
    Framing::new(8, 17, 8, 1).unwrap()
}

/// A piece that is punctuation alone, past every id the fake's scripts draw.
const PERIOD: i32 = 1001;
/// An apostrophe alone, as a contraction split at it ("I" | "'" "m") gives.
const APOSTROPHE: i32 = 1002;
/// A bare word start, as the tokenizer writes the space before " ..." or " -".
const SPACE: i32 = 1003;
/// An opening quote: no letter or digit, and not the test tokenizer's mark.
const QUOTE: i32 = 1004;
/// A language tag (`Text::with_tags`).
const TAG: i32 = 1005;
/// An opening mark, Spanish's `¿`, which keeps the space before it.
const OPEN: i32 = 1006;

fn text() -> Text {
    // Every seventh piece continues a word; 1001 is punctuation alone, 1002
    // an apostrophe alone, 1003 a bare word start and 1004 a quote.
    let pieces = (0..1025)
        .map(|i| {
            if i == PERIOD {
                ".".to_owned()
            } else if i == APOSTROPHE {
                "'".to_owned()
            } else if i == SPACE {
                "\u{2581}".to_owned()
            } else if i == QUOTE {
                "\"".to_owned()
            } else if i == TAG {
                "<de-DE>".to_owned()
            } else if i == OPEN {
                "\u{bf}".to_owned()
            } else if i % 7 == 0 {
                format!("x{i}")
            } else {
                format!("\u{2581}w{i}")
            }
        })
        .collect();
    Text::new(pieces, &[".".into(), "\u{bf}".into()])
        .unwrap()
        .with_tags(&[(TAG as usize, "de-DE".into())])
}

struct Setup {
    groups: Vec<(u32, Framing)>,
    /// Each group's own step cap, by position in `groups`; none past its end.
    group_caps: Vec<usize>,
    script: Script,
    max_streams: usize,
    max_span: usize,
    /// Whether the fake says it takes its members as row indices.
    by_index: bool,
    capacity: Vec<(u32, usize)>,
    event_capacity: usize,
    input_capacity: usize,
    max_backlog: usize,
    max_finishes: usize,
    max_step_runs: usize,
    max_step_rows: usize,
    /// The fake's cost per step and per row.
    cost: Option<(Duration, Duration)>,
    tick: Duration,
    overlap: bool,
    budget: Option<Budget>,
    /// `BackendSpec::prompts` and `Config::prompt`.
    prompts: usize,
    prompt: Option<u32>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            groups: vec![(160, k2_160())],
            group_caps: vec![],
            script: Script::Hashed,
            max_streams: 8,
            max_span: 64,
            by_index: false,
            capacity: vec![],
            event_capacity: 4096,
            input_capacity: 4096,
            max_backlog: 30 * RATE,
            cost: None,
            max_finishes: 4,
            max_step_runs: usize::MAX,
            max_step_rows: usize::MAX,
            tick: TICK,
            overlap: true,
            budget: None,
            prompts: 0,
            prompt: None,
        }
    }
}

struct Rig {
    engine: Engine<Fake>,
    handle: Handle,
    clock: Arc<ManualClock>,
    reports: Vec<Report>,
}

impl Rig {
    fn new(s: Setup) -> Self {
        let clock = Arc::new(ManualClock::new());
        let spec = BackendSpec {
            rows: s.max_streams + 3,
            max_span: s.max_span,
            by_index: s.by_index,
            n_mels: 128,
            blank: 1024,
            symbols: 3,
            prompts: s.prompts,
            groups: s
                .groups
                .iter()
                .enumerate()
                .map(|(i, &(lookahead_ms, framing))| GroupSpec {
                    lookahead_ms,
                    framing,
                    max_step_rows: s.group_caps.get(i).copied(),
                })
                .collect(),
        };
        let mut fake = Fake::new(spec, s.script);
        if let Some((per_step, per_row)) = s.cost {
            fake = fake.with_cost(clock.clone(), per_step, per_row);
        }
        let mut config = Config::new(model_config(), nemo_fb(), text());
        config.max_streams = s.max_streams;
        config.capacity = s.capacity;
        config.event_capacity = s.event_capacity;
        config.input_capacity = s.input_capacity;
        config.max_backlog = s.max_backlog;
        config.max_finishes = s.max_finishes;
        config.max_step_runs = s.max_step_runs;
        config.max_step_rows = s.max_step_rows;
        config.tick = s.tick;
        config.overlap = s.overlap;
        config.budget = s.budget;
        config.prompt = s.prompt;
        let (engine, handle) = Engine::new(config, fake, clock.clone()).unwrap();
        Self {
            engine,
            handle,
            clock,
            reports: Vec::new(),
        }
    }

    /// One tick, then the clock to the next tick's start.
    fn tick(&mut self) {
        let start = self.clock.now();
        self.reports.push(self.engine.tick());
        self.clock
            .advance_to(next_tick(start, TICK, self.clock.now()));
    }

    fn lags(&self) -> Vec<Duration> {
        self.reports
            .iter()
            .flat_map(|r| r.lags.iter().map(|l| l.1))
            .collect()
    }
}

#[derive(Debug, Clone)]
enum Act {
    Audio(Vec<f32>),
    Finish(Vec<f32>),
    Close,
    Endpointing(Option<u32>),
    Prompt(Option<u32>),
    Score { id: u64, pause_ms: u32, from: u64 },
}

/// One stream: when it opens, and what it sends on which tick after that.
#[derive(Debug, Clone)]
struct Plan {
    start: usize,
    lookahead_ms: u32,
    endpointing_ms: Option<u32>,
    background: bool,
    turn_audio: bool,
    /// `StreamConfig::word_hold_windows`.
    word_hold: usize,
    prompt: Option<u32>,
    /// `StreamConfig::isolate`.
    isolate: bool,
    acts: Vec<(usize, Act)>,
}

impl Plan {
    fn new(lookahead_ms: u32, endpointing_ms: Option<u32>) -> Self {
        Self {
            start: 0,
            lookahead_ms,
            endpointing_ms,
            background: false,
            turn_audio: false,
            word_hold: 0,
            prompt: None,
            isolate: false,
            acts: Vec::new(),
        }
    }

    fn last(&self) -> usize {
        self.acts.last().map_or(0, |a| a.0)
    }

    /// `audio` in real time, 20 ms a tick from `at`; returns the tick after.
    fn stream(&mut self, at: usize, audio: &[f32]) -> usize {
        let mut t = at;
        for chunk in audio.chunks(PER_TICK) {
            self.acts.push((t, Act::Audio(chunk.to_vec())));
            t += 1;
        }
        t
    }

    fn at(&mut self, t: usize, act: Act) -> &mut Self {
        self.acts.push((t, act));
        self
    }
}

fn input(act: &Act) -> Input {
    match act {
        Act::Audio(a) => Input::Audio(a.clone()),
        Act::Finish(tail) => Input::Finish { tail: tail.clone() },
        Act::Close => Input::Close { tail: vec![] },
        Act::Endpointing(ms) => Input::Endpointing(*ms),
        Act::Prompt(p) => Input::Prompt(*p),
        Act::Score { id, pause_ms, from } => Input::Score {
            id: *id,
            pause_ms: *pause_ms,
            from: *from,
        },
    }
}

/// Every plan through `rig`, all on one clock; each plan's events, in order.
fn run(rig: &mut Rig, plans: &[Plan]) -> Vec<Vec<Event>> {
    run_late(rig, plans, |_, _| false, Late::AfterTick)
}

/// When `run_late` sends the acts it holds back.
#[derive(Debug, Clone, Copy)]
enum Late {
    /// While the tick's first step is on the backend, or after the tick on
    /// a tick with no step.
    InStep,
    AfterTick,
}

type Held = Arc<std::sync::Mutex<Vec<(mpsc::Sender<(Instant, Input)>, Instant, Input)>>>;

fn send_held(held: &Held) {
    for (input, at, act) in held.lock().unwrap().drain(..) {
        input.try_send((at, act)).expect("room to send");
    }
}

/// As `run`, but the acts of plan `i` on tick `t` where `late(i, t)` go out
/// later in that tick, as `when` says, each with the arrival it would have
/// had at the tick's start.
fn run_late(
    rig: &mut Rig,
    plans: &[Plan],
    late: impl Fn(usize, usize) -> bool,
    when: Late,
) -> Vec<Vec<Event>> {
    run_late_timed(rig, plans, late, when)
        .into_iter()
        .map(|events| events.into_iter().map(|(_, e)| e).collect())
        .collect()
}

/// As `run_late`, each event with the tick it came out of.
fn run_late_timed(
    rig: &mut Rig,
    plans: &[Plan],
    late: impl Fn(usize, usize) -> bool,
    when: Late,
) -> Vec<Vec<(usize, Event)>> {
    let held = Held::default();
    if matches!(when, Late::InStep) {
        let held = held.clone();
        rig.engine.backend_mut().on_step(move || send_held(&held));
    }
    let mut sessions: Vec<Option<Session>> = plans.iter().map(|_| None).collect();
    let mut events: Vec<Vec<(usize, Event)>> = plans.iter().map(|_| Vec::new()).collect();
    let mut done = vec![false; plans.len()];
    let horizon = plans.iter().map(|p| p.start + p.last()).max().unwrap_or(0) + 2000;
    for tick in 0..horizon {
        for (i, p) in plans.iter().enumerate() {
            if tick == p.start {
                let config = StreamConfig {
                    lookahead_ms: p.lookahead_ms,
                    endpointing_ms: p.endpointing_ms,
                    background: p.background,
                    turn_audio: p.turn_audio,
                    isolate: p.isolate,
                    word_hold_windows: p.word_hold,
                    prompt: p.prompt,
                };
                sessions[i] = Some(
                    rig.handle
                        .open(config)
                        .unwrap_or_else(|e| panic!("plan {i}: {e}")),
                );
            }
            let Some(s) = &sessions[i] else { continue };
            if done[i] {
                continue;
            }
            for (_, act) in p.acts.iter().filter(|a| p.start + a.0 == tick) {
                let input = input(act);
                if late(i, tick) {
                    held.lock()
                        .unwrap()
                        .push((s.input.clone(), rig.clock.now(), input));
                } else {
                    s.input
                        .try_send((rig.clock.now(), input))
                        .expect("room to send");
                }
            }
        }
        rig.tick();
        send_held(&held);
        for (i, s) in sessions.iter_mut().enumerate() {
            let Some(s) = s else { continue };
            while let Ok(e) = s.events.try_recv() {
                done[i] |= matches!(e, Event::Closed | Event::Failed(_));
                events[i].push((tick, e));
            }
        }
        if done.iter().all(|&d| d) {
            return events;
        }
    }
    panic!("not every stream closed within {horizon} ticks");
}

fn alone(setup: impl Fn() -> Setup, plan: &Plan) -> Vec<Event> {
    let mut rig = Rig::new(setup());
    let mut p = plan.clone();
    p.start = 0;
    run(&mut rig, &[p]).remove(0)
}

/// A final's cause and tokens.
type Finals = Vec<(Cause, Vec<Token>)>;

/// The tokens of every final, in order.
fn finals(events: &[Event]) -> Finals {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Final { tokens, cause, .. } => Some((*cause, tokens.clone())),
            _ => None,
        })
        .collect()
}

fn partial_tokens(events: &[Event]) -> Vec<Token> {
    events
        .iter()
        .flat_map(|e| match e {
            Event::Partial { tokens, .. } => tokens.clone(),
            _ => vec![],
        })
        .collect()
}

/// xorshift64*, so every schedule is the same on every run.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) % n.max(1)
    }
}

/// `samples` of the fixture from `skip` on, its digital silence left out, at `gain`.
fn speech(samples: usize, skip: usize, gain: f32) -> Vec<f32> {
    static BASE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let base = BASE.get_or_init(|| {
        fixture("audio_3s.f32")
            .into_iter()
            .filter(|&x| x != 0.0)
            .collect()
    });
    (0..samples)
        .map(|j| base[(skip + j) % base.len()] * gain)
        .collect()
}

/// Two lookaheads, eight streams and runs of at most two rows.
fn join_and_leave_setup() -> Setup {
    Setup {
        groups: vec![(160, k2_160()), (80, nemo_80())],
        max_streams: 8,
        max_span: 2,
        ..Setup::default()
    }
}

/// 24 streams of either lookahead joining and leaving eight slots, with
/// finishes and silence between their speech, then three that finish on the
/// same tick.
fn join_and_leave_plans() -> Vec<Plan> {
    let mut rng = Rng(0x5eed);
    let mut plans = Vec::new();
    // Ticks each slot is busy until, so no more than max_streams are open at once.
    let mut busy = [0usize; 8];
    for i in 0..24 {
        let lookahead_ms = if rng.below(2) == 0 { 160 } else { 80 };
        let endpointing_ms = [Some(240), Some(400), None][rng.below(3) as usize];
        let mut p = Plan::new(lookahead_ms, endpointing_ms);
        let mut t = 0;
        for _ in 0..2 + rng.below(4) {
            let n = 4000 + rng.below(24_000) as usize;
            t = p.stream(
                t,
                &speech(n, rng.below(40_000) as usize, 0.5 + i as f32 / 24.0),
            );
            if rng.below(3) == 0 {
                let tail: Vec<f32> = speech(rng.below(80) as usize, 7, 0.3);
                p.at(t, Act::Finish(tail));
            }
            t = p.stream(t, &vec![0.0; 6400 * rng.below(2) as usize]);
        }
        p.at(t, Act::Close);
        let slot = (0..8).min_by_key(|&k| busy[k]).unwrap();
        p.start = busy[slot] + rng.below(30) as usize;
        busy[slot] = p.start + t + 40;
        plans.push(p);
    }
    // Three that finish on the same tick.
    let start = busy.iter().copied().max().unwrap();
    for i in 0..3 {
        let mut p = Plan::new(160, Some(240));
        p.start = start;
        let t = p.stream(0, &speech(20_000, 3000 * i, 1.0));
        p.at(t, Act::Finish(vec![]));
        let t = p.stream(t, &speech(6000, 0, 1.0));
        p.at(t, Act::Close);
        plans.push(p);
    }
    plans
}

#[test]
fn streams_joining_and_leaving_get_what_each_gets_alone() {
    let setup = join_and_leave_setup;
    let plans = join_and_leave_plans();
    let mut rig = Rig::new(setup());
    let together = run(&mut rig, &plans);
    let causes: HashSet<String> = together
        .iter()
        .flat_map(|e| finals(e))
        .map(|(c, _)| format!("{c:?}"))
        .collect();
    assert_eq!(
        causes.len(),
        3,
        "the schedule ends utterances every way: {causes:?}"
    );
    assert!(
        rig.reports
            .iter()
            .flat_map(|r| &r.steps)
            .any(|s| s.runs > 1),
        "no step split"
    );
    for (i, p) in plans.iter().enumerate() {
        assert_eq!(together[i], alone(setup, p), "plan {i}");
    }
    assert_eq!(rig.handle.admission().open().0, 0, "every place is back");
}

/// By index the same schedule gives every stream what it gets
/// alone and what it gets on a backend of contiguous ranges. Each step is
/// one run of its members, within a run's span, and no row is copied.
#[test]
fn by_index_streams_joining_and_leaving_get_what_each_gets_alone() {
    let setup = || Setup {
        by_index: true,
        ..join_and_leave_setup()
    };
    let plans = join_and_leave_plans();
    let mut rig = Rig::new(setup());
    let together = run(&mut rig, &plans);
    for (i, p) in plans.iter().enumerate() {
        assert_eq!(together[i], alone(setup, p), "plan {i}");
    }
    assert_eq!(
        together,
        run(&mut Rig::new(join_and_leave_setup()), &plans),
        "as on contiguous ranges"
    );
    let log = &rig.engine.backend().log;
    assert!(
        log.iter()
            .all(|l| l.runs == 1 && l.rows == l.members && l.rows <= 2),
        "{log:?}"
    );
    let copies: usize = log.iter().map(|l| l.copies).sum();
    assert_eq!(copies, 0, "by index no row moves");
    assert_eq!(log.iter().map(|l| l.inits).sum::<usize>(), plans.len());
    assert_eq!(rig.handle.admission().open().0, 0, "every place is back");
}

/// Two groups whose backend caps their steps apart, as the cuda backend's
/// tables do (1,024 rows at 160 ms, 512 at 560): six streams of each with
/// their windows due together, so each group has more due than its cap.
/// Each group's steps keep to its own cap, the wider one steps past the
/// narrower's, the engine's own cap holds where it is the smaller, and
/// every stream's finals are its finals alone.
#[test]
fn each_group_steps_within_its_own_cap() {
    let plans: Vec<Plan> = (0..12)
        .map(|i| {
            let mut p = Plan::new(if i % 2 == 0 { 160 } else { 80 }, None);
            let t = p.stream(0, &speech(24_000, i * 1000, 1.0));
            p.at(t, Act::Close);
            p
        })
        .collect();
    for (max_step_rows, want) in [(usize::MAX, (4, 2)), (3, (3, 2))] {
        let setup = || Setup {
            groups: vec![(160, k2_160()), (80, nemo_80())],
            group_caps: vec![4, 2],
            max_streams: 12,
            max_step_rows,
            ..Setup::default()
        };
        let mut rig = Rig::new(setup());
        let together = run(&mut rig, &plans);
        let most = |group: usize| {
            rig.reports
                .iter()
                .flat_map(|r| &r.steps)
                .filter(|s| s.group == group)
                .map(|s| s.rows)
                .max()
                .unwrap_or(0)
        };
        assert_eq!((most(0), most(1)), want, "the engine's cap {max_step_rows}");
        for (i, p) in plans.iter().enumerate() {
            assert_eq!(finals(&together[i]), finals(&alone(setup, p)), "plan {i}");
        }
    }
}

/// Each tick's steps as the report gives them, but for their time.
type Steps = Vec<Vec<(usize, usize, usize, usize, usize)>>;

/// The join-and-leave schedule with a quarter of each stream's ticks sent
/// late as `when` says: every stream's events, every tick's steps, every lag.
fn joined_late(overlap: bool, when: Late) -> (Vec<Vec<Event>>, Steps, Vec<Duration>) {
    let mut rig = Rig::new(Setup {
        overlap,
        ..join_and_leave_setup()
    });
    let events = run_late(
        &mut rig,
        &join_and_leave_plans(),
        |i, t| (7 * i + 3 * t) % 4 == 0,
        when,
    );
    let steps = rig
        .reports
        .iter()
        .map(|r| {
            r.steps
                .iter()
                .map(|s| (s.group, s.members, s.rows, s.runs, s.tokens))
                .collect()
        })
        .collect();
    (events, steps, rig.lags())
}

/// Input that arrives while a step is on the backend can step no sooner
/// than the next tick, whether the engine takes it during the step or at
/// the next tick's start: every outcome is what the same input arriving
/// after the tick gives.
#[test]
fn input_that_arrives_during_a_step_gives_what_it_gives_after_the_tick() {
    let (events, steps, lags) = joined_late(true, Late::AfterTick);
    let runs = [("overlap off", false), ("overlap on", true)]
        .into_iter()
        .chain((1..5).map(|_| ("overlap on, again", true)));
    for (what, overlap) in runs {
        let (e, st, l) = joined_late(overlap, Late::InStep);
        for (i, (got, want)) in e.iter().zip(&events).enumerate() {
            assert_eq!(got, want, "{what}: plan {i}'s events");
        }
        assert_eq!(e.len(), events.len(), "{what}: plans");
        if let Some(t) = st.iter().zip(&steps).position(|(a, b)| a != b) {
            panic!(
                "{what}: tick {t}'s steps (group, members, rows, runs, tokens) {:?}, \
                 where input after the tick gives {:?}",
                st[t], steps[t]
            );
        }
        assert_eq!(st.len(), steps.len(), "{what}: ticks");
        assert_eq!(l, lags, "{what}: lags");
    }
}

/// With one lookahead, every step is a tick's first, and the work that
/// takes streams, drains input and computes features for the next tick runs
/// while it is on the backend: passes keep starting until the step ends, and
/// input that arrives mid-step is taken before the step returns.
#[test]
fn the_next_ticks_inbound_work_runs_while_a_step_is_on_the_backend() {
    let mut rig = Rig::new(Setup::default());
    let (tx, rx) = std_mpsc::channel::<bool>();
    rig.engine.inbound_hook = Some(Box::new(move |during| {
        let _ = tx.send(during);
    }));
    // A pass during this step tells `true`; those before it, `false`.
    let pass = move || {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(true) => break true,
                Ok(false) => continue,
                Err(_) => break false,
            }
        }
    };
    let late = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    let (input, clock) = (late.input.clone(), rig.clock.clone());
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = seen.clone();
    rig.engine.backend_mut().on_step(move || {
        let first = pass();
        let _ = input.try_send((clock.now(), Input::Audio(vec![0.0; PER_TICK])));
        let again = pass();
        // Taken: the channel has its room back.
        let deadline = Instant::now() + Duration::from_secs(2);
        while input.capacity() < input.max_capacity() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        let taken = input.capacity() == input.max_capacity();
        log.lock().unwrap().push((first, again, taken));
    });
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    p.at(t, Act::Close);
    run(&mut rig, &[p]);
    drop(late);
    let seen = seen.lock().unwrap().clone();
    assert!(seen.len() > 3, "steps: {seen:?}");
    assert!(
        seen.iter().all(|&(first, _, _)| first),
        "steps with no pass under way while they ran: {seen:?}"
    );
    assert!(
        seen.iter().all(|&(_, again, _)| again),
        "steps with no pass begun after input arrived mid-step: {seen:?}"
    );
    assert!(
        seen.iter().all(|&(_, _, taken)| taken),
        "steps that returned with mid-step input not taken: {seen:?}"
    );
}

/// A finish pads its own stream only: another stream in the same steps
/// gets what it gets with no finish beside it.
#[test]
fn a_finish_leaves_the_other_streams_in_its_steps_unchanged() {
    let mut a = Plan::new(160, None);
    let after = a.stream(0, &speech(64_000, 0, 1.0));
    a.at(after, Act::Close);
    let mut b = Plan::new(160, Some(240));
    let t = b.stream(0, &speech(48_000, 9000, 0.7));
    b.at(t, Act::Close);
    let mut a_finished = a.clone();
    a_finished.at(50, Act::Finish(vec![]));
    a_finished.acts.sort_by_key(|x| x.0);
    let plain = run(&mut Rig::new(Setup::default()), &[a, b.clone()]);
    let finished = run(&mut Rig::new(Setup::default()), &[a_finished, b]);
    assert_eq!(finished[1], plain[1]);
}

/// A stream through `framing` with a finish after `samples`, then more audio
/// and a close; every final's tokens, and the finish's cut.
fn frames_reported(framing: Framing, offsets: &[usize], base: usize) -> Vec<(usize, Finals)> {
    let setup = || Setup {
        groups: vec![(160, framing)],
        script: Script::Frames,
        max_streams: 64,
        ..Setup::default()
    };
    let mut out = Vec::new();
    for batch in offsets.chunks(64) {
        let plans: Vec<Plan> = batch
            .iter()
            .enumerate()
            .map(|(i, &offset)| {
                let mut p = Plan::new(160, None);
                p.start = i % 8;
                let t = p.stream(0, &speech(base + offset, i, 1.0));
                p.at(t, Act::Finish(vec![]));
                let t = p.stream(t, &speech(4800, 3, 1.0));
                p.at(t, Act::Close);
                p
            })
            .collect();
        let events = run(&mut Rig::new(setup()), &plans);
        out.extend(
            batch
                .iter()
                .zip(events)
                .map(|(&offset, e)| (framing.cut(base + offset, HOP), finals(&e))),
        );
    }
    out
}

fn check_each_frame_once(framing: Framing, offsets: &[usize]) {
    let base = 3 * framing.window() * HOP;
    for (k, (cut, finals)) in frames_reported(framing, offsets, base)
        .into_iter()
        .enumerate()
    {
        let what = format!("{framing:?}, offset {}", offsets[k]);
        assert_eq!(finals.len(), 2, "{what}: {finals:?}");
        assert_eq!(finals[0].0, Cause::Finish, "{what}");
        let answer: Vec<usize> = finals[0].1.iter().map(|t| t.frame).collect();
        let (_, end) = padded(framing, base + offsets[k]);
        assert!(end > cut, "{what}: the padding runs past the cut");
        assert_eq!(
            answer,
            (0..end).collect::<Vec<_>>(),
            "{what}: the answer is every frame to the padding's end"
        );
        let all: Vec<&Token> = finals.iter().flat_map(|f| &f.1).collect();
        for (j, t) in all.iter().enumerate() {
            assert_eq!(t.frame, j, "{what}: frame {j} reported once, in order");
            assert_eq!(
                t.id as usize,
                j % 1000,
                "{what}: the fake saw frame {j} as {}",
                t.id
            );
        }
    }
}

#[test]
fn each_frame_is_reported_once_for_a_finish_at_any_sample_in_a_window() {
    let f = k2_160();
    check_each_frame_once(f, &(0..16 * HOP).collect::<Vec<_>>());
}

#[test]
fn each_frame_is_reported_once_at_every_lookahead() {
    for (framing, stride) in [
        (nemo_80(), 7),
        (Framing::new(9, 25, 16, 2).unwrap(), 13),
        (Framing::new(56, 65, 56, 7).unwrap(), 97),
        (Framing::new(112, 121, 112, 14).unwrap(), 211),
    ] {
        let span = framing.subsampling() * framing.frames() * HOP;
        check_each_frame_once(framing, &(0..span).step_by(stride).collect::<Vec<_>>());
    }
}

#[test]
fn a_finish_before_any_audio_is_answered_empty_at_once() {
    let mut rig = Rig::new(Setup::default());
    let s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
        .unwrap();
    rig.tick();
    let mut s = s;
    let got = s.events.try_recv().unwrap();
    assert_eq!(
        got,
        Event::Final {
            prompt: None,
            utterance: 0,
            tokens: vec![],
            text: String::new(),
            cause: Cause::Finish,
            language: None
        }
    );
}

/// A close before any audio runs no windows, so its answer and
/// the stream's end go out at the tick that takes it, as a finish's does.
#[test]
fn a_close_before_any_audio_is_answered_and_ended_at_once() {
    let mut rig = Rig::new(Setup::default());
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Close { tail: vec![] }))
        .unwrap();
    rig.tick();
    let got: Vec<Event> = std::iter::from_fn(|| s.events.try_recv().ok()).collect();
    assert_eq!(
        got,
        [
            Event::Final {
                prompt: None,
                utterance: 0,
                tokens: vec![],
                text: String::new(),
                cause: Cause::Close,
                language: None
            },
            Event::Closed
        ]
    );
}

#[test]
fn two_finishes_in_a_row_split_the_frames_between_them() {
    let setup = || Setup {
        script: Script::Frames,
        ..Setup::default()
    };
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(9000, 0, 1.0));
    p.at(t, Act::Finish(vec![]));
    let t = p.stream(t, &speech(1000, 0, 1.0));
    p.at(t, Act::Finish(vec![]));
    let t = p.stream(t, &speech(3000, 0, 1.0));
    p.at(t, Act::Close);
    let f = finals(&alone(setup, &p));
    let causes: Vec<Cause> = f.iter().map(|x| x.0).collect();
    assert_eq!(causes, [Cause::Finish, Cause::Finish, Cause::Close]);
    // The second finish's audio follows the first's padding.
    let (pad1, end1) = padded(k2_160(), 9000);
    let (_, end2) = padded(k2_160(), 9000 + pad1 + 1000);
    let frames = |k: usize| f[k].1.iter().map(|t| t.frame).collect::<Vec<_>>();
    assert_eq!(frames(0), (0..end1).collect::<Vec<_>>());
    assert_eq!(frames(1), (end1..end2).collect::<Vec<_>>());
    assert_eq!(f[2].1.first().map(|t| t.frame), Some(end2));
}

/// Audio and a second finish read in the tick of the first queue behind
/// the first's padding.
#[test]
fn a_finish_asked_while_another_runs_starts_at_its_padding_end() {
    let setup = || Setup {
        script: Script::Frames,
        ..Setup::default()
    };
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(9000, 0, 1.0));
    // Both in one tick: the second is asked before the first has run.
    p.at(t, Act::Finish(vec![]));
    p.at(t, Act::Audio(speech(1000, 0, 1.0)));
    p.at(t, Act::Finish(vec![]));
    let t = p.stream(t + 1, &speech(3000, 0, 1.0));
    p.at(t, Act::Close);
    let f = finals(&alone(setup, &p));
    let (pad1, end1) = padded(k2_160(), 9000);
    let (_, end2) = padded(k2_160(), 9000 + pad1 + 1000);
    let frames = |k: usize| f[k].1.iter().map(|t| t.frame).collect::<Vec<_>>();
    assert_eq!(frames(0), (0..end1).collect::<Vec<_>>());
    assert_eq!(frames(1), (end1..end2).collect::<Vec<_>>());
}

#[test]
fn a_finish_then_a_close_answer_in_order() {
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(12_000, 0, 1.0));
    p.at(t, Act::Finish(vec![]));
    p.at(t, Act::Close);
    let events = alone(Setup::default, &p);
    let tail: Vec<&Event> = events
        .iter()
        .filter(|e| {
            !matches!(
                e,
                Event::Partial { .. } | Event::Stepped { .. } | Event::Padded { .. }
            )
        })
        .collect();
    assert!(
        matches!(
            tail[..],
            [
                Event::Final {
                    cause: Cause::Finish,
                    utterance: 0,
                    ..
                },
                Event::Final {
                    cause: Cause::Close,
                    utterance: 1,
                    ..
                },
                Event::Closed
            ]
        ),
        "{tail:?}"
    );
}

/// A finish is answered in the tick its last padded window runs: the live
/// stream runs a window a tick, so as many ticks as windows the padding
/// adds to those already run.
#[test]
fn a_finish_is_answered_once_its_padded_windows_have_run() {
    let f = k2_160();
    let n = spills_two_windows();
    let ready = (0..)
        .take_while(|&k| f.samples_for(k, HOP, 400) <= n)
        .count();
    let windows = f.windows_to_close(f.cut(n, HOP)) - ready;
    assert!(windows >= 2, "{windows}");
    let mut rig = Rig::new(Setup {
        script: Script::Frames,
        ..Setup::default()
    });
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Audio(speech(n, 0, 1.0))))
        .unwrap();
    for _ in 0..20 {
        rig.tick();
    }
    while s.events.try_recv().is_ok() {}
    s.input
        .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
        .unwrap();
    for tick in 1..=windows {
        rig.tick();
        let got: Vec<Event> = std::iter::from_fn(|| s.events.try_recv().ok()).collect();
        let answered = got.iter().any(|e| {
            matches!(
                e,
                Event::Final {
                    cause: Cause::Finish,
                    ..
                }
            )
        });
        assert_eq!(
            answered,
            tick == windows,
            "tick {tick} of {windows}: {got:?}"
        );
    }
}

/// The metrics' finishes: a tick reports the finishes asked and not yet answered, and
/// each finish answered its ticks from the ask to the answer, both counted.
#[test]
fn each_tick_reports_its_open_finishes_and_each_finishs_ticks() {
    let mut rig = Rig::new(Setup::default());
    run(&mut rig, &three_finishes_at_once());
    assert_eq!(rig.reports.iter().map(|r| r.finishes).max(), Some(3));
    assert_eq!(rig.reports.last().expect("ticks").finishes, 0);
    let ticks: Vec<u64> = rig
        .reports
        .iter()
        .flat_map(|r| r.finish_ticks.iter().copied())
        .collect();
    assert_eq!(ticks.len(), 3, "{ticks:?}");
    // The live windows are current at the ask, so a finish runs only its
    // padding: at most 3 windows at 160 ms, one a tick.
    assert!(ticks.iter().all(|&t| (1..=4).contains(&t)), "{ticks:?}");
}

/// Three streams that each ask a finish on the same tick, then go on and close.
fn three_finishes_at_once() -> Vec<Plan> {
    (0..3)
        .map(|i| {
            let mut p = Plan::new(160, None);
            let t = p.stream(0, &speech(20_000, i * 1000, 1.0));
            p.at(t, Act::Finish(vec![]));
            let t = p.stream(t, &speech(8000, 0, 1.0));
            p.at(t, Act::Close);
            p
        })
        .collect()
}

#[test]
fn a_stream_runs_one_window_a_tick_and_catches_up() {
    let mut rig = Rig::new(Setup::default());
    let s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Audio(speech(32_000, 0, 1.0))))
        .unwrap();
    let ready = (0..)
        .take_while(|&k| k2_160().samples_for(k, HOP, 400) <= 32_000)
        .count();
    for _ in 0..ready + 5 {
        rig.tick();
    }
    let log = &rig.engine.backend().log;
    assert_eq!(
        log.len(),
        ready,
        "one step a tick until the backlog is gone"
    );
    assert!(log.iter().all(|l| l.members == 1));
    let lags = rig.lags();
    for (k, lag) in lags.iter().enumerate() {
        assert_eq!(*lag, TICK * k as u32, "window {k} waited {k} ticks");
    }
}

#[test]
fn silence_ends_an_utterance_when_endpointing_is_on() {
    let mut audio = speech(24_000, 0, 1.0);
    audio.extend(vec![0.0; 16_000]);
    audio.extend(speech(24_000, 5000, 1.0));
    let plan = |endpointing_ms| {
        let mut p = Plan::new(160, endpointing_ms);
        let t = p.stream(0, &audio);
        p.at(t, Act::Close);
        p
    };
    // A token on every frame with sound, so only silence leaves blanks.
    let setup = || Setup {
        script: Script::Cycle(vec![5, 6, 7]),
        ..Setup::default()
    };
    let on = finals(&alone(setup, &plan(Some(240))));
    let first_end = on
        .iter()
        .position(|f| f.0 == Cause::Endpoint)
        .expect("an endpoint");
    let speech_frames = k2_160().cut(24_000, HOP);
    assert!(
        on[first_end].1.iter().all(|t| t.frame < speech_frames + 4),
        "the endpoint is the silence's"
    );
    assert_eq!(on.last().map(|f| f.0), Some(Cause::Close));
    let off = finals(&alone(setup, &plan(None)));
    assert_eq!(off.iter().map(|f| f.0).collect::<Vec<_>>(), [Cause::Close]);
    let all = |f: &Finals| f.iter().flat_map(|x| x.1.clone()).collect::<Vec<_>>();
    assert_eq!(all(&on), all(&off), "the same tokens either way");
}

/// Speech then a second of silence, twice, all sent at once with `between`
/// sent between the two; each final's cause and its first token's frame.
fn twice_at_once(start_ms: Option<u32>, between: Option<u32>) -> Vec<(Cause, usize)> {
    let half = |skip| {
        let mut a = speech(24_000, skip, 1.0);
        a.extend(vec![0.0; 16_000]);
        a
    };
    let mut p = Plan::new(160, start_ms);
    p.at(0, Act::Audio(half(0)))
        .at(0, Act::Endpointing(between))
        .at(0, Act::Audio(half(5000)))
        .at(1, Act::Close);
    let setup = || Setup {
        script: Script::Cycle(vec![5, 6, 7]),
        ..Setup::default()
    };
    finals(&alone(setup, &p))
        .into_iter()
        .map(|(cause, tokens)| (cause, tokens.first().map_or(usize::MAX, |t| t.frame)))
        .collect()
}

#[test]
fn endpointing_set_mid_stream_holds_from_the_audio_after_it() {
    // The middle of the first silence: the first half's tokens fall before it.
    let half_frames = k2_160().cut(32_000, HOP);
    let f = twice_at_once(None, Some(240));
    let ends: Vec<_> = f.iter().filter(|x| x.0 == Cause::Endpoint).collect();
    assert_eq!(
        ends.len(),
        1,
        "only the second silence ends an utterance: {f:?}"
    );
    assert!(
        ends[0].1 < half_frames,
        "it ends the utterance the first half began: {f:?}"
    );
    assert_eq!(f.last().map(|x| x.0), Some(Cause::Close));
}

#[test]
fn endpointing_turned_off_mid_stream_ends_nothing_after_it() {
    // The middle of the first silence: the first half's tokens fall before it.
    let half_frames = k2_160().cut(32_000, HOP);
    let f = twice_at_once(Some(240), None);
    let ends: Vec<_> = f.iter().filter(|x| x.0 == Cause::Endpoint).collect();
    assert_eq!(
        ends.len(),
        1,
        "only the first silence ends an utterance: {f:?}"
    );
    assert!(ends[0].1 < half_frames, "{f:?}");
    let close = f.last().expect("the close");
    assert_eq!(close.0, Cause::Close);
    assert!(
        close.1 >= half_frames,
        "the second half runs to the close: {f:?}"
    );
}

/// Four live streams with a step that holds four rows, sent in real time
/// (their windows due on the same ticks) or all at once (each stepping
/// every tick to catch up); and, if `file`, a background stream opened
/// before them, with six seconds of audio sent at once. The
/// live streams' events, the file's, and every lag reported.
/// Each live stream's events, the file's events if there was one, and every
/// lag reported, by group.
type Beside = (Vec<Vec<Event>>, Option<Vec<Event>>, Vec<(usize, Duration)>);

fn live_beside_a_file(file: bool, at_once: bool) -> Beside {
    // Room for four live streams and a file's eight.
    let mut rig = Rig::new(Setup {
        max_streams: 16,
        max_step_rows: 4,
        script: Script::Cycle(vec![5, 6, 7]),
        ..Setup::default()
    });
    let mut plans = Vec::new();
    if file {
        let mut p = Plan::new(160, None);
        p.background = true;
        p.at(0, Act::Audio(speech(96_000, 7000, 1.0)))
            .at(0, Act::Close);
        plans.push(p);
    }
    for i in 0..4 {
        let mut p = Plan::new(160, None);
        let audio = speech(32_000, i * 1000, 1.0);
        if at_once {
            p.at(0, Act::Audio(audio)).at(0, Act::Close);
        } else {
            let t = p.stream(0, &audio);
            p.at(t, Act::Close);
        }
        plans.push(p);
    }
    let mut events = run(&mut rig, &plans);
    let lags = rig.reports.iter().flat_map(|r| r.lags.clone()).collect();
    let file_events = file.then(|| events.remove(0));
    (events, file_events, lags)
}

#[test]
fn a_file_counts_its_speed_up_against_its_group_and_gives_it_back() {
    // 160 ms windows ticked every 20 ms: a file costs 8 live streams.
    let mut rig = Rig::new(Setup {
        max_streams: 20,
        capacity: vec![(160, 10)],
        ..Setup::default()
    });
    let live = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let file = StreamConfig {
        background: true,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
        ..live
    };
    let mut lives: Vec<_> = (0..3).map(|_| rig.handle.open(live).unwrap()).collect();
    assert_eq!(
        rig.handle.open(file).err(),
        Some(Refusal::GroupFull { lookahead_ms: 160 })
    );
    lives.push(rig.handle.open(live).unwrap());
    lives.truncate(2);
    rig.tick();
    let f = rig.handle.open(file).unwrap();
    assert_eq!(
        rig.handle.open(live).err(),
        Some(Refusal::GroupFull { lookahead_ms: 160 })
    );
    drop(f);
    rig.tick();
    assert_eq!(rig.handle.admission().open(), (2, vec![2]));
    let more: Vec<_> = (0..8).map(|_| rig.handle.open(live)).collect();
    assert!(more.iter().all(Result::is_ok), "the file's 8 came back");
    // At 30 ms a tick, a 160 ms window is 5 1/3 ticks: a file costs 6.
    let mut rig = Rig::new(Setup {
        max_streams: 20,
        capacity: vec![(160, 6)],
        tick: Duration::from_millis(30),
        ..Setup::default()
    });
    let one = rig.handle.open(live).unwrap();
    assert_eq!(
        rig.handle.open(file).err(),
        Some(Refusal::GroupFull { lookahead_ms: 160 })
    );
    drop(one);
    rig.tick();
    assert!(rig.handle.open(file).is_ok());
}

#[test]
fn a_file_steps_after_every_live_stream_and_leaves_their_lag_as_it_was() {
    for at_once in [false, true] {
        let (alone, _, lags_alone) = live_beside_a_file(false, at_once);
        let (beside, file, lags_beside) = live_beside_a_file(true, at_once);
        assert_eq!(
            beside, alone,
            "at once {at_once}: the live streams' events, a file running or not"
        );
        assert_eq!(
            lags_beside, lags_alone,
            "at once {at_once}: the same lags, and none of the file's"
        );
        let file = finals(&file.expect("a file"));
        assert_eq!(file.last().map(|f| f.0), Some(Cause::Close));
        assert!(
            !file.iter().all(|f| f.1.is_empty()),
            "the file is transcribed"
        );
    }
}

#[test]
fn silence_alone_sends_only_its_steps_and_the_close() {
    let mut p = Plan::new(160, Some(240));
    let t = p.stream(0, &vec![0.0; 32_000]);
    p.at(t, Act::Close);
    let events = alone(Setup::default, &p);
    let f = k2_160();
    let windows = f.windows_to_close(f.cut(32_000, HOP));
    assert_eq!(
        stepped(&events),
        (1..=windows).map(|k| k * f.frames()).collect::<Vec<_>>()
    );
    let rest: Vec<Event> = events
        .into_iter()
        .filter(|e| !matches!(e, Event::Stepped { .. }))
        .collect();
    assert_eq!(
        rest,
        [
            Event::Final {
                prompt: None,
                utterance: 0,
                tokens: vec![],
                text: String::new(),
                cause: Cause::Close,
                language: None
            },
            Event::Closed
        ]
    );
}

/// The frames each `Stepped` reports, in order.
fn stepped(events: &[Event]) -> Vec<usize> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Stepped { frames } => Some(*frames),
            _ => None,
        })
        .collect()
}

#[test]
fn each_live_window_is_reported_stepped_after_its_events() {
    let mut p = Plan::new(160, Some(240));
    let t = p.stream(0, &speech(3 * RATE, 0, 1.0));
    let t = p.stream(t, &vec![0.0; RATE]);
    p.at(t, Act::Close);
    let events = alone(Setup::default, &p);
    let f = k2_160();
    let steps = stepped(&events);
    let windows = f.windows_to_close(f.cut(4 * RATE, HOP));
    assert_eq!(
        steps,
        (1..=windows).map(|k| k * f.frames()).collect::<Vec<_>>()
    );
    // A window's tokens come before the step that covers them.
    let mut done = 0;
    for e in &events {
        match e {
            Event::Stepped { frames } => done = *frames,
            Event::Partial { tokens, .. } => {
                assert!(tokens.iter().all(|t| t.frame >= done), "{e:?} after {done}")
            }
            _ => {}
        }
    }
    assert!(finals(&events).len() >= 2, "an endpoint and the close");
}

/// `streams` streams starting a tick apart, each three seconds in real time,
/// on a fake that costs 1 ms a step and 1 ms a row, holes included.
fn under_load(capacity: usize, streams: usize) -> (Rig, usize) {
    let mut rig = Rig::new(Setup {
        max_streams: capacity.max(streams),
        capacity: vec![(160, capacity)],
        cost: Some((Duration::from_millis(1), Duration::from_millis(1))),
        ..Setup::default()
    });
    let mut plans = Vec::new();
    let mut refused = 0;
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: Some(240),
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let mut probe = Vec::new();
    for _ in 0..streams {
        match rig.handle.open(config) {
            Ok(s) => probe.push(s),
            Err(Refusal::GroupFull { lookahead_ms: 160 }) => refused += 1,
            Err(e) => panic!("{e}"),
        }
    }
    drop(probe);
    rig.tick();
    assert_eq!(rig.handle.admission().open().0, 0, "the probes have gone");
    for i in 0..streams - refused {
        let mut p = Plan::new(160, Some(240));
        p.start = i;
        let t = p.stream(0, &speech(48_000, i * 100, 1.0));
        p.at(t, Act::Close);
        plans.push(p);
    }
    run(&mut rig, &plans);
    (rig, refused)
}

#[test]
fn at_capacity_every_window_goes_out_within_a_tick_and_past_it_connects_are_refused() {
    let (rig, refused) = under_load(64, 70);
    assert_eq!(refused, 6);
    let worst = rig.lags().into_iter().max().unwrap();
    assert!(worst <= TICK, "worst lag {worst:?}");
}

#[test]
fn past_capacity_the_lag_bound_fails() {
    let (rig, refused) = under_load(192, 192);
    assert_eq!(refused, 0);
    let worst = rig.lags().into_iter().max().unwrap();
    assert!(
        worst > TICK,
        "worst lag {worst:?}: the cost model never loads the engine"
    );
}

/// The fake's cost of 1 ms a step and 1 ms a row as a curve, and a host's
/// part of 10.9 ms: 64 streams at 160 ms are 8 rows a tick and 19.9 ms, 65
/// are 20.025 ms.
fn the_fakes_budget() -> Budget {
    Budget {
        tick: TICK,
        a: Duration::from_micros(10_900),
        b: Duration::ZERO,
        c: Duration::ZERO,
        curves: vec![Curve {
            top: 64,
            points: vec![
                (1, Duration::from_millis(2)),
                (64, Duration::from_millis(65)),
            ],
        }],
        isolator: None,
    }
}

#[test]
fn at_the_tick_rules_count_every_window_goes_out_within_a_tick_and_the_next_is_refused() {
    let mut rig = Rig::new(Setup {
        max_streams: 70,
        cost: Some((Duration::from_millis(1), Duration::from_millis(1))),
        budget: Some(the_fakes_budget()),
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: Some(240),
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let mut probe = Vec::new();
    let mut refused = Vec::new();
    for _ in 0..70 {
        match rig.handle.open(config) {
            Ok(s) => probe.push(s),
            Err(e) => refused.push(e),
        }
    }
    assert_eq!(probe.len(), 64);
    assert_eq!(refused, vec![Refusal::Tick { lookahead_ms: 160 }; 6]);
    drop(probe);
    rig.tick();
    assert_eq!(rig.handle.admission().open().0, 0, "the probes have gone");
    let plans: Vec<Plan> = (0..64)
        .map(|i| {
            let mut p = Plan::new(160, Some(240));
            p.start = i;
            let t = p.stream(0, &speech(48_000, i * 100, 1.0));
            p.at(t, Act::Close);
            p
        })
        .collect();
    run(&mut rig, &plans);
    let worst = rig.lags().into_iter().max().unwrap();
    assert!(worst <= TICK, "worst lag {worst:?}");
    assert_eq!(rig.handle.admission().scale(), 1.0, "no host's part to fit");
}

/// The engine's own measure of a tick: the clock's advance over it, and
/// the part outside its steps.
#[test]
fn a_report_has_its_ticks_time_and_the_part_outside_its_steps() {
    let mut rig = Rig::new(Setup {
        cost: Some((Duration::from_millis(3), Duration::from_millis(1))),
        overlap: false,
        ..Setup::default()
    });
    let clock = rig.clock.clone();
    rig.engine.inbound_hook = Some(Box::new(move |during| {
        assert!(!during, "no overlap");
        clock.advance(Duration::from_millis(2));
    }));
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    p.at(t, Act::Close);
    run(&mut rig, &[p]);
    let stepped = rig.reports.iter().filter(|r| !r.steps.is_empty()).count();
    assert!(stepped >= 5, "{stepped} ticks stepped");
    for r in &rig.reports {
        let steps: Duration = r.steps.iter().map(|s| s.took).sum();
        assert_eq!(r.host, Duration::from_millis(2), "{r:?}");
        assert_eq!(r.took, steps + r.host, "{r:?}");
    }
}

/// With a host's part of 8 ms a tick against a modelled 1 ms a stream for 4
/// streams, the engine fits a scale of 2 and admission reads it.
#[test]
fn the_engine_fits_the_scale_from_its_own_ticks() {
    let budget = Budget {
        tick: TICK,
        a: Duration::ZERO,
        b: Duration::from_millis(1),
        c: Duration::ZERO,
        curves: vec![Curve {
            top: 64,
            points: vec![
                (1, Duration::from_millis(8)),
                (64, Duration::from_millis(512)),
            ],
        }],
        isolator: None,
    };
    let mut rig = Rig::new(Setup {
        cost: Some((Duration::ZERO, Duration::from_millis(8))),
        overlap: false,
        budget: Some(budget),
        ..Setup::default()
    });
    let clock = rig.clock.clone();
    rig.engine.inbound_hook = Some(Box::new(move |_| {
        clock.advance(Duration::from_millis(8));
    }));
    assert_eq!(rig.handle.admission().scale(), 1.0);
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let mut sessions: Vec<Session> = (0..4).map(|_| rig.handle.open(config).unwrap()).collect();
    // Started two ticks apart, so steps of one row each come every other tick.
    for t in 0..120 {
        for (i, s) in sessions.iter().enumerate() {
            if t >= 2 * i {
                let audio = Input::Audio(vec![0.0; PER_TICK]);
                s.input.try_send((rig.clock.now(), audio)).unwrap();
            }
        }
        rig.tick();
        for s in &mut sessions {
            while s.events.try_recv().is_ok() {}
        }
    }
    let scale = rig.handle.admission().scale();
    assert!((scale - 2.0).abs() < 1e-9, "scale {scale}");
}

#[test]
fn a_dropped_session_gives_its_place_back() {
    let mut rig = Rig::new(Setup {
        max_streams: 1,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let s = rig.handle.open(config).unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Audio(speech(8000, 0, 1.0))))
        .unwrap();
    rig.tick();
    assert_eq!(rig.handle.open(config).err(), Some(Refusal::Full));
    drop(s);
    rig.tick();
    assert_eq!(rig.engine.streams(), 0);
    assert!(rig.handle.open(config).is_ok());
}

#[test]
fn a_session_that_stops_reading_is_ended() {
    let mut rig = Rig::new(Setup {
        event_capacity: 2,
        script: Script::Frames,
        ..Setup::default()
    });
    let s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Audio(speech(32_000, 0, 1.0))))
        .unwrap();
    for _ in 0..10 {
        rig.tick();
    }
    assert_eq!(rig.engine.streams(), 0);
    assert_eq!(rig.handle.admission().open().0, 0);
    let mut s = s;
    let mut got = Vec::new();
    while let Ok(e) = s.events.try_recv() {
        got.push(e);
    }
    assert_eq!(got.len(), 2, "what fitted, then the channel closed");
    assert!(s.events.try_recv().is_err());
}

#[test]
fn a_backend_failure_ends_the_streams_of_its_step_only() {
    let setup = || Setup {
        groups: vec![(160, k2_160()), (80, nemo_80())],
        ..Setup::default()
    };
    let mut rig = Rig::new(setup());
    rig.engine.backend_mut().fail_in(4);
    let mut plans = Vec::new();
    for ms in [160, 160, 80] {
        let mut p = Plan::new(ms, None);
        let t = p.stream(0, &speech(16_000, 0, 1.0));
        p.at(t, Act::Close);
        plans.push(p);
    }
    let events = run(&mut rig, &plans);
    let failed: Vec<bool> = events
        .iter()
        .map(|e| matches!(e.last(), Some(Event::Failed(_))))
        .collect();
    assert!(failed.iter().any(|&f| f), "the failed step's streams");
    assert!(
        failed.iter().any(|&f| !f),
        "a stream outside it closes normally"
    );
    assert_eq!(
        rig.reports.iter().map(|r| r.failures.len()).sum::<usize>(),
        1
    );
    assert_eq!(rig.handle.admission().open().0, 0);
}

#[test]
fn a_stream_far_ahead_waits_while_its_backlog_is_full() {
    let mut rig = Rig::new(Setup {
        max_backlog: RATE,
        input_capacity: 64,
        ..Setup::default()
    });
    let s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    let chunk = speech(2560, 0, 1.0);
    for _ in 0..64 {
        s.input
            .try_send((rig.clock.now(), Input::Audio(chunk.clone())))
            .unwrap();
    }
    rig.tick();
    let taken = 64 - (s.input.max_capacity() - s.input.capacity());
    let left = s.input.max_capacity() - s.input.capacity();
    assert!(left > 0, "the engine took everything: {taken} chunks");
    assert!(
        taken * 2560 <= RATE + 2560,
        "{taken} chunks taken past a one-second backlog"
    );
    for _ in 0..200 {
        rig.tick();
    }
    assert_eq!(
        s.input.capacity(),
        s.input.max_capacity(),
        "it drains as windows run"
    );
}

#[test]
fn a_window_before_frame_zero_is_zero_filled() {
    let framing = Framing::new(9, 25, 16, 2).unwrap();
    let fb = Filterbank::new(model_config(), &nemo_fb());
    let mut feats = features::Stream::default();
    feats.accept(&speech(4000, 0, 1.0));
    feats.compute(&fb, &mut Scratch::new(&fb));
    let mut dst = vec![f32::NAN; 128 * 25];
    fill(&framing, 0, &feats, 128, &mut dst);
    for m in 0..128 {
        for t in 0..25 {
            let want = if t < 16 {
                0.0
            } else {
                feats.frame(t - 16, 128)[m]
            };
            assert_eq!(dst[m * 25 + t], want, "mel {m}, column {t}");
        }
    }
}

#[test]
fn a_late_tick_is_followed_at_once() {
    let t0 = Instant::now();
    assert_eq!(
        next_tick(t0, TICK, t0 + Duration::from_millis(5)),
        t0 + TICK
    );
    assert_eq!(
        next_tick(t0, TICK, t0 + Duration::from_millis(35)),
        t0 + Duration::from_millis(35)
    );
}

/// Each stream's prompt reaches its member's position in every step: the
/// fake's tokens are its members' prompts, so each stream's tokens are its
/// own prompt's, its own or the server's, whichever streams share its steps.
#[test]
fn each_streams_prompt_reaches_its_members_position() {
    let setup = || Setup {
        script: Script::Prompted,
        prompts: 128,
        prompt: Some(101),
        ..Setup::default()
    };
    let audio = speech(16_000, 0, 1.0);
    let plans: Vec<Plan> = [(0, Some(9)), (8, None), (16, Some(4)), (24, Some(127))]
        .into_iter()
        .map(|(start, prompt)| {
            let mut p = Plan::new(160, None);
            p.start = start;
            p.prompt = prompt;
            let t = p.stream(0, &audio);
            p.at(t, Act::Close);
            p
        })
        .collect();
    let mut rig = Rig::new(setup());
    let events = run(&mut rig, &plans);
    assert!(
        rig.engine.backend().log.iter().any(|l| l.members == 4),
        "the four streams share a step: {:?}",
        rig.engine
            .backend()
            .log
            .iter()
            .map(|l| l.members)
            .collect::<Vec<_>>()
    );
    for (p, ev) in plans.iter().zip(&events) {
        let want = p.prompt.unwrap_or(101) as i32;
        let got = partial_tokens(ev);
        assert!(!got.is_empty(), "stream from tick {}: no tokens", p.start);
        assert!(
            got.iter().all(|t| t.id == want),
            "stream from tick {}: tokens {:?}, not all {want}",
            p.start,
            got.iter().map(|t| t.id).collect::<HashSet<_>>()
        );
    }
}

/// A stream's prompt changed mid-stream reaches every step from the tick it
/// is sent on, and none before: a window being filled takes the new one.
/// Set back to `None`, it is the server's again. Each final carries the
/// prompt its last window stepped at.
#[test]
fn a_prompt_changed_mid_stream_reaches_the_steps_from_the_next_window() {
    let mut rig = Rig::new(Setup {
        script: Script::Prompted,
        prompts: 128,
        prompt: Some(101),
        ..Setup::default()
    });
    let mut p = Plan::new(160, None);
    p.prompt = Some(9);
    let end = p.stream(0, &speech(64_000, 0, 1.0));
    // Each finish's padded windows have run well before the change after it.
    let (first, second) = (end / 4, end / 2);
    let (to_4, to_server) = (first + 30, second + 30);
    p.at(first, Act::Finish(vec![]));
    p.at(to_4, Act::Prompt(Some(4)));
    p.at(second, Act::Finish(vec![]));
    p.at(to_server, Act::Prompt(None));
    p.at(end, Act::Close);
    let events = run(&mut rig, &[p]).remove(0);
    let steps_before =
        |tick: usize| -> usize { rig.reports[..tick].iter().map(|r| r.steps.len()).sum() };
    let (a, b) = (steps_before(to_4), steps_before(to_server));
    let log = &rig.engine.backend().log;
    assert!(
        0 < a && a < b && b < log.len(),
        "steps {a}, {b} of {}",
        log.len()
    );
    let prompts: Vec<&[u32]> = log.iter().map(|l| &l.prompts[..]).collect();
    let want: Vec<&[u32]> = (0..log.len())
        .map(|i| match i {
            i if i < a => &[9][..],
            i if i < b => &[4][..],
            _ => &[101][..],
        })
        .collect();
    assert_eq!(
        prompts, want,
        "each step's prompts, the changes before steps {a} and {b}"
    );
    let ids: Vec<i32> = partial_tokens(&events).iter().map(|t| t.id).collect();
    let mut runs = ids.clone();
    runs.dedup();
    assert_eq!(runs, [9, 4, 101], "the stream's tokens: {ids:?}");
    let finals: Vec<(Cause, Option<u32>)> = events
        .iter()
        .filter_map(|e| match e {
            Event::Final { cause, prompt, .. } => Some((*cause, *prompt)),
            _ => None,
        })
        .collect();
    assert_eq!(
        finals,
        [
            (Cause::Finish, Some(9)),
            (Cause::Finish, Some(4)),
            (Cause::Close, Some(101))
        ],
        "each final's prompt"
    );
}

/// Without language prompts a final carries none; a stream that steps no
/// window carries the one it would have stepped at.
#[test]
fn a_final_carries_no_prompt_without_them_and_its_own_before_any_step() {
    let finals = |setup: Setup, prompt: Option<u32>, audio: bool| -> Vec<Option<u32>> {
        let mut rig = Rig::new(setup);
        let mut p = Plan::new(160, None);
        p.prompt = prompt;
        let t = if audio {
            p.stream(0, &speech(16_000, 0, 1.0))
        } else {
            0
        };
        p.at(t, Act::Close);
        run(&mut rig, &[p])
            .remove(0)
            .iter()
            .filter_map(|e| match e {
                Event::Final { prompt, .. } => Some(*prompt),
                _ => None,
            })
            .collect()
    };
    assert_eq!(finals(Setup::default(), None, true), [None]);
    let prompted = || Setup {
        script: Script::Prompted,
        prompts: 128,
        prompt: Some(101),
        ..Setup::default()
    };
    assert_eq!(finals(prompted(), Some(9), false), [Some(9)]);
    assert_eq!(finals(prompted(), None, false), [Some(101)]);
}

/// A prompt changed while the step whose commit takes a final is on the
/// backend: that final reports the prompt its window stepped at, and the
/// next utterance's the new one.
#[test]
fn a_prompt_changed_during_a_finals_step_is_the_next_utterances() {
    let setup = || Setup {
        script: Script::Prompted,
        prompts: 128,
        prompt: Some(101),
        ..Setup::default()
    };
    let mut p = Plan::new(160, None);
    p.prompt = Some(9);
    let end = p.stream(0, &speech(64_000, 0, 1.0));
    p.at(end / 2, Act::Finish(vec![]));
    p.at(end, Act::Close);
    let finals = |events: &[(usize, Event)]| -> Vec<(usize, Cause, Option<u32>)> {
        events
            .iter()
            .filter_map(|(t, e)| match e {
                Event::Final { cause, prompt, .. } => Some((*t, *cause, *prompt)),
                _ => None,
            })
            .collect()
    };
    let probe = finals(
        &run_late_timed(
            &mut Rig::new(setup()),
            &[p.clone()],
            |_, _| false,
            Late::InStep,
        )[0],
    );
    let at = probe[0].0;
    assert!(
        at < end,
        "the finish's final at tick {at}, before the close's"
    );
    p.at(at, Act::Prompt(Some(4)));
    let mut rig = Rig::new(setup());
    let got = finals(&run_late_timed(&mut rig, &[p], |_, t| t == at, Late::InStep)[0]);
    let got: Vec<(Cause, Option<u32>)> = got.into_iter().map(|(_, c, p)| (c, p)).collect();
    assert_eq!(
        got,
        [(Cause::Finish, Some(9)), (Cause::Close, Some(4))],
        "the change sent during tick {at}'s step"
    );
}

/// A prompt sent before any window steps is the one a final reports: a file
/// sends its language as input before its audio, and an empty file steps
/// none.
#[test]
fn a_prompt_sent_before_any_step_is_the_finals_with_no_audio() {
    let finals = |open: Option<u32>, sent: Option<u32>| -> Vec<Option<u32>> {
        let mut rig = Rig::new(Setup {
            script: Script::Prompted,
            prompts: 128,
            prompt: Some(101),
            ..Setup::default()
        });
        let mut p = Plan::new(160, None);
        p.prompt = open;
        p.at(0, Act::Prompt(sent));
        p.at(1, Act::Close);
        run(&mut rig, &[p])
            .remove(0)
            .iter()
            .filter_map(|e| match e {
                Event::Final { prompt, .. } => Some(*prompt),
                _ => None,
            })
            .collect()
    };
    assert_eq!(finals(None, Some(9)), [Some(9)], "the server's, then 9");
    assert_eq!(finals(Some(9), None), [Some(101)], "9, then the server's");
}

/// A prompt the backend does not take, a stream opened at it or changed to
/// it, ends that stream alone before any step runs at it, and nothing of it
/// follows, though its audio would step; a stream stepping beside it
/// carries on to its close.
#[test]
fn a_prompt_the_backend_lacks_fails_that_stream_alone_at_open_or_changed() {
    let check = |prompts: usize, prompt: Option<u32>, bad: u32, at_open: bool| {
        let mut rig = Rig::new(Setup {
            script: Script::Prompted,
            prompts,
            prompt,
            ..Setup::default()
        });
        let plan = |change: Option<u32>| {
            let mut p = Plan::new(160, None);
            if at_open {
                p.prompt = change;
                // Windows of audio queued as it opens.
                p.at(0, Act::Audio(speech(16_000, 0, 1.0)));
            }
            let end = p.stream(1, &speech(32_000, 0, 1.0));
            if let (Some(c), false) = (change, at_open) {
                p.at(end / 2, Act::Prompt(Some(c)));
                p.at(end / 2, Act::Audio(speech(16_000, 0, 1.0)));
            }
            p.at(end, Act::Close);
            p
        };
        let events = run(&mut rig, &[plan(Some(bad)), plan(None)]);
        let case = format!("{prompts} prompts, prompt {bad}, at open {at_open}");
        assert!(
            matches!(events[0].last(), Some(Event::Failed(_))),
            "{case}: the stream at it ends failed, nothing after: {:?}",
            events[0].iter().rev().take(3).collect::<Vec<_>>()
        );
        assert!(
            !events[0].iter().any(|e| matches!(e, Event::Closed)),
            "{case}: the stream at it does not close"
        );
        assert_eq!(
            events[1].last(),
            Some(&Event::Closed),
            "{case}: the stream beside it closes"
        );
        let log = &rig.engine.backend().log;
        assert!(
            log.iter().all(|l| !l.prompts.contains(&bad)),
            "{case}: no step runs at it"
        );
        if !at_open {
            assert!(
                log.iter().any(|l| l.members == 2),
                "{case}: the two streams stepped together"
            );
        }
        assert!(
            rig.reports.iter().all(|r| r.failures.is_empty()),
            "{case}: no step failed"
        );
    };
    for at_open in [false, true] {
        check(128, Some(101), 128, at_open);
        check(0, None, 0, at_open);
    }
}

#[test]
fn a_prompt_that_does_not_fit_the_backend_is_refused() {
    let clock: Arc<dyn Clock> = Arc::new(ManualClock::new());
    let err = |prompts: usize, prompt: Option<u32>| {
        let spec = BackendSpec {
            rows: 16,
            max_span: 8,
            by_index: false,
            n_mels: 128,
            blank: 1024,
            symbols: 3,
            prompts,
            groups: vec![GroupSpec {
                lookahead_ms: 160,
                framing: k2_160(),
                max_step_rows: None,
            }],
        };
        let mut c = Config::new(model_config(), nemo_fb(), text());
        c.max_streams = 8;
        c.prompt = prompt;
        Engine::new(c, Fake::new(spec, Script::Hashed), clock.clone()).err()
    };
    let refused = |prompts, prompt| Some(ConfigError::Prompt { prompt, prompts });
    assert_eq!(err(128, None), refused(128, None), "no server prompt");
    assert_eq!(
        err(128, Some(128)),
        refused(128, Some(128)),
        "past the last"
    );
    assert_eq!(err(0, Some(0)), refused(0, Some(0)), "a backend without");
    assert_eq!(err(128, Some(127)), None);
    assert_eq!(err(0, None), None);
}

#[test]
fn a_backend_that_cannot_hold_the_streams_is_refused() {
    let spec = |rows| BackendSpec {
        rows,
        max_span: 8,
        by_index: false,
        n_mels: 128,
        blank: 1024,
        symbols: 3,
        prompts: 0,
        groups: vec![GroupSpec {
            lookahead_ms: 160,
            framing: k2_160(),
            max_step_rows: None,
        }],
    };
    let config = || {
        let mut c = Config::new(model_config(), nemo_fb(), text());
        c.max_streams = 8;
        c
    };
    let clock: Arc<dyn Clock> = Arc::new(ManualClock::new());
    let err = |c: Config, rows| {
        Engine::new(c, Fake::new(spec(rows), Script::Hashed), clock.clone()).err()
    };
    assert_eq!(
        err(config(), 7),
        Some(ConfigError::Rows { rows: 7, slots: 8 })
    );
    assert_eq!(err(config(), 8), None, "a row per stream, none spare");
    let mut c = config();
    c.capacity = vec![(560, 4)];
    assert_eq!(err(c, 8), Some(ConfigError::Capacity(560)));
    let mut c = config();
    c.filterbank.pop();
    assert!(matches!(err(c, 8), Some(ConfigError::Filterbank { .. })));
}

#[test]
fn the_run_loop_ticks_until_stopped() {
    let mut rig = Rig::new(Setup::default());
    let stop = AtomicBool::new(false);
    let mut ticks = 0;
    rig.engine.run(Duration::from_millis(1), &stop, |_| {
        ticks += 1;
        if ticks == 3 {
            stop.store(true, Ordering::Relaxed);
        }
    });
    assert_eq!(ticks, 3);
}

/// Samples where the audio has completed every window the live stream can
/// run and the cut needs two more.
fn spills_two_windows() -> usize {
    let f = k2_160();
    (2000..20_000)
        .find(|&n| {
            let ready = (0..)
                .take_while(|&k| f.samples_for(k, HOP, 400) <= n)
                .count();
            f.windows_for(f.cut(n, HOP)) == ready + 2
        })
        .expect("a sample count with two windows to pad")
}

/// A finish costs its own stream its padded windows and waits for no other
/// stream's: one stream finishing every tick does not delay
/// another's.
#[test]
fn another_stream_finishing_every_tick_does_not_delay_a_finish() {
    let max_finishes = 4;
    let mut rig = Rig::new(Setup {
        max_finishes,
        script: Script::Frames,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let (mut busy, mut quiet) = (
        rig.handle.open(config).unwrap(),
        rig.handle.open(config).unwrap(),
    );
    let audio = speech(48_000, 0, 1.0);
    let (mut busy_answers, mut asked_at, mut answered_at) = (0, None, None);
    for (tick, chunk) in audio.chunks(PER_TICK).enumerate() {
        for s in [&busy, &quiet] {
            s.input
                .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
                .unwrap();
        }
        if tick > 15 && busy.input.capacity() > 0 {
            busy.input
                .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
                .unwrap();
        }
        if tick == 30 {
            quiet
                .input
                .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
                .unwrap();
            asked_at = Some(tick);
        }
        rig.tick();
        while let Ok(e) = busy.events.try_recv() {
            busy_answers += usize::from(matches!(
                e,
                Event::Final {
                    cause: Cause::Finish,
                    ..
                }
            ));
        }
        while let Ok(e) = quiet.events.try_recv() {
            if matches!(
                e,
                Event::Final {
                    cause: Cause::Finish,
                    ..
                }
            ) {
                answered_at.get_or_insert(tick);
            }
        }
    }
    // Its own padding only: at most 3 windows at 160 ms, one a tick.
    let waited = answered_at.expect("answered") - asked_at.unwrap();
    assert!(waited < 4, "waited {waited} ticks");
    // Each of the busy stream's finishes adds its padding to its own backlog.
    assert!(
        busy_answers > 10,
        "the busy stream's finishes are answered too: {busy_answers}"
    );
}

#[test]
fn a_stream_queues_a_bounded_number_of_finishes() {
    let mut rig = Rig::new(Setup {
        input_capacity: 128,
        max_finishes: 4,
        script: Script::Frames,
        ..Setup::default()
    });
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Audio(speech(48_000, 0, 1.0))))
        .unwrap();
    for _ in 0..100 {
        s.input
            .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
            .unwrap();
    }
    rig.tick();
    let queued = s.input.max_capacity() - s.input.capacity();
    assert!(
        queued >= 100 - 4,
        "the engine took {} finishes in one tick",
        100 - queued
    );
    let mut answers = 0;
    for _ in 0..400 {
        rig.tick();
        while let Ok(e) = s.events.try_recv() {
            answers += usize::from(matches!(
                e,
                Event::Final {
                    cause: Cause::Finish,
                    ..
                }
            ));
        }
    }
    assert_eq!(answers, 100, "every finish is answered in time");
}

#[test]
fn a_session_dropped_mid_finish_leaves_the_others_finish_answered() {
    let mut rig = Rig::new(Setup { ..Setup::default() });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let (gone, mut other) = (
        rig.handle.open(config).unwrap(),
        rig.handle.open(config).unwrap(),
    );
    let n = spills_two_windows();
    gone.input
        .try_send((rig.clock.now(), Input::Audio(speech(n, 0, 1.0))))
        .unwrap();
    other
        .input
        .try_send((rig.clock.now(), Input::Audio(speech(n, 500, 1.0))))
        .unwrap();
    for _ in 0..20 {
        rig.tick();
    }
    gone.input
        .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
        .unwrap();
    rig.tick();
    drop(gone);
    rig.tick();
    while other.events.try_recv().is_ok() {}
    other
        .input
        .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
        .unwrap();
    for _ in 0..4 {
        rig.tick();
    }
    assert!(
        std::iter::from_fn(|| other.events.try_recv().ok()).any(|e| matches!(
            e,
            Event::Final {
                cause: Cause::Finish,
                ..
            }
        )),
        "the other stream's finish is answered"
    );
}

#[test]
fn a_backend_failure_mid_finish_ends_that_stream_and_the_others_go_on() {
    let mut rig = Rig::new(Setup {
        groups: vec![(160, k2_160()), (80, nemo_80())],
        ..Setup::default()
    });
    let (failing, mut other) = (
        rig.handle
            .open(StreamConfig {
                lookahead_ms: 160,
                endpointing_ms: None,
                background: false,
                turn_audio: false,
                isolate: false,
                word_hold_windows: 0,
                prompt: None,
            })
            .unwrap(),
        rig.handle
            .open(StreamConfig {
                lookahead_ms: 80,
                endpointing_ms: None,
                background: false,
                turn_audio: false,
                isolate: false,
                word_hold_windows: 0,
                prompt: None,
            })
            .unwrap(),
    );
    let n = spills_two_windows();
    failing
        .input
        .try_send((rig.clock.now(), Input::Audio(speech(n, 0, 1.0))))
        .unwrap();
    for _ in 0..20 {
        rig.tick();
    }
    failing
        .input
        .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
        .unwrap();
    // The next step is the padding's first.
    rig.engine.backend_mut().fail_in(0);
    rig.tick();
    assert_eq!(rig.reports.last().unwrap().failures.len(), 1);
    other
        .input
        .try_send((rig.clock.now(), Input::Audio(speech(8000, 0, 1.0))))
        .unwrap();
    other
        .input
        .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
        .unwrap();
    // Its backlog of six 80 ms windows runs on the live row first.
    for _ in 0..12 {
        rig.tick();
    }
    assert!(
        std::iter::from_fn(|| other.events.try_recv().ok()).any(|e| matches!(
            e,
            Event::Final {
                cause: Cause::Finish,
                ..
            }
        )),
        "a finish runs after the failure"
    );
}

/// A finish pads as a close does, so its answer is what a
/// close on the same audio reports, the padding's tokens included.
#[test]
fn a_finish_answers_what_a_close_on_the_same_audio_reports() {
    let audio = speech(40_000, 0, 1.0);
    for (n, tail) in [
        (20_000, 37),
        (21_111, 80),
        (9000, 5),
        (30_000, 64),
        (19_260, 40),
    ] {
        let mut finished = Plan::new(160, None);
        let t = finished.stream(0, &audio[..n]);
        finished.at(t, Act::Finish(audio[n..n + tail].to_vec()));
        let t = finished.stream(t, &audio[n..n + 8000]);
        finished.at(t, Act::Close);
        let mut closed = Plan::new(160, None);
        let t = closed.stream(0, &audio[..n + tail]);
        closed.at(t, Act::Close);
        let answer = finals(&alone(Setup::default, &finished)).remove(0);
        assert_eq!(answer.0, Cause::Finish);
        let close = finals(&alone(Setup::default, &closed)).remove(0).1;
        assert!(!close.is_empty(), "{n} + {tail}: nothing to compare");
        assert_eq!(answer.1, close, "{n} samples and a {tail}-sample tail");
    }
}

#[test]
fn the_tail_counts_toward_a_finish_and_a_close() {
    let f = k2_160();
    let tail = 40;
    // Where the tail moves the cut into another window.
    let n = (8000..40_000)
        .find(|&n| f.windows_for(f.cut(n + tail, HOP)) > f.windows_for(f.cut(n, HOP)))
        .expect("a tail that moves the cut past a window");
    let setup = || Setup {
        script: Script::Frames,
        ..Setup::default()
    };
    let audio = speech(n + tail, 0, 1.0);
    let mut finished = Plan::new(160, None);
    let t = finished.stream(0, &audio[..n]);
    finished.at(t, Act::Finish(audio[n..].to_vec()));
    finished.at(t, Act::Close);
    let answer: Vec<usize> = finals(&alone(setup, &finished))[0]
        .1
        .iter()
        .map(|t| t.frame)
        .collect();
    // The window the tail completes, then 4 frames of zeros.
    let windows = f.windows_for(f.cut(n + tail, HOP)) + 4usize.div_ceil(f.frames());
    assert_eq!(answer, (0..windows * f.frames()).collect::<Vec<_>>());

    let mut rig = Rig::new(setup());
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Audio(audio[..n].to_vec())))
        .unwrap();
    s.input
        .try_send((
            rig.clock.now(),
            Input::Close {
                tail: audio[n..].to_vec(),
            },
        ))
        .unwrap();
    let mut frames = Vec::new();
    for _ in 0..40 {
        rig.tick();
        while let Ok(e) = s.events.try_recv() {
            if let Event::Final { tokens, .. } = e {
                frames.extend(tokens.iter().map(|t| t.frame));
            }
        }
    }
    assert_eq!(
        frames,
        (0..windows * f.frames()).collect::<Vec<_>>(),
        "the close runs the window its tail completes, then 4 frames of zeros"
    );
}

/// Every window covering a closed stream's cut reports
/// its lag, and none of the close's windows of zeros does.
#[test]
fn a_closed_stream_reports_a_lag_for_each_window_covering_its_cut_and_none_past() {
    let n = 20_000;
    let audio = speech(n, 0, 1.0);
    for (ms, f) in [
        (80, nemo_80()),
        (160, Framing::new(16, 25, 16, 2).unwrap()),
        (560, Framing::new(56, 65, 56, 7).unwrap()),
        (1120, Framing::new(112, 121, 112, 14).unwrap()),
    ] {
        let mut rig = Rig::new(Setup {
            groups: vec![(ms, f)],
            ..Setup::default()
        });
        let mut p = Plan::new(ms, None);
        let t = p.stream(0, &audio);
        p.at(t, Act::Close);
        run(&mut rig, &[p]);
        assert_eq!(rig.lags().len(), f.windows_for(f.cut(n, HOP)), "{ms} ms");
    }
}

/// A close and a finish each run windows of zeros covering at
/// least 4 encoder frames past their padded windows and keep their tokens.
#[test]
fn a_close_and_a_finish_each_report_four_frames_past_their_windows() {
    let framings = [
        (80, nemo_80()),
        (160, Framing::new(16, 25, 16, 2).unwrap()),
        (560, Framing::new(56, 65, 56, 7).unwrap()),
        (1120, Framing::new(112, 121, 112, 14).unwrap()),
    ];
    let n = 20_000;
    let audio = speech(n, 0, 1.0);
    for (ms, f) in framings {
        let setup = || Setup {
            groups: vec![(ms, f)],
            // A token on every encoder frame, sound or not.
            script: Script::Frames,
            ..Setup::default()
        };
        let cut = f.cut(n, HOP);
        let mut closed = Plan::new(ms, None);
        let t = closed.stream(0, &audio);
        closed.at(t, Act::Close);
        let frames: Vec<usize> = finals(&alone(setup, &closed))
            .into_iter()
            .flat_map(|(_, tokens)| tokens)
            .map(|t| t.frame)
            .collect();
        let windows = f.windows_for(cut) + 4usize.div_ceil(f.frames());
        assert!(windows * f.frames() >= cut + 4, "{ms} ms");
        assert_eq!(
            frames,
            (0..windows * f.frames()).collect::<Vec<_>>(),
            "{ms} ms: the close"
        );
        let mut finished = Plan::new(ms, None);
        let t = finished.stream(0, &audio);
        finished.at(t, Act::Finish(vec![]));
        finished.at(t, Act::Close);
        let answer = finals(&alone(setup, &finished)).remove(0);
        assert_eq!(answer.0, Cause::Finish);
        assert_eq!(
            answer.1.iter().map(|t| t.frame).collect::<Vec<_>>(),
            (0..windows * f.frames()).collect::<Vec<_>>(),
            "{ms} ms: the finish"
        );
    }
}

#[test]
fn opening_on_a_stopped_engine_gives_the_place_back() {
    let rig = Rig::new(Setup::default());
    let handle = rig.handle.clone();
    drop(rig);
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    assert_eq!(handle.open(config).err(), Some(Refusal::Stopped));
    assert_eq!(handle.admission().open(), (0, vec![0]));
}

#[test]
fn settings_that_would_stall_the_engine_are_refused() {
    let spec = || BackendSpec {
        rows: 16,
        max_span: 8,
        by_index: false,
        n_mels: 128,
        blank: 1024,
        symbols: 3,
        prompts: 0,
        groups: vec![GroupSpec {
            lookahead_ms: 160,
            framing: k2_160(),
            max_step_rows: None,
        }],
    };
    let clock: Arc<dyn Clock> = Arc::new(ManualClock::new());
    let err = |change: &dyn Fn(&mut Config)| {
        let mut c = Config::new(model_config(), nemo_fb(), text());
        c.max_streams = 8;
        change(&mut c);
        Engine::new(c, Fake::new(spec(), Script::Hashed), clock.clone()).err()
    };
    assert_eq!(err(&|c| c.max_finishes = 0), Some(ConfigError::Finishes));
    assert_eq!(err(&|c| c.max_step_runs = 0), Some(ConfigError::StepCap));
    assert_eq!(err(&|c| c.max_step_rows = 0), Some(ConfigError::StepCap));
    assert_eq!(err(&|c| c.tick = Duration::ZERO), Some(ConfigError::Tick));
    let curve = Curve {
        top: 8,
        points: vec![(8, Duration::from_millis(8))],
    };
    let budget = |curves: usize| Budget {
        tick: TICK,
        a: Duration::ZERO,
        b: Duration::ZERO,
        c: Duration::ZERO,
        curves: vec![curve.clone(); curves],
        isolator: None,
    };
    assert_eq!(
        err(&|c| c.budget = Some(budget(2))),
        Some(ConfigError::Curves {
            curves: 2,
            groups: 1
        })
    );
    assert_eq!(err(&|c| c.budget = Some(budget(1))), None);
    // A window is 25 frames: 24 hops and half the STFT window past its first.
    assert_eq!(
        err(&|c| c.max_backlog = 4039),
        Some(ConfigError::Backlog {
            got: 4039,
            need: 4040
        })
    );
    assert_eq!(err(&|c| c.max_backlog = 4040), None);
    let mut capped = spec();
    capped.groups[0].max_step_rows = Some(0);
    let c = {
        let mut c = Config::new(model_config(), nemo_fb(), text());
        c.max_streams = 8;
        c
    };
    assert_eq!(
        Engine::new(c, Fake::new(capped, Script::Hashed), clock.clone()).err(),
        Some(ConfigError::StepCap),
        "a group whose steps may take no rows"
    );
}

#[test]
fn each_step_reports_the_tokens_it_emitted() {
    let mut rig = Rig::new(Setup::default());
    let mut plans = Vec::new();
    for i in 0..3 {
        let mut p = Plan::new(160, Some(240));
        p.start = 7 * i;
        let t = p.stream(0, &speech(2 * RATE, 4000 * i, 1.0));
        p.at(t, Act::Close);
        plans.push(p);
    }
    let events = run(&mut rig, &plans);
    let reported: usize = rig
        .reports
        .iter()
        .flat_map(|r| &r.steps)
        .map(|st| st.tokens)
        .sum();
    let sent: usize = events.iter().map(|e| partial_tokens(e).len()).sum();
    assert!(sent > 30, "{sent} tokens");
    assert_eq!(reported, sent);
}

/// 24 streams starting a tick apart, each stepping half a second at its own
/// phase, then all handed one window more on one tick: their rows lie in
/// alternating sets, and one window of each is due at once.
fn scattered_burst() -> Vec<Plan> {
    let shift = 16 * 160;
    (0..24)
        .map(|i| {
            let mut p = Plan::new(160, None);
            p.start = i;
            let first = RATE / 2 + 320 * (i % 5);
            let speech = speech(first + shift, 1000 * i, 1.0);
            p.at(0, Act::Audio(speech[..first].to_vec()));
            p.at(60 - i, Act::Audio(speech[first..].to_vec()));
            p.at(90 - i, Act::Close);
            p
        })
        .collect()
}

#[test]
fn a_scattered_burst_steps_within_the_caps_and_every_window_runs_in_time() {
    // A step wider than a run spans gaps rather than packing, so the burst
    // scatters over runs as it would where rows are short.
    let setup = |runs: usize, rows: usize| {
        move || Setup {
            max_streams: 32,
            max_span: 4,
            max_step_runs: runs,
            max_step_rows: rows,
            ..Setup::default()
        }
    };
    let plans = scattered_burst();
    let mut open = Rig::new(setup(usize::MAX, usize::MAX)());
    let uncapped = run(&mut open, &plans);
    let widest = open
        .engine
        .backend()
        .log
        .iter()
        .map(|l| l.runs)
        .max()
        .unwrap();
    assert!(widest > 4, "the burst scatters into {widest} runs uncapped");

    let mut rig = Rig::new(setup(4, 16)());
    let capped = run(&mut rig, &plans);
    let log = &rig.engine.backend().log;
    assert!(log.iter().all(|l| l.runs <= 4 && l.rows <= 16), "{log:?}");
    // Each run takes at least one member, so a step at its cap of 4 runs
    // still takes 4 of the 24 windows due at once: the last runs within 6
    // ticks of being ready.
    let worst = rig.lags().into_iter().max().unwrap();
    assert!(worst < 6 * TICK, "{worst:?}");
    assert_eq!(capped, uncapped, "deferring a window changes no result");
}

#[test]
fn finishes_under_the_smallest_caps_answer_as_uncapped() {
    // A finish's padding queues behind the audio received before it, and a
    // step's caps only defer windows.
    let setup = |runs: usize, rows: usize| {
        move || Setup {
            max_streams: 32,
            max_step_runs: runs,
            max_step_rows: rows,
            ..Setup::default()
        }
    };
    let mut plans = Vec::new();
    for i in 0..12usize {
        let mut p = Plan::new(160, None);
        p.start = i % 3;
        let t = p.stream(0, &speech(16_000, 500 * i, 1.0));
        p.at(t, Act::Finish(vec![]));
        let t = p.stream(t, &speech(8_000, 7 * i, 1.0));
        p.at(t, Act::Finish(vec![]));
        let t = p.stream(t, &speech(4_000, 3, 1.0));
        p.at(t, Act::Close);
        plans.push(p);
    }
    let uncapped = run(&mut Rig::new(setup(usize::MAX, usize::MAX)()), &plans);
    let mut rig = Rig::new(setup(1, 1)());
    let capped = run(&mut rig, &plans);
    assert!(rig.engine.backend().log.iter().all(|l| l.rows <= 1));
    assert_eq!(capped, uncapped);
}

#[test]
fn under_a_cap_that_binds_every_tick_every_stream_takes_its_turn() {
    // Six streams handed two seconds each at once: a window of every one is
    // due on every tick, and three rows a step take half of them.
    let mut rig = Rig::new(Setup {
        max_streams: 8,
        max_step_rows: 3,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let mut sessions: Vec<Session> = (0..6)
        .map(|i| {
            let s = rig.handle.open(config).unwrap();
            s.input
                .try_send((
                    rig.clock.now(),
                    Input::Audio(speech(2 * RATE, 4000 * i, 1.0)),
                ))
                .unwrap();
            s
        })
        .collect();
    let mut stepped: Vec<Vec<usize>> = vec![Vec::new(); 6];
    for tick in 0..60 {
        rig.tick();
        for (i, s) in sessions.iter_mut().enumerate() {
            while let Ok(e) = s.events.try_recv() {
                if matches!(e, Event::Stepped { .. }) {
                    stepped[i].push(tick);
                }
            }
        }
    }
    let log = &rig.engine.backend().log;
    assert!(log.iter().all(|l| l.rows <= 3), "{log:?}");
    assert!(
        log.iter().take(10).all(|l| l.members == 3),
        "the cap binds: {log:?}"
    );
    for (i, ticks) in stepped.iter().enumerate() {
        assert!(ticks.len() >= 10, "stream {i}: {ticks:?}");
        assert!(
            ticks[0] <= 2,
            "stream {i} waited for its first turn: {ticks:?}"
        );
        assert!(
            ticks.windows(2).all(|w| w[1] - w[0] <= 2),
            "stream {i} waited more than two ticks between turns: {ticks:?}"
        );
    }
}

/// Eleven streams handed four seconds each at once, four rows a step: a
/// window of every stream is due on every tick, every step is full, and the
/// least lately stepped go first, so each step joins the rest of one
/// earlier step's members to the head of the next. What each of the first
/// twenty steps ran and copied.
fn backlog_steps(by_index: bool) -> Vec<StepLog> {
    backlog(by_index).engine.backend().log.clone()
}

/// `backlog_steps`' rig, after its twenty ticks.
fn backlog(by_index: bool) -> Rig {
    let mut rig = Rig::new(Setup {
        max_streams: 11,
        max_step_rows: 4,
        by_index,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let sessions: Vec<Session> = (0..11)
        .map(|i| {
            let s = rig.handle.open(config).unwrap();
            s.input
                .try_send((
                    rig.clock.now(),
                    Input::Audio(speech(4 * RATE, 4000 * i, 1.0)),
                ))
                .unwrap();
            s
        })
        .collect();
    for _ in 0..20 {
        rig.tick();
    }
    drop(sessions);
    rig
}

/// Three streams in step from tick 0 and three from tick 1, so two cohorts
/// whose windows fall due a tick apart, and one more from tick 0 that falls
/// a tick behind for good two seconds in: from then on its windows fall
/// due with the other cohort's. What each step ran and copied.
fn slipped_steps(by_index: bool) -> Vec<StepLog> {
    let mut rig = Rig::new(Setup {
        by_index,
        ..Setup::default()
    });
    let audio = |i: usize| speech(4 * RATE, 4000 * i, 1.0);
    let mut plans: Vec<Plan> = (0..6)
        .map(|i| {
            let mut p = Plan::new(160, None);
            p.start = i / 3;
            let end = p.stream(0, &audio(i));
            p.at(end, Act::Close);
            p
        })
        .collect();
    let mut slips = Plan::new(160, None);
    let whole = audio(6);
    let (head, tail) = whole.split_at(100 * PER_TICK);
    let late = slips.stream(0, head) + 1;
    let end = slips.stream(late, tail);
    slips.at(end, Act::Close);
    plans.push(slips);
    run(&mut rig, &plans);
    rig.engine.backend().log.clone()
}

/// For a backend that takes row indices a step's cost does not
/// depend on which earlier step its members last stepped in. Under a
/// backlog every step is full and none copies a row: each stream's row gets
/// its starting state in the first three steps and is where it is from then
/// on.
#[test]
fn a_backend_that_takes_row_indices_copies_no_row_under_a_backlog() {
    let log = backlog_steps(true);
    assert!(
        log.len() == 20 && log.iter().all(|l| l.members == 4 && l.rows == 4),
        "every step full: {log:?}"
    );
    let copies: Vec<usize> = log.iter().map(|l| l.copies).collect();
    assert_eq!(copies, vec![0; 20], "rows copied, step by step");
    let inits: Vec<usize> = log.iter().map(|l| l.inits).collect();
    assert_eq!(inits[..3], [4, 4, 3], "eleven streams' first steps");
    assert_eq!(inits[3..], [0; 17], "starting states after them");
}

/// Nor does a stream that slips to another cohort's tick move:
/// it steps there where its row is.
#[test]
fn a_backend_that_takes_row_indices_copies_no_row_after_a_slipped_tick() {
    let log = slipped_steps(true);
    let copies: Vec<(usize, usize)> = log
        .iter()
        .enumerate()
        .filter(|(_, l)| l.copies > 0)
        .map(|(i, l)| (i, l.copies))
        .collect();
    assert!(copies.is_empty(), "steps that copied rows: {copies:?}");
    assert_eq!(log.iter().map(|l| l.inits).sum::<usize>(), 7);
    // The slipped stream steps with the other cohort: four members a step there.
    assert!(log.iter().any(|l| l.members == 4), "{log:?}");
}

/// Each step's report carries the rows the backend was told to copy: some
/// under the packing's backlog, none by index.
#[test]
fn each_step_reports_the_rows_it_copied() {
    for by_index in [false, true] {
        let rig = backlog(by_index);
        let reported: Vec<usize> = rig
            .reports
            .iter()
            .flat_map(|r| &r.steps)
            .map(|s| s.copies)
            .collect();
        let told: Vec<usize> = rig.engine.backend().log.iter().map(|l| l.copies).collect();
        assert_eq!(reported, told, "by index: {by_index}");
        assert_eq!(
            reported.iter().sum::<usize>() == 0,
            by_index,
            "{reported:?}"
        );
    }
}

/// The two scenes reach the packing: on a backend of contiguous ranges both
/// copy rows.
#[test]
fn the_backlog_and_the_slipped_tick_copy_rows_on_a_backend_of_contiguous_ranges() {
    for (scene, log) in [
        ("backlog", backlog_steps(false)),
        ("slipped tick", slipped_steps(false)),
    ] {
        assert!(log.iter().any(|l| l.copies > 0), "{scene}: {log:?}");
    }
}

/// Each step costs 50 ms of the manual clock, so a tick that steps overruns
/// its 20 ms.
fn overrunning() -> Rig {
    Rig::new(Setup {
        cost: Some((Duration::from_millis(50), Duration::ZERO)),
        ..Setup::default()
    })
}

/// The samples window `k` of a 160 ms stream needs.
fn needs(k: usize) -> usize {
    let f = model_config();
    k2_160().samples_for(k, f.hop_length, f.win_length)
}

fn lags(rig: &Rig) -> Vec<Duration> {
    rig.reports
        .iter()
        .flat_map(|r| r.lags.iter().map(|&(_, d)| d))
        .collect()
}

const LIVE_160: StreamConfig = StreamConfig {
    lookahead_ms: 160,
    endpointing_ms: None,
    background: false,
    turn_audio: false,
    isolate: false,
    word_hold_windows: 0,
    prompt: None,
};

#[test]
fn a_windows_lag_counts_from_the_arrival_of_the_audio_that_completes_it() {
    let mut rig = overrunning();
    let audio = speech(needs(1), 0, 1.0);
    let s = rig.handle.open(LIVE_160).unwrap();
    let t0 = rig.clock.now();
    s.input
        .try_send((t0, Input::Audio(audio[..needs(0)].to_vec())))
        .unwrap();
    rig.tick();
    // The rest of window 1 arrived while that tick's step ran: all but its
    // last sample 10 ms in, the last 30 ms in.
    let last = needs(1) - 1;
    s.input
        .try_send((
            t0 + Duration::from_millis(10),
            Input::Audio(audio[needs(0)..last].to_vec()),
        ))
        .unwrap();
    let arrived = t0 + Duration::from_millis(30);
    s.input
        .try_send((arrived, Input::Audio(audio[last..].to_vec())))
        .unwrap();
    let t1 = rig.clock.now();
    assert!(t1 > arrived, "the tick overran");
    rig.tick();
    let step = Duration::from_millis(50);
    assert_eq!(lags(&rig), [step, t1 + step - arrived]);
}

/// The lags of a stream that sends a second of speech by the tick, then
/// `last` stamped `early` before the tick it is sent in, on a clock where
/// every step overruns its tick.
fn lags_with_last_input_early(last: Input, early: Duration) -> Vec<Duration> {
    let mut rig = overrunning();
    let audio = speech(needs(2) + 1000, 0, 1.0);
    let s = rig.handle.open(LIVE_160).unwrap();
    for chunk in audio.chunks(PER_TICK) {
        s.input
            .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
            .unwrap();
        rig.tick();
    }
    let at = rig.clock.now() - early;
    s.input.try_send((at, last)).unwrap();
    for _ in 0..40 {
        rig.tick();
    }
    lags(&rig)
}

#[test]
fn a_finishes_and_a_closes_windows_count_from_when_they_arrived() {
    let d = Duration::from_millis(20);
    for last in [
        Input::Finish { tail: vec![] },
        Input::Close { tail: vec![] },
    ] {
        let on_time = lags_with_last_input_early(last.clone(), Duration::ZERO);
        let early = lags_with_last_input_early(last.clone(), d);
        assert_eq!(on_time.len(), early.len(), "{last:?}");
        let moved: Vec<Duration> = on_time
            .iter()
            .zip(&early)
            .filter(|(a, b)| a != b)
            .map(|(a, b)| *b - *a)
            .collect();
        assert!(
            !moved.is_empty() && moved.iter().all(|&m| m == d),
            "{last:?}: the windows it completes count {d:?} more, the rest the same: {on_time:?} and {early:?}"
        );
    }
}

/// Each stream's events, with the tick each `Stepped` came in, for streams
/// sending a second of speech by the tick, on a step that takes one window;
/// `stamp` gives stream `i`'s arrival for audio sent at `now`.
fn turns(stamp: impl Fn(usize, Instant) -> Instant) -> Vec<Vec<(usize, Event)>> {
    let mut rig = Rig::new(Setup {
        max_step_runs: 1,
        max_step_rows: 1,
        ..Setup::default()
    });
    let mut streams: Vec<Session> = (0..4).map(|_| rig.handle.open(LIVE_160).unwrap()).collect();
    let audio = speech(RATE, 0, 1.0);
    let mut events: Vec<Vec<(usize, Event)>> = streams.iter().map(|_| Vec::new()).collect();
    for tick in 0..120 {
        let chunk = audio.chunks(PER_TICK).nth(tick);
        for (i, s) in streams.iter().enumerate() {
            if let Some(chunk) = chunk {
                let at = stamp(i, rig.clock.now());
                s.input
                    .try_send((at, Input::Audio(chunk.to_vec())))
                    .unwrap();
            }
        }
        rig.tick();
        for (i, s) in streams.iter_mut().enumerate() {
            while let Ok(e) = s.events.try_recv() {
                events[i].push((tick, e));
            }
        }
    }
    events
}

#[test]
fn when_audio_arrived_does_not_change_whose_window_steps_first() {
    let same = turns(|_, now| now);
    // The last stream opened's audio arrived first, the first's last.
    let reversed = turns(|i, now| now - Duration::from_millis(5 * (i as u64 + 1)));
    assert!(same.iter().all(|e| !e.is_empty()));
    assert_eq!(same, reversed);
}

/// Each of `streams` streams sent 2 s of audio at once, on an engine whose
/// steps take at most 8 rows: the most slots one of ticks 5 to 25 hands to
/// the layout's plans, every stream with a window due in each.
fn planned_past_the_cap(streams: usize) -> usize {
    let mut rig = Rig::new(Setup {
        max_streams: streams,
        max_step_rows: 8,
        overlap: false,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let chunk = speech(2560, 0, 1.0);
    let sessions: Vec<Session> = (0..streams)
        .map(|_| {
            let s = rig.handle.open(config).unwrap();
            for _ in 0..2 * RATE / 2560 {
                s.input
                    .try_send((rig.clock.now(), Input::Audio(chunk.clone())))
                    .unwrap();
            }
            s
        })
        .collect();
    let mut most = 0;
    for tick in 0..25 {
        let before = rig.engine.planned.load(Ordering::Relaxed);
        rig.tick();
        let planned = rig.engine.planned.load(Ordering::Relaxed) - before;
        let members: usize = rig
            .reports
            .last()
            .unwrap()
            .steps
            .iter()
            .map(|s| s.members)
            .sum();
        if tick >= 5 {
            assert_eq!(members, 8, "tick {tick} of {streams} streams: a full step");
            most = most.max(planned);
        }
    }
    drop(sessions);
    most
}

/// Past capacity, throughput holds, and the tick's host work
/// does not grow with the windows due. Planning a step stands for it: with
/// 32 times the step's cap due each tick, a tick hands the layout's plans no
/// more slots than with 4 times. At 4,000 streams on the RTX PRO 6000 the
/// step rate halved and stayed there until the load stopped.
#[test]
fn a_ticks_planning_does_not_grow_with_the_windows_due_past_the_step_cap() {
    let (four, thirty_two) = (planned_past_the_cap(32), planned_past_the_cap(256));
    assert!(
        thirty_two <= four,
        "a tick planned {thirty_two} slots with 256 streams due against {four} with 32, for steps of 8"
    );
}

/// Floats of features dropped and floats moved to drop them, over 25 ticks of
/// 32 streams each sent `seconds` of audio at once, steps of at most 8 rows.
fn features_dropped_and_moved(seconds: usize) -> (usize, usize) {
    let mut rig = Rig::new(Setup {
        max_streams: 32,
        max_step_rows: 8,
        overlap: false,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let chunk = speech(2560, 0, 1.0);
    let sessions: Vec<Session> = (0..32)
        .map(|_| {
            let s = rig.handle.open(config).unwrap();
            for _ in 0..seconds * RATE / 2560 {
                s.input
                    .try_send((rig.clock.now(), Input::Audio(chunk.clone())))
                    .unwrap();
            }
            s
        })
        .collect();
    for _ in 0..25 {
        rig.tick();
    }
    let totals = rig
        .engine
        .streams
        .values()
        .fold((0, 0), |(d, m), s| (d + s.feats.dropped, m + s.feats.moved));
    drop(sessions);
    totals
}

/// The tick's host work does not grow with a
/// backlog. A window's commit drops the frames no later window reads; dropping them must not move
/// every frame the stream holds behind them, or each commit costs more the
/// further behind its stream is: at 4,000 streams on the RTX PRO 6000 the
/// commit took 26 ms of a 45 ms tick, its streams up to 30 s behind.
#[test]
fn a_commit_moves_no_more_features_than_it_drops_however_far_behind_its_stream_is() {
    for seconds in [2, 16] {
        let (dropped, moved) = features_dropped_and_moved(seconds);
        assert!(dropped > 0, "{seconds} s ahead: no frames dropped");
        assert!(
            moved <= dropped,
            "{seconds} s ahead: {moved} floats moved to drop {dropped}"
        );
    }
}

/// 160 ms windows ticked every 20 ms: 5 s, `CLOSE_BOUND`, is 250 ticks.
const CLOSE_BOUND_TICKS: usize = 250;

/// `Class`: closing windows take only the rows live windows leave. `cap`
/// rows a step; `live` streams each with `seconds` of backlog, which fill
/// every step; and a stream that sends nothing for ten ticks, then half a
/// second and its close at once. Ticks run until `horizon`. The ticks on
/// which each stream stepped a window, the closing one first, and the
/// reports.
fn closing_beside_a_full_live_load(
    cap: usize,
    live: usize,
    seconds: usize,
    horizon: usize,
) -> (usize, Vec<Vec<usize>>, Vec<Report>) {
    let mut rig = Rig::new(Setup {
        max_streams: 8,
        max_step_rows: cap,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let mut closing = rig.handle.open(config).unwrap();
    let mut live: Vec<Session> = (0..live)
        .map(|i| {
            let s = rig.handle.open(config).unwrap();
            s.input
                .try_send((
                    rig.clock.now(),
                    Input::Audio(speech(seconds * RATE, 4000 * i, 1.0)),
                ))
                .unwrap();
            s
        })
        .collect();
    let asked = 10;
    let mut stepped: Vec<Vec<usize>> = vec![Vec::new(); 1 + live.len()];
    for tick in 0..horizon {
        if tick == asked {
            closing
                .input
                .try_send((rig.clock.now(), Input::Audio(speech(RATE / 2, 0, 1.0))))
                .unwrap();
            closing
                .input
                .try_send((rig.clock.now(), Input::Close { tail: vec![] }))
                .unwrap();
        }
        rig.tick();
        let all = std::iter::once(&mut closing).chain(live.iter_mut());
        for (i, s) in all.enumerate() {
            while let Ok(e) = s.events.try_recv() {
                if matches!(e, Event::Stepped { .. }) {
                    stepped[i].push(tick);
                }
            }
        }
    }
    (asked, stepped, rig.reports)
}

/// Every step's members are its windows by class.
fn members_by_class_add_up(reports: &[Report]) {
    for st in reports.iter().flat_map(|r| &r.steps) {
        assert_eq!(
            st.live + st.closing + st.overdue + st.files,
            st.members,
            "{st:?}"
        );
    }
}

#[test]
fn closing_windows_step_after_the_live_streams_windows() {
    let (asked, stepped, reports) = closing_beside_a_full_live_load(2, 2, 20, 150);
    let first = stepped[0][0];
    assert!(
        first > asked + 100,
        "the closing stream stepped on tick {first}, its close asked on {asked}"
    );
    for (i, ticks) in stepped[1..].iter().enumerate() {
        assert!(
            (asked..first).all(|t| ticks.contains(&t)),
            "live stream {i} missed a tick before the closing window's: {ticks:?}"
        );
    }
    members_by_class_add_up(&reports);
}

/// A closing window that has waited 5 s takes rows first, so a close
/// finishes within 5 s and its own windows, one a tick, while live windows
/// fill every step: two rows a step against four live streams' backlogs.
#[test]
fn a_closing_window_that_has_waited_5_s_takes_rows_first() {
    let (asked, stepped, reports) = closing_beside_a_full_live_load(2, 4, 25, 320);
    let f = k2_160();
    let windows = f.windows_to_close(f.cut(RATE / 2, HOP));
    let closing = &stepped[0];
    assert_eq!(closing.len(), windows, "{closing:?}");
    assert_eq!(
        closing[0],
        asked + CLOSE_BOUND_TICKS,
        "the closing stream's first step, its close asked on tick {asked}"
    );
    assert!(
        closing.windows(2).all(|w| w[1] - w[0] == 1),
        "once past the bound, one closing window a tick: {closing:?}"
    );
    // Until then the live streams take both rows of every step.
    for t in asked + 1..closing[0] {
        let live = stepped[1..].iter().filter(|s| s.contains(&t)).count();
        assert_eq!(live, 2, "tick {t}");
    }
    let classes: Vec<(usize, usize, usize)> = reports
        .iter()
        .flat_map(|r| &r.steps)
        .map(|st| (st.live, st.closing, st.overdue))
        .collect();
    assert_eq!(
        classes.iter().filter(|c| c.2 == 1).count(),
        windows,
        "a step of each overdue window"
    );
    assert!(
        classes.iter().all(|c| c.1 == 0),
        "no closing window took a live row"
    );
    members_by_class_add_up(&reports);
}

/// Four live streams in real time, their windows due on the same ticks and
/// filling a step of four rows, and, if `burst`, forty streams that send a
/// second at once and close on tick 40: each waits several window lengths
/// for its turn in the rows the live windows leave. The ticks on which each live stream
/// stepped, and the reports; with a burst, every closing stream's close.
fn live_beside_a_burst_of_closes(burst: bool) -> (Vec<Vec<usize>>, Vec<Report>) {
    let mut rig = Rig::new(Setup {
        max_streams: 48,
        max_step_rows: 4,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let mut live: Vec<Session> = (0..4).map(|_| rig.handle.open(config).unwrap()).collect();
    let mut closers: Vec<Session> = (0..if burst { 40 } else { 0 })
        .map(|_| rig.handle.open(config).unwrap())
        .collect();
    let audio: Vec<Vec<f32>> = (0..4).map(|i| speech(3 * RATE, 3000 * i, 1.0)).collect();
    let (at, mut stepped, mut closed) = (40, vec![Vec::new(); 4], vec![false; closers.len()]);
    for tick in 0..400 {
        for (s, a) in live.iter().zip(&audio) {
            if let Some(chunk) = a.chunks(PER_TICK).nth(tick) {
                s.input
                    .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
                    .unwrap();
            }
        }
        if tick == at {
            for (i, s) in closers.iter().enumerate() {
                s.input
                    .try_send((rig.clock.now(), Input::Audio(speech(RATE, 1000 * i, 1.0))))
                    .unwrap();
                s.input
                    .try_send((rig.clock.now(), Input::Close { tail: vec![] }))
                    .unwrap();
            }
        }
        rig.tick();
        for (i, s) in live.iter_mut().enumerate() {
            while let Ok(e) = s.events.try_recv() {
                if matches!(e, Event::Stepped { .. }) {
                    stepped[i].push(tick);
                }
            }
        }
        for (i, s) in closers.iter_mut().enumerate() {
            while let Ok(e) = s.events.try_recv() {
                if e == Event::Closed {
                    assert!(
                        tick < at + CLOSE_BOUND_TICKS,
                        "closer {i} closed on tick {tick}"
                    );
                    closed[i] = true;
                }
            }
        }
    }
    assert!(
        closed.iter().all(|&c| c),
        "every close answered: {closed:?}"
    );
    (stepped, rig.reports)
}

/// `Class`: a burst of closing windows takes only the rows the live
/// windows leave: the live streams step on the ticks they step without it,
/// and the closes finish in the headroom, none of their windows overdue.
#[test]
fn a_burst_of_closing_windows_never_takes_a_row_a_live_window_is_due_for() {
    let (alone, _) = live_beside_a_burst_of_closes(false);
    let (beside, reports) = live_beside_a_burst_of_closes(true);
    assert_eq!(
        beside, alone,
        "the live streams' steps, a burst of closes beside them or not"
    );
    let steps: Vec<&StepReport> = reports.iter().flat_map(|r| &r.steps).collect();
    assert!(
        steps.iter().any(|st| st.closing > 0),
        "the closes used the headroom"
    );
    assert!(steps.iter().all(|st| st.overdue == 0), "none waited 5 s");
    assert!(
        steps.iter().all(|st| st.members <= 4),
        "the cap binds: {steps:?}"
    );
    members_by_class_add_up(&reports);
}

/// A close's padding is audio like any other. The inbound pass
/// that reads a close appends its zeros once, and their features are
/// computed in that pass's work on the thread pool; the tick's settle
/// computes none, so a burst of closes does not stall the engine thread.
#[test]
fn a_closes_padding_is_computed_in_the_inbound_pass_and_settle_computes_none() {
    let mut rig = Rig::new(Setup {
        max_streams: 64,
        ..Setup::default()
    });
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let n = 20_000;
    let mut sessions: Vec<Session> = (0..32)
        .map(|i| {
            let s = rig.handle.open(config).unwrap();
            s.input
                .try_send((rig.clock.now(), Input::Audio(speech(n, 500 * i, 1.0))))
                .unwrap();
            s
        })
        .collect();
    for _ in 0..20 {
        rig.tick();
    }
    for s in &sessions {
        s.input
            .try_send((rig.clock.now(), Input::Close { tail: vec![] }))
            .unwrap();
    }
    let now = rig.clock.now();
    let turn = rig.engine.ticks + 1;
    rig.engine.split().4.run(turn, now, false);
    let f = k2_160();
    let until = f.windows_to_close(f.cut(n, HOP));
    let computed = |e: &Engine<Fake>| -> Vec<usize> {
        e.streams
            .values()
            .map(|s| s.feats.frames_computed())
            .collect()
    };
    for s in rig.engine.streams.values() {
        assert!(
            matches!(s.closing, Closing::Until(w) if w == until),
            "stream {}: the close not padded to window {until} by the inbound pass",
            s.id
        );
        assert!(
            f.end(until - 1) <= s.feats.frames_computed(),
            "stream {}: the padded windows' features not computed",
            s.id
        );
    }
    let before = computed(&rig.engine);
    let received = |e: &Engine<Fake>| -> Vec<usize> {
        e.streams
            .values()
            .map(|s| s.feats.samples_received())
            .collect()
    };
    let padded = received(&rig.engine);
    rig.engine.settle(&mut Report::default());
    assert_eq!(computed(&rig.engine), before, "settle computed features");
    // The padding is appended once: a later pass adds no zeros.
    rig.engine.split().4.run(turn, now, true);
    assert_eq!(received(&rig.engine), padded, "a second pass padded again");
    assert_eq!(
        computed(&rig.engine),
        before,
        "a second pass computed features"
    );
    for _ in 0..40 {
        rig.tick();
    }
    for s in sessions.iter_mut() {
        let mut last = None;
        while let Ok(e) = s.events.try_recv() {
            last = Some(e);
        }
        assert_eq!(last, Some(Event::Closed));
    }
}

/// The wall time of a tick that takes every close of a burst, on this
/// machine: 2,384 streams at 160 ms and 2,752 at 1120 ms, each with 5 s
/// stepped. Release build: `cargo test --release -p voxasr-engine --lib
/// probe_close_burst_tick_wall_time -- --ignored --nocapture`.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_close_burst_tick_wall_time() {
    for (ms, framing, n) in [
        (160, k2_160(), 2384usize),
        (1120, Framing::new(112, 121, 112, 14).unwrap(), 2752),
    ] {
        let mut rig = Rig::new(Setup {
            groups: vec![(ms, framing)],
            max_streams: n,
            max_span: 8192,
            by_index: true,
            ..Setup::default()
        });
        let config = StreamConfig {
            lookahead_ms: ms,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        };
        let mut s: Vec<Session> = (0..n).map(|_| rig.handle.open(config).unwrap()).collect();
        let audio = speech(5 * RATE, 0, 1.0);
        for x in &s {
            x.input
                .try_send((rig.clock.now(), Input::Audio(audio.clone())))
                .unwrap();
        }
        for _ in 0..60 {
            rig.tick();
            for x in s.iter_mut() {
                while x.events.try_recv().is_ok() {}
            }
        }
        let t = std::time::Instant::now();
        rig.tick();
        let quiet = t.elapsed();
        for x in &s {
            x.input
                .try_send((rig.clock.now(), Input::Close { tail: vec![] }))
                .unwrap();
        }
        let t = std::time::Instant::now();
        rig.tick();
        let close = t.elapsed();
        eprintln!(
            "{ms} ms, {n} streams: a quiet tick {quiet:?}, the tick that takes every close {close:?}"
        );
    }
}

/// The piece the trailing fake emits after an utterance's audio.
const TRAIL: i32 = 999;

fn trailing(after: u64) -> Setup {
    Setup {
        script: Script::Trailing {
            tokens: (0..900).collect(),
            trail: TRAIL,
            after,
        },
        ..Setup::default()
    }
}

/// The model emits an utterance's last piece a few frames after its audio. A finish asked 160 ms after
/// the speech ends answers with it, and the live stream, going on through more silence, does not begin
/// the next utterance with it.
#[test]
fn a_finish_answers_with_the_piece_emitted_after_its_audio() {
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    let t = p.stream(t, &vec![0.0; 160 * 16]);
    p.at(t, Act::Finish(vec![]));
    let t = p.stream(t + 1, &vec![0.0; 480 * 16]);
    let t = p.stream(t, &speech(16_000, 3000, 1.0));
    p.at(t, Act::Close);
    let f = finals(&alone(|| trailing(2), &p));
    let causes: Vec<Cause> = f.iter().map(|x| x.0).collect();
    assert_eq!(causes, [Cause::Finish, Cause::Close], "{f:?}");
    assert_eq!(
        f[0].1.last().map(|t| t.id),
        Some(TRAIL),
        "the answer: {:?}",
        f[0].1
    );
    assert_ne!(
        f[1].1.first().map(|t| t.id),
        Some(TRAIL),
        "the next: {:?}",
        f[1].1
    );
}

/// The samples a finish after `n` received pads with, and the encoder
/// frame its padded windows end at.
fn padded(framing: Framing, n: usize) -> (usize, usize) {
    let until = framing.windows_to_close(framing.cut(n, HOP));
    if until == 0 {
        return (0, 0);
    }
    let samples = framing.samples_for(until - 1, HOP, 400).saturating_sub(n);
    (samples, until * framing.frames())
}

#[test]
fn a_finish_reports_its_padding_before_its_answer() {
    let n = 9000;
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(n, 0, 1.0));
    p.at(t, Act::Finish(vec![]));
    let t = p.stream(t + 1, &speech(3000, 0, 1.0));
    p.at(t, Act::Close);
    let events = alone(Setup::default, &p);
    let at = |pred: &dyn Fn(&Event) -> bool| events.iter().position(pred);
    let (samples, _) = padded(k2_160(), n);
    assert!(
        samples >= 4 * 1280,
        "at least 4 encoder frames of padding: {samples}"
    );
    let pad = at(&|e| matches!(e, Event::Padded { .. })).expect("a Padded event");
    assert_eq!(events[pad], Event::Padded { at: n, samples });
    let answer = at(&|e| {
        matches!(
            e,
            Event::Final {
                cause: Cause::Finish,
                ..
            }
        )
    })
    .unwrap();
    assert!(pad < answer, "the padding is known before the answer");
}

/// Speech of 12 frames, `silence` samples, then a close, at a stop of 480 ms
/// (6 blank frames); the finals' causes and whether the last holds tokens.
fn close_after_silence(silence: usize) -> (Vec<Cause>, bool) {
    let mut audio = speech(15_360, 0, 1.0);
    audio.extend(vec![0.0; silence]);
    let mut p = Plan::new(160, Some(480));
    let t = p.stream(0, &audio);
    p.at(t, Act::Close);
    // A token on every frame with sound, so only silence leaves blanks.
    let setup = || Setup {
        script: Script::Cycle(vec![5, 6, 7]),
        ..Setup::default()
    };
    let f = finals(&alone(setup, &p));
    let held = f.last().is_some_and(|x| !x.1.is_empty());
    (f.into_iter().map(|x| x.0).collect(), held)
}

/// A close's padding is no pause of the speaker's either: with 3 blank
/// frames of audio before the close and a stop of 6, the utterance ends with
/// the close, not an endpoint.
#[test]
fn a_closes_padding_completes_no_stop() {
    let (causes, held) = close_after_silence(3 * 1_280);
    assert_eq!(causes, [Cause::Close], "the padding ended the utterance");
    assert!(held, "the close's final holds the speech");
}

/// Audio that holds the whole stop ends the utterance at an endpoint, ahead
/// of the close's final, which holds nothing.
#[test]
fn a_stop_the_audio_holds_is_an_endpoint_before_the_close() {
    let (causes, held) = close_after_silence(10 * 1_280);
    assert_eq!(causes, [Cause::Endpoint, Cause::Close]);
    assert!(!held, "the close's final is empty");
}

/// The close's cut is the stop's edge to the frame: the first silent frame
/// still holds a token, so 6 frames of silence leave 5 blank labels before
/// the cut, short of the stop's 6, and 7 leave 6.
#[test]
fn the_closes_cut_bounds_the_stop_to_the_frame() {
    assert_eq!(close_after_silence(6 * 1_280).0, [Cause::Close]);
    assert_eq!(
        close_after_silence(7 * 1_280).0,
        [Cause::Endpoint, Cause::Close]
    );
}

/// Blank labels on a finish's padding count toward no endpoint: with a stop
/// far shorter than the padding, a finish asked mid-speech is answered with
/// the speech before it, nothing ended in between.
#[test]
fn a_finishs_padding_ends_no_utterance() {
    let mut p = Plan::new(160, Some(80));
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    p.at(t, Act::Finish(vec![]));
    let t = p.stream(t, &speech(8_000, 0, 1.0));
    p.at(t, Act::Close);
    // A token on every frame with sound: one blank frame is a stop of 80 ms.
    let setup = || Setup {
        script: Script::Cycle(vec![5, 6, 7]),
        ..Setup::default()
    };
    let f = finals(&alone(setup, &p));
    assert_eq!(f[0].0, Cause::Finish, "{f:?}");
    assert!(!f[0].1.is_empty(), "the answer holds the speech: {f:?}");
}

/// The finish clears the endpointer: right after its answer,
/// the stream's endpointer has seen no label, as a fresh stream's.
#[test]
fn a_finish_leaves_the_endpointer_as_a_fresh_streams() {
    let mut rig = Rig::new(Setup::default());
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: Some(480),
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    s.input
        .try_send((rig.clock.now(), Input::Audio(speech(16_000, 0, 1.0))))
        .unwrap();
    for _ in 0..60 {
        rig.tick();
    }
    let id = s.id;
    assert!(
        !rig.engine.streams[&id].endpointer.is_clear(),
        "speech was seen"
    );
    s.input
        .try_send((rig.clock.now(), Input::Finish { tail: vec![] }))
        .unwrap();
    for _ in 0..10 {
        rig.tick();
        let answered = std::iter::from_fn(|| s.events.try_recv().ok()).any(|e| {
            matches!(
                e,
                Event::Final {
                    cause: Cause::Finish,
                    ..
                }
            )
        });
        if answered {
            assert!(rig.engine.streams[&id].endpointer.is_clear());
            return;
        }
    }
    panic!("no answer");
}

/// A scorer that records what it is asked and answers `p` for each.
struct Recording {
    calls: Arc<std::sync::Mutex<Vec<Vec<crate::scorer::Ask>>>>,
    p: f32,
}

impl crate::scorer::Scorer for Recording {
    fn score(&mut self, asked: &[crate::scorer::Ask]) -> Vec<f32> {
        self.calls.lock().unwrap().push(asked.to_vec());
        vec![self.p; asked.len()]
    }
}

/// Asks for a score are answered once a tick, after
/// the steps, every stream's in one call to the scorer, each by its id.
#[test]
fn asks_for_a_score_are_answered_by_id_in_one_call_a_tick() {
    let mut rig = Rig::new(Setup::default());
    let calls = Arc::default();
    rig.engine.set_scorer(Box::new(Recording {
        calls: Arc::clone(&calls),
        p: 0.25,
    }));
    let plans: Vec<Plan> = [7, 8]
        .into_iter()
        .map(|id| {
            let mut p = Plan::new(160, None);
            let t = p.stream(0, &speech(16_000, 0, 0.3));
            p.at(
                t,
                Act::Score {
                    id,
                    pause_ms: 400,
                    from: 0,
                },
            )
            .at(t + 3, Act::Close);
            p
        })
        .collect();
    let events = run(&mut rig, &plans);
    for (got, id) in events.iter().zip([7, 8]) {
        let scored: Vec<&Event> = got
            .iter()
            .filter(|e| matches!(e, Event::Scored { .. }))
            .collect();
        assert_eq!(
            scored,
            [&Event::Scored {
                id,
                probability: 0.25
            }],
            "{got:?}"
        );
    }
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 1, "both asks in one call: {calls:?}");
    let pauses: Vec<u32> = calls[0].iter().map(|a| a.pause_ms).collect();
    assert_eq!(pauses, [400, 400]);
    assert_ne!(calls[0][0].stream, calls[0][1].stream);
}

/// A tick answers its asks after its steps, so a
/// scorer that hears the stream hears the audio stepped that tick: within
/// each tick, the stream's `Scored` comes after its `Stepped`.
#[test]
fn a_ticks_scores_come_after_its_steps() {
    let mut rig = Rig::new(Setup::default());
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    let mut ticks: Vec<Vec<Event>> = Vec::new();
    for (t, chunk) in speech(32_000, 0, 0.3).chunks(PER_TICK).enumerate() {
        s.input
            .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
            .unwrap();
        if t >= 4 {
            s.input
                .try_send((
                    rig.clock.now(),
                    Input::Score {
                        id: t as u64,
                        pause_ms: 0,
                        from: 0,
                    },
                ))
                .unwrap();
        }
        rig.tick();
        let mut got = Vec::new();
        while let Ok(e) = s.events.try_recv() {
            got.push(e);
        }
        ticks.push(got);
    }
    let both: Vec<&Vec<Event>> = ticks
        .iter()
        .filter(|got| {
            got.iter().any(|e| matches!(e, Event::Stepped { .. }))
                && got.iter().any(|e| matches!(e, Event::Scored { .. }))
        })
        .collect();
    assert!(both.len() >= 3, "ticks that step and score: {ticks:?}");
    for got in both {
        let stepped = got
            .iter()
            .rposition(|e| matches!(e, Event::Stepped { .. }))
            .unwrap();
        let scored = got
            .iter()
            .position(|e| matches!(e, Event::Scored { .. }))
            .unwrap();
        assert!(stepped < scored, "a score before the tick's step: {got:?}");
    }
}

/// A tick's asks go to the scorer after its steps,
/// and their answers reach the streams in the next tick, after that tick's
/// steps.
#[test]
fn a_ticks_asks_are_answered_in_the_next_tick() {
    let mut rig = Rig::new(Setup::default());
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: false,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    let mut ticks: Vec<Vec<Event>> = Vec::new();
    for (t, chunk) in speech(32_000, 0, 0.3).chunks(PER_TICK).enumerate() {
        s.input
            .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
            .unwrap();
        if t == 20 {
            s.input
                .try_send((
                    rig.clock.now(),
                    Input::Score {
                        id: 7,
                        pause_ms: 0,
                        from: 0,
                    },
                ))
                .unwrap();
        }
        rig.tick();
        let mut got = Vec::new();
        while let Ok(e) = s.events.try_recv() {
            got.push(e);
        }
        ticks.push(got);
    }
    let answered: Vec<usize> = ticks
        .iter()
        .enumerate()
        .filter(|(_, got)| got.iter().any(|e| matches!(e, Event::Scored { id: 7, .. })))
        .map(|(t, _)| t)
        .collect();
    assert_eq!(answered, [21], "{ticks:?}");
}

/// A scorer that takes its time: the next tick's steps run while it works,
/// so a step never waits for it.
#[test]
fn the_steps_run_while_the_scorer_works() {
    struct Slow(Arc<std::sync::atomic::AtomicBool>);
    impl crate::scorer::Scorer for Slow {
        fn score(&mut self, asked: &[crate::scorer::Ask]) -> Vec<f32> {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(50));
            self.0.store(false, std::sync::atomic::Ordering::SeqCst);
            vec![0.5; asked.len()]
        }
    }
    let mut rig = Rig::new(Setup::default());
    let busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    rig.engine.set_scorer(Box::new(Slow(Arc::clone(&busy))));
    let overlapped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let (busy, overlapped) = (Arc::clone(&busy), Arc::clone(&overlapped));
        rig.engine.backend_mut().on_step(move || {
            // The scorer took its batch at the end of the last tick.
            std::thread::sleep(std::time::Duration::from_millis(5));
            if busy.load(std::sync::atomic::Ordering::SeqCst) {
                overlapped.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        });
    }
    // An ask every tick, so some tick that steps follows one.
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(32_000, 0, 0.3));
    for k in 10..30 {
        p.at(
            k,
            Act::Score {
                id: k as u64,
                pause_ms: 0,
                from: 0,
            },
        );
    }
    p.at(t + 3, Act::Close);
    let events = run(&mut rig, &[p]).remove(0);
    let answered = events
        .iter()
        .filter(|e| matches!(e, Event::Scored { .. }))
        .count();
    assert_eq!(answered, 20, "{events:?}");
    assert!(
        overlapped.load(std::sync::atomic::Ordering::SeqCst) >= 1,
        "no step ran while the scorer worked"
    );
}

/// The audio each `Act::Score` in `plan` hands the scorer, in order.
fn heard(plan: Plan) -> Vec<Vec<f32>> {
    let mut rig = Rig::new(Setup::default());
    let calls = Arc::default();
    rig.engine.set_scorer(Box::new(Recording {
        calls: Arc::clone(&calls),
        p: 0.0,
    }));
    run(&mut rig, &[plan]);
    let calls = calls.lock().unwrap();
    calls.iter().flatten().map(|a| a.audio.clone()).collect()
}

/// The audio as the scorer hears it: 16-bit, as the stream keeps it.
fn as_kept(audio: &[f32]) -> Vec<f32> {
    audio
        .iter()
        .map(|&x| (x * 32_768.0).round().clamp(-32_768.0, 32_767.0) / 32_768.0)
        .collect()
}

/// The scorer hears the open turn's audio, from the
/// sample the ask names to the last the stream has sent.
#[test]
fn a_scored_streams_ask_carries_its_turn_from_where_it_starts() {
    let audio = speech(32_000, 0, 0.3);
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    let t = p.stream(0, &audio);
    p.at(
        t,
        Act::Score {
            id: 1,
            pause_ms: 160,
            from: 4_000,
        },
    )
    .at(t + 3, Act::Close);
    let got = heard(p);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0], as_kept(&audio[4_000..]));
}

/// A turn longer than 8 s is heard by its last 8 s.
#[test]
fn a_turns_audio_is_its_last_8_s() {
    let audio = speech(10 * 16_000, 0, 0.3);
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    let t = p.stream(0, &audio);
    p.at(
        t,
        Act::Score {
            id: 1,
            pause_ms: 160,
            from: 0,
        },
    )
    .at(t + 3, Act::Close);
    let got = heard(p);
    assert_eq!(got[0].len(), crate::scorer::TURN_SAMPLES);
    assert_eq!(got[0], as_kept(&audio[2 * 16_000..]));
}

/// A turn that starts after the stream's first 8 s is heard from its start:
/// the samples kept are counted from where the ring holds them.
#[test]
fn a_turn_past_the_streams_first_8_s_is_heard_from_its_start() {
    let audio = speech(10 * 16_000, 0, 0.3);
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    let t = p.stream(0, &audio);
    p.at(
        t,
        Act::Score {
            id: 1,
            pause_ms: 160,
            from: 5 * 16_000,
        },
    )
    .at(t + 3, Act::Close);
    let got = heard(p);
    assert_eq!(got[0], as_kept(&audio[5 * 16_000..]));
}

/// A finish's tail is the client's audio and its padding is not: after a
/// finish, the turn's audio runs on from the tail with no zeros in it.
#[test]
fn a_finishs_tail_is_heard_and_its_padding_is_not() {
    let audio = speech(32_000, 0, 0.3);
    let (first, rest) = audio.split_at(16_000);
    let (tail, rest) = rest.split_at(320);
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    let t = p.stream(0, first);
    p.at(t, Act::Finish(tail.to_vec()));
    let t = p.stream(t + 1, rest);
    p.at(
        t,
        Act::Score {
            id: 1,
            pause_ms: 160,
            from: 0,
        },
    )
    .at(t + 3, Act::Close);
    let got = heard(p);
    assert_eq!(got[0], as_kept(&audio));
}

/// A stream opened without `turn_audio` keeps none: its asks carry no audio.
#[test]
fn a_stream_not_scored_keeps_no_audio() {
    let mut p = Plan::new(160, None);
    let t = p.stream(0, &speech(16_000, 0, 0.3));
    p.at(
        t,
        Act::Score {
            id: 1,
            pause_ms: 160,
            from: 0,
        },
    )
    .at(t + 3, Act::Close);
    assert_eq!(heard(p), [Vec::<f32>::new()]);
}

#[test]
fn the_silence_scorer_says_no_turn_is_over() {
    let asks = [crate::scorer::Ask {
        stream: 1,
        pause_ms: 5_000,
        audio: Vec::new(),
    }];
    assert_eq!(
        crate::scorer::Scorer::score(&mut crate::scorer::Silence, &asks),
        [0.0]
    );
}

#[test]
fn the_fake_pause_scorer_is_half_the_pause_in_seconds() {
    let asks: Vec<crate::scorer::Ask> = [0, 600, 1_400, 3_000]
        .into_iter()
        .map(|pause_ms| crate::scorer::Ask {
            stream: 1,
            pause_ms,
            audio: Vec::new(),
        })
        .collect();
    assert_eq!(
        crate::scorer::Scorer::score(&mut crate::scorer::ByPause, &asks),
        [0.0, 0.3, 0.7, 1.0]
    );
}

/// A detector that hears a frame's mean loudness, to the hundredth, as its
/// probability of speech, and records the frames it hears and the streams
/// it forgets.
#[derive(Clone, Default)]
struct Ear {
    frames: Arc<std::sync::Mutex<Vec<crate::voice::Frame>>>,
    forgot: Arc<std::sync::Mutex<Vec<u64>>>,
}

impl crate::voice::Vad for Ear {
    fn speech(&mut self, frames: &[crate::voice::Frame]) -> Vec<f32> {
        self.frames.lock().unwrap().extend_from_slice(frames);
        frames
            .iter()
            .map(|f| {
                let mean = f.audio.iter().map(|x| x.abs()).sum::<f32>() / f.audio.len() as f32;
                (mean * 100.0).round() / 100.0
            })
            .collect()
    }

    fn forget(&mut self, ended: &[u64]) {
        self.forgot.lock().unwrap().extend_from_slice(ended);
    }
}

/// Whole detector frames at each loudness, in order.
fn levels(runs: &[(f32, usize)]) -> Vec<f32> {
    runs.iter()
        .flat_map(|&(x, frames)| std::iter::repeat_n(x, frames * crate::voice::FRAME))
        .collect()
}

/// A scored stream sending `audio` in real time, closed well after it.
fn turn_plan(audio: &[f32]) -> Plan {
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    let t = p.stream(0, audio);
    p.at(t + 5, Act::Close);
    p
}

/// What a detector makes of `plan`, each as (frames heard, the frame the
/// silence starts at): the stream's shared detector state after each tick
/// that changed it, and its `Voice` events.
type Heards = Vec<(u64, Option<u64>)>;

fn listen(ear: &Ear, plan: Plan) -> (Heards, Heards) {
    listen_with(Box::new(ear.clone()), plan)
}

fn listen_with(vad: Box<dyn crate::voice::Vad>, plan: Plan) -> (Heards, Heards) {
    let mut rig = Rig::new(Setup::default());
    rig.engine.set_vad(vad);
    let (states, events, _) = listen_rig(rig, plan);
    (states, events)
}

/// `listen_with` on a rig already set up, with the stream's other events.
fn listen_rig(mut rig: Rig, plan: Plan) -> (Heards, Heards, Vec<String>) {
    let frame = crate::voice::FRAME as u64;
    let as_frames = |(heard, silent_from): (u64, Option<u64>)| {
        assert_eq!(heard % frame, 0, "{heard}");
        (heard / frame, silent_from.map(|s| s / frame))
    };
    let mut s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: plan.lookahead_ms,
            endpointing_ms: plan.endpointing_ms,
            background: plan.background,
            turn_audio: plan.turn_audio,
            isolate: plan.isolate,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    let (mut states, mut events, mut others) = (Vec::new(), Vec::new(), Vec::new());
    for tick in 0..plan.last() + 2_000 {
        for (_, act) in plan.acts.iter().filter(|a| a.0 == tick) {
            s.input.try_send((rig.clock.now(), input(act))).unwrap();
        }
        rig.tick();
        let mut closed = false;
        while let Ok(e) = s.events.try_recv() {
            match e {
                Event::Voice { heard, silent_from } => events.push(as_frames((heard, silent_from))),
                Event::Closed | Event::Failed(_) => closed = true,
                e => others.push(format!("{e:?}")),
            }
        }
        if let Some(v) = &s.voice {
            let now = as_frames(v.read());
            if now.0 > 0 && states.last() != Some(&now) {
                states.push(now);
            }
        }
        if closed {
            return (states, events, others);
        }
    }
    panic!("the stream did not close");
}

/// Checks each report against `want(frames heard)`, and that the reports
/// grow and reach `frames`.
fn reports_follow(got: &[(u64, Option<u64>)], frames: u64, want: impl Fn(u64) -> Option<u64>) {
    assert!(got.windows(2).all(|w| w[0].0 < w[1].0), "{got:?}");
    assert_eq!(got.last().map(|r| r.0), Some(frames), "{got:?}");
    for &(f, silent) in got {
        assert_eq!(silent, want(f), "after {f} frames: {got:?}");
    }
}

/// The detector hears a scored stream's audio as the
/// stream keeps it, in whole frames, a finish's tail in and its padding out.
#[test]
fn the_detector_hears_a_scored_streams_audio_in_whole_frames() {
    let audio = speech(32_000, 0, 0.3);
    let (first, rest) = audio.split_at(16_000);
    let (tail, rest) = rest.split_at(320);
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    let t = p.stream(0, first);
    p.at(t, Act::Finish(tail.to_vec()));
    let t = p.stream(t + 1, rest);
    p.at(t + 5, Act::Close);
    let ear = Ear::default();
    listen(&ear, p);
    let frames = ear.frames.lock().unwrap();
    assert!(frames.iter().all(|f| f.audio.len() == crate::voice::FRAME));
    assert_eq!(
        frames
            .iter()
            .map(|f| f.stream)
            .collect::<HashSet<_>>()
            .len(),
        1
    );
    let heard: Vec<f32> = frames.iter().flat_map(|f| f.audio.clone()).collect();
    let whole = audio.len() / crate::voice::FRAME * crate::voice::FRAME;
    assert_eq!(heard, as_kept(&audio[..whole]));
}

/// Silero's reading as tools/fixtures/vad.py has it: speech from a frame at or
/// over 0.5 until one under 0.35; the silence starts at that frame.
#[test]
fn voice_reports_where_the_clients_silence_starts() {
    let (got, _) = listen(
        &Ear::default(),
        turn_plan(&levels(&[(0.0, 10), (0.9, 10), (0.0, 20)])),
    );
    reports_follow(&got, 40, |f| match f {
        0..=10 => Some(0),
        11..=20 => None,
        _ => Some(20),
    });
}

/// The stream's shared state follows the detector every tick, and a `Voice`
/// event goes only when the silence changes, with the state of that tick.
#[test]
fn voice_events_go_only_when_the_silence_changes() {
    let (states, events) = listen(
        &Ear::default(),
        turn_plan(&levels(&[(0.0, 10), (0.9, 10), (0.0, 20)])),
    );
    assert_eq!(events, [(11, None), (21, Some(20))], "{states:?}");
    for e in &events {
        assert!(states.contains(e), "{e:?} is no tick's state: {states:?}");
    }
    assert_eq!(
        states.len(),
        40,
        "a state for every frame heard: {states:?}"
    );
}

/// A run of speech shorter than 250 ms is none: the silence before it goes
/// on. 224 ms is short, 256 ms is not.
#[test]
fn speech_shorter_than_250_ms_leaves_the_silence_where_it_was() {
    let audio = levels(&[(0.0, 10), (0.9, 7), (0.0, 10), (0.9, 8), (0.0, 10)]);
    let (got, _) = listen(&Ear::default(), turn_plan(&audio));
    reports_follow(&got, 45, |f| match f {
        0..=10 => Some(0),
        11..=17 => None,
        18..=27 => Some(0),
        28..=35 => None,
        _ => Some(35),
    });
}

/// Between the thresholds a frame holds speech under way and starts none;
/// 0.5 starts speech, 0.35 holds it.
#[test]
fn between_the_thresholds_a_frame_holds_speech_and_starts_none() {
    let audio = levels(&[
        (0.0, 5),
        (0.4, 4),
        (0.0, 3),
        (0.5, 1),
        (0.9, 9),
        (0.4, 5),
        (0.35, 2),
        (0.0, 6),
    ]);
    let (got, _) = listen(&Ear::default(), turn_plan(&audio));
    reports_follow(&got, 35, |f| match f {
        0..=12 => Some(0),
        13..=29 => None,
        _ => Some(29),
    });
}

/// The level gate at the setting these tests use: a
/// frame more than 10 dB under the 90th percentile of the last 5 s of speech
/// counts as silence.
const GATE: crate::voice::GateRule = crate::voice::GateRule {
    margin_db: 10.0,
    percentile: 90.0,
    window_ms: 5_000,
};

/// What `Level` makes of `plan` with `gate`, as `listen` has it, and the
/// stream's events besides `Voice`, which carry the recogniser's output.
fn listen_gated(gate: Option<crate::voice::GateRule>, plan: Plan) -> (Heards, Vec<String>) {
    let mut rig = Rig::new(Setup::default());
    rig.engine.set_vad(Box::new(crate::voice::Level));
    rig.engine.set_gate(gate);
    let (states, _, others) = listen_rig(rig, plan);
    (states, others)
}

/// A voice 14 dB under the caller's level
/// counts as silence, where with no gate it is speech. A pause as long as
/// the smoothing comes between, so the voice's level is its own.
#[test]
fn a_quieter_second_voice_counts_as_silence() {
    let audio = levels(&[(0.0, 10), (0.05, 20), (0.0, 20), (0.01, 20), (0.0, 10)]);
    let (gated, _) = listen_gated(Some(GATE), turn_plan(&audio));
    reports_follow(&gated, 80, |f| match f {
        0..=10 => Some(0),
        11..=30 => None,
        _ => Some(30),
    });
    let (open, _) = listen_gated(None, turn_plan(&audio));
    reports_follow(&open, 80, |f| match f {
        0..=10 => Some(0),
        11..=30 => None,
        31..=50 => Some(30),
        51..=70 => None,
        _ => Some(70),
    });
}

/// A gap between words shorter than the smoothing keeps the caller's level:
/// the detector's hold through it stands.
#[test]
fn a_gap_between_words_is_not_silenced() {
    let audio = levels(&[(0.0, 10), (0.05, 20), (0.0005, 8), (0.05, 20), (0.0, 10)]);
    struct Hold;
    impl crate::voice::Vad for Hold {
        fn speech(&mut self, frames: &[crate::voice::Frame]) -> Vec<f32> {
            frames
                .iter()
                .map(|f| match f.audio[0] {
                    0.0 => 0.0,
                    x if x < 0.01 => 0.4,
                    _ => 0.9,
                })
                .collect()
        }

        fn forget(&mut self, _: &[u64]) {}
    }
    let mut rig = Rig::new(Setup::default());
    rig.engine.set_vad(Box::new(Hold));
    rig.engine.set_gate(Some(GATE));
    let (got, _, _) = listen_rig(rig, turn_plan(&audio));
    reports_follow(&got, 68, |f| match f {
        0..=10 => Some(0),
        11..=58 => None,
        _ => Some(58),
    });
}

/// The caller's own speech, within the margin of its level, is never
/// silenced.
#[test]
fn the_callers_own_speech_never_counts_as_silence() {
    let audio = levels(&[
        (0.0, 10),
        (0.05, 10),
        (0.035, 10),
        (0.06, 10),
        (0.04, 10),
        (0.0, 10),
    ]);
    let (got, _) = listen_gated(Some(GATE), turn_plan(&audio));
    reports_follow(&got, 60, |f| match f {
        0..=10 => Some(0),
        11..=50 => None,
        _ => Some(50),
    });
}

/// Before the caller has spoken there is no level, so a quiet voice first is
/// speech, and the gate learns its level from it.
#[test]
fn no_gate_before_the_caller_has_spoken() {
    let audio = levels(&[(0.0, 10), (0.01, 20), (0.0, 10), (0.05, 20), (0.0, 10)]);
    let (gated, _) = listen_gated(Some(GATE), turn_plan(&audio));
    let (open, _) = listen_gated(None, turn_plan(&audio));
    assert_eq!(gated, open);
    reports_follow(&gated, 70, |f| match f {
        0..=10 => Some(0),
        11..=30 => None,
        31..=40 => Some(30),
        41..=60 => None,
        _ => Some(60),
    });
}

/// The gate changes what the detector reports and nothing the recogniser
/// hears: with the hashed script every token follows the features stepped.
#[test]
fn the_recogniser_hears_the_same_audio_with_the_gate() {
    let audio = levels(&[(0.0, 10), (0.05, 20), (0.0, 20), (0.01, 20), (0.0, 10)]);
    let (_, gated) = listen_gated(Some(GATE), turn_plan(&audio));
    let (_, open) = listen_gated(None, turn_plan(&audio));
    assert!(gated.iter().any(|e| e.starts_with("Final")), "{gated:?}");
    assert_eq!(gated, open);
}

/// A tick's whole frames go to the detector after
/// its steps, and the stream's shared state has its answers in the next
/// tick.
#[test]
fn a_ticks_frames_are_reported_in_the_next_tick() {
    let mut rig = Rig::new(Setup::default());
    rig.engine.set_vad(Box::new(Ear::default()));
    let s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: true,
            isolate: false,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    let audio = levels(&[(0.9, 30)]);
    let mut got = Vec::new();
    for (t, chunk) in audio.chunks(PER_TICK).enumerate() {
        s.input
            .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
            .unwrap();
        rig.tick();
        let (heard, _) = s.voice.as_ref().expect("turn audio").read();
        if heard > got.last().map_or(0, |g: &(usize, u64)| g.1) {
            got.push((t, heard));
        }
    }
    let frame = crate::voice::FRAME;
    let want: Vec<(usize, u64)> = (1..audio.len() / PER_TICK)
        .filter(|t| PER_TICK * t / frame > PER_TICK * (t - 1) / frame)
        .map(|t| (t, (PER_TICK * t / frame * frame) as u64))
        .collect();
    assert_eq!(got, want);
}

/// A detector that takes its time: the next tick's steps run while it works.
#[test]
fn the_steps_run_while_the_detector_works() {
    struct Slow(Arc<std::sync::atomic::AtomicBool>);
    impl crate::voice::Vad for Slow {
        fn speech(&mut self, frames: &[crate::voice::Frame]) -> Vec<f32> {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(50));
            self.0.store(false, std::sync::atomic::Ordering::SeqCst);
            vec![0.0; frames.len()]
        }
        fn forget(&mut self, _: &[u64]) {}
    }
    let mut rig = Rig::new(Setup::default());
    let busy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    rig.engine.set_vad(Box::new(Slow(Arc::clone(&busy))));
    let overlapped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let (busy, overlapped) = (Arc::clone(&busy), Arc::clone(&overlapped));
        rig.engine.backend_mut().on_step(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            if busy.load(std::sync::atomic::Ordering::SeqCst) {
                overlapped.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        });
    }
    run(&mut rig, &[turn_plan(&speech(32_000, 0, 0.3))]);
    assert!(
        overlapped.load(std::sync::atomic::Ordering::SeqCst) >= 1,
        "no step ran while the detector worked"
    );
}

/// A stream opened without `turn_audio` gives the detector nothing and gets
/// no reports.
#[test]
fn a_stream_not_scored_is_not_listened_to() {
    let mut p = turn_plan(&speech(16_000, 0, 0.3));
    p.turn_audio = false;
    let ear = Ear::default();
    assert_eq!(listen(&ear, p), (vec![], vec![]));
    assert!(ear.frames.lock().unwrap().is_empty());
}

/// The detector forgets a stream once it has ended, and only then.
#[test]
fn the_detector_forgets_a_stream_once_it_ends() {
    let mut rig = Rig::new(Setup::default());
    let ear = Ear::default();
    rig.engine.set_vad(Box::new(ear.clone()));
    let config = StreamConfig {
        lookahead_ms: 160,
        endpointing_ms: None,
        background: false,
        turn_audio: true,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let mut ended = rig.handle.open(config).unwrap();
    let mut open = rig.handle.open(config).unwrap();
    for chunk in speech(16_000, 0, 0.3).chunks(PER_TICK) {
        for s in [&ended, &open] {
            s.input
                .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
                .unwrap();
        }
        rig.tick();
    }
    assert_eq!(*ear.forgot.lock().unwrap(), Vec::<u64>::new());
    ended
        .input
        .try_send((rig.clock.now(), Input::Close { tail: vec![] }))
        .unwrap();
    let mut closed = false;
    for _ in 0..100 {
        rig.tick();
        while let Ok(e) = ended.events.try_recv() {
            closed |= e == Event::Closed;
        }
        while open.events.try_recv().is_ok() {}
    }
    assert!(closed);
    assert_eq!(*ear.forgot.lock().unwrap(), [ended.id]);
}

/// A detector whose thread has gone hears silence: the speech under way
/// ends, and the reports go on.
#[test]
fn a_lost_detector_hears_silence() {
    struct Dies(usize);
    impl crate::voice::Vad for Dies {
        fn speech(&mut self, frames: &[crate::voice::Frame]) -> Vec<f32> {
            self.0 += 1;
            assert!(self.0 < 20, "the detector fails");
            vec![1.0; frames.len()]
        }
        fn forget(&mut self, _: &[u64]) {}
    }
    let (got, _) = listen_with(Box::new(Dies(0)), turn_plan(&levels(&[(0.9, 60)])));
    let (heard, silent) = *got.last().expect("reports");
    assert_eq!(heard, 60, "{got:?}");
    let from = silent.expect("silent once the detector has gone");
    assert!((8..60).contains(&from), "{got:?}");
}

/// Frames the detector leaves unanswered are heard as silence.
#[test]
fn frames_the_detector_leaves_unanswered_are_silence() {
    struct Mute;
    impl crate::voice::Vad for Mute {
        fn speech(&mut self, _: &[crate::voice::Frame]) -> Vec<f32> {
            Vec::new()
        }
        fn forget(&mut self, _: &[u64]) {}
    }
    let (got, events) = listen_with(Box::new(Mute), turn_plan(&levels(&[(0.9, 30)])));
    assert_eq!(events, [], "silence from the start never changes");
    reports_follow(&got, 30, |_| Some(0));
}

/// A stream keeps its 8 s ring and its detector frames by bulk copies, and
/// they hold what keeping each sample in turn does: the ring the last 8 s of
/// every sample kept and the count of them all, the frames every whole 512
/// of them in order. Chunks of random length run the ring past its wrap and
/// split frames across chunks and calls, and one chunk is longer than the
/// ring.
#[test]
fn bulk_copies_keep_what_sample_by_sample_does() {
    use crate::scorer::{Heard, TURN_SAMPLES, kept};
    use crate::voice::{FRAME, Listening};
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut heard, mut listening) = (Heard::default(), Listening::default());
    let mut all: Vec<i16> = Vec::new();
    let mut framed: Vec<f32> = Vec::new();
    let mut long = true;
    while all.len() < 2 * TURN_SAMPLES + 3 * FRAME + 77 {
        let n = if long && all.len() > TURN_SAMPLES / 2 {
            long = false;
            TURN_SAMPLES + 333
        } else {
            1 + rng.below(1_500) as usize
        };
        // Past full scale too, which the 16-bit samples clip.
        let audio: Vec<f32> = (0..n)
            .map(|_| (rng.below(70_000) as f32 - 35_000.0) / 32_768.0)
            .collect();
        let samples = keep(&audio);
        heard.push(&samples);
        listening.push(&samples);
        all.extend(audio.iter().map(|&x| kept(x)));
        if rng.below(3) == 0 {
            framed.extend(listening.frames(7).into_iter().flat_map(|f| {
                assert_eq!(f.stream, 7);
                assert_eq!(f.audio.len(), FRAME);
                f.audio
            }));
        }
        assert_eq!(heard.total(), all.len() as u64);
        let last = &all[all.len().saturating_sub(TURN_SAMPLES)..];
        let as_f32 = |s: &[i16]| {
            s.iter()
                .map(|&x| f32::from(x) / 32_768.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(heard.since(0), as_f32(last), "after {} samples", all.len());
        let from = rng.below(all.len() as u64 + 1);
        let held_from = all.len() - last.len();
        let want = &all[(from as usize).max(held_from)..];
        assert_eq!(heard.since(from), as_f32(want), "from {from}");
    }
    assert!(!long, "no chunk was longer than the ring");
    framed.extend(listening.frames(7).into_iter().flat_map(|f| f.audio));
    let whole = all.len() / FRAME * FRAME;
    assert_eq!(
        framed,
        all[..whole]
            .iter()
            .map(|&x| f32::from(x) / 32_768.0)
            .collect::<Vec<_>>()
    );
}

// Whole-word finals (`Hold`): an endpoint's final held for whole windows.

/// The first speech's tokens on the fake, a token on every frame with sound.
const FIRST: usize = 18;
/// Silence after which the first speech's endpoint, at 240 ms, falls in the
/// window before the second speech's first token.
const GAP: usize = 5_760;
/// One 160 ms window, in samples and in ticks of real-time audio.
const WINDOW: usize = 2_560;
const WINDOW_TICKS: usize = WINDOW / PER_TICK;

/// The first speech, `gap` samples of silence, then the second.
fn first_and_gap(gap: usize) -> Vec<f32> {
    let mut a = speech(24_000, 0, 1.0);
    a.extend(vec![0.0; gap]);
    a
}

fn second() -> Vec<f32> {
    let mut b = speech(8_000, 5000, 1.0);
    b.extend(vec![0.0; 16_000]);
    b
}

/// Word starts for the first speech, then `next` in turn, then word starts.
fn after_first(next: &[i32]) -> Setup {
    let mut tokens = vec![5; FIRST];
    tokens.extend_from_slice(next);
    Setup {
        script: Script::Cycle(tokens),
        ..Setup::default()
    }
}

/// Both speeches in real time with `gap` between, then a close, at 240 ms
/// endpointing and a hold of `hold` windows.
fn held_plan(gap: usize, hold: usize) -> Plan {
    let mut p = Plan::new(160, Some(240));
    p.word_hold = hold;
    let audio = [first_and_gap(gap), second()].concat();
    let t = p.stream(0, &audio);
    p.at(t, Act::Close);
    p
}

/// Every event of `plan` alone with the tick it came out of, and every lag.
fn held_run(next: &[i32], plan: &Plan) -> (Vec<(usize, Event)>, Vec<Duration>) {
    let mut rig = Rig::new(after_first(next));
    let mut p = plan.clone();
    p.start = 0;
    let events = run_late_timed(&mut rig, &[p], |_, _| false, Late::AfterTick).remove(0);
    (events, rig.lags())
}

/// The tick each final came out of, with its cause and tokens' ids.
fn timed_finals(events: &[(usize, Event)]) -> Vec<(usize, Cause, Vec<i32>)> {
    events
        .iter()
        .filter_map(|(t, e)| match e {
            Event::Final { tokens, cause, .. } => {
                Some((*t, *cause, tokens.iter().map(|k| k.id).collect()))
            }
            _ => None,
        })
        .collect()
}

/// Each partial's utterance and tokens' ids, in order.
fn partials(events: &[(usize, Event)]) -> Vec<(u64, Vec<i32>)> {
    events
        .iter()
        .filter_map(|(_, e)| match e {
            Event::Partial {
                utterance, tokens, ..
            } => Some((*utterance, tokens.iter().map(|k| k.id).collect())),
            _ => None,
        })
        .collect()
}

/// Each event as a mark, in order: `P<utterance>` a partial, `F<cause>` a
/// final, `S<windows>` a step's report, `D` a padding, `C` the close.
fn marks(events: &[(usize, Event)]) -> Vec<String> {
    events
        .iter()
        .filter_map(|(_, e)| match e {
            Event::Partial { utterance, .. } => Some(format!("P{utterance}")),
            Event::Final { cause, .. } => Some(format!("F{cause:?}")),
            Event::Stepped { frames } => Some(format!("S{}", frames / 2)),
            Event::Padded { .. } => Some("D".into()),
            Event::Closed => Some("C".into()),
            _ => None,
        })
        .collect()
}

fn ids(tokens: &[i32]) -> Vec<i32> {
    tokens.to_vec()
}

#[test]
fn without_a_hold_the_fixture_ends_its_first_utterance_the_window_before_the_next_token() {
    let (ev, _) = held_run(&[6], &held_plan(GAP, 0));
    let f = timed_finals(&ev);
    assert_eq!((f[0].1, f[0].2.len()), (Cause::Endpoint, FIRST), "{f:?}");
    let m = marks(&ev);
    let end = m.iter().position(|x| x == "FEndpoint").unwrap();
    let step = end
        + 1
        + m[end + 1..]
            .iter()
            .position(|x| x.starts_with('S'))
            .unwrap();
    assert_eq!(m.get(step + 1).map(String::as_str), Some("P1"), "{m:?}");
}

#[test]
fn a_continuing_token_withdraws_the_end_and_the_utterance_goes_on() {
    let (at0, _) = held_run(&[14], &held_plan(GAP, 0));
    let (held, _) = held_run(&[14], &held_plan(GAP, 1));
    let f0 = timed_finals(&at0);
    let f1 = timed_finals(&held);
    assert_eq!(
        f1[0].2,
        [ids(&f0[0].2), ids(&f0[1].2)].concat(),
        "one utterance, the first speech's tokens and the second's: {f1:?}"
    );
    assert_eq!(f1[0].1, Cause::Endpoint);
    assert!(
        partials(&held)
            .iter()
            .any(|(u, t)| *u == 0 && t.first() == Some(&14)),
        "the second speech's first token is the first utterance's: {:?}",
        partials(&held)
    );
}

#[test]
fn an_endpoint_after_a_withdrawal_is_held_afresh() {
    let (at0, _) = held_run(&[14], &held_plan(GAP, 0));
    let (held, _) = held_run(&[14], &held_plan(GAP, 1));
    let (f0, f1) = (timed_finals(&at0), timed_finals(&held));
    assert_eq!(
        f1[0].0,
        f0[1].0 + WINDOW_TICKS,
        "the second speech's endpoint, a window later: {f0:?} {f1:?}"
    );
}

#[test]
fn a_word_start_sends_the_held_final_and_begins_the_next_utterance() {
    let (at0, _) = held_run(&[6], &held_plan(GAP, 0));
    let (held, _) = held_run(&[6], &held_plan(GAP, 1));
    let strip =
        |f: Vec<(usize, Cause, Vec<i32>)>| f.into_iter().map(|x| (x.1, x.2)).collect::<Vec<_>>();
    assert_eq!(
        strip(timed_finals(&held)),
        strip(timed_finals(&at0)),
        "the finals the endpoint gives as it fires"
    );
    assert_eq!(
        partials(&held),
        partials(&at0),
        "every token in the utterance it is in without a hold"
    );
    assert_eq!(
        timed_finals(&held)[0].0,
        timed_finals(&at0)[0].0 + WINDOW_TICKS,
        "the final waits the window its next token comes in"
    );
    assert_eq!(
        marks(&held),
        marks(&at0),
        "the events in the order they have without a hold"
    );
}

#[test]
fn a_hold_without_a_token_sends_the_final_once_its_windows_pass() {
    let gap = GAP + WINDOW;
    let (at0, _) = held_run(&[14], &held_plan(gap, 0));
    let (held, _) = held_run(&[14], &held_plan(gap, 1));
    let (f0, f1) = (timed_finals(&at0), timed_finals(&held));
    assert_eq!((f1[0].1, f1[0].2.len()), (Cause::Endpoint, FIRST), "{f1:?}");
    assert_eq!(f1[0].0, f0[0].0 + WINDOW_TICKS, "a window later");
    assert_eq!(
        marks(&held),
        marks(&at0),
        "later events wait behind the final"
    );
}

#[test]
fn a_hold_of_two_windows_waits_through_an_empty_window_for_its_token() {
    let gap = GAP + WINDOW;
    let (at0, _) = held_run(&[14], &held_plan(gap, 0));
    let (held, _) = held_run(&[14], &held_plan(gap, 2));
    let (f0, f1) = (timed_finals(&at0), timed_finals(&held));
    assert_eq!(
        f1[0].2,
        [ids(&f0[0].2), ids(&f0[1].2)].concat(),
        "withdrawn: {f1:?}"
    );
}

#[test]
fn a_hold_of_two_windows_passes_before_a_token_two_windows_on() {
    // The next token comes two windows after the hold's first.
    let gap = GAP + 2 * WINDOW;
    let (at0, _) = held_run(&[14], &held_plan(gap, 0));
    let (held, _) = held_run(&[14], &held_plan(gap, 2));
    let (f0, f1) = (timed_finals(&at0), timed_finals(&held));
    assert_eq!(
        (f1[0].1, f1[0].2.len()),
        (Cause::Endpoint, FIRST),
        "not withdrawn: {f1:?}"
    );
    assert_eq!(
        f1[0].0,
        f0[0].0 + 2 * WINDOW_TICKS,
        "two windows from its own endpoint"
    );
}

/// An opening mark straight after a held final, the piece after it
/// continuing its word as `¿` `Q` does, sends the final and opens the next
/// utterance; a closing mark would join it.
#[test]
fn an_opening_mark_after_a_held_final_opens_the_next_utterance() {
    let (out, _) = held_run(&[OPEN, 14], &held_plan(GAP, 1));
    let f = timed_finals(&out);
    assert_eq!(f[0].2, vec![5; FIRST], "the held final as it was: {f:?}");
    assert_eq!(
        f[1].2.first(),
        Some(&OPEN),
        "the next utterance's first token: {f:?}"
    );
    let p = partials(&out);
    let at = p
        .iter()
        .position(|x| x.1.first() == Some(&OPEN))
        .expect("the mark's partial");
    assert_eq!(p[at].0, 1, "in the next utterance: {p:?}");
}

#[test]
fn punctuation_alone_joins_the_held_final_and_the_next_token_decides() {
    let (at0, _) = held_run(&[PERIOD, 6], &held_plan(GAP, 0));
    let (out, _) = held_run(&[PERIOD, 6], &held_plan(GAP, 1));
    let f = timed_finals(&out);
    assert_eq!(
        f[0].2,
        [vec![5; FIRST], vec![PERIOD]].concat(),
        "the period is the held final's: {f:?}"
    );
    let p = partials(&out);
    let at = p
        .iter()
        .position(|x| x.1 == [PERIOD])
        .expect("the period's own partial");
    assert_eq!(p[at].0, 0, "its utterance is the held one: {p:?}");
    assert_eq!(
        p[at + 1].1.first(),
        Some(&6),
        "the word start begins the next utterance: {p:?}"
    );
    assert_eq!(p[at + 1].0, 1);
    let m = marks(&out);
    let fin = m.iter().position(|x| x == "FEndpoint").unwrap();
    assert_eq!(
        m[fin - 1],
        "P0",
        "the period's partial ahead of the final: {m:?}"
    );
    assert_ne!(
        timed_finals(&at0)[0].2,
        f[0].2,
        "without a hold the period is not the first final's"
    );
    let (gone, _) = held_run(&[PERIOD, 14], &held_plan(GAP, 1));
    let g = timed_finals(&gone);
    assert_eq!(
        g[0].2.get(..FIRST + 2),
        Some(&[vec![5; FIRST], vec![PERIOD, 14]].concat()[..]),
        "withdrawn past the period: {g:?}"
    );
}

/// An utterance never starts with punctuation alone (`Lead`): after a
/// final sent at once, or once a hold has run out, the period that comes
/// next is dropped, and the word start after it begins the next utterance.
#[test]
fn punctuation_alone_after_a_sent_final_begins_no_utterance() {
    for (gap, hold) in [(GAP, 0), (GAP + WINDOW, 1)] {
        let (ev, _) = held_run(&[PERIOD, 6], &held_plan(gap, hold));
        let ctx = format!("gap {gap}, hold {hold}");
        let f = timed_finals(&ev);
        assert_eq!(
            f[0].2,
            vec![5; FIRST],
            "{ctx}: the first final as sent: {f:?}"
        );
        assert_eq!(
            f[1].2.first(),
            Some(&6),
            "{ctx}: the word start begins the next: {f:?}"
        );
        assert!(f.iter().all(|x| !x.2.contains(&PERIOD)), "{ctx}: {f:?}");
        let p = partials(&ev);
        assert!(p.iter().all(|x| !x.1.contains(&PERIOD)), "{ctx}: {p:?}");
    }
}

/// An apostrophe alone is no punctuation (`Lead`): after a final sent at
/// once, or once a hold has run out, it opens the next utterance with the
/// piece after it ("I" | "'m"); while a hold runs it joins the held final, and
/// the piece after it withdraws the end.
#[test]
fn an_apostrophe_after_a_sent_final_opens_the_next_utterance() {
    for (gap, hold) in [(GAP, 0), (GAP + WINDOW, 1)] {
        let (ev, _) = held_run(&[APOSTROPHE, 7, 6], &held_plan(gap, hold));
        let ctx = format!("gap {gap}, hold {hold}");
        let f = timed_finals(&ev);
        assert_eq!(
            f[0].2,
            vec![5; FIRST],
            "{ctx}: the first final as sent: {f:?}"
        );
        assert_eq!(
            f[1].2.get(..2),
            Some(&[APOSTROPHE, 7][..]),
            "{ctx}: the apostrophe opens the next: {f:?}"
        );
    }
    let (ev, _) = held_run(&[APOSTROPHE, 7, 6], &held_plan(GAP, 1));
    let f = timed_finals(&ev);
    assert_eq!(
        f[0].2.get(..FIRST + 2),
        Some(&[vec![5; FIRST], vec![APOSTROPHE, 7]].concat()[..]),
        "withdrawn past the apostrophe: {f:?}"
    );
}

/// A group, a word start and the pieces up to the next, that holds no
/// letter or digit opens no utterance (`Lead`): after a final sent at
/// once, or once a hold has run out, it is dropped; under a hold still
/// running when the next word start ends it, it joins the held final, and
/// that word start sends the final.
#[test]
fn a_letterless_group_after_an_endpoint_opens_no_utterance() {
    // At GAP a hold of one window runs out on the window that ends with the
    // group still open.
    for (gap, hold) in [(GAP, 0), (GAP + WINDOW, 1), (GAP, 1)] {
        let (ev, _) = held_run(&[SPACE, PERIOD, 6], &held_plan(gap, hold));
        let ctx = format!("gap {gap}, hold {hold}");
        let f = timed_finals(&ev);
        assert_eq!(
            f[0].2,
            vec![5; FIRST],
            "{ctx}: the first final as sent: {f:?}"
        );
        assert_eq!(
            f[1].2.first(),
            Some(&6),
            "{ctx}: the word start begins the next: {f:?}"
        );
        let gone = |ids: &[i32]| !ids.contains(&SPACE) && !ids.contains(&PERIOD);
        assert!(f.iter().all(|x| gone(&x.2)), "{ctx}: {f:?}");
        let p = partials(&ev);
        assert!(p.iter().all(|x| gone(&x.1)), "{ctx}: {p:?}");
    }
    let (ev, _) = held_run(&[SPACE, PERIOD, 6], &held_plan(GAP, 2));
    let f = timed_finals(&ev);
    assert_eq!(
        f[0].2,
        [vec![5; FIRST], vec![SPACE, PERIOD]].concat(),
        "the group is the held final's: {f:?}"
    );
    assert_eq!(f[1].2.first(), Some(&6), "{f:?}");
}

/// A group with a letter or digit opens the next utterance whole, whatever
/// comes first in it: an opening quote after a bare word start, or a bare
/// word start before a continuation. At a hold of 0; at GAP a one-window
/// hold runs out on the window that ends with the group open, so it opens
/// after the hold; a two-window hold is still running when the letter comes,
/// and the group waits behind the held final and then opens the next.
#[test]
fn a_group_with_a_letter_opens_the_next_utterance_whole() {
    for next in [vec![SPACE, QUOTE, 7, 6], vec![SPACE, 7, 6]] {
        for hold in [0, 1, 2] {
            let (ev, _) = held_run(&next, &held_plan(GAP, hold));
            let f = timed_finals(&ev);
            let ctx = format!("{next:?}, hold {hold}: {f:?}");
            assert_eq!(f[0].2, vec![5; FIRST], "{ctx}");
            let group = &next[..next.len() - 1];
            assert_eq!(f[1].2.get(..group.len()), Some(group), "{ctx}");
        }
    }
}

/// Pieces before the first word start with a letter or digit in them open
/// the next utterance whole, marks included: "." "5" after an endpoint
/// inside "3.5" keeps its point. After a final sent at once, or once a hold
/// has run out; under a running hold the end is withdrawn and the held
/// utterance goes on with them.
#[test]
fn a_mark_before_a_letter_opens_the_next_utterance_with_it() {
    let next = [PERIOD, 7, 6];
    for (gap, hold) in [(GAP, 0), (GAP + WINDOW, 1)] {
        let (ev, _) = held_run(&next, &held_plan(gap, hold));
        let f = timed_finals(&ev);
        let ctx = format!("gap {gap}, hold {hold}: {f:?}");
        assert_eq!(f[0].2, vec![5; FIRST], "{ctx}");
        assert_eq!(f[1].2.get(..2), Some(&[PERIOD, 7][..]), "{ctx}");
    }
    let (ev, _) = held_run(&next, &held_plan(GAP, 2));
    let f = timed_finals(&ev);
    assert_eq!(
        f[0].2.get(..FIRST + 2),
        Some(&[vec![5; FIRST], vec![PERIOD, 7]].concat()[..]),
        "withdrawn, the utterance goes on: {f:?}"
    );
}

/// Under a hold that runs out on the window, a window's letterless group
/// ended by the next word start joins the held final, and the open one
/// after it waits and goes.
#[test]
fn of_two_letterless_groups_in_a_window_the_ended_one_joins_the_held_final() {
    let (ev, _) = held_run(&[SPACE, SPACE, 6], &held_plan(GAP, 1));
    let f = timed_finals(&ev);
    assert_eq!(
        f[0].2,
        [vec![5; FIRST], vec![SPACE]].concat(),
        "the first group is the held final's: {f:?}"
    );
    assert_eq!(f[1].2.first(), Some(&6), "the second goes: {f:?}");
}

/// A letterless group open at a window's end waits, with no partial, for
/// the next window: a letter in the same group opens the utterance with it,
/// its partial then carrying the group; the next word start drops it.
#[test]
fn a_letterless_group_across_two_windows_waits_for_the_next() {
    let plan = || {
        let mut p = Plan::new(160, Some(240));
        let t = p.stream(0, &speech(16_000, 0, 1.0));
        let t = p.stream(t, &vec![0.0; 16_000]);
        p.at(t, Act::Close);
        p
    };
    let first_partial = |ev: &[Event]| {
        ev.iter().find_map(|e| match e {
            Event::Partial { tokens, .. } => Some(tokens.iter().map(|t| t.id).collect::<Vec<_>>()),
            _ => None,
        })
    };
    // Each window holds two of the cycle's tokens, the first window its first two.
    for (cycle, opens) in [
        (vec![SPACE, QUOTE, 7, 6], vec![SPACE, QUOTE, 7, 6]),
        (vec![SPACE, PERIOD, 6, 5], vec![6, 5]),
    ] {
        let setup = || Setup {
            script: Script::Cycle(cycle.clone()),
            ..Setup::default()
        };
        let ev = alone(setup, &plan());
        assert_eq!(
            first_partial(&ev).as_deref(),
            Some(&opens[..]),
            "{cycle:?}: {ev:?}"
        );
        let f = finals(&ev);
        let first: Vec<i32> = f[0].1.iter().take(opens.len()).map(|t| t.id).collect();
        assert_eq!(first, opens, "{cycle:?}: {f:?}");
    }
}

/// A letterless group still waiting when the stream closes is dropped: no
/// partial or final holds it.
#[test]
fn a_letterless_group_waiting_at_a_close_is_dropped() {
    let mut p = Plan::new(160, Some(240));
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    p.at(t, Act::Close);
    let setup = || Setup {
        script: Script::Cycle(vec![SPACE, PERIOD]),
        ..Setup::default()
    };
    let ev = alone(setup, &p);
    assert!(partial_tokens(&ev).is_empty(), "{ev:?}");
    let f = finals(&ev);
    assert!(f.iter().all(|x| x.1.is_empty()), "{f:?}");
}

/// A finish drops a group without a letter or digit still waiting: its
/// final is empty, and the letters after it open the next utterance
/// without the group.
#[test]
fn a_letterless_group_waiting_at_a_finish_is_dropped() {
    let mut p = Plan::new(160, Some(240));
    // One window of sound: the cycle's first two tokens.
    let t = p.stream(0, &speech(2560, 0, 1.0));
    p.at(t, Act::Finish(vec![]));
    let t = p.stream(t, &vec![0.0; 8000]);
    let t = p.stream(t, &speech(8000, 4000, 1.0));
    let t = p.stream(t, &vec![0.0; 16_000]);
    p.at(t, Act::Close);
    let setup = || Setup {
        script: Script::Cycle(vec![SPACE, QUOTE, 7, 6]),
        ..Setup::default()
    };
    let f: Vec<(Cause, Vec<i32>)> = finals(&alone(setup, &p))
        .into_iter()
        .map(|(c, t)| (c, t.iter().map(|k| k.id).collect()))
        .collect();
    assert_eq!(f[0], (Cause::Finish, vec![]), "{f:?}");
    assert_eq!(f[1].1.get(..2), Some(&[7, 6][..]), "{f:?}");
}

/// Nor at a stream's start: the period before its first word is dropped.
#[test]
fn punctuation_alone_at_a_streams_start_is_dropped() {
    let mut p = Plan::new(160, Some(240));
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    let t = p.stream(t, &vec![0.0; 16_000]);
    p.at(t, Act::Close);
    let setup = || Setup {
        script: Script::Cycle(vec![PERIOD, 6, 5, 5]),
        ..Setup::default()
    };
    let ev = alone(setup, &p);
    let f = finals(&ev);
    assert_eq!(f[0].1.first().map(|t| t.id), Some(6), "{f:?}");
    assert_eq!(
        partial_tokens(&ev).first().map(|t| t.id),
        Some(6),
        "no partial holds the period that opens the stream"
    );
}

/// Only the leading pieces go: a period after an utterance's first word, in
/// the same window, stays.
#[test]
fn a_period_after_an_utterances_first_word_stays() {
    let mut p = Plan::new(160, Some(240));
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    let t = p.stream(t, &vec![0.0; 16_000]);
    p.at(t, Act::Close);
    let setup = || Setup {
        script: Script::Cycle(vec![6, PERIOD, 5, 5]),
        ..Setup::default()
    };
    let f = finals(&alone(setup, &p));
    let first: Vec<(i32, usize)> = f[0].1.iter().take(2).map(|t| (t.id, t.frame)).collect();
    assert_eq!(
        first,
        [(6, 0), (PERIOD, 1)],
        "one window's two tokens: {f:?}"
    );
}

/// A period the model emits after an endpoint's final, with nothing after
/// it, is no final of its own.
#[test]
fn punctuation_alone_after_an_endpoint_is_no_final() {
    let mut p = Plan::new(160, Some(240));
    let t = p.stream(0, &speech(16_000, 0, 1.0));
    let t = p.stream(t, &vec![0.0; 2 * 16_000]);
    p.at(t, Act::Close);
    let setup = || Setup {
        script: Script::Trailing {
            tokens: vec![6, 5],
            trail: PERIOD,
            after: 4,
        },
        ..Setup::default()
    };
    let ev = alone(setup, &p);
    let f = finals(&ev);
    assert_eq!(f[0].0, Cause::Endpoint, "{f:?}");
    assert!(
        !f[0].1.iter().any(|t| t.id == PERIOD),
        "the period comes after the endpoint's final: {f:?}"
    );
    assert!(
        f.iter().all(|x| x.1.first().map(|t| t.id) != Some(PERIOD)),
        "no final opens with the period: {f:?}"
    );
    assert!(
        partial_tokens(&ev).iter().all(|t| t.id != PERIOD),
        "nor any partial"
    );
}

/// The first speech and `gap` of silence in real time, then `extra` of the
/// second speech if any, then `end` at once, then a close if `end` is a finish.
fn ended_in_hold(gap: usize, extra: usize, end: Act, hold: usize) -> Plan {
    let mut p = Plan::new(160, Some(240));
    p.word_hold = hold;
    let audio = [first_and_gap(gap), second()[..extra].to_vec()].concat();
    let t = p.stream(0, &audio);
    let finish = matches!(end, Act::Finish(_));
    p.at(t, end);
    if finish {
        p.at(t + 1, Act::Close);
    }
    p
}

fn finals_of(next: &[i32], plan: &Plan) -> Vec<(Cause, Vec<i32>)> {
    timed_finals(&held_run(next, plan).0)
        .into_iter()
        .map(|x| (x.1, x.2))
        .collect()
}

#[test]
fn a_finish_in_the_hold_resolves_it_by_its_own_tokens() {
    let finish = || Act::Finish(vec![]);
    // Its tokens continue the word: one final, the finish's.
    let at0 = finals_of(&[14], &ended_in_hold(GAP, WINDOW, finish(), 0));
    let held = finals_of(&[14], &ended_in_hold(GAP, WINDOW, finish(), 1));
    assert_eq!(at0[0].0, Cause::Endpoint, "{at0:?}");
    assert_eq!(
        held[0],
        (Cause::Finish, [ids(&at0[0].1), ids(&at0[1].1)].concat()),
        "{held:?}"
    );
    // They start a word: the held final, then the finish's.
    let at0 = finals_of(&[6], &ended_in_hold(GAP, WINDOW, finish(), 0));
    let held = finals_of(&[6], &ended_in_hold(GAP, WINDOW, finish(), 1));
    assert_eq!(held, at0);
    // None: the held final, then the finish's empty one.
    let at0 = finals_of(&[14], &ended_in_hold(GAP + WINDOW, 0, finish(), 0));
    let held = finals_of(&[14], &ended_in_hold(GAP + WINDOW, 0, finish(), 1));
    assert_eq!(held, at0);
    assert_eq!(
        held.iter().map(|f| f.0).collect::<Vec<_>>(),
        [Cause::Endpoint, Cause::Finish, Cause::Close]
    );
}

#[test]
fn a_merge_into_a_finish_comes_after_its_padding() {
    let plan = ended_in_hold(GAP, WINDOW, Act::Finish(vec![]), 1);
    let m = marks(&held_run(&[14], &plan).0);
    let pad = m
        .iter()
        .position(|x| x == "D")
        .expect("the finish's padding");
    let fin = m
        .iter()
        .position(|x| x == "FFinish")
        .expect("the finish's final");
    assert!(pad < fin, "{m:?}");
    assert!(
        !m[..fin].contains(&"FEndpoint".to_string()),
        "no endpoint's final before it: {m:?}"
    );
}

#[test]
fn a_close_in_the_hold_resolves_it_by_its_own_tokens() {
    // The close's zeros end no stop: the merged utterance ends
    // with the close, as the second one does without a hold.
    let at0 = finals_of(&[14], &ended_in_hold(GAP, WINDOW, Act::Close, 0));
    let held = finals_of(&[14], &ended_in_hold(GAP, WINDOW, Act::Close, 1));
    assert_eq!(
        at0.iter().map(|f| f.0).collect::<Vec<_>>(),
        [Cause::Endpoint, Cause::Close],
        "{at0:?}"
    );
    assert_eq!(
        held,
        [(Cause::Close, [ids(&at0[0].1), ids(&at0[1].1)].concat())],
        "{at0:?}"
    );
    let at0 = finals_of(&[6], &ended_in_hold(GAP, WINDOW, Act::Close, 0));
    let held = finals_of(&[6], &ended_in_hold(GAP, WINDOW, Act::Close, 1));
    assert_eq!(held, at0);
    let at0 = finals_of(&[14], &ended_in_hold(GAP + WINDOW, 0, Act::Close, 0));
    let held = finals_of(&[14], &ended_in_hold(GAP + WINDOW, 0, Act::Close, 1));
    assert_eq!(held, at0);
    assert_eq!(
        held.iter().map(|f| f.0).collect::<Vec<_>>(),
        [Cause::Endpoint, Cause::Close]
    );
}

/// `held_plan`, with `endpointing` asked right after the gap's audio.
fn changed_in_hold(endpointing: Option<u32>, hold: usize) -> Plan {
    let mut p = Plan::new(160, Some(240));
    p.word_hold = hold;
    let t = p.stream(0, &first_and_gap(GAP));
    p.at(t, Act::Endpointing(endpointing));
    let t = p.stream(t, &second());
    p.at(t, Act::Close);
    p
}

#[test]
fn a_held_final_resolves_as_it_began_when_endpointing_changes_or_turns_off() {
    for change in [None, Some(1_000)] {
        let held = finals_of(&[14], &changed_in_hold(change, 1));
        let first = [vec![5; FIRST], vec![14]].concat();
        assert_eq!(
            held[0].1.get(..FIRST + 1),
            Some(&first[..]),
            "{change:?}: withdrawn: {held:?}"
        );
        let at0 = finals_of(&[6], &changed_in_hold(change, 0));
        let held = finals_of(&[6], &changed_in_hold(change, 1));
        assert_eq!(held, at0, "{change:?}: the held final goes out");
    }
}

#[test]
fn a_held_streams_lag_is_its_lag_without_a_hold() {
    for next in [&[14][..], &[6]] {
        let (_, at0) = held_run(next, &held_plan(GAP, 0));
        let (_, held) = held_run(next, &held_plan(GAP, 2));
        assert_eq!(held, at0, "next {next:?}");
    }
}

#[test]
fn a_finish_while_the_hold_is_open_sends_the_held_final_first_then_its_own() {
    // A hold of four windows outlasts a finish's padding (up to three at
    // 160 ms), and the padding gives no token: the finish resolves the hold.
    let plan = ended_in_hold(GAP, 0, Act::Finish(vec![]), 4);
    let (events, _) = held_run(&[14], &plan);
    let f: Vec<_> = timed_finals(&events)
        .into_iter()
        .map(|x| (x.1, x.2.len()))
        .collect();
    assert_eq!(
        f,
        [
            (Cause::Endpoint, FIRST),
            (Cause::Finish, 0),
            (Cause::Close, 0)
        ],
        "the held final, then the finish's own"
    );
    let m = marks(&events);
    let held = m.iter().position(|x| x == "FEndpoint").unwrap();
    let pad = m
        .iter()
        .position(|x| x == "D")
        .expect("the finish's padding");
    let finish = m.iter().position(|x| x == "FFinish").unwrap();
    assert!(
        held < pad && pad < finish,
        "the padding waits behind the held final: {m:?}"
    );
    assert!(
        m[held + 1].starts_with('S'),
        "the windows held behind it follow it: {m:?}"
    );
    assert!(!m[finish..].contains(&"FEndpoint".to_string()), "{m:?}");
}

#[test]
fn a_withdrawal_lets_out_every_held_windows_events_as_they_came() {
    let steps = |m: Vec<String>| {
        m.into_iter()
            .filter(|x| x.starts_with('S'))
            .collect::<Vec<_>>()
    };
    let (at0, _) = held_run(&[14], &held_plan(GAP, 0));
    let (held, _) = held_run(&[14], &held_plan(GAP, 1));
    assert_eq!(
        steps(marks(&held)),
        steps(marks(&at0)),
        "every window's report, in order"
    );
}

// The ratio rule (`endpoint`): an end falls on a frame inside a window.

/// 560 ms windows: seven 80 ms frames.
fn k7_560() -> Framing {
    Framing::new(56, 65, 56, 7).unwrap()
}

/// One stream at 560 ms and a 400 ms stop, five frames, with a token on each
/// frame `placed` holds one, `windows` windows of audio in real time, then a
/// close; a hold of `hold` windows. Its events, each with the tick it came
/// out of.
fn placed_560_timed(placed: &[Option<i32>], windows: usize, hold: usize) -> Vec<(usize, Event)> {
    let mut rig = Rig::new(Setup {
        groups: vec![(560, k7_560())],
        script: Script::Placed(placed.to_vec()),
        ..Setup::default()
    });
    let mut p = Plan::new(560, Some(400));
    p.word_hold = hold;
    let samples = k7_560().samples_for(windows - 1, HOP, 400);
    let t = p.stream(0, &vec![0.0; samples]);
    p.at(t, Act::Close);
    run_late_timed(&mut rig, &[p], |_, _| false, Late::AfterTick).remove(0)
}

fn placed_560(placed: &[Option<i32>], windows: usize, hold: usize) -> Vec<Event> {
    placed_560_timed(placed, windows, hold)
        .into_iter()
        .map(|(_, e)| e)
        .collect()
}

/// Each event as a mark: `P<utterance>:<ids>` a partial, `F<cause>:<ids>` a
/// final, `S<window>` a step's report, `C` the close.
fn placed_marks(events: &[Event]) -> Vec<String> {
    let ids = |tokens: &[Token]| {
        tokens
            .iter()
            .map(|t| t.id.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    events
        .iter()
        .filter_map(|e| match e {
            Event::Partial {
                utterance, tokens, ..
            } => Some(format!("P{utterance}:{}", ids(tokens))),
            Event::Final { tokens, cause, .. } => Some(format!("F{cause:?}:{}", ids(tokens))),
            Event::Stepped { frames } => Some(format!("S{}", frames / 7)),
            Event::Closed => Some("C".into()),
            _ => None,
        })
        .collect()
}

const N: Option<i32> = None;

fn languages(events: &[Event]) -> Vec<Option<String>> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Final { language, .. } => Some(language.clone()),
            _ => None,
        })
        .collect()
}

/// A tag is in no event and no endpoint frame: each stream's events are
/// those of the same stream with a blank in the tag's place, but for the
/// final's language (`Text::with_tags`).
#[test]
fn a_tag_is_in_no_event_or_label_and_the_final_carries_its_locale() {
    let de = Some("de-DE".to_owned());
    type Case = (&'static str, Vec<Option<i32>>, Vec<Option<String>>);
    let cases: [Case; 3] = [
        (
            "in the token's window, a frame before the end",
            vec![Some(5), N, N, N, Some(TAG), N, N, N, N, N, N, N, N, N],
            vec![de.clone(), None],
        ),
        (
            "alone in the window after the token's",
            vec![N, N, N, N, N, N, Some(5), Some(TAG), N, N, N, N, N, N],
            vec![de, None],
        ),
        (
            "after the end",
            vec![Some(5), N, N, N, N, N, Some(TAG), N, N, N, N, N, N, N],
            vec![None, None],
        ),
    ];
    for (ctx, placed, expected) in cases {
        let blank: Vec<_> = placed.iter().map(|&p| p.filter(|&t| t != TAG)).collect();
        let (tagged, plain) = (placed_560(&placed, 3, 0), placed_560(&blank, 3, 0));
        assert_eq!(placed_marks(&tagged), placed_marks(&plain), "{ctx}");
        assert_eq!(tagged.len(), plain.len(), "{ctx}: {tagged:?}");
        assert_eq!(languages(&tagged), expected, "{ctx}");
        assert_eq!(languages(&plain), [None, None], "{ctx}");
    }
}

/// A tag right after the end, with the final held a window: it joins the
/// held utterance as punctuation does, is in none of its events, and the
/// held final carries its locale.
#[test]
fn a_tag_that_joins_a_held_final_is_in_no_event_and_the_final_carries_its_locale() {
    let placed = vec![Some(5), N, N, N, N, N, Some(TAG), N, N, N, N, N, N, N];
    let blank: Vec<_> = placed.iter().map(|&p| p.filter(|&t| t != TAG)).collect();
    let (tagged, plain) = (placed_560(&placed, 3, 1), placed_560(&blank, 3, 1));
    assert_eq!(placed_marks(&tagged), placed_marks(&plain));
    assert_eq!(tagged.len(), plain.len(), "{tagged:?}");
    assert_eq!(languages(&tagged), [Some("de-DE".to_owned()), None]);
}

/// A final reports the last tag in its own utterance only: the next
/// utterance, with text and no tag, reports none though the one before it
/// had one.
#[test]
fn an_utterance_without_a_tag_reports_none_after_one_with_a_tag() {
    let placed = vec![
        Some(5),
        Some(PERIOD),
        Some(TAG),
        N,
        N,
        N,
        N,
        N,
        Some(6),
        N,
        N,
        N,
        N,
        N,
        N,
    ];
    let events = placed_560(&placed, 3, 0);
    let finals: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, Event::Final { .. }))
        .collect();
    let m = placed_marks(&events);
    assert!(
        m.contains(&"FEndpoint:5,1001".to_owned()) && m.contains(&"FEndpoint:6".to_owned()),
        "two utterances, each ended: {m:?}"
    );
    assert_eq!(
        languages(&events)[..2],
        [Some("de-DE".to_owned()), None],
        "{finals:?}"
    );
}

#[test]
fn an_end_inside_a_window_splits_its_tokens_between_the_final_and_the_next_utterance() {
    // A token on frame 0, five blanks end it on frame 5, a token on frame 6.
    let ev = placed_560(&[Some(5), N, N, N, N, N, Some(6)], 3, 0);
    let m = placed_marks(&ev);
    assert_eq!(
        m[..4],
        ["P0:5", "FEndpoint:5", "P1:6", "S1"],
        "the end's partial and final, then the later token's partial: {m:?}"
    );
    // The same in the second window: the end's frame counts from the stream's.
    let placed = [N, N, N, N, N, N, N, Some(5), N, N, N, N, N, Some(6)];
    let m = placed_marks(&placed_560(&placed, 3, 0));
    assert_eq!(m[..4], ["S1", "P0:5", "FEndpoint:5", "P1:6"], "{m:?}");
}

#[test]
fn two_ends_in_one_window_give_two_finals_in_frame_order() {
    // An end on the second window's first frame, a token, five blanks.
    let placed = [N, N, Some(5), N, N, N, N, N, Some(6)];
    let m = placed_marks(&placed_560(&placed, 3, 0));
    assert_eq!(
        m[..5],
        ["P0:5", "S1", "FEndpoint:5", "P1:6", "FEndpoint:6"],
        "{m:?}"
    );
    assert_eq!(m[5], "S2", "{m:?}");
}

#[test]
fn a_holds_windows_count_from_the_window_after_the_ends() {
    // The end on frame 5 leaves one blank frame of its window: the hold of
    // one window runs through the next window, not the rest of this one.
    let placed = [Some(5), N, N, N, N, N, N];
    let tick = |hold| {
        placed_560_timed(&placed, 3, hold)
            .into_iter()
            .find(|(_, e)| {
                matches!(
                    e,
                    Event::Final {
                        cause: Cause::Endpoint,
                        ..
                    }
                )
            })
            .expect("an endpoint")
            .0
    };
    let window_ticks = k7_560().samples_for(1, HOP, 400) - k7_560().samples_for(0, HOP, 400);
    assert_eq!(tick(1), tick(0) + window_ticks / PER_TICK, "a window later");
    assert_eq!(
        placed_marks(&placed_560(&placed, 3, 1)),
        placed_marks(&placed_560(&placed, 3, 0)),
        "the events in the order they have without a hold"
    );
}

#[test]
fn the_ends_windows_later_tokens_decide_a_hold_first() {
    // A word start on frame 6 sends the held final at once.
    let placed = [Some(5), N, N, N, N, N, Some(6)];
    let at0 = placed_marks(&placed_560(&placed, 3, 0));
    let held = placed_marks(&placed_560(&placed, 3, 1));
    assert_eq!(held, at0);
    // A continuing piece there withdraws it.
    let placed = [Some(5), N, N, N, N, N, Some(14)];
    let held = placed_marks(&placed_560(&placed, 3, 1));
    assert_eq!(held[..3], ["P0:5", "P0:14", "S1"], "{held:?}");
}

#[test]
fn an_end_while_a_final_is_held_neither_restarts_nor_extends_the_hold() {
    // A period on frame 14 joins the held final and starts the stop's
    // windows again: their end on frame 19 falls in the hold's second
    // window of three.
    let mut placed = vec![N; 15];
    placed[0] = Some(5);
    placed[14] = Some(PERIOD);
    let final_at = |hold| {
        placed_560_timed(&placed, 6, hold)
            .into_iter()
            .find_map(|(t, e)| match e {
                Event::Final {
                    cause: Cause::Endpoint,
                    tokens,
                    ..
                } => Some((t, tokens.iter().map(|k| k.id).collect::<Vec<_>>())),
                _ => None,
            })
            .expect("an endpoint")
    };
    let window_ticks = k7_560().samples_for(1, HOP, 400) - k7_560().samples_for(0, HOP, 400);
    let (t0, _) = final_at(0);
    let (t3, tokens) = final_at(3);
    assert_eq!(tokens, [5, PERIOD], "the period is the held final's");
    assert_eq!(
        t3,
        t0 + 3 * window_ticks / PER_TICK,
        "three windows from its own end"
    );
}

mod isolate;

/// The fall backs' causes are `voxasr_isolator_fallbacks_total`'s `cause` labels.
#[test]
fn each_fall_back_cause_is_named_as_its_metric_label() {
    let names = [
        Fallback::Bound,
        Fallback::StepError,
        Fallback::ThreadLost,
        Fallback::NoRow,
    ]
    .map(Fallback::name);
    assert_eq!(names, ["bound", "step_error", "thread_lost", "no_row"]);
}
