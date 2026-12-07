//! The isolator seam: what the detector and the scorer hear of a stream opened with `isolate`.

use std::sync::Mutex;

use super::*;
use crate::isolate::{Chunk, Delay, Isolate};
use crate::scorer::{Ask, Scorer};

/// The fake's delay: neither a tick's samples nor a detector frame's.
const DELAY: usize = 700;
/// The fake's gain, so its copy is told from the client's audio.
const SCALE: f32 = 0.5;

fn delay() -> Delay {
    Delay::new(DELAY, 8).scaled(SCALE)
}

/// What the isolator was asked: the streams opened and whether it took each, every chunk it stepped, and
/// the ended streams it was told of, in order.
#[derive(Clone, Default)]
struct Log {
    opened: Arc<Mutex<Vec<(u64, bool)>>>,
    given: Arc<Mutex<Vec<Chunk>>>,
    ended: Arc<Mutex<Vec<u64>>>,
}

impl Log {
    /// Every sample `stream` was given, in order.
    fn given(&self, stream: u64) -> Vec<f32> {
        self.given
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.stream == stream)
            .flat_map(|c| c.samples.clone())
            .collect()
    }

    fn opened(&self) -> Vec<(u64, bool)> {
        self.opened.lock().unwrap().clone()
    }
}

struct Recording {
    inner: Delay,
    log: Log,
}

impl Isolate for Recording {
    fn open(&mut self, stream: u64) -> bool {
        let took = self.inner.open(stream);
        self.log.opened.lock().unwrap().push((stream, took));
        took
    }

    fn isolate(&mut self, new: &[Chunk], ended: &[u64]) -> Result<Vec<Chunk>, String> {
        self.log.given.lock().unwrap().extend_from_slice(new);
        self.log.ended.lock().unwrap().extend_from_slice(ended);
        self.inner.isolate(new, ended)
    }
}

fn recording(inner: Delay) -> (Box<dyn Isolate>, Log) {
    let log = Log::default();
    (
        Box::new(Recording {
            inner,
            log: log.clone(),
        }),
        log,
    )
}

/// A scorer that keeps every ask and answers 0.
#[derive(Clone, Default)]
struct Asked(Arc<Mutex<Vec<Ask>>>);

impl Scorer for Asked {
    fn score(&mut self, asked: &[Ask]) -> Vec<f32> {
        self.0.lock().unwrap().extend_from_slice(asked);
        vec![0.0; asked.len()]
    }
}

impl Asked {
    /// The audio of the ask with the highest id, as the scorer got it.
    fn last(&self) -> Vec<f32> {
        self.0.lock().unwrap().last().expect("an ask").audio.clone()
    }
}

/// The client's audio as the stream keeps it, back to `f32` as the detector and the scorer get it.
fn as_kept(audio: &[f32]) -> Vec<f32> {
    keep(audio)
        .into_iter()
        .map(|x| f32::from(x) / 32_768.0)
        .collect()
}

/// The isolator's copy of `audio`, as the stream keeps it.
fn isolated_copy(audio: &[f32]) -> Vec<f32> {
    as_kept(&audio.iter().map(|&x| x * SCALE).collect::<Vec<_>>())
}

/// A scored stream sending `audio` in real time, asked for a score from its first sample once the audio
/// is in and the isolator has had a few ticks, and closed after that.
fn scored(audio: &[f32], isolate: bool) -> Plan {
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    p.isolate = isolate;
    let t = p.stream(0, audio);
    p.at(
        t + 10,
        Act::Score {
            id: 1,
            pause_ms: 0,
            from: 0,
        },
    );
    p.at(t + 20, Act::Close);
    p
}

/// The detector's frames of `stream`, joined.
fn frames_of(ear: &Ear, stream: u64) -> Vec<f32> {
    ear.frames
        .lock()
        .unwrap()
        .iter()
        .filter(|f| f.stream == stream)
        .flat_map(|f| f.audio.clone())
        .collect()
}

/// `audio`'s whole detector frames.
fn whole_frames(audio: &[f32]) -> Vec<f32> {
    audio[..audio.len() / crate::voice::FRAME * crate::voice::FRAME].to_vec()
}

/// An isolated stream's detector frames and the scorer's audio are the fake's copy, sample for sample,
/// all of it released before the close; a stream beside it without isolation gets what it gets with no
/// isolator at all, events included.
#[test]
fn an_isolated_stream_hears_the_isolators_copy_and_a_stream_beside_it_is_unchanged() {
    let audio = speech(48_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    let ear = Ear::default();
    let asked = Asked::default();
    rig.engine.set_vad(Box::new(ear.clone()));
    rig.engine.set_scorer(Box::new(asked.clone()));
    let (isolator, log) = recording(delay());
    rig.engine.set_isolator(isolator);
    let got = run(&mut rig, &[scored(&audio, true), scored(&audio, false)]);
    let opened = log.opened();
    let [(a, true)] = opened[..] else {
        panic!("one stream taken: {opened:?}")
    };
    let released = isolated_copy(&audio[..audio.len() - DELAY]);
    assert_eq!(frames_of(&ear, a), whole_frames(&released));
    let asks = asked.0.lock().unwrap().clone();
    let of = |isolated: bool| {
        asks.iter()
            .find(|k| (k.stream == a) == isolated)
            .expect("an ask")
            .audio
            .clone()
    };
    assert_eq!(of(true), released);
    assert_eq!(of(false), as_kept(&audio));

    let mut alone = Rig::new(Setup::default());
    let ear_alone = Ear::default();
    alone.engine.set_vad(Box::new(ear_alone.clone()));
    alone.engine.set_scorer(Box::new(Asked::default()));
    let by_itself = run(&mut alone, &[scored(&audio, false)]).remove(0);
    assert_eq!(got[1], by_itself);
    let b = ear_alone.frames.lock().unwrap()[0].stream;
    let beside = ear
        .frames
        .lock()
        .unwrap()
        .iter()
        .find(|f| f.stream != a)
        .expect("frames beside")
        .stream;
    assert_eq!(frames_of(&ear, beside), frames_of(&ear_alone, b));
}

/// A sample handed to the isolator on one tick is pushed on the next, before that tick's detector frames
/// and score asks are read: after each tick the ring and the detector have the samples handed up to the
/// tick before, less the delay, and a score asked on a tick hears as much.
#[test]
fn the_isolators_copy_is_heard_one_tick_after_it_is_handed_over() {
    let mut rig = Rig::new(Setup::default());
    let asked = Asked::default();
    rig.engine.set_scorer(Box::new(asked.clone()));
    let (isolator, _log) = recording(delay());
    rig.engine.set_isolator(isolator);
    let s = rig
        .handle
        .open(StreamConfig {
            lookahead_ms: 160,
            endpointing_ms: None,
            background: false,
            turn_audio: true,
            isolate: true,
            word_hold_windows: 0,
            prompt: None,
        })
        .unwrap();
    let audio = speech(PER_TICK * 40, 0, 0.3);
    for (t, chunk) in audio.chunks(PER_TICK).enumerate() {
        s.input
            .try_send((rig.clock.now(), Input::Audio(chunk.to_vec())))
            .unwrap();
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
        rig.tick();
        let want = (PER_TICK * t).saturating_sub(DELAY) as u64;
        let st = &rig.engine.streams[&s.id];
        assert_eq!(st.heard.as_ref().unwrap().total(), want, "after tick {t}");
        assert_eq!(
            st.listening.as_ref().unwrap().pushed(),
            want,
            "after tick {t}"
        );
        let (heard, _) = s.voice.as_ref().unwrap().read();
        assert!(
            heard <= want,
            "after tick {t}: the detector reports {heard} of {want}"
        );
    }
    rig.tick();
    rig.tick();
    let asks = asked.0.lock().unwrap().clone();
    assert_eq!(asks.len(), audio.len() / PER_TICK);
    for (t, ask) in asks.iter().enumerate() {
        assert_eq!(
            ask.audio.len(),
            (PER_TICK * t).saturating_sub(DELAY),
            "the score asked on tick {t}"
        );
    }
}

/// A finish mid-stream is answered when it is without isolation, and the isolator hears the client's
/// audio exactly, its tail included and the finish's padding left out.
#[test]
fn a_finish_is_answered_as_without_isolation_and_its_padding_never_reaches_the_isolator() {
    let first = speech(16_000, 0, 0.3);
    let tail = speech(100, 16_000, 0.3);
    let second = speech(16_000, 20_000, 0.3);
    let plan = |isolate: bool| {
        let mut p = Plan::new(160, None);
        p.turn_audio = true;
        p.isolate = isolate;
        let t = p.stream(0, &first);
        p.at(t, Act::Finish(tail.clone()));
        let t = p.stream(t + 1, &second);
        p.at(t + 20, Act::Close);
        p
    };
    let not_voice = |events: Vec<(usize, Event)>| -> Vec<(usize, Event)> {
        events
            .into_iter()
            .filter(|(_, e)| !matches!(e, Event::Voice { .. }))
            .collect()
    };
    let mut rig = Rig::new(Setup::default());
    let (isolator, log) = recording(delay());
    rig.engine.set_isolator(isolator);
    let isolated = run_late_timed(&mut rig, &[plan(true)], |_, _| false, Late::AfterTick).remove(0);
    let mut plain = Rig::new(Setup::default());
    let raw = run_late_timed(&mut plain, &[plan(false)], |_, _| false, Late::AfterTick).remove(0);
    assert!(isolated.iter().any(|(_, e)| matches!(
        e,
        Event::Final {
            cause: Cause::Finish,
            ..
        }
    )));
    assert_eq!(not_voice(isolated), not_voice(raw));
    let [(id, true)] = log.opened()[..] else {
        panic!("one stream taken")
    };
    let client: Vec<f32> = [first, tail, second].concat();
    assert_eq!(log.given(id), client);
}

/// The fall back: a step that fails or a thread that ends leaves the stream on the client's audio. The
/// ring and the detector hear the isolator's copy up to what it released, then the client's audio from
/// there, every client sample once and in order; the handle stops reporting the isolator as running.
fn falls_back(isolator: Delay) {
    let audio = speech(48_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    let ear = Ear::default();
    let asked = Asked::default();
    rig.engine.set_vad(Box::new(ear.clone()));
    rig.engine.set_scorer(Box::new(asked.clone()));
    let (isolator, log) = recording(isolator);
    rig.engine.set_isolator(isolator);
    assert!(rig.handle.isolating());
    run(&mut rig, &[scored(&audio, true)]);
    assert!(!rig.handle.isolating());
    let [(id, true)] = log.opened()[..] else {
        panic!("one stream taken")
    };
    let heard = asked.last();
    assert_eq!(heard.len(), audio.len());
    let copy = isolated_copy(&audio);
    let raw = as_kept(&audio);
    let released = (0..=audio.len())
        .find(|&r| heard[..r] == copy[..r] && heard[r..] == raw[r..])
        .unwrap_or_else(|| panic!("the ring is not the copy then the client's audio"));
    assert!(
        released > 0 && released < audio.len() - DELAY,
        "released {released}"
    );
    let mut want = copy[..released].to_vec();
    want.extend_from_slice(&raw[released..]);
    assert_eq!(frames_of(&ear, id), whole_frames(&want));
}

#[test]
fn a_failed_step_leaves_the_stream_on_the_clients_audio() {
    falls_back(delay().failing_at(20));
}

#[test]
fn an_ended_thread_leaves_the_stream_on_the_clients_audio() {
    falls_back(delay().ending_at(20));
}

/// What the scorer heard of a stream of `audio` opened as `plan` makes it, on `rig`.
fn heard_raw(rig: &mut Rig, plan: Plan, audio: &[f32]) {
    let asked = Asked::default();
    rig.engine.set_scorer(Box::new(asked.clone()));
    run(rig, &[plan]);
    assert_eq!(asked.last(), as_kept(audio));
}

/// `isolate` without `turn_audio` has nothing to isolate: the isolator never hears of the stream, which
/// gets what it gets without isolation.
#[test]
fn isolation_without_turn_audio_is_nothing() {
    let audio = speech(16_000, 0, 0.3);
    let plan = |isolate: bool| {
        let mut p = turn_plan(&audio);
        p.turn_audio = false;
        p.isolate = isolate;
        p
    };
    let mut rig = Rig::new(Setup::default());
    let (isolator, log) = recording(delay());
    rig.engine.set_isolator(isolator);
    let got = run(&mut rig, &[plan(true)]).remove(0);
    assert!(log.opened().is_empty());
    assert!(log.given.lock().unwrap().is_empty());
    assert_eq!(got, alone(Setup::default, &plan(false)));
}

/// With no isolator set, an isolated stream hears the client's audio from its first sample.
#[test]
fn with_no_isolator_a_stream_hears_the_clients_audio() {
    let audio = speech(16_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    assert!(!rig.handle.isolating());
    heard_raw(&mut rig, scored(&audio, true), &audio);
}

/// A stream opened once the isolator has gone hears the client's audio from its first sample, and the
/// isolator never hears of it.
#[test]
fn after_the_isolator_has_gone_a_stream_hears_the_clients_audio() {
    let audio = speech(16_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    let (isolator, log) = recording(delay().failing_at(1));
    rig.engine.set_isolator(isolator);
    run(&mut rig, &[scored(&audio, true)]);
    assert!(!rig.handle.isolating());
    let before = log.opened();
    heard_raw(&mut rig, scored(&audio, true), &audio);
    assert_eq!(log.opened(), before);
}

/// A stream the isolator has no row for hears the client's audio from its first sample, and the
/// isolator, which goes on running, never steps it.
#[test]
fn a_stream_the_isolator_will_not_take_hears_the_clients_audio() {
    let audio = speech(16_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    let (isolator, log) = recording(Delay::new(DELAY, 0));
    rig.engine.set_isolator(isolator);
    heard_raw(&mut rig, scored(&audio, true), &audio);
    assert!(rig.handle.isolating());
    let [(id, false)] = log.opened()[..] else {
        panic!("one stream refused")
    };
    assert!(log.given(id).is_empty());
}

/// Each isolated stream's end reaches the isolator's ended list once, after its last samples.
#[test]
fn a_streams_end_reaches_the_isolator_once() {
    let audio = speech(16_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    let (isolator, log) = recording(delay());
    rig.engine.set_isolator(isolator);
    let mut later = scored(&audio, true);
    later.start = 30;
    let mut plain = scored(&audio, false);
    plain.start = 10;
    run(&mut rig, &[scored(&audio, true), later, plain]);
    // The ended list goes with the next step, which only another stream's samples or end makes.
    let mut tail = scored(&audio, true);
    tail.start = 0;
    run(&mut rig, &[tail]);
    let opened: Vec<u64> = log.opened().iter().map(|&(id, _)| id).collect();
    assert_eq!(opened.len(), 3);
    let ended = log.ended.lock().unwrap().clone();
    assert_eq!(ended, opened[..2]);
}
