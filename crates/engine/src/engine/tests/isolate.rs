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
    fn delay(&self) -> usize {
        self.inner.delay()
    }

    fn end(&mut self, streams: &[u64]) {
        self.log.ended.lock().unwrap().extend_from_slice(streams);
        self.inner.end(streams);
    }

    fn open(&mut self, stream: u64) -> bool {
        let took = self.inner.open(stream);
        self.log.opened.lock().unwrap().push((stream, took));
        took
    }

    fn isolate(&mut self, new: &[Chunk]) -> Result<Vec<Chunk>, String> {
        self.log.given.lock().unwrap().extend_from_slice(new);
        self.inner.isolate(new)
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
    assert!(fell_back(&rig).is_empty(), "an end is no fall back");
    assert!(
        rig.reports
            .iter()
            .any(|r| r.isolated == 1 && r.isolator.is_some()),
        "a tick's job with the isolated stream, and the isolator's time"
    );
}

/// A sample handed to the isolator on one tick is pushed on the next, before that tick's detector frames
/// and score asks are read: after each tick the ring and the detector have the samples handed up to the
/// tick before, less the delay, the detector those samples' whole frames, and a score asked on a tick hears
/// as much.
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
        assert_eq!(
            st.listening.as_ref().unwrap().given(),
            want / crate::voice::FRAME as u64,
            "frames handed to the detector after tick {t}"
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

/// The fall backs reported over the rig's ticks, and that admission counts no isolated stream and no
/// stream open once they have all closed.
fn fell_back(rig: &Rig) -> Vec<Fallback> {
    let a = rig.handle.admission();
    assert_eq!(
        (a.open().0, a.isolated()),
        (0, 0),
        "streams and isolated streams open"
    );
    rig.reports
        .iter()
        .flat_map(|r| r.fallbacks.clone())
        .collect()
}

/// The fall back: a step that fails or a thread that ends leaves the stream on the client's audio. The
/// ring and the detector hear the isolator's copy up to what it released, then the client's audio from
/// there, every client sample once and in order; the handle stops reporting the isolator as running.
/// The fall back is reported once, as `cause`, and admission stops counting the stream as isolated.
fn falls_back(isolator: Delay, cause: Fallback) {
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
    assert_eq!(fell_back(&rig), [cause]);
}

#[test]
fn a_failed_step_leaves_the_stream_on_the_clients_audio() {
    falls_back(delay().failing_at(20), Fallback::StepError);
}

#[test]
fn an_ended_thread_leaves_the_stream_on_the_clients_audio() {
    falls_back(delay().ending_at(20), Fallback::ThreadLost);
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
    assert!(fell_back(&rig).is_empty());
}

/// With no isolator set, an isolated stream hears the client's audio from its first sample.
#[test]
fn with_no_isolator_a_stream_hears_the_clients_audio() {
    let audio = speech(16_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    assert!(!rig.handle.isolating());
    heard_raw(&mut rig, scored(&audio, true), &audio);
    assert!(fell_back(&rig).is_empty());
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
    assert_eq!(fell_back(&rig), [Fallback::NoRow]);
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

/// On an isolator of one row, a stream opened in the job that carries the last stream's end gets its row:
/// the isolator frees ended rows before it takes the job's opens.
#[test]
fn an_ended_streams_row_takes_the_stream_opened_with_its_end() {
    let audio = speech(16_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    let (isolator, log) = recording(Delay::new(DELAY, 1).scaled(SCALE));
    rig.engine.set_isolator(isolator);
    run(&mut rig, &[scored(&audio, true)]);
    run(&mut rig, &[scored(&audio, true)]);
    let [(first, true), (second, true)] = log.opened()[..] else {
        panic!("both streams taken: {:?}", log.opened())
    };
    assert_eq!(log.ended.lock().unwrap()[..], [first]);
    assert_eq!(log.given(second), audio);
}

/// An isolator that releases more than it was given is held to what it was given: the ring has the
/// client's count, and the engine goes on.
#[test]
fn a_release_past_what_was_given_is_cut_to_it() {
    struct Twice;
    impl Isolate for Twice {
        fn delay(&self) -> usize {
            0
        }
        fn end(&mut self, _: &[u64]) {}
        fn open(&mut self, _: u64) -> bool {
            true
        }
        fn isolate(&mut self, new: &[Chunk]) -> Result<Vec<Chunk>, String> {
            Ok(new
                .iter()
                .map(|c| Chunk {
                    stream: c.stream,
                    samples: [c.samples.clone(), c.samples.clone()].concat(),
                })
                .collect())
        }
    }
    let audio = speech(16_000, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    rig.engine.set_isolator(Box::new(Twice));
    let asked = Asked::default();
    rig.engine.set_scorer(Box::new(asked.clone()));
    run(&mut rig, &[scored(&audio, true)]);
    let heard = asked.last();
    assert_eq!(heard.len(), audio.len());
    assert!(rig.handle.isolating());
}

/// Two more ticks, so the ended list a last close leaves reaches the isolator and its step is done.
fn settle(rig: &mut Rig) {
    rig.tick();
    rig.tick();
}

/// The paced fake, releasing a tick's samples a step as the real isolator does.
fn paced() -> Delay {
    delay().paced(PER_TICK)
}

/// A scored, isolated stream sending `audio` `per_tick` samples a tick, from `start`, asked for a score
/// from its first sample 10 ticks after the audio and closed 10 after that.
fn sending(audio: &[f32], per_tick: usize, start: usize) -> Plan {
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    p.isolate = true;
    p.start = start;
    let mut t = 0;
    for chunk in audio.chunks(per_tick) {
        p.at(t, Act::Audio(chunk.to_vec()));
        t += 1;
    }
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

/// The scorer's audio of each stream, by stream.
fn asked_by_stream(asked: &Asked) -> BTreeMap<u64, Vec<f32>> {
    asked
        .0
        .lock()
        .unwrap()
        .iter()
        .map(|a| (a.stream, a.audio.clone()))
        .collect()
}

/// How often each stream reached the isolator's ended list.
fn ends(log: &Log) -> BTreeMap<u64, usize> {
    let mut n = BTreeMap::new();
    for &id in log.ended.lock().unwrap().iter() {
        *n.entry(id).or_insert(0) += 1;
    }
    n
}

/// A client at twice real time outruns the paced isolator: past 2 s of backlog it hears its own audio,
/// every sample once and in order, and its row is freed once. A stream beside it at real time stays
/// isolated.
#[test]
fn a_client_faster_than_real_time_falls_back_past_the_backlog() {
    let fast = speech(96_000, 0, 0.3);
    let steady = speech(48_000, 5_000, 0.3);
    let mut rig = Rig::new(Setup::default());
    let asked = Asked::default();
    rig.engine.set_scorer(Box::new(asked.clone()));
    let (isolator, log) = recording(paced());
    rig.engine.set_isolator(isolator);
    run(
        &mut rig,
        &[
            sending(&fast, 2 * PER_TICK, 0),
            sending(&steady, PER_TICK, 0),
        ],
    );
    settle(&mut rig);
    let opened: Vec<u64> = log.opened().iter().map(|&(id, _)| id).collect();
    let [a, b] = opened[..] else {
        panic!("two streams taken: {opened:?}")
    };
    let heard = asked_by_stream(&asked);
    let (copy, raw) = (isolated_copy(&fast), as_kept(&fast));
    let got = &heard[&a];
    assert_eq!(got.len(), fast.len());
    let released = (0..=fast.len())
        .find(|&r| got[..r] == copy[..r] && got[r..] == raw[r..])
        .unwrap_or_else(|| panic!("the ring is not the copy then the client's audio"));
    assert!(released > 0, "released {released}");
    let got = &heard[&b];
    assert_eq!(got[..], isolated_copy(&steady)[..got.len()]);
    assert!(
        got.len() >= steady.len() - DELAY - 2 * PER_TICK,
        "{}",
        got.len()
    );
    assert_eq!(ends(&log), BTreeMap::from([(a, 1), (b, 1)]));
    assert_eq!(fell_back(&rig), [Fallback::Bound]);
}

/// A client at real time in 2 s messages stays isolated for the whole stream.
#[test]
fn a_client_sending_two_second_messages_stays_isolated() {
    let audio = speech(96_000, 0, 0.3);
    let mut p = Plan::new(160, None);
    p.turn_audio = true;
    p.isolate = true;
    for (i, chunk) in audio.chunks(32_000).enumerate() {
        p.at(i * 100, Act::Audio(chunk.to_vec()));
    }
    let end = 300;
    p.at(
        end + 10,
        Act::Score {
            id: 1,
            pause_ms: 0,
            from: 0,
        },
    );
    p.at(end + 20, Act::Close);
    let mut rig = Rig::new(Setup::default());
    let asked = Asked::default();
    rig.engine.set_scorer(Box::new(asked.clone()));
    let (isolator, log) = recording(paced());
    rig.engine.set_isolator(isolator);
    run(&mut rig, &[p]);
    settle(&mut rig);
    let got = asked.last();
    assert_eq!(got.len(), audio.len() - DELAY);
    assert_eq!(got, isolated_copy(&audio)[..got.len()]);
    let [(id, true)] = log.opened()[..] else {
        panic!("one stream taken")
    };
    assert_eq!(ends(&log), BTreeMap::from([(id, 1)]));
}

/// A client that stalls 1.5 s and then sends it at once stays isolated, and stays behind by the burst:
/// its lag afterwards is the fake's delay, the tick in flight and the 1.5 s.
#[test]
fn a_client_that_stalls_and_bursts_stays_isolated_and_behind_by_the_burst() {
    let audio = speech(PER_TICK * 300, 0, 0.3);
    let mut rig = Rig::new(Setup::default());
    let (isolator, log) = recording(paced());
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
    let stall = 75..150;
    let mut sent = 0;
    for t in 0..300 {
        if !stall.contains(&t) {
            let from = if t == stall.end { stall.start } else { t };
            let chunk = audio[PER_TICK * from..PER_TICK * (t + 1)].to_vec();
            sent += chunk.len();
            s.input
                .try_send((rig.clock.now(), Input::Audio(chunk)))
                .unwrap();
        }
        rig.tick();
        let st = &rig.engine.streams[&s.id];
        assert!(st.isolation.is_some(), "fell back on tick {t}");
        if t > stall.end + 10 {
            let lag = sent - st.heard.as_ref().unwrap().total() as usize;
            assert_eq!(
                lag,
                DELAY + PER_TICK + PER_TICK * stall.len(),
                "on tick {t}"
            );
        }
    }
    assert!(ends(&log).is_empty());
}
