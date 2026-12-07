//! Parity against a real package, on ONNX Runtime's CPU
//! provider. Behind the `gpu` feature, as a GPU machine's tests, and run with
//! `cargo nextest run --profile gpu --features gpu`; the default nextest
//! profile filters this binary out, so CI builds it and never runs it.
//!
//! Environment:
//! - `VOXASR_PACKAGE`: the package directory tools/export/package.py built.
//! - `VOXASR_ONNX_PYTHON`: a Python with onnx, for the weights-file test.
//! - `ORT_DYLIB_PATH`: the ONNX Runtime 1.31 library.
//!
//! The references, tests/fixtures/librispeech/reference-<ms>ms.json, are
//! NeMo's own tokens: tools/fixtures/reference.py streams each clip, padded
//! as the engine pads a close, through NeMo 3.0.0 on the CPU with
//! `pad_and_drop_preencoded` (a first window's 9 pre-encode frames zeros), one
//! clip at a time.
#![cfg(feature = "gpu")]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};

use voxasr_backend_ort::{Options, OrtBackend};
use voxasr_engine::clock::{Clock, ManualClock};
use voxasr_engine::engine::{
    Cause, Config, Engine, Event, Handle, Input, Session, StreamConfig, Token,
};
use voxasr_model::{FramingSpec, Package};

/// Every lookahead a package carries: right contexts 0, 1, 6 and 13.
const LOOKAHEADS: [u32; 4] = [80, 160, 560, 1120];
const PER_TICK: usize = 320;

/// Each test taking a lookahead, once per lookahead: `ms80::name` and so on.
macro_rules! at_each_lookahead {
    ($($test:ident),* $(,)?) => {
        at_each_lookahead!(@ ms80 80; $($test),*);
        at_each_lookahead!(@ ms160 160; $($test),*);
        at_each_lookahead!(@ ms560 560; $($test),*);
        at_each_lookahead!(@ ms1120 1120; $($test),*);
    };
    (@ $m:ident $ms:literal; $($test:ident),*) => {
        mod $m {
            $( #[test] fn $test() { super::$test($ms) } )*
        }
    };
}

at_each_lookahead!(
    each_clip_alone_matches_the_reference,
    batched_clips_match_each_clip_alone,
    clips_that_join_and_leave_match_each_alone,
    a_finalize_answers_all_a_close_on_the_same_audio_reports,
    words_split_by_a_finish_at_every_endpoint,
    words_split_by_a_finish_in_the_pause_at_every_endpoint,
    endpointing_stop_times_and_the_words_they_split,
);

/// The backend as a start builds it: its files checked (`Package::check`'s rule), then made.
fn started(package: &Package, options: &Options) -> Result<OrtBackend, voxasr_backend_ort::Error> {
    let mut package = package.clone();
    voxasr_backend_ort::check(&mut package, &options.lookaheads)?;
    OrtBackend::new(&package, options)
}

fn need(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set; see the module docs"))
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/librispeech")
}

struct Reference {
    model: String,
    framing: FramingSpec,
    clips: Vec<(String, Vec<f32>, Vec<Token>)>,
}

fn reference(lookahead_ms: u32) -> Reference {
    let r: serde_json::Value = serde_json::from_slice(
        &std::fs::read(fixtures().join(format!("reference-{lookahead_ms}ms.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(r["lookahead_ms"], lookahead_ms);
    let f = &r["framing"];
    let n = |k: &str| f[k].as_u64().unwrap() as usize;
    let framing = FramingSpec {
        first: n("first"),
        window: n("window"),
        shift: n("shift"),
        frames: n("frames"),
    };
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("clips.json")).unwrap()).unwrap();
    let clips = index
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let id = c["id"].as_str().unwrap().to_owned();
            let bytes = std::fs::read(fixtures().join(format!("{id}.s16"))).unwrap();
            let audio = bytes
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
                .collect();
            let tokens = r["clips"][&id]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| Token {
                    id: t[0].as_i64().unwrap() as i32,
                    frame: t[1].as_u64().unwrap() as usize,
                })
                .collect();
            (id, audio, tokens)
        })
        .collect();
    Reference {
        model: r["model"].as_str().unwrap().to_owned(),
        framing,
        clips,
    }
}

/// The package, held to the references: built from their checkpoint, with
/// every lookahead framed as NeMo framed it.
fn package() -> Package {
    let package = Package::open(need("VOXASR_PACKAGE")).unwrap();
    for ms in LOOKAHEADS {
        let r = reference(ms);
        assert_eq!(
            package.manifest.model, r.model,
            "the {ms} ms reference is another checkpoint's"
        );
        let l = package
            .lookahead(ms)
            .unwrap_or_else(|| panic!("the package has no {ms} ms lookahead"));
        assert_eq!(l.framing, r.framing, "{ms} ms framing");
    }
    package
}

fn ort() {
    static INIT: Once = Once::new();
    INIT.call_once(|| OrtBackend::init(Path::new(&need("ORT_DYLIB_PATH"))).unwrap());
}

/// One stream: the tick it opens on, its lookahead and its audio.
type Stream<'a> = (usize, u32, &'a [f32]);

/// Each stream opens on its tick, sends 20 ms a tick, and closes; every
/// final's tokens per stream, on an engine with `slots` streams and the
/// streams' lookaheads loaded.
fn run(package: &Package, streams: &[Stream], slots: usize) -> Vec<Vec<Token>> {
    ort();
    let mut config = Config::new(
        package.features(),
        package.filterbank.clone(),
        package.text(),
    );
    config.max_streams = slots;
    let rows = slots + 2;
    let mut lookaheads: Vec<u32> = streams.iter().map(|s| s.1).collect();
    lookaheads.sort_unstable();
    lookaheads.dedup();
    let backend = started(
        package,
        &Options {
            rows,
            max_span: rows,
            lookaheads,
        },
    )
    .unwrap();
    let clock = Arc::new(ManualClock::new());
    let (mut engine, handle) = Engine::new(config, backend, clock.clone()).unwrap();
    let mut sessions: Vec<Option<Session>> = streams.iter().map(|_| None).collect();
    let mut tokens: Vec<Vec<Token>> = streams.iter().map(|_| Vec::new()).collect();
    let mut closed = vec![false; streams.len()];
    for tick in 0.. {
        for (i, &(start, lookahead_ms, audio)) in streams.iter().enumerate() {
            if tick == start {
                sessions[i] = Some(
                    handle
                        .open(StreamConfig {
                            lookahead_ms,
                            endpointing_ms: None,
                            background: false,
                            turn_audio: false,
                            isolate: false,
                            word_hold_windows: 0,
                            prompt: None,
                        })
                        .unwrap(),
                );
            }
            let Some(s) = &sessions[i] else { continue };
            let k = tick - start.min(tick);
            let chunks = audio.len().div_ceil(PER_TICK);
            if tick >= start && k < chunks {
                s.input
                    .try_send((
                        clock.now(),
                        Input::Audio(
                            audio[k * PER_TICK..((k + 1) * PER_TICK).min(audio.len())].to_vec(),
                        ),
                    ))
                    .unwrap();
            } else if tick >= start && k == chunks {
                s.input
                    .try_send((clock.now(), Input::Close { tail: vec![] }))
                    .unwrap();
            }
        }
        engine.tick();
        for (i, s) in sessions.iter_mut().enumerate() {
            let Some(s) = s else { continue };
            while let Ok(e) = s.events.try_recv() {
                match e {
                    Event::Final {
                        tokens: t, cause, ..
                    } => {
                        assert_eq!(cause, Cause::Close, "endpointing is off");
                        tokens[i].extend(t);
                    }
                    Event::Closed => closed[i] = true,
                    Event::Failed(why) => panic!("stream {i}: {why}"),
                    Event::Partial { .. }
                    | Event::Stepped { .. }
                    | Event::Padded { .. }
                    | Event::Scored { .. }
                    | Event::Voice { .. } => {}
                }
            }
        }
        if closed.iter().all(|&c| c) {
            break;
        }
    }
    tokens
}

fn alone(package: &Package, lookahead_ms: u32, audio: &[f32]) -> Vec<Token> {
    run(package, &[(0, lookahead_ms, audio)], 1).remove(0)
}

fn each_clip_alone_matches_the_reference(ms: u32) {
    let (package, r) = (package(), reference(ms));
    for (id, audio, want) in &r.clips {
        assert!(want.len() > 30, "{id}: the reference is nearly empty");
        assert_eq!(&alone(&package, ms, audio), want, "{id} at {ms} ms");
    }
}

fn batched_clips_match_each_clip_alone(ms: u32) {
    let (package, r) = (package(), reference(ms));
    let together = run(
        &package,
        &r.clips
            .iter()
            .map(|c| (0, ms, &c.1[..]))
            .collect::<Vec<_>>(),
        r.clips.len(),
    );
    for ((id, audio, _), got) in r.clips.iter().zip(&together) {
        assert_eq!(got, &alone(&package, ms, audio), "{id} at {ms} ms");
    }
}

/// Each clip in two halves, on `slots` slots, staggered: slots are reused
/// and most steps carry only some of the live streams. Half `k` takes
/// lookahead `lookahead(k)`.
fn joining_and_leaving<'a>(
    r: &'a Reference,
    slots: usize,
    lookahead: impl Fn(usize) -> u32,
) -> Vec<Stream<'a>> {
    let halves = r.clips.iter().flat_map(|c| {
        let (a, b) = c.1.split_at(c.1.len() / 2);
        [a, b]
    });
    let mut streams = Vec::new();
    let mut busy = vec![0usize; slots];
    for (k, h) in halves.enumerate() {
        let slot = k % slots;
        let start = busy[slot] + 3 + k;
        busy[slot] = start + h.len().div_ceil(PER_TICK) + 30;
        streams.push((start, lookahead(k), h));
    }
    streams
}

fn clips_that_join_and_leave_match_each_alone(ms: u32) {
    let (package, r) = (package(), reference(ms));
    let streams = joining_and_leaving(&r, 2, |_| ms);
    let together = run(&package, &streams, 2);
    for (k, ((_, _, h), got)) in streams.iter().zip(&together).enumerate() {
        assert_eq!(got, &alone(&package, ms, h), "half {k} at {ms} ms");
    }
}

/// Lookaheads share the state slabs and never a step. Streams
/// of all four at once, joining and leaving, each as it is alone.
#[test]
fn streams_of_every_lookahead_at_once_join_and_leave_and_match_each_alone() {
    let (package, r) = (package(), reference(160));
    // Each half a lookahead in turn, on three slots, so a half's neighbours
    // in time are other lookaheads.
    let streams = joining_and_leaving(&r, 3, |k| LOOKAHEADS[k % LOOKAHEADS.len()]);
    let mut seen: Vec<u32> = streams.iter().map(|s| s.1).collect();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen, LOOKAHEADS);
    let together = run(&package, &streams, 3);
    for (k, ((_, ms, h), got)) in streams.iter().zip(&together).enumerate() {
        assert!(!got.is_empty(), "half {k} at {ms} ms decoded nothing");
        assert_eq!(got, &alone(&package, *ms, h), "half {k} at {ms} ms");
    }
}

/// Streams one after another through one engine, so a test opens its
/// sessions once. Two slots, so a stream never waits for the last to leave.
struct Driver {
    engine: Engine<OrtBackend>,
    handle: Handle,
    clock: Arc<ManualClock>,
    lookahead_ms: u32,
}

/// The most finishes one driven stream may queue.
const MAX_FINISHES: usize = 64;

impl Driver {
    fn new(package: &Package, lookahead_ms: u32) -> Self {
        ort();
        let mut config = Config::new(
            package.features(),
            package.filterbank.clone(),
            package.text(),
        );
        config.max_streams = 2;
        config.max_finishes = MAX_FINISHES;
        let rows = config.max_streams + 2;
        let backend = started(
            package,
            &Options {
                rows,
                max_span: rows,
                lookaheads: vec![lookahead_ms],
            },
        )
        .unwrap();
        let clock = Arc::new(ManualClock::new());
        let (engine, handle) = Engine::new(config, backend, clock.clone()).unwrap();
        Self {
            engine,
            handle,
            clock,
            lookahead_ms,
        }
    }

    /// One stream at 20 ms a tick: a finish once the audio sent reaches
    /// each of `finishes`, then a close. Every event, and per event the
    /// samples sent when it arrived.
    fn drive(
        &mut self,
        audio: &[f32],
        endpointing_ms: Option<u32>,
        finishes: &[usize],
    ) -> Vec<(usize, Event)> {
        assert!(
            finishes.len() <= MAX_FINISHES,
            "{} finishes",
            finishes.len()
        );
        let mut s = self
            .handle
            .open(StreamConfig {
                lookahead_ms: self.lookahead_ms,
                endpointing_ms,
                background: false,
                turn_audio: false,
                isolate: false,
                word_hold_windows: 0,
                prompt: None,
            })
            .unwrap();
        let mut events = Vec::new();
        let (mut sent, mut next, mut closed) = (0, 0, false);
        loop {
            if sent < audio.len() {
                let end = (sent + PER_TICK).min(audio.len());
                s.input
                    .try_send((self.clock.now(), Input::Audio(audio[sent..end].to_vec())))
                    .unwrap();
                sent = end;
            }
            while next < finishes.len() && finishes[next] <= sent {
                s.input
                    .try_send((self.clock.now(), Input::Finish { tail: vec![] }))
                    .unwrap();
                next += 1;
            }
            if sent == audio.len() && next == finishes.len() && !closed {
                s.input
                    .try_send((self.clock.now(), Input::Close { tail: vec![] }))
                    .unwrap();
                closed = true;
            }
            self.engine.tick();
            while let Ok(e) = s.events.try_recv() {
                match e {
                    Event::Closed => return events,
                    Event::Failed(why) => panic!("{why}"),
                    e => events.push((sent, e)),
                }
            }
        }
    }
}

fn finals(events: &[(usize, Event)], want: Cause) -> Vec<(usize, Vec<Token>)> {
    events
        .iter()
        .filter_map(|(at, e)| match e {
            Event::Final { tokens, cause, .. } if *cause == want => Some((*at, tokens.clone())),
            _ => None,
        })
        .collect()
}

/// A finish pads the live stream as a close does, and its answer
/// is the utterance to the padding's end, the padding's tokens included: all
/// a close on the same audio reports. Some answers hold a token at or past
/// the cut, so a finish that answered only what lies below it fails here.
fn a_finalize_answers_all_a_close_on_the_same_audio_reports(ms: u32) {
    let (package, r) = (package(), reference(ms));
    let framing = package.framing(package.lookahead(ms).unwrap());
    let hop = package.meta.features.hop_length;
    let mut driver = Driver::new(&package, ms);
    let (mut checked, mut past_the_cut) = (0, 0);
    for (id, audio, _) in &r.clips {
        // Asks every 1.7 s, so they fall at every offset within a window.
        for n in (1..)
            .map(|k| k * 27_200 + 1_234)
            .take_while(|&n| n < audio.len())
        {
            let answer = finals(&driver.drive(&audio[..n], None, &[n]), Cause::Finish);
            assert_eq!(answer.len(), 1, "{id} at {n}, {ms} ms");
            let cut = framing.cut(n, hop);
            let closed = finals(&driver.drive(&audio[..n], None, &[]), Cause::Close);
            assert_eq!(
                answer[0].1, closed[0].1,
                "{id}: a finish at sample {n}, cut {cut}, {ms} ms"
            );
            checked += 1;
            past_the_cut += usize::from(answer[0].1.iter().any(|t| t.frame >= cut));
        }
    }
    eprintln!(
        "{ms} ms: {checked} finishes matched their close, {past_the_cut} with a token at or past the cut"
    );
    assert!(checked >= 20);
    assert!(
        past_the_cut >= 1,
        "{ms} ms: no answer holds a token at or past the cut, so nothing tells all of the close from what lies below the cut"
    );
}

/// The endpointing (240 ms) used to find each clip's endpoints.
const ENDPOINTING_MS: u32 = 240;

/// With a finish where `place` puts one for each endpoint of a clip run with
/// endpointing on, and endpointing off: (finishes, those that split a word,
/// words).
fn splits(
    ms: u32,
    place: impl Fn(&Package, usize, &(usize, Vec<Token>)) -> usize,
) -> (usize, usize, usize) {
    let (package, r) = (package(), reference(ms));
    let text = package.text();
    let mut driver = Driver::new(&package, ms);
    let (mut finishes, mut splits, mut words) = (0, 0, 0);
    for (id, audio, _) in &r.clips {
        let at: Vec<usize> = finals(
            &driver.drive(audio, Some(ENDPOINTING_MS), &[]),
            Cause::Endpoint,
        )
        .iter()
        .map(|e| place(&package, audio.len(), e))
        .filter(|&n| n < audio.len())
        .collect();
        let events = driver.drive(audio, None, &at);
        let utterances: Vec<Vec<Token>> = events
            .iter()
            .filter_map(|(_, e)| match e {
                Event::Final { tokens, .. } => Some(tokens.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            utterances.len(),
            at.len() + 1,
            "{id}: an answer per finish, then the close"
        );
        for pair in utterances.windows(2) {
            let (answer, next) = (&pair[0], &pair[1]);
            finishes += 1;
            if !answer.is_empty() && continues_a_word(&text, next) {
                splits += 1;
                eprintln!("{ms} ms, {id}: a word split at frame {}", next[0].frame);
            }
        }
        words += utterances
            .iter()
            .flatten()
            .filter(|t| text.starts_word(t.id))
            .count();
    }
    eprintln!(
        "{ms} ms: {finishes} finishes, {splits} split a word ({:.1}%), over {words} words",
        100.0 * splits as f64 / finishes.max(1) as f64
    );
    (finishes, splits, words)
}

/// As a client that sends Finalize on `speech_final`: at the audio sent
/// when the endpoint's final arrived, up to a window after the pause.
fn words_split_by_a_finish_at_every_endpoint(ms: u32) {
    let (finishes, _, _) = splits(ms, |_, _, (at, _)| *at);
    assert!(finishes >= 8, "endpoints found at {ms} ms: {finishes}");
}

/// As a client whose own VAD sends Finalize in the pause: at the end of the
/// utterance's last token's frame plus the endpointing silence.
fn words_split_by_a_finish_in_the_pause_at_every_endpoint(ms: u32) {
    let (finishes, _, _) = splits(ms, |package, _, (_, tokens)| {
        let framing = package.framing(package.lookahead(ms).unwrap());
        let hop = package.meta.features.hop_length as isize;
        let last = tokens
            .last()
            .expect("an endpoint ends a non-empty utterance")
            .frame;
        let frame_end = framing.frame_start(last) + framing.subsampling() as isize;
        let samples = (hop * frame_end - hop / 2).max(0) as usize;
        samples + ENDPOINTING_MS as usize * 16
    });
    assert!(finishes >= 8, "endpoints found at {ms} ms: {finishes}");
}

/// The utterance opens with a piece that continues the last word: one that
/// does not start a word and is not punctuation alone.
fn continues_a_word(text: &voxasr_engine::text::Text, utterance: &[Token]) -> bool {
    utterance.first().is_some_and(|t| {
        !text.starts_word(t.id) && text.segment(&[t.id]).chars().any(char::is_alphanumeric)
    })
}

/// The endpointer's stop times the server's floor is chosen from: whole
/// 80 ms frames.
const STOPS_MS: [u32; 5] = [160, 240, 320, 400, 480];

/// Per stop time, on the four clips: finals, words split across two finals
/// (the next final opening with a piece that continues the last word), and
/// words in the finals joined with spaces against the clips' transcripts.
fn endpointing_stop_times_and_the_words_they_split(ms: u32) {
    let (package, r) = (package(), reference(ms));
    let text = package.text();
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("clips.json")).unwrap()).unwrap();
    let reference_words: usize = index
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap().split_whitespace().count())
        .sum();
    let mut driver = Driver::new(&package, ms);
    eprintln!("{ms} ms: stop ms | finals | split | words joined | reference words");
    let mut rows = Vec::new();
    for stop in STOPS_MS {
        let (mut finals_n, mut split, mut joined) = (0, 0, 0);
        for (_, audio, _) in &r.clips {
            let utterances: Vec<Vec<Token>> = driver
                .drive(audio, Some(stop), &[])
                .into_iter()
                .filter_map(|(_, e)| match e {
                    Event::Final { tokens, .. } if !tokens.is_empty() => Some(tokens),
                    _ => None,
                })
                .collect();
            finals_n += utterances.len();
            for p in utterances.windows(2) {
                if continues_a_word(&text, &p[1]) {
                    split += 1;
                    let tail =
                        |u: &[Token]| text.segment(&u.iter().map(|t| t.id).collect::<Vec<_>>());
                    eprintln!(
                        "  {ms} ms, stop {stop} ms: {:?} | {:?}",
                        tail(&p[0]),
                        tail(&p[1])
                    );
                }
            }
            joined += utterances
                .iter()
                .map(|u| {
                    let ids: Vec<i32> = u.iter().map(|t| t.id).collect();
                    text.segment(&ids).split_whitespace().count()
                })
                .sum::<usize>();
        }
        eprintln!("{ms} ms: {stop} | {finals_n} | {split} | {joined} | {reference_words}");
        rows.push((stop, split));
    }
    let floor = rows.iter().find(|r| r.1 == 0).map(|r| r.0);
    eprintln!("{ms} ms: the smallest stop time that splits no word: {floor:?}");
    assert!(rows.iter().all(|r| r.0 % 80 == 0));
}

/// The real package's files in a new directory, as links: the manifest,
/// the files opening it reads, and `names`.
fn linked(dir: &Path, names: &[&str]) -> tempfile::TempDir {
    let only = tempfile::tempdir().unwrap();
    for f in names
        .iter()
        .copied()
        .chain(voxasr_model::READ_AT_OPEN)
        .chain([voxasr_model::MANIFEST])
    {
        std::os::unix::fs::symlink(dir.join(f), only.path().join(f)).unwrap();
    }
    only
}

/// `Package::check`'s rule on the real package at 160 ms: in a directory holding only the
/// files its start checks, it starts, so it opened no other, ONNX Runtime's
/// reads of the weights included; with any one of them out of the directory
/// and the check, it does not.
#[test]
fn a_start_opens_only_the_files_it_checks() {
    ort();
    let dir = PathBuf::from(need("VOXASR_PACKAGE"));
    let options = Options {
        rows: 4,
        max_span: 2,
        lookaheads: vec![160],
    };
    let mut p = Package::open(&dir).unwrap();
    let set: Vec<String> = voxasr_backend_ort::check(&mut p, &options.lookaheads)
        .unwrap()
        .into_iter()
        .collect();
    eprintln!("its start checks {set:?}");
    let start = |without: Option<&str>| -> Result<OrtBackend, String> {
        let kept: Vec<&str> = set
            .iter()
            .map(String::as_str)
            .filter(|f| Some(*f) != without)
            .collect();
        let only = linked(&dir, &kept);
        let mut p = Package::open(only.path()).map_err(|e| e.to_string())?;
        p.check(kept.iter().copied()).map_err(|e| e.to_string())?;
        OrtBackend::new(&p, &options).map_err(|e| e.to_string())
    };
    if let Err(e) = start(None) {
        panic!("the backend opened a file its start did not check: {e}");
    }
    for f in &set {
        match start(Some(f)) {
            Ok(_) => panic!("it started without {f}, which its start checks"),
            Err(e) => eprintln!("without {f}: {}", e.chars().take(200).collect::<String>()),
        }
    }
}

/// `voxasr_model::onnx::external_data` against onnx's own reading of
/// every tensor a graph holds (external_data_helper's `_get_all_tensors`:
/// initializers and node attribute tensors, subgraphs' included), for every
/// graph the package names. `VOXASR_ONNX_PYTHON`: a Python with onnx.
#[test]
fn the_weights_files_read_from_each_graph_are_onnxs() {
    let dir = PathBuf::from(need("VOXASR_PACKAGE"));
    let p = Package::open(&dir).unwrap();
    let graphs: Vec<String> = p
        .meta
        .lookaheads
        .iter()
        .flat_map(|l| {
            [
                Some(&l.encoder),
                l.encoder_fp8.as_ref(),
                l.encoder_s16.as_ref(),
                l.encoder_fp8_s16.as_ref(),
                Some(&l.greedy),
            ]
        })
        .flatten()
        .cloned()
        .collect();
    let script = "import json, sys, onnx\n\
        from onnx.external_data_helper import _get_all_tensors\n\
        out = {}\n\
        for g in sys.argv[2:]:\n\
        \x20   m = onnx.load(sys.argv[1] + '/' + g, load_external_data=False)\n\
        \x20   out[g] = sorted({e.value for t in _get_all_tensors(m) for e in t.external_data if e.key == 'location'})\n\
        print(json.dumps(out))\n";
    let run = std::process::Command::new(need("VOXASR_ONNX_PYTHON"))
        .arg("-I")
        .arg("-c")
        .arg(script)
        .arg(&dir)
        .args(&graphs)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let theirs: std::collections::BTreeMap<String, Vec<String>> =
        serde_json::from_slice(&run.stdout).unwrap();
    for g in &graphs {
        let ours: Vec<String> =
            voxasr_model::onnx::external_data(&std::fs::read(dir.join(g)).unwrap())
                .unwrap()
                .into_iter()
                .collect();
        assert_eq!(ours, theirs[g], "{g}");
        eprintln!("{g}: {ours:?}");
    }
}
