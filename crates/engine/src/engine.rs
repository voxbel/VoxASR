//! The engine: one thread that owns the backend and runs a fixed
//! tick over every live stream.
//!
//! Each tick takes new streams and drains every stream's input, computes
//! features, then runs one batched step per lookahead group over the
//! streams with a window ready, at most one window per stream, and sends
//! the events.
//!
//! A finish (Deepgram `Finalize`, OpenAI `commit`) is answered so: zeros covering at least 4 encoder
//! frames past the cut are appended to the stream's audio, as a close's are, and the live stream
//! runs them. The answer is the utterance to the padding's end, its tokens
//! included; the utterance and the endpointer then start afresh, and the
//! client's later audio follows the padding. Each encoder frame is
//! reported once, by the live stream.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use rayon::prelude::*;
use tokio::sync::mpsc;

use crate::admission::{Admission, Budget, Fit, Place, Refusal};
use crate::backend::{Backend, GroupSpec};
use crate::clock::Clock;
use crate::endpoint::{self, Endpointer};
use crate::features::{self, Filterbank, Scratch};
use crate::framing::Framing;
use crate::isolate::{Chunk, Isolate};
use crate::layout::{Layout, Run};
use crate::scorer::{Ask, Heard, Scorer, Silence, kept};
use crate::text::Text;
use crate::trace;
use crate::voice::{Deaf, Frame, GateRule, Listening, Vad, VoiceState};

/// The engine's sample rate.
const RATE: usize = 16_000;

/// How long the inbound work waits between passes while a step is on the
/// backend.
const INBOUND_EVERY: Duration = Duration::from_millis(2);

/// A closing window that has waited this long takes rows first (`Class`).
const CLOSE_BOUND: Duration = Duration::from_secs(5);

/// A window's period at `framing` and a feature hop of `hop` samples, to
/// the microsecond: a live stream steps tick / window rows a tick, and
/// admission counts by it.
pub fn window(framing: &Framing, hop: usize) -> Duration {
    let us = (framing.subsampling() * framing.frames() * hop) as u128 * 1_000_000 / RATE as u128;
    Duration::from_micros(u64::try_from(us).unwrap_or(u64::MAX))
}

pub struct Config {
    pub features: features::Config,
    /// The preprocessor's `[n_mels, n_fft / 2 + 1]` mel filterbank.
    pub filterbank: Vec<f32>,
    pub text: Text,
    /// The server's language prompt, which a stream without its own takes:
    /// set exactly where `BackendSpec::prompts` is not 0, and below it.
    pub prompt: Option<u32>,
    pub max_streams: usize,
    /// Finishes one stream may have queued before the engine stops taking
    /// its input. At least one.
    pub max_finishes: usize,
    /// Streams admitted per lookahead; a loaded lookahead not listed takes `max_streams`.
    pub capacity: Vec<(u32, usize)>,
    /// Messages a session may queue before its sends wait.
    pub input_capacity: usize,
    /// Events the engine may queue for a session before the stream is ended.
    pub event_capacity: usize,
    /// Samples a stream may hold received but not yet stepped before the
    /// engine stops taking its input. At least one window's worth.
    pub max_backlog: usize,
    /// The most runs one step takes: each is its own call into the backend,
    /// so a burst due at once over scattered rows could take many ticks.
    /// The rest wait for the next tick, the longest waiting first.
    pub max_step_runs: usize,
    /// The most state rows one step runs, holes included.
    pub max_step_rows: usize,
    /// The period the engine is ticked at. A file steps every tick, so it
    /// counts against its group's capacity as window over tick live streams.
    pub tick: Duration,
    /// Take new streams, drain their input and compute features for the
    /// next tick while the tick's first step is on the backend, so that work
    /// does not add to the time between steps. Off, it all waits for the
    /// next tick's start.
    pub overlap: bool,
    /// What one tick may hold (`Budget`'s rule); none admits by the slots
    /// and capacities alone.
    pub budget: Option<Budget>,
    /// The most isolated streams admitted at once; none sets no such limit.
    pub isolator_streams: Option<usize>,
}

impl Config {
    pub fn new(features: features::Config, filterbank: Vec<f32>, text: Text) -> Self {
        Self {
            features,
            filterbank,
            text,
            max_streams: 64,
            max_finishes: 4,
            capacity: Vec::new(),
            input_capacity: 256,
            event_capacity: 1024,
            max_backlog: 30 * RATE,
            max_step_runs: 16,
            max_step_rows: 1024,
            tick: Duration::from_millis(20),
            overlap: true,
            budget: None,
            isolator_streams: None,
            prompt: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("the backend loads no lookahead")]
    NoGroups,
    #[error("the backend has {backend} mels and the features {features}")]
    Mels { backend: usize, features: usize },
    #[error("the filterbank has {got} weights, not {want}")]
    Filterbank { got: usize, want: usize },
    #[error("{rows} state rows for {slots} streams")]
    Rows { rows: usize, slots: usize },
    #[error("a capacity for {0} ms, which the backend does not load")]
    Capacity(u32),
    #[error("no streams, no runs or no tokens per frame")]
    Empty,
    #[error("no finishes may queue, so none would be taken")]
    Finishes,
    #[error("a step may take no runs or no rows, so none would run")]
    StepCap,
    #[error("a backlog of {got} samples, short of the {need} a window needs")]
    Backlog { got: usize, need: usize },
    #[error("a tick of zero")]
    Tick,
    #[error("the budget has {curves} step curves for {groups} groups")]
    Curves { curves: usize, groups: usize },
    #[error("prompt {prompt:?} for a backend of {prompts} prompts")]
    Prompt { prompt: Option<u32>, prompts: usize },
}

/// What a session asks for when it opens a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    pub lookahead_ms: u32,
    /// Silence that ends an utterance; `None` or 0 never ends one.
    pub endpointing_ms: Option<u32>,
    /// A file: it holds a slot and counts against its group's
    /// capacity as window over tick live streams; its windows step after
    /// every live stream's in its group, are left out first when a step is
    /// full, and report no lag.
    pub background: bool,
    /// Keep the client's last 8 s for the scorer, which `Input::Score` hands
    /// it.
    pub turn_audio: bool,
    /// Windows an endpoint's final waits for the next token, which withdraws
    /// the end when it continues a word (`Hold`); 0 holds none.
    pub word_hold_windows: usize,
    /// The stream's language prompt, below `BackendSpec::prompts`; `None`
    /// takes `Config::prompt`.
    pub prompt: Option<u32>,
    /// With `turn_audio`, the detector and the scorer hear the isolator's
    /// copy of the client's audio (`Engine::set_isolator`). A stream that
    /// cannot have it hears the client's audio raw, from its first sample.
    pub isolate: bool,
}

/// What a session sends. `tail` on a finish or a close: the samples the
/// session's resampler still owes for the audio so far.
#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    /// 16 kHz samples.
    Audio(Vec<f32>),
    /// Answer with the text up to the audio so far. The tail counts for the
    /// finish only.
    Finish { tail: Vec<f32> },
    /// Flush the audio and its tail, answer with the last text, and end the stream.
    Close { tail: Vec<f32> },
    /// The stream's `endpointing_ms` from the audio after this on: windows
    /// that need any later audio end utterances with it.
    Endpointing(Option<u32>),
    /// The stream's language prompt from the next window stepped on, below
    /// `BackendSpec::prompts`; `None` takes `Config::prompt`.
    Prompt(Option<u32>),
    /// Score the open turn, paused `pause_ms`, its audio from the client's
    /// sample `from` (16 kHz, a finish's padding not counted). The answer is `Event::Scored` with the
    /// same `id`.
    Score { id: u64, pause_ms: u32, from: u64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub id: i32,
    /// The encoder frame it was emitted at, counted from the stream's start.
    pub frame: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cause {
    Endpoint,
    Finish,
    Close,
}

/// What the engine sends a session.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A step added tokens to the current utterance. `delta`: the new
    /// tokens' text as they stand. The utterance so far is not sent: making
    /// it costs its length every step, which a stream without endpoints
    /// grows without bound.
    Partial {
        utterance: u64,
        tokens: Vec<Token>,
        delta: String,
    },
    /// The utterance ended; the next has the next number.
    Final {
        utterance: u64,
        tokens: Vec<Token>,
        text: String,
        cause: Cause,
        /// The last language tag's locale as the tokenizer writes it, of a
        /// release that emits them (`Text::with_tags`).
        language: Option<String>,
        /// The prompt the stream's last window stepped at, its own or
        /// `Config::prompt`; None without language prompts.
        prompt: Option<u32>,
    },
    /// The live row has stepped through this many encoder frames from the
    /// stream's start: sent after each live window, behind that window's
    /// other events, so a silent window shows too.
    Stepped { frames: usize },
    /// A finish's padding: `samples` of zeros in the stream
    /// after its first `at` samples, padding before included. Frames and
    /// times past it count them; the client's audio does not.
    Padded { at: usize, samples: usize },
    /// The answer to `Input::Score` with this `id`: the probability that
    /// the turn is over.
    Scored { id: u64, probability: f32 },
    /// On a stream opened with `turn_audio`, when the client's silence by
    /// the voice detector changes: the detector has heard the client's first
    /// `heard` samples (16 kHz, a finish's padding not counted), and the
    /// client is silent from sample `silent_from`, or speaking (`None`). The
    /// stream's `Session::voice` holds the same pair, written every tick.
    Voice {
        heard: u64,
        silent_from: Option<u64>,
    },
    /// The stream has ended after a close; nothing follows.
    Closed,
    /// The stream has ended on an engine failure; nothing follows.
    Failed(String),
}

/// A session's end of its stream. A stream whose events fill
/// `event_capacity` unread is ended, and its event channel then closes
/// without `Closed`. Dropping `input` before a close ends the stream too.
pub struct Session {
    pub id: u64,
    /// Each input with when it arrived from the client, on the engine's
    /// clock: a window's lag runs from the arrival of the audio that
    /// completes it. Realtime audio held for a session's first
    /// update arrives, for this, when it is released.
    pub input: mpsc::Sender<(Instant, Input)>,
    pub events: mpsc::Receiver<Event>,
    /// On a stream opened with `turn_audio`: the detector's state, which
    /// the engine writes once a tick.
    pub voice: Option<Arc<VoiceState>>,
    /// Admitted for the isolator: it cleans the stream's audio unless the
    /// stream falls back to the client's.
    pub isolated: bool,
}

struct Opened {
    place: Place,
    config: StreamConfig,
    input: mpsc::Receiver<(Instant, Input)>,
    events: mpsc::Sender<Event>,
    voice: Option<Arc<VoiceState>>,
}

/// Opens streams; cheap to clone, one per connection handler.
#[derive(Clone)]
pub struct Handle {
    admission: Arc<Admission>,
    opened: std_mpsc::Sender<Opened>,
    isolating: Arc<AtomicBool>,
    input_capacity: usize,
    event_capacity: usize,
}

impl Handle {
    /// A stream, or the reason there is none, decided before any audio.
    pub fn open(&self, config: StreamConfig) -> Result<Session, Refusal> {
        let place = self
            .admission
            .admit(config.lookahead_ms, config.background, config.isolate)?;
        let (input_tx, input_rx) = mpsc::channel(self.input_capacity);
        let (events_tx, events_rx) = mpsc::channel(self.event_capacity);
        let voice = config.turn_audio.then(Arc::default);
        let opened = Opened {
            place,
            config,
            input: input_rx,
            events: events_tx,
            voice: voice.clone(),
        };
        if self.opened.send(opened).is_err() {
            self.admission
                .release(place.group, config.background, place.isolated);
            return Err(Refusal::Stopped);
        }
        Ok(Session {
            id: place.id,
            input: input_tx,
            events: events_rx,
            voice,
            isolated: place.isolated,
        })
    }

    /// Whether the isolator is running: from `Engine::set_isolator` until
    /// its thread ends or a step fails.
    pub fn isolating(&self) -> bool {
        self.isolating.load(Ordering::Relaxed)
    }

    /// Refuse new streams; open ones carry on.
    pub fn drain(&self) {
        self.admission.drain();
    }

    pub fn admission(&self) -> &Admission {
        &self.admission
    }
}

/// One tick's work.
#[derive(Debug, Default)]
pub struct Report {
    pub steps: Vec<StepReport>,
    /// Per window run: its group, and the time from the arrival of the audio
    /// that completes it, or of the finish or close that does, to its events
    /// being sent, a wait behind an unanswered finish included.
    /// A window of a stream that ended first has none, nor has a window of
    /// zeros a close runs past its cut's windows: those are ready at once and
    /// wait as backlog.
    pub lags: Vec<(usize, Duration)>,
    /// Backend failures, each ending the streams of its step.
    pub failures: Vec<String>,
    /// Finishes asked and not yet answered, at the tick's end.
    pub finishes: usize,
    /// For each finish answered: its ticks from the ask to the answer, both
    /// counted.
    pub finish_ticks: Vec<u64>,
    /// The tick's time by the engine's clock, from its start to the end of
    /// its work.
    pub took: Duration,
    /// `took` less its steps' time.
    pub host: Duration,
    /// Isolated streams in the job this tick handed the isolator.
    pub isolated: usize,
    /// The isolator's time on the job whose answer this tick took, timed on
    /// its own thread.
    pub isolator: Option<Duration>,
    /// Streams that fell back to the client's audio this tick, each with
    /// its cause.
    pub fallbacks: Vec<Fallback>,
}

/// Why an isolated stream fell back to the client's audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    /// It outran the isolator past `BACKLOG`.
    Bound,
    /// The isolator's step failed.
    StepError,
    /// The isolator's thread ended.
    ThreadLost,
    /// The isolator had no row for it.
    NoRow,
}

impl Fallback {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bound => "bound",
            Self::StepError => "step_error",
            Self::ThreadLost => "thread_lost",
            Self::NoRow => "no_row",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    pub group: usize,
    pub members: usize,
    pub rows: usize,
    pub runs: usize,
    /// State rows copied before the step ran: the packing's moves. A new
    /// stream's starting state is not counted.
    pub copies: usize,
    /// Tokens the step emitted.
    pub tokens: usize,
    pub took: Duration,
    /// Members that were live windows, closing windows, closing windows that
    /// had waited 5 s, and files' windows (`Class`).
    pub live: usize,
    pub closing: usize,
    pub overdue: usize,
    pub files: usize,
}

enum Closing {
    Open,
    /// The close is read and padded: windows the live row runs before the
    /// stream ends.
    Until(usize),
    /// The close is sent or queued; the stream ends once its events are out.
    Done,
}

/// A finish, from its ask to its answer.
struct Finish {
    /// The padding's first encoder frame: frames from here to the padding's
    /// end feed the endpointer nothing.
    cut: usize,
    /// The live stream answers once it has run windows to here.
    until: usize,
    /// The tick it was asked in.
    asked: u64,
    /// `Event::Padded`'s fields, until the first window that reads the
    /// padding sends it, ahead of its tokens.
    pad: Option<(usize, usize)>,
}

/// A stream's next event, or the end of a window's events: its group and
/// when the audio completing it arrived.
enum Out {
    Event(Event),
    Sent(usize, Instant),
}

struct Stream {
    id: u64,
    group: usize,
    slot: usize,
    input: mpsc::Receiver<(Instant, Input)>,
    events: mpsc::Sender<Event>,
    feats: features::Stream,
    next_window: usize,
    /// For each window from `next_window` on: the turn it is due in, which
    /// orders turns, and when the audio completing it arrived, which its lag
    /// counts from. The turn is the tick its features were computed in, or
    /// the next for features computed while a step was on the backend, which
    /// can step no sooner. Turns stay in tick order so that windows due
    /// together step in slot order and pack into few runs.
    ready: VecDeque<(u64, Instant)>,
    /// The samples received once each input not yet behind a ready window
    /// is in, and when it arrived; a close counts for every sample after.
    arrivals: VecDeque<(usize, Instant)>,
    endpointer: Endpointer,
    /// `Input::Endpointing` not yet applied: the samples received at the
    /// ask, and the new `endpointing_ms`.
    stops: VecDeque<(usize, Option<u32>)>,
    ms_per_frame: i64,
    background: bool,
    utterance: Vec<Token>,
    /// While the utterance is empty, or behind a held final, the pieces of a
    /// group, a word start and those up to the next, that has no letter or
    /// digit yet and no word start has ended: they wait for it to end
    /// (`Lead`).
    lead: Vec<Token>,
    utterance_index: u64,
    finishes: VecDeque<Finish>,
    outbox: VecDeque<Out>,
    /// `StreamConfig::word_hold_windows`.
    word_hold: usize,
    /// `StreamConfig::prompt`.
    prompt: Option<u32>,
    /// The prompt its last window stepped at, or would have.
    stepped_prompt: Option<u32>,
    /// Whether a window of it has been filled for a step.
    filled: bool,
    /// An endpoint's final waiting for the next token (`Hold`).
    held: Option<Hold>,
    closing: Closing,
    /// The first window of zeros a close runs past its cut's windows.
    zeros_from: usize,
    /// A close's padding's first encoder frame: frames from here on feed the
    /// endpointer nothing.
    close_cut: usize,
    /// Zeros a close's padding owes the features, appended in the features
    /// pass with their computation.
    padding: usize,
    /// No more events; released at the end of the tick.
    ended: bool,
    /// The tick its live row last stepped, 0 before its first.
    last_step: u64,
    /// `Input::Score` asks not yet scored: id, pause and the turn's first
    /// sample.
    asks: Vec<(u64, u32, u64)>,
    /// The client's audio for the scorer, on a stream opened with
    /// `turn_audio`.
    heard: Option<Heard>,
    /// The client's speech by the detector, on a stream opened with
    /// `turn_audio`.
    listening: Option<Listening>,
    /// On a stream opened with `isolate` and `turn_audio` while the
    /// isolator runs: the client's samples the isolator has not released.
    isolation: Option<Isolation>,
    /// What the session reads of it.
    voice: Option<Arc<VoiceState>>,
}

/// An isolated stream's client audio not yet heard: the detector and the
/// ring hear the isolator's copy of each sample in its place.
#[derive(Debug, Default)]
struct Isolation {
    /// Samples not yet handed to the isolator.
    unsent: Vec<f32>,
    /// From the first sample the isolator has not released on, as the
    /// stream keeps them: handed over or not.
    raw: VecDeque<i16>,
    /// The isolator has been asked to take the stream.
    told: bool,
}

impl Stream {
    /// The client's audio, a finish's padding left out.
    fn hear(&mut self, audio: &[f32]) {
        if self.heard.is_none() && self.listening.is_none() {
            return;
        }
        let samples = keep(audio);
        if let Some(i) = &mut self.isolation {
            i.unsent.extend_from_slice(audio);
            i.raw.extend(&samples);
            return;
        }
        self.push_heard(&samples);
    }

    /// Samples to the ring and the detector's frames.
    fn push_heard(&mut self, samples: &[i16]) {
        if let Some(h) = &mut self.heard {
            h.push(samples);
        }
        if let Some(l) = &mut self.listening {
            l.push(samples);
        }
    }

    /// The isolator's copies of the next samples heard in their place.
    fn released(&mut self, samples: &[f32]) {
        let Some(i) = &mut self.isolation else {
            return;
        };
        let n = samples.len().min(i.raw.len());
        i.raw.drain(..n);
        self.push_heard(&keep(&samples[..n]));
    }

    /// Isolation given up: the samples the isolator has not released heard
    /// raw, and the stream's input after them. Whether it was isolated.
    fn unisolate(&mut self) -> bool {
        let Some(i) = self.isolation.take() else {
            return false;
        };
        self.push_heard(&Vec::from(i.raw));
        true
    }

    /// `unisolate`, counted: admission no longer counts the stream as
    /// isolated, and `fallbacks` has its cause.
    fn fall_back(&mut self, cause: Fallback, admission: &Admission, fallbacks: &mut Vec<Fallback>) {
        if self.unisolate() {
            admission.unisolate();
            fallbacks.push(cause);
        }
    }

    /// Ends the stream as failed if the backend lacks `prompt`: an id at or
    /// past `prompts`, or any on a backend of none. Whether it did.
    fn fail_on_prompt(&mut self, prompt: Option<u32>, prompts: usize) -> bool {
        let Some(p) = prompt.filter(|&p| p as usize >= prompts) else {
            return false;
        };
        // The stream ends either way; a full channel only loses the reason.
        let _ = self.events.try_send(Event::Failed(format!(
            "prompt {p} for a backend of {prompts} prompts"
        )));
        self.ended = true;
        true
    }
}

impl Stream {
    /// Every window whose features are computed is ready: due in `turn`,
    /// and arrived when the audio completing it did, or `now` if no input is
    /// on record for it.
    fn mark_ready(&mut self, framing: &Framing, hop: usize, win: usize, turn: u64, now: Instant) {
        while framing.end(self.next_window + self.ready.len()) <= self.feats.frames_computed() {
            let needs = framing.samples_for(self.next_window + self.ready.len(), hop, win);
            while self.arrivals.front().is_some_and(|&(end, _)| end < needs) {
                self.arrivals.pop_front();
            }
            let arrived = self.arrivals.front().map_or(now, |&(_, at)| at);
            self.ready.push_back((turn, arrived));
        }
    }

    /// An event out, or behind a held final while one is.
    fn emit(&mut self, event: Event) {
        match &mut self.held {
            Some(h) => h.waiting.push_back(Out::Event(event)),
            None => self.outbox.push_back(Out::Event(event)),
        }
    }

    /// The held final out as its endpoint's, the events behind it after it.
    fn release(&mut self, text: &Text) {
        if let Some(h) = self.held.take() {
            let last = self.take_utterance(text, Cause::Endpoint);
            self.outbox.push_back(Out::Event(last));
            self.outbox.extend(h.waiting);
        }
    }

    /// The held end withdrawn: the events behind it, as they came.
    fn withdraw(&mut self) {
        if let Some(h) = self.held.take() {
            self.outbox.extend(h.waiting);
        }
    }

    /// The utterance's final, its tags left out of its tokens.
    fn take_utterance(&mut self, text: &Text, cause: Cause) -> Event {
        let tokens = std::mem::take(&mut self.utterance);
        let ids: Vec<_> = tokens.iter().map(|t| t.id).collect();
        let utterance = self.utterance_index;
        self.utterance_index += 1;
        Event::Final {
            utterance,
            text: text.segment(&ids),
            language: text.language(&ids).map(str::to_owned),
            tokens: untagged(text, tokens),
            cause,
            prompt: self.stepped_prompt,
        }
    }

    /// Answers every finish whose padded windows have run, in the order
    /// asked; their ticks from ask to answer into `ticks`.
    fn answer_finishes(&mut self, text: &Text, tick: u64, ticks: &mut Vec<u64>) {
        while self
            .finishes
            .front()
            .is_some_and(|f| f.until <= self.next_window)
        {
            let f = self.finishes.pop_front().expect("checked");
            self.lead.clear();
            self.release(text);
            let last = self.take_utterance(text, Cause::Finish);
            self.outbox.push_back(Out::Event(last));
            self.endpointer.clear();
            ticks.push(tick.saturating_sub(f.asked) + 1);
        }
    }
}

/// A member a step may take: its order (its class, the tick its live row
/// last stepped, then the tick its window became due), its stream and its
/// slot.
type Due = ((Class, u64, u64), u64, usize);

/// The order of a stream's window in a step, first first. Closing windows
/// take only the rows live ones leave, so closes that come at once do not
/// delay the streams that go on, until one has waited `CLOSE_BOUND`, so
/// every close finishes; files go last, so a full step leaves them out
/// first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    /// A closing window that has waited `CLOSE_BOUND`.
    Overdue,
    Live,
    Closing,
    File,
}

pub struct Engine<B: Backend> {
    backend: B,
    scoring: Scoring,
    voices: Voices,
    /// None until set, and once it has gone.
    isolator: Option<Isolator>,
    /// `Handle::isolating`.
    isolating: Arc<AtomicBool>,
    /// The isolator's part of this tick's report.
    isolated: usize,
    isolator_took: Option<Duration>,
    fallbacks: Vec<Fallback>,
    gate: Option<GateRule>,
    clock: Arc<dyn Clock>,
    fb: Filterbank,
    text: Text,
    groups: Vec<GroupSpec>,
    blank: i32,
    symbols: usize,
    n_mels: usize,
    max_backlog: usize,
    max_finishes: usize,
    max_step_runs: usize,
    max_step_rows: usize,
    /// Ticks run, counting from 1.
    ticks: u64,
    /// `CLOSE_BOUND` in ticks, rounded up.
    close_bound: u64,
    layout: Layout,
    streams: BTreeMap<u64, Stream>,
    free_slots: Vec<usize>,
    /// A stream admitted before its slot was released: it takes the next
    /// slot given back, and those opened after it wait in `opened` behind
    /// it.
    waiting_slot: Option<Opened>,
    admission: Arc<Admission>,
    opened: std_mpsc::Receiver<Opened>,
    batch: Vec<f32>,
    /// The step's members' prompts, empty for a backend without them.
    prompts: Vec<u32>,
    /// `Config::prompt`.
    prompt: Option<u32>,
    /// `BackendSpec::prompts`.
    prompt_count: usize,
    tokens: Vec<i32>,
    overlap: bool,
    /// The host's scale from the engine's own ticks, with a budget.
    fit: Option<Fit>,
    /// Told at the start of each pass that takes streams, drains input and
    /// computes features, whether it runs while a step is on the backend.
    #[cfg(test)]
    inbound_hook: Option<Box<dyn Fn(bool) + Send + Sync>>,
    /// Slots handed to the layout's plans, trial plans included.
    #[cfg(test)]
    planned: std::sync::atomic::AtomicUsize,
}

impl<B: Backend> Engine<B> {
    pub fn new(
        config: Config,
        backend: B,
        clock: Arc<dyn Clock>,
    ) -> Result<(Self, Handle), ConfigError> {
        let spec = backend.spec().clone();
        if spec.groups.is_empty() {
            return Err(ConfigError::NoGroups);
        }
        if spec.n_mels != config.features.n_mels {
            return Err(ConfigError::Mels {
                backend: spec.n_mels,
                features: config.features.n_mels,
            });
        }
        let want = config.features.n_mels * (config.features.n_fft / 2 + 1);
        if config.filterbank.len() != want {
            return Err(ConfigError::Filterbank {
                got: config.filterbank.len(),
                want,
            });
        }
        if config.max_finishes == 0 {
            return Err(ConfigError::Finishes);
        }
        if config.max_step_runs == 0
            || config.max_step_rows == 0
            || spec.groups.iter().any(|g| g.max_step_rows == Some(0))
        {
            return Err(ConfigError::StepCap);
        }
        let slots = config.max_streams;
        if spec.rows < slots {
            return Err(ConfigError::Rows {
                rows: spec.rows,
                slots,
            });
        }
        if config.max_streams == 0 || spec.max_span == 0 || spec.symbols == 0 {
            return Err(ConfigError::Empty);
        }
        // A window past the consumed audio must fit in the backlog, or the
        // drain stops before the window is ready and nothing ever steps.
        let (hop, win) = (config.features.hop_length, config.features.win_length);
        let need = spec
            .groups
            .iter()
            .map(|g| hop * (g.framing.window() - 1) + win / 2)
            .max()
            .unwrap_or(0);
        if config.max_backlog < need {
            return Err(ConfigError::Backlog {
                got: config.max_backlog,
                need,
            });
        }
        if let Some(&(ms, _)) = config
            .capacity
            .iter()
            .find(|(ms, _)| spec.groups.iter().all(|g| g.lookahead_ms != *ms))
        {
            return Err(ConfigError::Capacity(ms));
        }
        let tick_us = config.tick.as_micros();
        if tick_us == 0 {
            return Err(ConfigError::Tick);
        }
        if (spec.prompts == 0) != config.prompt.is_none()
            || config.prompt.is_some_and(|p| p as usize >= spec.prompts)
        {
            return Err(ConfigError::Prompt {
                prompt: config.prompt,
                prompts: spec.prompts,
            });
        }
        if let Some(b) = &config.budget
            && b.curves.len() != spec.groups.len()
        {
            return Err(ConfigError::Curves {
                curves: b.curves.len(),
                groups: spec.groups.len(),
            });
        }
        let close_bound =
            u64::try_from(CLOSE_BOUND.as_micros().div_ceil(tick_us)).unwrap_or(u64::MAX);
        let capacity: Vec<(u32, usize, usize, Duration)> = spec
            .groups
            .iter()
            .map(|g| {
                let cap = config
                    .capacity
                    .iter()
                    .find(|c| c.0 == g.lookahead_ms)
                    .map_or(config.max_streams, |c| c.1);
                let window = window(&g.framing, config.features.hop_length);
                let file =
                    usize::try_from(window.as_micros().div_ceil(tick_us)).unwrap_or(usize::MAX);
                (g.lookahead_ms, cap, file, window)
            })
            .collect();
        let admission = Arc::new(Admission::new(
            config.max_streams,
            &capacity,
            config.budget.clone(),
        ));
        if let Some(n) = config.isolator_streams {
            admission.set_isolator_streams(n);
        }
        let (tx, rx) = std_mpsc::channel();
        let fb = Filterbank::new(config.features, &config.filterbank);
        let isolating = Arc::new(AtomicBool::new(false));
        let handle = Handle {
            admission: admission.clone(),
            opened: tx,
            isolating: isolating.clone(),
            input_capacity: config.input_capacity,
            event_capacity: config.event_capacity,
        };
        let engine = Self {
            fb,
            backend,
            scoring: Scoring::new(Box::new(Silence)),
            voices: Voices::new(Box::new(Deaf)),
            isolator: None,
            isolating,
            isolated: 0,
            isolator_took: None,
            fallbacks: Vec::new(),
            gate: None,
            clock,
            text: config.text,
            groups: spec.groups,
            blank: spec.blank,
            symbols: spec.symbols,
            n_mels: spec.n_mels,
            max_backlog: config.max_backlog,
            max_finishes: config.max_finishes,
            max_step_runs: config.max_step_runs,
            // By index a step is one run, so it keeps to a run's span too.
            max_step_rows: if spec.by_index {
                config.max_step_rows.min(spec.max_span)
            } else {
                config.max_step_rows
            },
            ticks: 0,
            close_bound,
            layout: if spec.by_index {
                Layout::by_index(slots, spec.rows)
            } else {
                Layout::new(slots, spec.rows, spec.max_span)
            },
            streams: BTreeMap::new(),
            free_slots: (0..config.max_streams).rev().collect(),
            waiting_slot: None,
            admission,
            opened: rx,
            batch: Vec::new(),
            prompts: Vec::new(),
            prompt: config.prompt,
            prompt_count: spec.prompts,
            tokens: Vec::new(),
            overlap: config.overlap,
            fit: config.budget.map(Fit::new),
            #[cfg(test)]
            inbound_hook: None,
            #[cfg(test)]
            planned: Default::default(),
        };
        Ok((engine, handle))
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Streams the engine holds, ended ones included until the tick's end.
    pub fn streams(&self) -> usize {
        self.streams.len()
    }

    /// Ticks every `period` until `stop` is set. A tick that overruns its
    /// period is followed at once by the next.
    pub fn run(&mut self, period: Duration, stop: &AtomicBool, mut each: impl FnMut(Report)) {
        let mut start = self.clock.now();
        while !stop.load(Ordering::Relaxed) {
            each(self.tick());
            let now = self.clock.now();
            start = next_tick(start, period, now);
            std::thread::sleep(start.saturating_duration_since(now));
        }
    }

    pub fn tick(&mut self) -> Report {
        self.ticks += 1;
        let _tick = trace::range(|| format!("tick {}", self.ticks));
        let now = self.clock.now();
        let mut report = Report::default();
        let turn = self.ticks;
        self.split().4.run(turn, now, false);
        {
            let _r = trace::range(|| "settle".into());
            self.settle(&mut report);
        }
        let mut beside = self.overlap;
        for group in 0..self.groups.len() {
            self.step(group, &mut report, &mut beside);
        }
        self.score();
        {
            let _r = trace::range(|| "flush".into());
            self.flush(&mut report);
            self.reap();
        }
        report.finishes = self.streams.values().map(|s| s.finishes.len()).sum();
        report.took = self.clock.now().saturating_duration_since(now);
        let steps: Duration = report.steps.iter().map(|st| st.took).sum();
        report.host = report.took.saturating_sub(steps);
        report.isolated = std::mem::take(&mut self.isolated);
        report.isolator = self.isolator_took.take();
        report.fallbacks = std::mem::take(&mut self.fallbacks);
        if let Some(fit) = &mut self.fit {
            let stepped: Vec<(usize, usize)> =
                report.steps.iter().map(|st| (st.group, st.rows)).collect();
            let open = self.admission.open().0;
            self.admission
                .set_scale(fit.add(now, open, &stepped, report.isolated, report.took));
        }
        report
    }

    /// The scorer for `Input::Score`; `Silence` until set.
    pub fn set_scorer(&mut self, scorer: Box<dyn Scorer>) {
        self.scoring = Scoring::new(scorer);
    }

    /// The voice detector for streams opened with `turn_audio`; `Deaf`
    /// until set.
    pub fn set_vad(&mut self, vad: Box<dyn Vad>) {
        self.voices = Voices::new(vad);
    }

    /// The isolator for streams opened from now with `isolate` and
    /// `turn_audio`; none until set.
    pub fn set_isolator(&mut self, isolator: Box<dyn Isolate>) {
        self.isolator = Some(Isolator::new(isolator));
        self.isolating.store(true, Ordering::Relaxed);
    }

    /// The level gate for streams opened from now with `turn_audio`; none
    /// until set.
    pub fn set_gate(&mut self, gate: Option<GateRule>) {
        self.gate = gate;
    }

    /// After the tick's steps: the last tick's asks answered, then this
    /// tick's, every stream's, to the scorer in one call, which runs while
    /// the next tick steps.
    fn score(&mut self) {
        let scores = {
            let _r = trace::range(|| "scorer answers".into());
            self.scoring.answers()
        };
        for (stream, id, probability) in scores {
            tracing::debug!(stream, id, probability, "scored");
            if let Some(s) = self.streams.get_mut(&stream) {
                s.emit(Event::Scored { id, probability });
            }
        }
        let answered = {
            let _r = trace::range(|| "detector answers".into());
            self.voices.answers()
        };
        self.listened(answered);
        {
            let _r = trace::range(|| "isolator".into());
            self.isolate();
        }
        let mut frames = Vec::new();
        for s in self.streams.values_mut().filter(|s| !s.ended) {
            if let Some(l) = &mut s.listening {
                frames.extend(l.frames(s.id));
            }
        }
        if let Some(silence) = self.voices.ask(frames) {
            self.listened(silence);
        }
        let mut asked = Vec::new();
        let mut ids = Vec::new();
        for s in self.streams.values_mut().filter(|s| !s.ended) {
            for (id, pause_ms, from) in s.asks.drain(..) {
                // The window the scorer hears, for checking it offline: the
                // server's probability is held to the offline model's within
                // 1e-4.
                tracing::debug!(
                    stream = s.id,
                    id,
                    pause_ms,
                    from,
                    to = s.heard.as_ref().map_or(0, Heard::total),
                    "score asked"
                );
                asked.push(Ask {
                    stream: s.id,
                    pause_ms,
                    audio: s.heard.as_ref().map_or_else(Vec::new, |h| h.since(from)),
                });
                ids.push(id);
            }
        }
        if !asked.is_empty() {
            self.scoring.ask(asked, ids);
        }
    }

    /// The isolator's answers to the last job pushed to the detector and the
    /// ring, then this tick's new samples, the streams opened and those
    /// ended, to it in one job, which runs while the next tick steps. An
    /// isolator that has gone leaves every isolated stream on its raw
    /// samples.
    fn isolate(&mut self) {
        let Some(iso) = &mut self.isolator else {
            return;
        };
        match iso.beside.take() {
            Some(Ok((refused, released, took))) => {
                self.isolator_took = Some(took);
                for id in refused {
                    if let Some(s) = self.streams.get_mut(&id) {
                        tracing::warn!(
                            stream = id,
                            "the isolator has no row for the stream: it hears the client's audio"
                        );
                        s.fall_back(Fallback::NoRow, &self.admission, &mut self.fallbacks);
                    }
                }
                for c in released {
                    if let Some(s) = self.streams.get_mut(&c.stream) {
                        s.released(&c.samples);
                    }
                }
            }
            Some(Err(e)) => {
                tracing::error!(
                    "the isolator's step failed: {e}: isolated streams hear the client's audio"
                );
                return self.lose_isolator(Fallback::StepError);
            }
            None if iso.beside.lost => return self.lose_isolator(Fallback::ThreadLost),
            None => {}
        }
        // A client faster than real time outruns an isolator that runs at
        // real time: past `BACKLOG` the stream hears its own audio.
        for s in self.streams.values_mut().filter(|s| !s.ended) {
            let Some(i) = &s.isolation else { continue };
            if i.raw.len().saturating_sub(iso.delay) > BACKLOG {
                tracing::warn!(
                    stream = s.id,
                    "the stream outran the isolator by over {BACKLOG} samples: it hears the client's audio"
                );
                if i.told {
                    iso.ended.push(s.id);
                }
                s.fall_back(Fallback::Bound, &self.admission, &mut self.fallbacks);
            }
        }
        let (mut opened, mut new, mut live) = (Vec::new(), Vec::new(), 0);
        for s in self.streams.values_mut().filter(|s| !s.ended) {
            let Some(i) = &mut s.isolation else { continue };
            live += 1;
            if !std::mem::replace(&mut i.told, true) {
                opened.push(s.id);
            }
            if !i.unsent.is_empty() {
                new.push(Chunk {
                    stream: s.id,
                    samples: std::mem::take(&mut i.unsent),
                });
            }
        }
        let ended = std::mem::take(&mut iso.ended);
        // The isolator releases at its own pace: it steps every tick an
        // isolated stream lives, new samples or none.
        if live == 0 && ended.is_empty() {
            return;
        }
        if !iso.beside.send((opened, new, ended)) {
            return self.lose_isolator(Fallback::ThreadLost);
        }
        self.isolated = live;
    }

    /// The isolator gone for good: every isolated stream hears its raw
    /// samples, then its input as a stream without isolation does.
    fn lose_isolator(&mut self, cause: Fallback) {
        self.isolator = None;
        self.isolating.store(false, Ordering::Relaxed);
        for s in self.streams.values_mut() {
            s.fall_back(cause, &self.admission, &mut self.fallbacks);
        }
    }

    fn framing(&self, group: usize) -> Framing {
        self.groups[group].framing
    }

    /// The detector's answers, each stream's in its order: one report a
    /// stream.
    fn listened(&mut self, answered: Vec<(u64, f32)>) {
        let mut last = None;
        for (stream, p) in answered {
            let Some(s) = self.streams.get_mut(&stream) else {
                continue;
            };
            let Some(l) = &mut s.listening else { continue };
            l.answer(p);
            if last.is_some_and(|last| last != stream) {
                self.report(last);
            }
            last = Some(stream);
        }
        self.report(last);
    }

    fn report(&mut self, stream: Option<u64>) {
        let Some(s) = stream.and_then(|id| self.streams.get_mut(&id)) else {
            return;
        };
        if let (false, Some(l), Some(v)) = (s.ended, &mut s.listening, &s.voice) {
            let ((heard, silent_from), changed) = l.changed();
            v.write(heard, silent_from);
            if changed {
                s.emit(Event::Voice { heard, silent_from });
            }
        }
    }

    /// The backend and the step's buffers, and apart from them what the
    /// inbound work touches.
    fn split(&mut self) -> (&mut B, &[u32], &[f32], &mut Vec<i32>, Inbound<'_>) {
        let Engine {
            ref mut backend,
            ref prompts,
            ref batch,
            ref mut tokens,
            ref mut streams,
            ref mut opened,
            ref mut waiting_slot,
            ref mut free_slots,
            ref mut layout,
            ref isolator,
            ref admission,
            ref fb,
            ref groups,
            blank,
            max_backlog,
            max_finishes,
            gate,
            prompt,
            prompt_count,
            ..
        } = *self;
        let inbound = Inbound {
            isolating: isolator.is_some(),
            admission,
            streams,
            opened,
            waiting_slot,
            free_slots,
            layout,
            fb,
            groups,
            blank,
            max_backlog,
            max_finishes,
            gate,
            prompt,
            prompt_count,
            #[cfg(test)]
            hook: self.inbound_hook.as_deref(),
        };
        (backend, prompts, batch, tokens, inbound)
    }

    /// One step on the backend while another thread takes new streams,
    /// drains input and computes features for the next tick, a pass every
    /// `INBOUND_EVERY` until the step ends; the step's commit waits for the
    /// pass under way.
    fn step_beside_inbound(&mut self, group: usize, runs: &[Run]) -> Result<(), String> {
        let (turn, clock) = (self.ticks + 1, self.clock.clone());
        let (backend, prompts, batch, tokens, mut inbound) = self.split();
        let (done, stepping) = std_mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let helper = std::thread::Builder::new()
                .name("inbound".into())
                .spawn_scoped(scope, move || {
                    loop {
                        inbound.run(turn, clock.now(), true);
                        if !matches!(
                            stepping.recv_timeout(INBOUND_EVERY),
                            Err(std_mpsc::RecvTimeoutError::Timeout)
                        ) {
                            break;
                        }
                    }
                });
            let stepped = backend
                .step(group, runs, prompts, batch, tokens)
                .map_err(|e| e.to_string());
            drop(done);
            // A thread that could not start leaves its work to the next tick's start.
            if let Ok(helper) = helper
                && let Err(panic) = helper.join()
            {
                std::panic::resume_unwind(panic);
            }
            stepped
        })
    }

    /// Answers the finishes whose padded windows have run (one asked before
    /// any audio runs none); a close is sent once its windows have run and
    /// every finish is answered.
    fn settle(&mut self, report: &mut Report) {
        let (text, ticks) = (&self.text, self.ticks);
        for s in self.streams.values_mut().filter(|s| !s.ended) {
            s.answer_finishes(text, ticks, &mut report.finish_ticks);
            if matches!(s.closing, Closing::Until(w) if s.next_window >= w) && s.finishes.is_empty()
            {
                s.release(text);
                let last = s.take_utterance(text, Cause::Close);
                s.outbox.push_back(Out::Event(last));
                s.outbox.push_back(Out::Event(Event::Closed));
                s.closing = Closing::Done;
            }
        }
    }

    /// `beside`: the tick's inbound work is still to run beside a step; the
    /// first step with a plan takes it.
    fn step(&mut self, group: usize, report: &mut Report, beside: &mut bool) {
        // Live rows, the least lately stepped first, so a stream catching up
        // on a backlog does not starve a stream at real time, nor do
        // backlogged streams starve one another. A closing
        // stream's windows take only the rows live ones leave, so closes
        // that come at once do not delay the streams that go on; one that
        // has waited `CLOSE_BOUND` goes before them, so every close finishes.
        // Files last, so a full step leaves them out first.
        let mut due: Vec<Due> = {
            let _r = trace::range(|| format!("due scan, group {group}"));
            let mut due = Vec::new();
            for s in self
                .streams
                .values()
                .filter(|s| s.group == group && !s.ended)
            {
                let closed = match s.closing {
                    Closing::Until(w) => s.next_window >= w,
                    Closing::Done => true,
                    _ => false,
                };
                // A window found while this tick's first step was on the backend
                // is due in the next tick, not in a later group's step of this one.
                if !closed
                    && let Some(&(turn, _)) = s.ready.front()
                    && turn <= self.ticks
                {
                    // A file's whole audio and its Close come at once, so every
                    // window of a closing file would be overdue: files stay last.
                    let class = if s.background {
                        Class::File
                    } else if matches!(s.closing, Closing::Open) {
                        Class::Live
                    } else if self.ticks >= turn.saturating_add(self.close_bound) {
                        Class::Overdue
                    } else {
                        Class::Closing
                    };
                    due.push(((class, s.last_step, turn), s.id, s.slot));
                }
            }
            due
        };
        if due.is_empty() {
            return;
        }
        let take = {
            let _r = trace::range(|| format!("due sort and fitting: {} due", due.len()));
            due.sort_by_key(|d| d.0);
            let slots: Vec<usize> = due.iter().map(|d| d.2).collect();
            self.fitting(group, &slots)
        };
        let slots: Vec<usize> = due.iter().take(take).map(|d| d.2).collect();
        let class = |c: Class| due.iter().take(take).filter(|d| d.0.0 == c).count();
        let (live, closing, overdue, files) = (
            class(Class::Live),
            class(Class::Closing),
            class(Class::Overdue),
            class(Class::File),
        );
        let members: Vec<u64> = due.iter().take(take).map(|d| d.1).collect();
        let framing = self.framing(group);
        let (window, frames, n_mels) = (framing.window(), framing.frames(), self.n_mels);
        let per = n_mels * window;
        {
            let _r = trace::range(|| format!("batch fill: {} members", members.len()));
            self.batch.clear();
            self.batch.resize(members.len() * per, 0.0);
            let streams = &self.streams;
            // Each member's window is its own chunk, read from its own stream.
            self.batch
                .par_chunks_mut(per)
                .zip(members.par_iter())
                .for_each(|(dst, id)| {
                    let s = &streams[id];
                    fill(&framing, s.next_window, &s.feats, n_mels, dst);
                });
        }
        self.prompts.clear();
        if let Some(default) = self.prompt {
            for id in members.iter() {
                let s = self.streams.get_mut(id).expect("a member is a stream");
                let p = s.prompt.unwrap_or(default);
                s.stepped_prompt = Some(p);
                s.filled = true;
                self.prompts.push(p);
            }
        }
        let per_tok = frames * self.symbols;
        self.tokens.clear();
        self.tokens.resize(members.len() * per_tok, self.blank);
        let started = self.clock.now();
        #[cfg(test)]
        self.planned.fetch_add(slots.len(), Ordering::Relaxed);
        let result = match self.layout.plan(&slots) {
            Err(e) => Err(e.to_string()),
            Ok(runs) => {
                let _r = trace::range(|| {
                    format!(
                        "step group {group}: {} members, {} runs, {} rows",
                        members.len(),
                        runs.len(),
                        runs.iter().map(|r| r.len).sum::<usize>()
                    )
                });
                let stepped = if std::mem::take(beside) {
                    self.step_beside_inbound(group, &runs)
                } else {
                    self.backend
                        .step(group, &runs, &self.prompts, &self.batch, &mut self.tokens)
                        .map_err(|e| e.to_string())
                };
                stepped.map(|()| runs)
            }
        };
        let took = self.clock.now() - started;
        let runs: Vec<Run> = match result {
            Ok(runs) => runs,
            Err(e) => {
                for id in &members {
                    let s = self.streams.get_mut(id).expect("listed");
                    if !s.ended {
                        // The stream ends either way; a full channel only loses the reason.
                        let _ = s.events.try_send(Event::Failed(e.clone()));
                        s.ended = true;
                    }
                }
                report.failures.push(e);
                return;
            }
        };
        let tokens = std::mem::take(&mut self.tokens);
        let emitted = tokens.iter().filter(|&&t| t != self.blank).count();
        {
            let _r = trace::range(|| format!("commit: {} members", members.len()));
            // On the thread pool: each member is its own stream.
            let mut live: Vec<(u64, &[i32])> = members
                .iter()
                .zip(tokens.chunks(per_tok))
                .map(|(&id, row)| (id, row))
                .collect();
            live.sort_unstable_by_key(|&(id, _)| id);
            let mut rows = live.into_iter().peekable();
            let mut pairs: Vec<(&mut Stream, &[i32])> = Vec::new();
            for s in self.streams.values_mut() {
                if rows.peek().is_some_and(|&(id, _)| id == s.id) {
                    pairs.push((s, rows.next().expect("peeked").1));
                }
            }
            // The merge needs the map in id order: a member left over would
            // lose its commit.
            debug_assert!(
                rows.next().is_none(),
                "a live member's stream was not met in id order"
            );
            let c = Commit {
                text: &self.text,
                ticks: self.ticks,
                group,
                framing,
                hop: self.fb.cfg.hop_length,
                win: self.fb.cfg.win_length,
                n_mels: self.n_mels,
                blank: self.blank,
                symbols: self.symbols,
            };
            let answered: Vec<Vec<u64>> = pairs
                .par_iter_mut()
                .map(|(s, row)| commit_live(s, &c, row))
                .collect();
            report.finish_ticks.extend(answered.into_iter().flatten());
        }
        self.tokens = tokens;
        report.steps.push(StepReport {
            group,
            members: members.len(),
            rows: runs.iter().map(|r| r.len).sum(),
            runs: runs.len(),
            copies: runs.iter().map(|r| r.copies.len()).sum(),
            tokens: emitted,
            took,
            live,
            closing,
            overdue,
            files,
        });
    }

    /// The most rows one of `group`'s steps runs: the engine's cap, or the
    /// backend's for the group where that is smaller.
    fn step_rows(&self, group: usize) -> usize {
        self.groups[group]
            .max_step_rows
            .map_or(self.max_step_rows, |cap| cap.min(self.max_step_rows))
    }

    /// How many of `slots`, from the first, one step of `group` takes: all
    /// of them, or the most whose plan keeps to the step's runs and rows.
    fn fitting(&self, group: usize, slots: &[usize]) -> usize {
        let max_rows = self.step_rows(group);
        // A member takes at least one of the step's rows, so no more than
        // the row cap fit; planning past them costs plans of every due slot,
        // which grows with a backlog.
        let slots = &slots[..slots.len().min(max_rows)];
        let fits = |n: usize| {
            #[cfg(test)]
            self.planned.fetch_add(n, Ordering::Relaxed);
            // A plan commits to the layout, so each trial plans on a copy.
            match self.layout.clone().plan(&slots[..n]) {
                Ok(runs) => {
                    runs.len() <= self.max_step_runs
                        && runs.iter().map(|r| r.len).sum::<usize>() <= max_rows
                }
                // The step's own plan reports it.
                Err(_) => true,
            }
        };
        if fits(slots.len()) {
            return slots.len();
        }
        // One slot is one run of one row.
        let (mut lo, mut hi) = (1, slots.len());
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Every stream's events in order.
    fn flush(&mut self, report: &mut Report) {
        let now = self.clock.now();
        // One walk: on the thread pool the flush took 2.19 ms of the tick
        // at 3,840 streams against 0.73 here.
        let (mut scanned, mut sent) = (0usize, 0usize);
        for s in self.streams.values_mut().filter(|s| !s.ended) {
            scanned += 1;
            sent += flush_stream(s, now, &mut report.lags);
        }
        // A range of no length whose name carries the flush's counts.
        let _ = trace::range(|| format!("flushed {sent} events from {scanned} streams"));
    }

    fn reap(&mut self) {
        let gone: Vec<u64> = self
            .streams
            .values()
            .filter(|s| s.ended)
            .map(|s| s.id)
            .collect();
        for id in gone {
            let s = self.streams.remove(&id).expect("listed");
            if s.listening.is_some() {
                self.voices.ended.push(id);
            }
            if let (Some(iso), Some(Isolation { told: true, .. })) =
                (&mut self.isolator, &s.isolation)
            {
                iso.ended.push(id);
            }
            self.layout.release(s.slot);
            self.free_slots.push(s.slot);
            self.admission
                .release(s.group, s.background, s.isolation.is_some());
        }
    }
}

/// What takes new streams, drains their input and computes features: the
/// engine's state apart from the backend and the step's buffers, so it can
/// run while a step is on the backend.
struct Inbound<'a> {
    /// An isolator is set and has not gone.
    isolating: bool,
    admission: &'a Admission,
    streams: &'a mut BTreeMap<u64, Stream>,
    opened: &'a mut std_mpsc::Receiver<Opened>,
    waiting_slot: &'a mut Option<Opened>,
    free_slots: &'a mut Vec<usize>,
    layout: &'a mut Layout,
    fb: &'a Filterbank,
    groups: &'a [GroupSpec],
    blank: i32,
    max_backlog: usize,
    max_finishes: usize,
    gate: Option<GateRule>,
    /// `Config::prompt`.
    prompt: Option<u32>,
    /// `BackendSpec::prompts`.
    prompt_count: usize,
    #[cfg(test)]
    hook: Option<&'a (dyn Fn(bool) + Send + Sync)>,
}

impl Inbound<'_> {
    /// Windows found here are due in `turn`. `during`: a step is on the
    /// backend, so streams it holds have not committed it yet.
    fn run(&mut self, turn: u64, now: Instant, during: bool) {
        #[cfg(test)]
        if let Some(hook) = self.hook {
            hook(during);
        }
        {
            let _r = trace::range(|| {
                if during {
                    "intake and drain beside the step".into()
                } else {
                    "intake and drain".into()
                }
            });
            self.intake();
            self.drain(turn);
        }
        let _r = trace::range(|| {
            if during {
                "features beside the step".into()
            } else {
                "features".into()
            }
        });
        self.compute(turn, now);
    }

    fn framing(&self, group: usize) -> Framing {
        self.groups[group].framing
    }

    fn intake(&mut self) {
        while let Some(o) = self
            .waiting_slot
            .take()
            .or_else(|| self.opened.try_recv().ok())
        {
            // Admission holds streams to the slots; an ended stream's slot
            // comes back at the end of its tick.
            let Some(slot) = self.free_slots.pop() else {
                *self.waiting_slot = Some(o);
                break;
            };
            self.layout.reset(slot);
            let ms_per_frame =
                (self.framing(o.place.group).subsampling() * self.fb.cfg.hop_length * 1000 / RATE)
                    as i64;
            let stop_ms = i64::from(o.config.endpointing_ms.unwrap_or(0));
            let isolation = match (o.config.isolate, o.config.turn_audio, self.isolating) {
                (false, ..) => None,
                (true, false, _) => {
                    tracing::warn!(
                        stream = o.place.id,
                        "isolation asked without turn audio: nothing to isolate"
                    );
                    None
                }
                (true, true, false) => {
                    tracing::warn!(
                        stream = o.place.id,
                        "isolation asked with no isolator running: the stream hears the client's audio"
                    );
                    None
                }
                (true, true, true) => Some(Isolation::default()),
            };
            if o.place.isolated && isolation.is_none() {
                self.admission.unisolate();
            }
            let mut stream = Stream {
                id: o.place.id,
                group: o.place.group,
                slot,
                input: o.input,
                events: o.events,
                feats: features::Stream::default(),
                next_window: 0,
                ready: VecDeque::new(),
                arrivals: VecDeque::new(),
                endpointer: Endpointer::new(Some(stop_ms), ms_per_frame, self.blank),
                stops: VecDeque::new(),
                ms_per_frame,
                background: o.config.background,
                utterance: Vec::new(),
                lead: Vec::new(),
                utterance_index: 0,
                finishes: VecDeque::new(),
                outbox: VecDeque::new(),
                word_hold: o.config.word_hold_windows,
                prompt: o.config.prompt,
                stepped_prompt: o.config.prompt.or(self.prompt),
                filled: false,
                held: None,
                closing: Closing::Open,
                zeros_from: usize::MAX,
                close_cut: usize::MAX,
                padding: 0,
                ended: false,
                last_step: 0,
                asks: Vec::new(),
                heard: o.config.turn_audio.then(Heard::default),
                listening: o.config.turn_audio.then(|| Listening::new(self.gate)),
                isolation,
                voice: o.voice,
            };
            stream.fail_on_prompt(o.config.prompt, self.prompt_count);
            self.streams.insert(stream.id, stream);
        }
    }

    fn drain(&mut self, turn: u64) {
        let (hop, win) = (self.fb.cfg.hop_length, self.fb.cfg.win_length);
        let limits = (self.max_backlog, self.max_finishes);
        let prompting = (self.prompt_count, self.prompt);
        let mut read = Read::default();
        // One walk over the streams in place. A finish needs the inbound
        // work's other state, so a stream's read stops at one; finishes are
        // asked after the walk in stream order, as the walk met them, each
        // stream's input after its finish read on before the next stream's.
        let mut asked: Vec<(u64, Vec<f32>, Instant)> = Vec::new();
        for s in self.streams.values_mut() {
            let framing = self.groups[s.group].framing;
            if let Some((tail, at)) =
                read_input(s, framing, (hop, win), limits, prompting, &mut read)
            {
                asked.push((s.id, tail, at));
            }
        }
        for (id, tail, at) in asked {
            let (mut tail, mut at) = (tail, at);
            loop {
                self.ask_finish(id, &tail, at, turn);
                let s = self.streams.get_mut(&id).expect("listed");
                let framing = self.groups[s.group].framing;
                match read_input(s, framing, (hop, win), limits, prompting, &mut read) {
                    Some(next) => (tail, at) = next,
                    None => break,
                }
            }
        }
        // A range of no length whose name carries the pass's counts.
        let _ = trace::range(|| {
            format!(
                "drained {} messages, {} samples from {} streams",
                read.messages,
                read.samples,
                self.streams.len()
            )
        });
    }

    /// A finish: its tail, then zeros up to the last window a
    /// close would run, appended to the stream's audio at once, so input read
    /// after the ask follows them.
    fn ask_finish(&mut self, id: u64, tail: &[f32], asked: Instant, turn: u64) {
        let (hop, win) = (self.fb.cfg.hop_length, self.fb.cfg.win_length);
        let framing = self.framing(self.streams[&id].group);
        let s = self.streams.get_mut(&id).expect("listed");
        s.feats.accept(tail);
        let at = s.feats.samples_received();
        let cut = framing.cut(at, hop);
        let until = framing.windows_to_close(cut).max(s.next_window);
        let samples = until.checked_sub(1).map_or(0, |last| {
            framing.samples_for(last, hop, win).saturating_sub(at)
        });
        if samples > 0 {
            s.feats.accept(&vec![0.0; samples]);
        }
        // The padding's windows count their lag from the ask.
        s.arrivals.push_back((s.feats.samples_received(), asked));
        s.finishes.push_back(Finish {
            cut,
            until,
            asked: turn,
            pad: (samples > 0).then_some((at, samples)),
        });
    }

    fn compute(&mut self, turn: u64, now: Instant) {
        let (hop, win) = (self.fb.cfg.hop_length, self.fb.cfg.win_length);
        let fb = self.fb;
        let mut live: Vec<&mut Stream> = self.streams.values_mut().filter(|s| !s.ended).collect();
        live.par_iter_mut().for_each_init(
            || Scratch::new(fb),
            |scratch, s| {
                let padding = std::mem::take(&mut s.padding);
                if padding > 0 {
                    s.feats.accept(&vec![0.0; padding]);
                }
                s.feats.compute(fb, scratch)
            },
        );
        for s in self.streams.values_mut() {
            let framing = self.groups[s.group].framing;
            s.mark_ready(&framing, hop, win, turn, now);
        }
    }
}

/// When the tick after one that started at `start` begins: a period on, or
/// at once if that has passed.
pub fn next_tick(start: Instant, period: Duration, now: Instant) -> Instant {
    (start + period).max(now)
}

/// What a live member's commit reads besides its stream.
struct Commit<'a> {
    text: &'a Text,
    ticks: u64,
    group: usize,
    framing: Framing,
    hop: usize,
    win: usize,
    n_mels: usize,
    blank: i32,
    symbols: usize,
}

/// The tokens of one window, with their frames from the stream's start.
fn window_tokens(
    framing: &Framing,
    k: usize,
    row: &[i32],
    blank: i32,
    symbols: usize,
) -> Vec<Token> {
    let frames = framing.frames();
    row.iter()
        .enumerate()
        .filter(|&(_, &t)| t != blank)
        .map(|(i, &id)| Token {
            id,
            frame: k * frames + i / symbols,
        })
        .collect()
}

/// One live window's tokens into its stream; the ticks from ask to answer
/// of each finish it answers.
fn commit_live(s: &mut Stream, c: &Commit<'_>, row: &[i32]) -> Vec<u64> {
    let (group, framing) = (c.group, &c.framing);
    let k = s.next_window;
    let new = window_tokens(framing, k, row, c.blank, c.symbols);
    let mut labels = endpoint::labels(
        &new.iter().map(|t| (t.id, t.frame)).collect::<Vec<_>>(),
        framing.frames(),
        c.blank,
        |t| c.text.tag(t).is_some(),
    );
    // A finish's or a close's padding is no pause of the speaker's: its
    // frames feed the endpointer nothing.
    let cut = s.finishes.front().map_or(s.close_cut, |f| f.cut);
    labels.truncate(cut.saturating_sub(k * framing.frames()));
    // The session learns of a padding before any token from a window that
    // reads it, at the same place whatever the steps' timing.
    let reads = framing.samples_for(k, c.hop, c.win);
    let mut pads = Vec::new();
    for f in s.finishes.iter_mut() {
        if let Some((at, samples)) = f.pad.filter(|&(at, _)| reads > at) {
            pads.push(Event::Padded { at, samples });
            f.pad = None;
        }
    }
    for pad in pads {
        s.emit(pad);
    }
    let text = c.text;
    let ticks = c.ticks;
    let (_, arrived) = s.ready.pop_front().expect("a ready window");
    s.next_window += 1;
    s.last_step = ticks;
    s.feats
        .drop_frames_before(framing.start(s.next_window).max(0) as usize, c.n_mels);
    let needs = c.hop * framing.end(k);
    while s.stops.front().is_some_and(|&(at, _)| at < needs) {
        let (_, ms) = s.stops.pop_front().expect("checked");
        s.endpointer
            .set_stop(Some(i64::from(ms.unwrap_or(0))), s.ms_per_frame);
    }
    // Each end splits the window's tokens at its frame, in frame order: the
    // final carries those up to it, the rest begin the next utterance.
    let mut rest = new;
    let mut fresh = false;
    for e in s.endpointer.push(&labels) {
        let at = k * framing.frames() + e;
        let after = rest.split_off(rest.partition_point(|t| t.frame <= at));
        take_tokens(s, text, rest, false);
        rest = after;
        fresh |= end(s, text);
    }
    // A hold begun in this window counts from the next.
    take_tokens(s, text, rest, !fresh);
    s.emit(Event::Stepped {
        frames: s.next_window * framing.frames(),
    });
    if s.next_window <= s.zeros_from {
        s.outbox.push_back(Out::Sent(group, arrived));
    }
    let mut answered = Vec::new();
    s.answer_finishes(text, ticks, &mut answered);
    answered
}

/// Tokens into the utterance in frame order, through a held final's decision
/// first; `count` runs the hold's windows down if they decide nothing.
fn take_tokens(s: &mut Stream, text: &Text, mut kept: Vec<Token>, count: bool) {
    if s.held.is_some() {
        decide(s, text, &mut kept, count);
    }
    // A group without a letter or digit opens no utterance (`Lead`); the
    // endpointer has had it in `labels`.
    if s.utterance.is_empty() {
        let mut tokens = std::mem::take(&mut s.lead);
        tokens.append(&mut kept);
        kept = match lead(text, &tokens) {
            Lead::Opens(n) => tokens.split_off(n),
            Lead::Waits(n) => {
                s.lead = tokens.split_off(n);
                Vec::new()
            }
        };
    }
    s.utterance.extend_from_slice(&kept);
    let kept = untagged(text, kept);
    if !kept.is_empty() {
        let delta = text.step(&kept.iter().map(|t| t.id).collect::<Vec<_>>());
        let utterance = s.utterance_index;
        s.emit(Event::Partial {
            utterance,
            tokens: kept,
            delta,
        });
    }
}

/// An end: the utterance's final, or a hold begun on it; nothing for an empty
/// utterance, or while a final is held, which an end neither restarts nor
/// extends (`Hold`). Whether a hold began.
fn end(s: &mut Stream, text: &Text) -> bool {
    if s.held.is_some() || s.utterance.is_empty() {
        return false;
    }
    if s.word_hold == 0 {
        let last = s.take_utterance(text, Cause::Endpoint);
        s.emit(last);
        return false;
    }
    s.held = Some(Hold {
        windows: s.word_hold,
        waiting: VecDeque::new(),
    });
    true
}

/// `tokens` without the language tags, which no event carries
/// (`Text::with_tags`).
fn untagged(text: &Text, mut tokens: Vec<Token>) -> Vec<Token> {
    tokens.retain(|t| text.tag(t.id).is_none());
    tokens
}

/// Where `tokens` first hold a group, a word start and the pieces up to the
/// next, with a letter or digit. `tokens[..n]` are groups without one, each
/// ended by the next word start. An utterance never opens with such a
/// group: under a hold it joins the held final; otherwise it is dropped.
enum Lead {
    /// From `n` on, that group and what follows it.
    Opens(usize),
    /// From `n` on, a group without one that no word start has ended yet.
    Waits(usize),
}

fn lead(text: &Text, tokens: &[Token]) -> Lead {
    let mut start = 0;
    for (i, t) in tokens.iter().enumerate() {
        if i > start && text.starts_word(t.id) {
            start = i;
        }
        if text.has_letter(t.id) {
            return Lead::Opens(start);
        }
    }
    Lead::Waits(start)
}

/// A held endpoint's next tokens: the pieces that join the word before
/// them, then any groups without a letter or digit, join the held final,
/// their partial ahead of it. Then a piece that continues the word
/// withdraws the end and a group with a letter or digit sends the final;
/// a group without one that no word start has ended waits in `lead`, and
/// with nothing to decide and `count`, the hold's windows run down. `kept`
/// is left with the tokens from the deciding one on, which the caller adds
/// to the utterance.
fn decide(s: &mut Stream, text: &Text, kept: &mut Vec<Token>, count: bool) {
    let mut tokens = std::mem::take(&mut s.lead);
    tokens.append(kept);
    let mut joined = tokens.iter().take_while(|t| text.joins(t.id)).count();
    let continues = tokens.get(joined).is_some_and(|t| !text.starts_word(t.id));
    let mut opens = false;
    if !continues {
        match lead(text, &tokens[joined..]) {
            Lead::Opens(n) => {
                joined += n;
                opens = true;
            }
            Lead::Waits(n) => joined += n,
        }
    }
    let rest = tokens.split_off(joined);
    s.utterance.extend_from_slice(&tokens);
    let tokens = untagged(text, tokens);
    if !tokens.is_empty() {
        let delta = text.step(&tokens.iter().map(|t| t.id).collect::<Vec<_>>());
        s.outbox.push_back(Out::Event(Event::Partial {
            utterance: s.utterance_index,
            tokens,
            delta,
        }));
    }
    if continues {
        *kept = rest;
        s.withdraw();
    } else if opens {
        *kept = rest;
        s.release(text);
    } else {
        s.lead = rest;
        let h = s.held.as_mut().expect("a held final");
        if count {
            h.windows -= 1;
            if h.windows == 0 {
                s.release(text);
            }
        }
    }
}

/// An endpoint's final held: the stream's windows left before it goes out,
/// and the events since, which wait behind it. The first deciding token, one
/// that is not punctuation alone, withdraws the end when it continues a word
/// and sends the final when it starts one; with none in the hold, the final
/// goes out. Punctuation alone joins the held final without deciding. The
/// hold counts from the endpoint that began it; later ends neither restart
/// nor extend it.
struct Hold {
    windows: usize,
    waiting: VecDeque<Out>,
}

/// Sends `s`'s events in order, its windows' lags into `lags`; ends a stream
/// whose events cannot be sent or whose close is answered. The events sent.
fn flush_stream(s: &mut Stream, now: Instant, lags: &mut Vec<(usize, Duration)>) -> usize {
    let mut sent = 0;
    while let Some(out) = s.outbox.pop_front() {
        let event = match out {
            Out::Sent(group, ready) => {
                if !s.background {
                    lags.push((group, now.saturating_duration_since(ready)));
                }
                continue;
            }
            Out::Event(e) => e,
        };
        if s.events.try_send(event).is_err() {
            s.ended = true;
            break;
        }
        sent += 1;
    }
    if matches!(s.closing, Closing::Done) && s.outbox.is_empty() {
        s.ended = true;
    }
    sent
}

/// Messages and samples a drain read.
#[derive(Default)]
struct Read {
    messages: usize,
    samples: usize,
}

/// `audio` as a stream keeps it for the scorer and the detector.
fn keep(audio: &[f32]) -> Vec<i16> {
    audio.iter().map(|&x| kept(x)).collect()
}

/// Work on a thread of its own: a job goes to it after one tick's steps and
/// its answer is taken after the next tick's, so it runs beside that tick's
/// step and waits only past a tick.
struct Beside<J, A> {
    jobs: std::sync::mpsc::Sender<J>,
    answers: std::sync::mpsc::Receiver<A>,
    /// A job is on the thread.
    out: bool,
    /// The thread has gone; logged once, as `gone`.
    lost: bool,
    gone: &'static str,
}

impl<J: Send + 'static, A: Send + 'static> Beside<J, A> {
    fn new(name: &str, gone: &'static str, mut work: impl FnMut(J) -> A + Send + 'static) -> Self {
        let (jobs, taken) = std::sync::mpsc::channel::<J>();
        let (answer, answers) = std::sync::mpsc::channel();
        let job = format!("{name} job");
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok(j) = taken.recv() {
                    let done = {
                        let _r = trace::range(|| job.clone());
                        work(j)
                    };
                    if answer.send(done).is_err() {
                        return;
                    }
                }
            })
            .unwrap_or_else(|e| panic!("spawn {name}: {e}"));
        Self {
            jobs,
            answers,
            out: false,
            lost: false,
            gone,
        }
    }

    /// False once the thread has gone.
    fn send(&mut self, job: J) -> bool {
        if self.lost {
            return false;
        }
        if self.jobs.send(job).is_err() {
            self.lose();
            return false;
        }
        self.out = true;
        true
    }

    /// The answer to the job on the thread: `None` with no job out or the
    /// thread gone.
    fn take(&mut self) -> Option<A> {
        if !std::mem::take(&mut self.out) {
            return None;
        }
        self.answers.recv().map_err(|_| self.lose()).ok()
    }

    fn lose(&mut self) {
        if !self.lost {
            self.lost = true;
            tracing::error!("{}", self.gone);
        }
    }
}

/// The scorer beside the tick.
struct Scoring {
    beside: Beside<Vec<Ask>, Vec<f32>>,
    /// The batch on the thread, as (stream, id).
    out: Vec<(u64, u64)>,
}

impl Scoring {
    fn new(mut scorer: Box<dyn Scorer>) -> Self {
        Self {
            beside: Beside::new(
                "voxasr-scorer",
                "the scorer's thread ended: turns end at their timeout",
                move |batch: Vec<Ask>| scorer.score(&batch),
            ),
            out: Vec::new(),
        }
    }

    fn ask(&mut self, batch: Vec<Ask>, ids: Vec<u64>) {
        let out = batch.iter().map(|a| a.stream).zip(ids).collect();
        if self.beside.send(batch) {
            self.out = out;
        }
    }

    /// The batch on the thread, answered, as (stream, id, probability).
    fn answers(&mut self) -> Vec<(u64, u64, f32)> {
        let out = std::mem::take(&mut self.out);
        match self.beside.take() {
            Some(scores) => out
                .into_iter()
                .zip(scores)
                .map(|((stream, id), p)| (stream, id, p))
                .collect(),
            None => Vec::new(),
        }
    }
}

/// The voice detector beside the tick. A detector
/// whose thread has gone hears silence, so a pause is the token gap alone.
struct Voices {
    beside: Beside<(Vec<Frame>, Vec<u64>), Vec<f32>>,
    /// The streams of the frames on the thread, in order.
    out: Vec<u64>,
    /// Streams ended since the last job.
    ended: Vec<u64>,
}

impl Voices {
    fn new(mut vad: Box<dyn Vad>) -> Self {
        Self {
            beside: Beside::new(
                "voxasr-vad",
                "the voice detector's thread ended: it hears silence, so a pause is the token gap alone",
                move |(frames, ended): (Vec<Frame>, Vec<u64>)| {
                    vad.forget(&ended);
                    vad.speech(&frames)
                },
            ),
            out: Vec::new(),
            ended: Vec::new(),
        }
    }

    /// `frames` to the detector, and the streams ended since the last;
    /// answered at once as silence if its thread has gone.
    fn ask(&mut self, frames: Vec<Frame>) -> Option<Vec<(u64, f32)>> {
        if frames.is_empty() && self.ended.is_empty() {
            return None;
        }
        let out: Vec<u64> = frames.iter().map(|f| f.stream).collect();
        if self.beside.send((frames, std::mem::take(&mut self.ended))) {
            self.out = out;
            None
        } else {
            Some(out.into_iter().map(|s| (s, 0.0)).collect())
        }
    }

    /// The frames on the thread, answered as (stream, probability); silence
    /// for any it did not answer.
    fn answers(&mut self) -> Vec<(u64, f32)> {
        let out = std::mem::take(&mut self.out);
        let got = self.beside.take().unwrap_or_default();
        out.into_iter()
            .zip(got.into_iter().chain(std::iter::repeat(0.0)))
            .collect()
    }
}

/// The most an isolated stream's unreleased samples pass the isolator's
/// delay before it hears the client's audio: 2 s at 16 kHz.
const BACKLOG: usize = 32_000;

/// The streams opened since the last job, every isolated stream's new
/// samples and the streams ended.
type IsolatorJob = (Vec<u64>, Vec<Chunk>, Vec<u64>);
/// The streams refused a row and the samples released, or the step's
/// failure.
type IsolatorAnswer = Result<(Vec<u64>, Vec<Chunk>, Duration), String>;

/// The isolator beside the tick.
struct Isolator {
    beside: Beside<IsolatorJob, IsolatorAnswer>,
    /// `Isolate::delay`.
    delay: usize,
    /// Isolated streams ended since the last job.
    ended: Vec<u64>,
}

impl Isolator {
    fn new(mut isolator: Box<dyn Isolate>) -> Self {
        let delay = isolator.delay();
        Self {
            delay,
            beside: Beside::new(
                "voxasr-isolator",
                "the isolator's thread ended: isolated streams hear the client's audio",
                move |(opened, new, ended): IsolatorJob| {
                    let t0 = std::time::Instant::now();
                    isolator.end(&ended);
                    let refused: Vec<u64> =
                        opened.into_iter().filter(|&s| !isolator.open(s)).collect();
                    let new: Vec<Chunk> = new
                        .into_iter()
                        .filter(|c| !refused.contains(&c.stream))
                        .collect();
                    isolator
                        .isolate(&new)
                        .map(|out| (refused, out, t0.elapsed()))
                },
            ),
            ended: Vec::new(),
        }
    }
}

/// Reads `s`'s input until it is empty, the stream is closing, ended or
/// holds `limits.1` finishes, or holds `limits.0` samples it has not
/// stepped; stops at a finish, which it returns as its tail and when it was
/// asked, unread input left behind it.
fn read_input(
    s: &mut Stream,
    framing: Framing,
    (hop, win): (usize, usize),
    (max_backlog, max_finishes): (usize, usize),
    (prompts, default): (usize, Option<u32>),
    read: &mut Read,
) -> Option<(Vec<f32>, Instant)> {
    loop {
        if s.ended || !matches!(s.closing, Closing::Open) || s.finishes.len() >= max_finishes {
            return None;
        }
        let consumed = hop * framing.start(s.next_window).max(0) as usize;
        if s.feats.samples_received().saturating_sub(consumed) > max_backlog {
            return None;
        }
        let got = s.input.try_recv();
        if got.is_ok() {
            read.messages += 1;
        }
        match got {
            Ok((at, Input::Audio(audio))) => {
                read.samples += audio.len();
                s.hear(&audio);
                s.feats.accept(&audio);
                s.arrivals.push_back((s.feats.samples_received(), at));
            }
            Ok((at, Input::Finish { tail })) => {
                s.hear(&tail);
                return Some((tail, at));
            }
            Ok((at, Input::Close { tail })) => {
                s.hear(&tail);
                s.feats.accept(&tail);
                s.arrivals.push_back((usize::MAX, at));
                // The padding is audio like any other: the pass's features
                // work computes it on the thread pool, never one stream after
                // another on the engine thread, which stalls the tick when
                // many close at once.
                let cut = framing.cut(s.feats.samples_received(), hop);
                s.close_cut = cut;
                s.zeros_from = framing.windows_for(cut).max(s.next_window);
                let until = framing.windows_to_close(cut).max(s.next_window);
                if until > 0 {
                    s.padding = framing
                        .samples_for(until - 1, hop, win)
                        .saturating_sub(s.feats.samples_received());
                }
                s.closing = Closing::Until(until);
            }
            Ok((_, Input::Endpointing(ms))) => {
                s.stops.push_back((s.feats.samples_received(), ms));
            }
            Ok((_, Input::Prompt(p))) => {
                if !s.fail_on_prompt(p, prompts) {
                    s.prompt = p;
                    if !s.filled {
                        s.stepped_prompt = p.or(default);
                    }
                }
            }
            Ok((_, Input::Score { id, pause_ms, from })) => s.asks.push((id, pause_ms, from)),
            Err(mpsc::error::TryRecvError::Empty) => return None,
            Err(mpsc::error::TryRecvError::Disconnected) => s.ended = true,
        }
    }
}

/// Window `k` of `feats` into `dst` as `[n_mels, window]`, zero before frame 0.
fn fill(framing: &Framing, k: usize, feats: &features::Stream, n_mels: usize, dst: &mut [f32]) {
    let window = framing.window();
    let start = framing.start(k);
    for t in 0..window {
        let i = start + t as isize;
        if i < 0 {
            for m in 0..n_mels {
                dst[m * window + t] = 0.0;
            }
        } else {
            let frame = feats.frame(i as usize, n_mels);
            for m in 0..n_mels {
                dst[m * window + t] = frame[m];
            }
        }
    }
}

#[cfg(test)]
mod tests;
