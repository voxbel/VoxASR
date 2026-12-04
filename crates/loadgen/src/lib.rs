//! Load on a server speaking Deepgram's `/v1/listen`, one level of a capacity run: streams
//! paced at real time from random phases, optionally coming
//! and going, and the latency of every window that emitted words.
//!
//! A window's latency is from the moment the audio it needs had been sent
//! to the arrival of the first `Results` carrying its newest word. The
//! earlier prototype's emission starts instead at the window's
//! first new sample, a shift earlier.
//!
//! On `/v2`, each word's latency is from the moment the audio to its end
//! had been sent to the arrival of the first `TurnInfo` carrying it, and
//! its emission from its start.
//!
//! On `/v1` and Riva's `StreamingRecognize` alike, each word's latency is
//! from the moment the audio to its end had been sent, its end as the final
//! carrying it gives it, to the arrival of the first message whose
//! transcript held it, a word matched to the final's by its place in its
//! segment. Riva gives word times only on finals, so this is the figure both
//! servers give.

pub mod finishes;
pub mod fires;
pub mod riva;
pub mod spill;
pub mod wer;

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde::Serialize;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::Mutex;
// tokio's clock is the system's unless a test's runtime pauses it.
use tokio::time::Instant;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use voxasr_engine::framing::Framing;

const RATE: usize = 16_000;

#[derive(Debug, Clone)]
pub struct Config {
    pub addr: SocketAddr,
    /// Which of the server's streaming APIs the calls use.
    pub listen: Listen,
    /// Extra query parameters, such as `model=voxasr-160`.
    pub query: String,
    pub streams: usize,
    pub duration: Duration,
    /// Streams start at random times within this, so their windows fall at
    /// random phases, and each stops `duration` after it started.
    pub ramp: Duration,
    /// Mean call length; each lane runs one call after another. `None`:
    /// one call per lane for the whole run.
    pub churn: Option<Duration>,
    /// Mean time between a call's Deepgram Finalize messages, each answered
    /// by a Results with `from_finalize`. `None`: no Finalize.
    pub finalize: Option<Duration>,
    /// A share of the lanes, the first that many, that stop in one instant
    /// half the run's length after the ramp; the rest run on. `None`: none.
    pub mass_close: Option<f64>,
    /// 16 kHz samples to loop through, one clip per stream at a random offset.
    pub clips: Vec<Vec<f32>>,
    /// Send 8 kHz mu-law, as telephony does, rather than 16 kHz linear16.
    pub telephony: bool,
    /// The audio each message carries, sent one a chunk's time apart.
    pub chunk: Duration,
    /// Riva's recognition config, for [`Listen::Riva`].
    pub riva: Riva,
    /// The lookahead's framing, to find each word's window.
    pub framing: Framing,
    pub hop: usize,
    pub win: usize,
    pub seed: u64,
}

/// A server's streaming API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Listen {
    /// `/v1/listen`: interim results, no endpointing, Finalize as asked.
    #[default]
    V1,
    /// `/v2/listen`, Flux's turns: the query is Flux's, no
    /// Finalize, and a `CloseStream` closes with no status. Its `TurnInfo`
    /// carries no Results, so the run times no windows.
    V2,
    /// Riva's gRPC `StreamingRecognize` (nvidia-riva/common's
    /// riva_asr.proto): interim results, the server's own endpointing, and
    /// word times on finals alone, so the run times words and no windows. No
    /// Finalize.
    Riva,
}

/// The fields of Riva's `RecognitionConfig` a run sets; the rest are fixed:
/// one alternative, word times and no inverse text normalisation (verbatim
/// transcripts). Punctuation is off unless `punctuation` is set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Riva {
    pub language_code: String,
    /// The server's model name; empty, the server's choice.
    pub model: String,
    /// `endpointing_config.stop_history`, in ms; `None` sends no
    /// `endpointing_config`, the server's own endpointing.
    pub stop_ms: Option<u32>,
    /// `enable_automatic_punctuation`.
    pub punctuation: bool,
}

impl Default for Riva {
    fn default() -> Self {
        Self {
            language_code: "en-US".into(),
            model: String::new(),
            stop_ms: None,
            punctuation: false,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Report {
    pub streams: usize,
    pub seconds: f64,
    /// The run's length and its ramp: what `seconds` is held against.
    pub due_seconds: f64,
    pub calls: usize,
    /// Connects refused at the upgrade, by HTTP status.
    pub refused: usize,
    /// Calls that ended other than with a normal close after CloseStream.
    pub broken: usize,
    /// The broken calls by how they ended: the server's close code and
    /// reason, that it sent none, or that the connect or upgrade failed.
    pub broken_by: std::collections::BTreeMap<String, usize>,
    pub windows: usize,
    /// Window end to its Results, in ms.
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    /// The p95 over the last quarter of the run's length, before any stream
    /// closes: a server falling behind grows it.
    pub p95_last_quarter_ms: f64,
    /// The p95 over the first quarter of the run's length after the ramp.
    pub p95_after_ramp_ms: f64,
    /// The prototype's emission: from the window's first new sample.
    pub emission_p50_ms: f64,
    pub emission_p95_ms: f64,
    pub emission_p99_ms: f64,
    /// Words timed on `/v1` and Riva (the module's doc), and their latency in
    /// ms: the audio to a word's end sent to the first message holding it.
    pub words: usize,
    pub word_p50_ms: f64,
    pub word_p95_ms: f64,
    pub word_p99_ms: f64,
    pub word_max_ms: f64,
    /// As `p95_last_quarter_ms` and `p95_after_ramp_ms`, of the words.
    pub word_p95_last_quarter_ms: f64,
    pub word_p95_after_ramp_ms: f64,
    /// Finalize messages sent, and those a Results with `from_finalize`
    /// answered.
    pub finalizes: usize,
    pub finalized: usize,
    /// A Finalize's send to its answer, in ms.
    pub finalize_p50_ms: f64,
    pub finalize_p95_ms: f64,
    pub finalize_p99_ms: f64,
    pub finalize_max_ms: f64,
    /// With a mass close: when it falls, in seconds into the run; its calls;
    /// and each one's CloseStream to the server's close, in ms.
    pub mass_close_at_seconds: f64,
    pub mass_closes: usize,
    pub mass_close_p50_ms: f64,
    pub mass_close_p95_ms: f64,
    pub mass_close_max_ms: f64,
    /// The other lanes' window p95 in the 10 s before the mass close and the
    /// 10 s from it.
    pub live_p95_before_ms: f64,
    pub live_p95_after_ms: f64,
    /// The mass close's drain: from it to the last of its calls' closes, in
    /// ms, and the other lanes' windows in that time: their count, p95 and max.
    pub mass_close_drain_ms: f64,
    pub live_drain_windows: usize,
    pub live_p95_drain_ms: f64,
    pub live_max_drain_ms: f64,
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) % n.max(1)
    }

    /// Exponential with mean `mean`.
    fn exp(&mut self, mean: Duration) -> Duration {
        let u = (self.below(1 << 30) as f64 + 1.0) / (1u64 << 30) as f64;
        mean.mul_f64(-u.ln())
    }
}

#[derive(Default)]
struct Totals {
    calls: usize,
    refused: usize,
    broken: usize,
    broken_by: std::collections::BTreeMap<String, usize>,
    /// (seconds into the run, window latency in ms, emission in ms)
    windows: Vec<(f64, f64, f64)>,
    /// (seconds into the run, word latency in ms)
    words: Vec<(f64, f64)>,
    finalizes: usize,
    /// Each answered Finalize's send to its answer, in ms.
    finalize_ms: Vec<f64>,
    /// Each mass-closed call's CloseStream to the server's close, in ms.
    mass_close_ms: Vec<f64>,
    /// When each mass-closed call's close came, in seconds into the run.
    mass_closed_at: Vec<f64>,
    /// (seconds into the run, window latency in ms) of the lanes a mass
    /// close leaves running.
    live: Vec<(f64, f64)>,
}

/// The load over TCP to `config.addr`.
pub async fn run(config: Config) -> Report {
    let addr = config.addr;
    run_over(config, move || tokio::net::TcpStream::connect(addr)).await
}

/// The load, each call over the stream `connect` opens.
pub async fn run_over<C, F, S>(config: Config, connect: C) -> Report
where
    C: Fn() -> F + Send + Sync + 'static,
    F: Future<Output = std::io::Result<S>> + Send,
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let config = Arc::new(config);
    let connect = Arc::new(connect);
    let totals = Arc::new(Mutex::new(Totals::default()));
    let t0 = Instant::now();
    let mut rng = Rng(config.seed | 1);
    let mut lanes = Vec::new();
    for lane in 0..config.streams {
        let delay = config.ramp.mul_f64(rng.below(1_000_000) as f64 / 1e6);
        let end = t0 + lane_end(&config, lane, delay);
        let seed = rng.below(u64::MAX - 1) + 1;
        let (config, totals, connect) = (config.clone(), totals.clone(), connect.clone());
        lanes.push(tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            let mut rng = Rng(seed ^ lane as u64);
            let closing = closing(&config, lane);
            while Instant::now() < end {
                let length = match config.churn {
                    Some(mean) => rng.exp(mean).max(Duration::from_secs(2)),
                    None => end - Instant::now(),
                };
                let stop = (Instant::now() + length).min(end);
                let kind = match (closing, stop == end) {
                    (true, true) => Lane::MassClosed,
                    (true, false) => Lane::Closing,
                    (false, _) => Lane::Live,
                };
                let began = Instant::now();
                let ran = call(&config, &*connect, &totals, &mut rng, t0, stop, kind).await;
                // The lane's last call sent its audio to the lane's end: a close
                // that comes back before that end, the last chunk's audio
                // running past it, does not start another.
                if ran && stop == end {
                    break;
                }
                // A call that ends at once, failed or refused, would have its
                // lane connect again without yielding: on a paused clock that
                // never ends, and each connect holds its memory.
                tokio::time::sleep_until(began + Duration::from_millis(200)).await;
            }
        }));
    }
    for l in lanes {
        let _ = l.await;
    }
    let t = totals.lock().await;
    summarise(&config, &t, t0.elapsed())
}

/// When a lane that starts `delay` into the run stops, from the run's start:
/// the run's length later, so the closes fall over the ramp as the connects
/// do. Streams that all stop in one instant put every stream's closing
/// windows on the server at once.
fn lane_end(config: &Config, lane: usize, delay: Duration) -> Duration {
    match mass_close_at(config) {
        Some(at) if closing(config, lane) => at,
        _ => delay + config.duration,
    }
}

/// Whether lane `lane` is in the mass close's share: the first that many.
fn closing(config: &Config, lane: usize) -> bool {
    config
        .mass_close
        .is_some_and(|share| (lane as f64) < (share * config.streams as f64).round())
}

/// When a mass close falls, from the run's start: half the run's length
/// after the ramp, every stream sending by then.
fn mass_close_at(config: &Config) -> Option<Duration> {
    config.mass_close.map(|_| config.ramp + config.duration / 2)
}

/// A call's part in a mass close.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lane {
    /// Its lane runs on through the mass close.
    Live,
    /// Its lane is in the mass close, and the call ends before it.
    Closing,
    /// It is closed by the mass close.
    MassClosed,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    (sorted[i] * 10.0).round() / 10.0
}

fn summarise(config: &Config, t: &Totals, took: Duration) -> Report {
    let mut lat: Vec<f64> = t.windows.iter().map(|w| w.1).collect();
    lat.sort_by(f64::total_cmp);
    let mut emission: Vec<f64> = t.windows.iter().map(|w| w.2).collect();
    emission.sort_by(f64::total_cmp);
    let mut finalize = t.finalize_ms.clone();
    finalize.sort_by(f64::total_cmp);
    let mut mass = t.mass_close_ms.clone();
    mass.sort_by(f64::total_cmp);
    let at = mass_close_at(config).map(|d| d.as_secs_f64());
    // The live lanes' window p95 from `from` to `to` seconds of the mass close.
    let live = |from: f64, to: f64| {
        let Some(at) = at else { return 0.0 };
        let mut w: Vec<f64> = t
            .live
            .iter()
            .filter(|w| w.0 >= at + from && w.0 < at + to)
            .map(|w| w.1)
            .collect();
        w.sort_by(f64::total_cmp);
        percentile(&w, 0.95)
    };
    // From the mass close to the last of its calls' closes.
    let drain = at
        .zip(t.mass_closed_at.iter().copied().reduce(f64::max))
        .map(|(at, last)| (at, last.max(at)));
    let mut drained: Vec<f64> = drain.map_or_else(Vec::new, |(at, last)| {
        t.live
            .iter()
            .filter(|w| w.0 >= at && w.0 <= last)
            .map(|w| w.1)
            .collect()
    });
    drained.sort_by(f64::total_cmp);
    // The quarter before the first close, which comes no sooner than the
    // run's length in: every stream is still sending there, where the ramp
    // is under three quarters of the run.
    let until = config.duration.as_secs_f64();
    // The first quarter of the run's length after the ramp, where every
    // stream has connected: a lag that grows through the run reads far
    // lower here than in the last quarter.
    let (from, to) = (
        config.ramp.as_secs_f64(),
        (config.ramp + config.duration / 4).as_secs_f64(),
    );
    // The p95 of the (seconds into the run, ms) pairs in [from, to).
    let p95_in = |pairs: &mut dyn Iterator<Item = (f64, f64)>, from: f64, to: f64| {
        let mut ms: Vec<f64> = pairs
            .filter(|w| w.0 >= from && w.0 < to)
            .map(|w| w.1)
            .collect();
        ms.sort_by(f64::total_cmp);
        percentile(&ms, 0.95)
    };
    let windows = || t.windows.iter().map(|w| (w.0, w.1));
    let mut words: Vec<f64> = t.words.iter().map(|w| w.1).collect();
    words.sort_by(f64::total_cmp);
    Report {
        streams: config.streams,
        seconds: (took.as_secs_f64() * 10.0).round() / 10.0,
        due_seconds: (config.duration + config.ramp).as_secs_f64(),
        calls: t.calls,
        refused: t.refused,
        broken: t.broken,
        broken_by: t.broken_by.clone(),
        windows: lat.len(),
        p50_ms: percentile(&lat, 0.50),
        p95_ms: percentile(&lat, 0.95),
        p99_ms: percentile(&lat, 0.99),
        max_ms: percentile(&lat, 1.0),
        p95_last_quarter_ms: p95_in(&mut windows(), 0.75 * until, until),
        p95_after_ramp_ms: p95_in(&mut windows(), from, to),
        emission_p50_ms: percentile(&emission, 0.50),
        emission_p95_ms: percentile(&emission, 0.95),
        emission_p99_ms: percentile(&emission, 0.99),
        words: words.len(),
        word_p50_ms: percentile(&words, 0.50),
        word_p95_ms: percentile(&words, 0.95),
        word_p99_ms: percentile(&words, 0.99),
        word_max_ms: percentile(&words, 1.0),
        word_p95_last_quarter_ms: p95_in(&mut t.words.iter().copied(), 0.75 * until, until),
        word_p95_after_ramp_ms: p95_in(&mut t.words.iter().copied(), from, to),
        finalizes: t.finalizes,
        finalized: finalize.len(),
        finalize_p50_ms: percentile(&finalize, 0.50),
        finalize_p95_ms: percentile(&finalize, 0.95),
        finalize_p99_ms: percentile(&finalize, 0.99),
        finalize_max_ms: percentile(&finalize, 1.0),
        mass_close_at_seconds: at.unwrap_or(0.0),
        mass_closes: mass.len(),
        mass_close_p50_ms: percentile(&mass, 0.50),
        mass_close_p95_ms: percentile(&mass, 0.95),
        mass_close_max_ms: percentile(&mass, 1.0),
        live_p95_before_ms: live(-10.0, 0.0),
        live_p95_after_ms: live(0.0, 10.0),
        mass_close_drain_ms: drain.map_or(0.0, |(at, last)| ((last - at) * 1e4).round() / 10.0),
        live_drain_windows: drained.len(),
        live_p95_drain_ms: percentile(&drained, 0.95),
        live_max_drain_ms: percentile(&drained, 1.0),
    }
}

/// The 16 kHz samples a server session has given its stream: its decoder's
/// output, less the samples a finish's tail gave already, and each finish's
/// tail. The session's own count, kept on the client's side.
pub struct Given {
    decoder: voxasr_audio::Input,
    given: usize,
    skip: usize,
    decoded: Vec<f32>,
}

impl Given {
    pub fn new(encoding: voxasr_audio::Encoding, rate: u32) -> Self {
        Self {
            decoder: voxasr_audio::Input::new(encoding, rate).expect("a known rate"),
            given: 0,
            skip: 0,
            decoded: Vec::new(),
        }
    }

    /// One binary message's bytes.
    pub fn push(&mut self, bytes: &[u8]) {
        self.decoded.clear();
        self.decoder.push(bytes, &mut self.decoded);
        let dropped = self.skip.min(self.decoded.len());
        self.skip -= dropped;
        self.given += self.decoded.len() - dropped;
    }

    /// A finish: its tail given; the samples given then.
    pub fn finish(&mut self) -> usize {
        let tail = self.decoder.tail().len().saturating_sub(self.skip);
        self.skip += tail;
        self.given += tail;
        self.given
    }
}

/// The padding finishes add to the server's stream: zeros to the end of the
/// last window a close would run (`Framing::windows_to_close`), worked out
/// from what the client sent as the engine works it out: the times the
/// server reports are in the client's audio, and its windows count on the
/// stream.
#[derive(Debug, Default, Clone)]
pub struct Paddings {
    /// Per finish: the client's 16 kHz samples at the ask (its tail
    /// included), the stream's, and the padding's.
    spans: Vec<(usize, usize, usize)>,
}

impl Paddings {
    /// A finish asked after `client` samples of the client's 16 kHz audio.
    pub fn ask(&mut self, client: usize, framing: &Framing, hop: usize, win: usize) {
        let at = client + self.spans.iter().map(|s| s.2).sum::<usize>();
        let until = framing.windows_to_close(framing.cut(at, hop));
        let samples = until.checked_sub(1).map_or(0, |last| {
            framing.samples_for(last, hop, win).saturating_sub(at)
        });
        self.spans.push((client, at, samples));
    }

    /// A time in the client's audio on the stream: every padding asked
    /// before it added.
    pub fn stream_s(&self, client_s: f64) -> f64 {
        client_s
            + self
                .spans
                .iter()
                .filter(|s| (s.0 as f64) < client_s * RATE as f64)
                .map(|s| s.2 as f64 / RATE as f64)
                .sum::<f64>()
    }

    /// What a stream position takes from the client: its audio to a sample
    /// (the padding before it taken out), or, inside a padding, the finish
    /// that brought it.
    pub fn needs(&self, stream: usize) -> Needs {
        let mut before = 0;
        for (i, &(_, at, samples)) in self.spans.iter().enumerate() {
            if stream <= at {
                return Needs::Audio(stream - before);
            }
            if stream < at + samples {
                return Needs::Finish(i);
            }
            before += samples;
        }
        Needs::Audio(stream - before)
    }
}

/// The words of a `/v2` `TurnInfo` no earlier message carried, as (start,
/// end) in the client's seconds. Flux's times are the client's audio, and
/// the client cannot know where the server padded a finish, so a `/v2`
/// word's latency runs from the audio to its end, not from its window.
fn turn_words(
    v: &serde_json::Value,
    seen: &mut std::collections::BTreeSet<i64>,
) -> Vec<(f64, f64)> {
    if v["type"] != "TurnInfo" {
        return Vec::new();
    }
    v["words"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|w| Some((w["start"].as_f64()?, w["end"].as_f64()?)))
        .filter(|&(_, end)| seen.insert((end * 1e3).round() as i64))
        .collect()
}

/// What completes a window: the client's audio to a sample, or the
/// `Finalize` asked `i`th, whose padding came with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Needs {
    Audio(usize),
    Finish(usize),
}

/// The window whose newest encoder frame ends at `end_s` seconds, by the
/// framing's map from frames to audio (`voxasr_protocol`'s `Timeline`).
fn window_of(config: &Config, end_s: f64) -> Option<usize> {
    let f = &config.framing;
    let (hop, sub) = (config.hop as f64, f.subsampling() as f64);
    let lag = f.frame_start(0) as f64;
    // frame_end(j) = (hop * (lag + sub * (j + 1)) - hop / 2) / RATE
    let j = ((end_s * RATE as f64 + hop / 2.0) / hop - lag) / sub - 1.0;
    (j >= -0.5).then(|| j.round() as usize / f.frames())
}

/// One call: connect, stream at real time until `stop`, CloseStream, and
/// every window's latency. Whether it sent all its audio.
#[allow(clippy::too_many_arguments)]
async fn call<F, S>(
    config: &Config,
    connect: &(dyn Fn() -> F + Send + Sync),
    totals: &Mutex<Totals>,
    rng: &mut Rng,
    t0: Instant,
    stop: Instant,
    lane: Lane,
) -> bool
where
    F: Future<Output = std::io::Result<S>> + Send,
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let tcp = match connect().await {
        Ok(t) => t,
        Err(_) => {
            let mut t = totals.lock().await;
            t.broken += 1;
            *t.broken_by.entry("connect failed".into()).or_default() += 1;
            drop(t);
            tokio::time::sleep(Duration::from_millis(200)).await;
            return false;
        }
    };
    let encoding = if config.telephony {
        "encoding=mulaw&sample_rate=8000"
    } else {
        "encoding=linear16&sample_rate=16000"
    };
    let url = match config.listen {
        Listen::V1 => format!(
            "ws://{}/v1/listen?{encoding}&interim_results=true&endpointing=false&{}",
            config.addr, config.query
        ),
        Listen::V2 => format!("ws://{}/v2/listen?{encoding}&{}", config.addr, config.query),
        Listen::Riva => return riva::call(config, tcp, totals, rng, t0, stop, lane).await,
    };
    let request = url.into_client_request().expect("a valid URL");
    let ws = match tokio_tungstenite::client_async(request, tcp).await {
        Ok((ws, _)) => ws,
        Err(tokio_tungstenite::tungstenite::Error::Http(_)) => {
            totals.lock().await.refused += 1;
            tokio::time::sleep(Duration::from_millis(500)).await;
            return false;
        }
        Err(_) => {
            let mut t = totals.lock().await;
            t.broken += 1;
            *t.broken_by.entry("upgrade failed".into()).or_default() += 1;
            return false;
        }
    };
    totals.lock().await.calls += 1;
    let clip = &config.clips[rng.below(config.clips.len() as u64) as usize];
    let offset = rng.below(clip.len() as u64) as usize;
    let (mut tx, mut rx) = ws.split();
    let per_chunk = chunk_samples(config.chunk);
    // When each 20 ms chunk went, by chunk index.
    let sent: Arc<std::sync::Mutex<Vec<Instant>>> = Arc::default();
    let asked: Arc<std::sync::Mutex<Asks>> = Arc::default();
    let paddings: Arc<std::sync::Mutex<Paddings>> = Arc::default();
    // When each Finalize went, in order.
    let finalized_at: Arc<std::sync::Mutex<Vec<Instant>>> = Arc::default();
    let mut gaps = Rng(rng.below(u64::MAX - 1) + 1);
    let sender = {
        let (sent, asked, paddings) = (sent.clone(), asked.clone(), paddings.clone());
        let finalized_at = finalized_at.clone();
        let telephony = config.telephony;
        let clip = clip.clone();
        let finalize = config.finalize;
        let (framing, hop, win) = (config.framing, config.hop, config.win);
        async move {
            let start = Instant::now();
            let mut k = 0usize;
            let mut next = finalize.map(|mean| start + gaps.exp(mean));
            let mut finalizes = 0usize;
            let mut given = if telephony {
                Given::new(voxasr_audio::Encoding::Mulaw, 8_000)
            } else {
                Given::new(voxasr_audio::Encoding::Linear16, 16_000)
            };
            loop {
                let due = start + config.chunk * k as u32;
                if due >= stop {
                    break;
                }
                tokio::time::sleep_until(due).await;
                if let (Some(at), Some(mean)) = (next, finalize)
                    && due >= at
                {
                    if tx
                        .send(Message::Text(r#"{"type":"Finalize"}"#.into()))
                        .await
                        .is_err()
                    {
                        return (false, finalizes, None);
                    }
                    let now = Instant::now();
                    asked.lock().unwrap().ask(now);
                    finalized_at.lock().unwrap().push(now);
                    paddings
                        .lock()
                        .unwrap()
                        .ask(given.finish(), &framing, hop, win);
                    finalizes += 1;
                    next = Some(at + gaps.exp(mean));
                }
                let chunk: Vec<f32> = (0..per_chunk)
                    .map(|i| clip[(offset + k * per_chunk + i) % clip.len()])
                    .collect();
                let bytes = if telephony {
                    mulaw_8k(&chunk)
                } else {
                    linear16(&chunk)
                };
                given.push(&bytes);
                if tx.send(Message::Binary(bytes.into())).await.is_err() {
                    return (false, finalizes, None);
                }
                sent.lock().unwrap().push(Instant::now());
                k += 1;
            }
            let at = Instant::now();
            let closed = tx
                .send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
                .await
                .is_ok();
            (closed, finalizes, Some(at))
        }
    };
    let receiver = async {
        let mut seen = std::collections::BTreeSet::new();
        let mut seen_words = std::collections::BTreeSet::new();
        let mut shown = Shown::default();
        let mut words = Vec::new();
        let mut normal = false;
        let mut found = Vec::new();
        let mut answered = Vec::new();
        let mut closed_at = None;
        let mut close = None;
        while let Some(m) = rx.next().await {
            match m {
                Ok(Message::Text(t)) => {
                    let now = Instant::now();
                    let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) else {
                        continue;
                    };
                    if config.listen == Listen::V2 {
                        for w in turn_words(&v, &mut seen_words) {
                            let sent = sent.lock().unwrap();
                            let at = |s: f64| {
                                let samples = ((s * RATE as f64).ceil() as usize).max(1);
                                sent.get(samples.div_ceil(per_chunk) - 1).copied()
                            };
                            if let (Some(end_at), Some(start_at)) = (at(w.1), at(w.0)) {
                                let ms = |from: Instant| {
                                    now.saturating_duration_since(from).as_secs_f64() * 1e3
                                };
                                found.push(((now - t0).as_secs_f64(), ms(end_at), ms(start_at)));
                            }
                        }
                        continue;
                    }
                    if v["type"] != "Results" {
                        continue;
                    }
                    let alt = &v["channel"]["alternatives"][0];
                    let held = alt["transcript"]
                        .as_str()
                        .map_or(0, |t| t.split_whitespace().count());
                    if v["is_final"] == true {
                        let ends: Vec<f64> = alt["words"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|w| w["end"].as_f64())
                            .collect();
                        let n = if ends.is_empty() { held } else { ends.len() };
                        let firsts = shown.last(n, now);
                        let sent = sent.lock().unwrap();
                        for (end, first) in ends.iter().zip(firsts) {
                            let samples = (end * RATE as f64).round() as usize;
                            if let Some(at) = sent_at(&sent, samples, per_chunk) {
                                let ms = first.saturating_duration_since(at).as_secs_f64() * 1e3;
                                words.push(((first - t0).as_secs_f64(), ms));
                            }
                        }
                    } else {
                        shown.interim(held, now);
                    }
                    if v["from_finalize"] == true
                        && let Some(ms) = asked.lock().unwrap().answer(now)
                    {
                        answered.push(ms);
                    }
                    let Some(end) = v["channel"]["alternatives"][0]["words"]
                        .as_array()
                        .and_then(|w| w.last())
                        .and_then(|w| w["end"].as_f64())
                    else {
                        continue;
                    };
                    let start = v["start"].as_f64().unwrap_or(0.0);
                    // The server's times are the client's audio; its windows
                    // count on the stream, padding included.
                    let paddings = paddings.lock().unwrap().clone();
                    let Some(k) = window_of(config, paddings.stream_s(end.max(start))) else {
                        continue;
                    };
                    if !seen.insert(k) {
                        continue;
                    }
                    let f = &config.framing;
                    let ready = paddings.needs(f.samples_for(k, config.hop, config.win));
                    let first = if k == 0 {
                        Needs::Audio(1)
                    } else {
                        match paddings.needs(f.samples_for(k - 1, config.hop, config.win)) {
                            Needs::Audio(n) => Needs::Audio(n + 1),
                            finish => finish,
                        }
                    };
                    let sent = sent.lock().unwrap();
                    let finalized_at = finalized_at.lock().unwrap();
                    // A window a padding completes was ready at its Finalize.
                    let at = |needs: Needs| match needs {
                        Needs::Audio(samples) => sent
                            .get(samples.div_ceil(per_chunk).saturating_sub(1))
                            .copied(),
                        Needs::Finish(i) => finalized_at.get(i).copied(),
                    };
                    if let (Some(ready_at), Some(first_at)) = (at(ready), at(first)) {
                        let ms =
                            |from: Instant| now.saturating_duration_since(from).as_secs_f64() * 1e3;
                        found.push(((now - t0).as_secs_f64(), ms(ready_at), ms(first_at)));
                    }
                }
                Ok(Message::Close(c)) => {
                    normal = match &c {
                        Some(c) => u16::from(c.code) == 1000,
                        None => config.listen == Listen::V2,
                    };
                    close = c.map(|c| (u16::from(c.code), c.reason.to_string()));
                    closed_at = Some(Instant::now());
                    break;
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        (normal, found, answered, closed_at, close, words)
    };
    let ((sent_ok, finalizes, close_sent), (normal, found, answered, closed_at, close, words)) =
        tokio::join!(sender, receiver);
    let mut t = totals.lock().await;
    match lane {
        Lane::Live => t.live.extend(found.iter().map(|w| (w.0, w.1))),
        Lane::MassClosed => {
            if let (Some(sent), Some(closed)) = (close_sent, closed_at) {
                t.mass_close_ms
                    .push(closed.saturating_duration_since(sent).as_secs_f64() * 1e3);
                t.mass_closed_at
                    .push(closed.saturating_duration_since(t0).as_secs_f64());
            }
        }
        Lane::Closing => {}
    }
    t.windows.extend(found);
    t.words.extend(words);
    t.finalizes += finalizes;
    t.finalize_ms.extend(answered);
    if !(sent_ok && normal) {
        t.broken += 1;
        let how = ended(close.as_ref().map(|(c, r)| (*c, r.as_str())), sent_ok);
        *t.broken_by.entry(how).or_default() += 1;
    }
    sent_ok
}

/// One call's Finalizes not yet answered: the server answers them in the
/// order asked.
#[derive(Default)]
struct Asks(std::collections::VecDeque<Instant>);

impl Asks {
    fn ask(&mut self, at: Instant) {
        self.0.push_back(at);
    }

    /// An answer that came at `now`: the oldest ask's wait for it, in ms.
    fn answer(&mut self, now: Instant) -> Option<f64> {
        self.0
            .pop_front()
            .map(|at| now.saturating_duration_since(at).as_secs_f64() * 1e3)
    }
}

/// How a broken call ended: the server's close frame, code and reason, or
/// that it sent none, and whether the load's own send had failed.
fn ended(close: Option<(u16, &str)>, sent: bool) -> String {
    let how = match close {
        Some((code, "")) => code.to_string(),
        Some((code, reason)) => format!("{code} {reason}"),
        None => "no close frame".to_owned(),
    };
    match sent {
        true => how,
        false => format!("{how}, after a send of the load's failed"),
    }
}

/// The 16 kHz samples of a chunk's length.
fn chunk_samples(chunk: Duration) -> usize {
    (RATE as f64 * chunk.as_secs_f64()).round() as usize
}

/// When the chunk holding the client's 16 kHz sample `samples` (counted from
/// one) went: `sent` by chunk index, `per_chunk` samples a chunk.
fn sent_at(sent: &[Instant], samples: usize, per_chunk: usize) -> Option<Instant> {
    sent.get(samples.max(1).div_ceil(per_chunk) - 1).copied()
}

/// A call's open segment: by each word's place in it, when a message first
/// held that many words. A segment's final takes its words' first showings;
/// the places past its words, which a cut segment's final leaves to the
/// next, open the next segment with theirs. A final that holds fewer words
/// than its interims did after a server's revision hands the next segment
/// showings too early, so its first words read fast.
#[derive(Default)]
struct Shown(Vec<Instant>);

impl Shown {
    /// A message holding `n` words of the open segment, come `now`.
    fn interim(&mut self, n: usize, now: Instant) {
        while self.0.len() < n {
            self.0.push(now);
        }
    }

    /// The open segment's final, holding `n` words, come `now`: each word's
    /// first showing.
    fn last(&mut self, n: usize, now: Instant) -> Vec<Instant> {
        self.interim(n, now);
        let rest = self.0.split_off(n);
        std::mem::replace(&mut self.0, rest)
    }
}

fn linear16(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
        .collect()
}

/// Every other sample, as G.711 mu-law.
fn mulaw_8k(x: &[f32]) -> Vec<u8> {
    x.iter().step_by(2).map(|s| mulaw(*s)).collect()
}

/// One sample as G.711 mu-law (ITU-T G.711, the segment encoder).
pub fn mulaw(s: f32) -> u8 {
    let v = (s.clamp(-1.0, 1.0) * 32767.0) as i32;
    let sign = if v < 0 { 0x80 } else { 0 };
    let mag = (v.abs().min(32_635) + 0x84) as u32;
    let exponent = (31 - mag.leading_zeros()).saturating_sub(7).min(7);
    let mantissa = (mag >> (exponent + 3)) & 0x0f;
    !(sign | (exponent << 4) as u8 | mantissa as u8)
}

/// Every `.s16` file in `dir`: 16 kHz linear16.
pub fn clips(dir: &std::path::Path) -> std::io::Result<Vec<Vec<f32>>> {
    let mut out = Vec::new();
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "s16"))
        .collect();
    paths.sort();
    for p in paths {
        let b = std::fs::read(p)?;
        out.push(
            b.chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect(),
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every `/v2` word counts once, at the first `TurnInfo` that carries
    /// it, by its start and end in the client's seconds, older words an
    /// Update brings with a newer one included; other messages and turns
    /// with no words count nothing.
    #[test]
    fn every_turn_word_counts_once() {
        let info = |words: &[(f64, f64)]| {
            serde_json::json!({
                "type": "TurnInfo",
                "words": words.iter().map(|&(start, end)| serde_json::json!({"word": "w", "start": start, "end": end})).collect::<Vec<_>>(),
            })
        };
        let mut seen = std::collections::BTreeSet::new();
        assert_eq!(turn_words(&info(&[(0.1, 0.4)]), &mut seen), [(0.1, 0.4)]);
        assert_eq!(turn_words(&info(&[(0.1, 0.4)]), &mut seen), []);
        assert_eq!(
            turn_words(&info(&[(0.1, 0.4), (0.5, 0.7), (0.7, 0.9)]), &mut seen),
            [(0.5, 0.7), (0.7, 0.9)]
        );
        assert_eq!(turn_words(&info(&[]), &mut seen), []);
        let mut other = info(&[(1.0, 1.2)]);
        other["type"] = "Connected".into();
        assert_eq!(turn_words(&other, &mut seen), []);
    }

    /// The engine pads a finish to the end of the last window a close would
    /// run (`Paddings`' rule); the load generator works it out from what it sent.
    #[test]
    fn a_finishs_padding_is_the_engines_and_maps_both_ways() {
        let f = Framing::new(25, 25, 16, 2).unwrap();
        let mut p = Paddings::default();
        p.ask(9_000, &f, 160, 400);
        let until = f.windows_to_close(f.cut(9_000, 160));
        let first = f.samples_for(until - 1, 160, 400) - 9_000;
        assert!(first >= 4 * 1_280, "at least 4 encoder frames: {first}");
        // A second ask 1,000 client samples on is at the stream's 10,000 + first.
        p.ask(10_000, &f, 160, 400);
        let at2 = 10_000 + first;
        let until2 = f.windows_to_close(f.cut(at2, 160));
        let second = f.samples_for(until2 - 1, 160, 400) - at2;
        let s = |n: usize| n as f64 / 16_000.0;
        // Client times to the stream: the padding asked before them added.
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} against {b}");
        near(p.stream_s(s(8_000)), s(8_000));
        near(p.stream_s(s(9_500)), s(9_500 + first));
        near(p.stream_s(s(12_000)), s(12_000 + first + second));
        // Stream samples to the client's: inside a padding, its finish.
        assert_eq!(p.needs(8_000), Needs::Audio(8_000));
        assert_eq!(p.needs(9_000 + first / 2), Needs::Finish(0));
        assert_eq!(p.needs(9_500 + first), Needs::Audio(9_500));
        assert_eq!(p.needs(at2 + second / 2), Needs::Finish(1));
        assert_eq!(p.needs(at2 + second + 100), Needs::Audio(10_100));
    }

    #[test]
    fn finalizes_waiting_at_once_are_answered_oldest_first() {
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        let mut asks = Asks::default();
        asks.ask(ms(0));
        asks.ask(ms(100));
        assert_eq!(asks.answer(ms(300)), Some(300.0));
        asks.ask(ms(400));
        assert_eq!(asks.answer(ms(500)), Some(400.0));
        assert_eq!(asks.answer(ms(600)), Some(200.0));
        assert_eq!(asks.answer(ms(700)), None, "an answer with no ask waiting");
    }

    #[test]
    fn a_broken_call_is_named_by_the_servers_close() {
        assert_eq!(ended(Some((1011, "NET-0001")), true), "1011 NET-0001");
        assert_eq!(ended(Some((1011, "NET-0000")), true), "1011 NET-0000");
        assert_eq!(ended(None, true), "no close frame");
        assert_eq!(
            ended(Some((1000, "")), false),
            "1000, after a send of the load's failed"
        );
        assert_eq!(
            ended(None, false),
            "no close frame, after a send of the load's failed"
        );
    }

    #[test]
    fn mulaw_matches_g711_at_its_segment_edges() {
        // Values from ITU-T G.711's mu-law table, as the decoder reads them back.
        let decode = |c: u8| {
            let c = !c;
            let t = ((((c & 0x0f) as i32) << 3) + 0x84) << ((c & 0x70) >> 4);
            if c & 0x80 != 0 { 0x84 - t } else { t - 0x84 }
        };
        for v in [-32_000i32, -8_000, -100, 0, 1, 100, 1_000, 8_000, 32_000] {
            let x = v as f32 / 32767.0;
            let got = decode(mulaw_8k(&[x, 0.0])[0]);
            let err = (got - v).abs() as f64;
            assert!(
                err <= (v.abs() as f64 / 16.0).max(8.0),
                "{v} came back as {got}"
            );
        }
        assert_eq!(mulaw_8k(&[0.0; 320]).len(), 160);
    }

    #[test]
    fn a_word_maps_to_the_window_that_emitted_it() {
        let config = Config {
            listen: Listen::V1,
            addr: "127.0.0.1:1".parse().unwrap(),
            query: String::new(),
            streams: 0,
            duration: Duration::ZERO,
            ramp: Duration::ZERO,
            churn: None,
            finalize: None,
            mass_close: None,
            clips: vec![],
            telephony: false,
            chunk: Duration::from_millis(20),
            riva: Riva::default(),
            framing: Framing::new(25, 25, 16, 2).unwrap(),
            hop: 160,
            win: 400,
            seed: 1,
        };
        // Encoder frame j ends at 0.085 + 0.08 (j + 1) s; two frames a window.
        assert_eq!(window_of(&config, 0.165), Some(0));
        assert_eq!(window_of(&config, 0.245), Some(0));
        assert_eq!(window_of(&config, 0.325), Some(1));
        assert_eq!(window_of(&config, 0.085 + 0.08 * 41.0), Some(20));
    }

    fn config(duration: u64, ramp: u64) -> Config {
        Config {
            listen: Listen::V1,
            addr: "127.0.0.1:1".parse().unwrap(),
            query: String::new(),
            streams: 3,
            duration: Duration::from_secs(duration),
            ramp: Duration::from_secs(ramp),
            churn: None,
            finalize: None,
            mass_close: None,
            clips: vec![],
            telephony: false,
            chunk: Duration::from_millis(20),
            riva: Riva::default(),
            framing: Framing::new(25, 25, 16, 2).unwrap(),
            hop: 160,
            win: 400,
            seed: 1,
        }
    }

    #[test]
    fn every_lane_runs_the_runs_whole_length_from_its_own_start() {
        let c = config(300, 20);
        for delay in [0.0, 0.004, 7.5, 19.999] {
            let delay = Duration::from_secs_f64(delay);
            for lane in 0..c.streams {
                assert_eq!(
                    lane_end(&c, lane, delay),
                    delay + c.duration,
                    "lane {lane}, {delay:?} in"
                );
            }
        }
    }

    #[test]
    fn a_mass_close_stops_its_share_of_lanes_at_half_the_run_after_the_ramp() {
        let mut c = config(300, 20);
        c.streams = 4;
        c.mass_close = Some(0.5);
        for delay in [0.0, 7.5, 19.999] {
            let delay = Duration::from_secs_f64(delay);
            for lane in 0..2 {
                assert_eq!(
                    lane_end(&c, lane, delay),
                    Duration::from_secs(170),
                    "lane {lane}"
                );
            }
            for lane in 2..4 {
                assert_eq!(lane_end(&c, lane, delay), delay + c.duration, "lane {lane}");
            }
        }
        c.mass_close = Some(1.0);
        for lane in 0..4 {
            assert_eq!(
                lane_end(&c, lane, Duration::from_secs(3)),
                Duration::from_secs(170)
            );
        }
    }

    #[test]
    fn the_last_quarter_is_the_quarter_before_the_first_close() {
        // A window a second for the 120 s a 100 s run with a 20 s ramp
        // takes, its latency its second: the streams all send from 20 s to
        // 100 s, and from 100 s on they close.
        let t = Totals {
            calls: 3,
            refused: 0,
            broken: 0,
            windows: (0..120).map(|j| (j as f64, j as f64, j as f64)).collect(),
            ..Totals::default()
        };
        let r = summarise(&config(100, 20), &t, Duration::from_secs(120));
        // Seconds 75 to 99: 25 windows, the p95 the 24th.
        assert_eq!(r.p95_last_quarter_ms, 98.0);
        assert_eq!(
            (r.p95_ms, r.max_ms),
            (113.0, 119.0),
            "the run's own over every window"
        );
    }

    #[test]
    fn a_report_gives_the_p95_of_the_quarter_after_the_ramp() {
        // A window a second for the 120 s a 100 s run with a 20 s ramp
        // takes, its latency its second: the quarter after the ramp is 20 s
        // to 45 s.
        let t = Totals {
            calls: 3,
            refused: 0,
            broken: 0,
            windows: (0..120).map(|j| (j as f64, j as f64, j as f64)).collect(),
            ..Totals::default()
        };
        let r = summarise(&config(100, 20), &t, Duration::from_secs(120));
        // Seconds 20 to 44: 25 windows, the p95 the 24th.
        assert_eq!(r.p95_after_ramp_ms, 43.0);
    }

    #[test]
    fn a_report_says_how_long_the_run_is_due_to_take() {
        let t = Totals::default();
        let r = summarise(&config(300, 20), &t, Duration::from_secs_f64(319.4));
        assert_eq!((r.seconds, r.due_seconds), (319.4, 320.0));
    }

    #[test]
    fn a_report_takes_each_percentile_of_window_and_emission_latency() {
        let config = config(100, 0);
        // Window j at second j, its latency 10 + j ms and its emission a
        // 160 ms shift more, out of order: 37 steps through 0..101.
        let windows = (0..101)
            .map(|i| {
                let j = (i * 37 % 101) as f64;
                (j, 10.0 + j, 170.0 + j)
            })
            .collect();
        let t = Totals {
            calls: 3,
            refused: 1,
            broken: 2,
            windows,
            ..Totals::default()
        };
        let r = summarise(&config, &t, Duration::from_secs(100));
        assert_eq!(
            (
                r.streams, r.seconds, r.calls, r.refused, r.broken, r.windows
            ),
            (3, 100.0, 3, 1, 2, 101)
        );
        assert_eq!(
            (r.p50_ms, r.p95_ms, r.p99_ms, r.max_ms),
            (60.0, 105.0, 109.0, 110.0),
            "window latency"
        );
        // Windows 75 to 99: 25 of them, the p95 the 24th.
        assert_eq!(r.p95_last_quarter_ms, 108.0, "last quarter");
        assert_eq!(
            (r.emission_p50_ms, r.emission_p95_ms, r.emission_p99_ms),
            (220.0, 265.0, 269.0),
            "emission"
        );
    }
}
