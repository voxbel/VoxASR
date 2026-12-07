//! `voxasr serve`: one engine thread on the backend, the client protocols
//! over HTTP and WebSocket, health, readiness, metrics and drain.

mod calibrate;
mod connect;
pub mod datasets;
mod deepgram;
mod drive;
#[cfg(feature = "fake")]
pub mod fake;
pub mod fetch;
mod file;
pub mod floors;
mod flux;
pub mod hub;
pub mod isolator;
mod metrics;
mod openai;
mod pending;
mod riva;
pub mod sizing;

use sizing::Rule;
pub use sizing::{Bound, Sizing};
use voxasr_backend_cuda::backend::Bound as CudaBound;
use voxasr_engine::admission::Curve;
pub mod tls;

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use sha2::{Digest, Sha256};
use tokio::sync::{Notify, oneshot, watch};
use voxasr_backend_cuda::backend::{Card, CudaBackend, Options as CudaOptions};
use voxasr_engine::backend::Backend;
use voxasr_engine::clock::SystemClock;
use voxasr_engine::engine::{Config, ConfigError, Engine, Handle, next_tick};
use voxasr_engine::text::Text;
use voxasr_model::{Package, PackageError, release};
use voxasr_protocol::deepgram::{Model, ModelInfo, Timeline};

pub use crate::floors::{Floors, Holds};
use crate::metrics::Metrics;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the package: {0}")]
    Package(#[from] PackageError),
    #[error("the turn models: {0}")]
    Turn(#[from] voxasr_turn::Error),
    #[error("the engine: {0}")]
    Config(#[from] ConfigError),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("TLS: {0}")]
    Tls(String),
    #[error("fetching the package: {0}")]
    Fetch(String),
    #[error("fetching the release: {0}")]
    Release(String),
    #[error("calibrating: {0}")]
    Calibration(String),
    #[error("the isolator: {0}")]
    Isolator(String),
    #[error("{0}")]
    Options(String),
    /// A stop before ready ended start-up at a point between its stages.
    #[error("start-up stopped")]
    Stopped,
}

/// What a start runs on: the cuda backend, where no card it runs on is a
/// start-up error. `Server::bind` reads
/// the card.
#[derive(Debug, Clone)]
pub enum Device {
    Cuda(Cuda),
    #[cfg(feature = "fake")]
    Fake(FakeDevice),
}

/// The engine's scripted backend: one token per encoder frame with sound,
/// cycling through the package's tokens.
#[cfg(feature = "fake")]
#[derive(Debug, Clone, PartialEq)]
pub struct FakeDevice {
    /// Stands for building and warming engines.
    pub warm_up: Duration,
    /// Stands for the cuda backend's build, which has no stop point inside.
    pub build: Duration,
    /// Whether it stands for a backend that runs FP8.
    pub fp8: bool,
    /// Its step's time for the curve: `step_cost`, and `row_cost` a row.
    pub step_cost: Duration,
    pub row_cost: Duration,
    /// The streams it is built for without `--max-streams`, where the cuda
    /// backend fits the card's memory.
    pub fit: usize,
    /// Records its build, with its rows, among the turn models' warm-ups, and its drop.
    pub built: Option<fake::Warming>,
    /// The tokens it writes, in place of the model's default script.
    pub script: Option<voxasr_engine::fake::Script>,
    /// The isolator beside it, in place of the cuda one.
    pub isolator: FakeIsolator,
}

/// The engine's `Delay` isolator, on the weights' checked file, for tests: the client's audio times `scale`,
/// `delay` samples behind, `pace` samples a stream a tick; its curve `step_cost` and `stream_cost` a stream.
#[cfg(feature = "fake")]
#[derive(Debug, Clone, PartialEq)]
pub struct FakeIsolator {
    pub delay: usize,
    pub pace: usize,
    pub scale: f32,
    /// Fails that step, counting from 1.
    pub fail_at: Option<usize>,
    /// Ends its thread at that step.
    pub end_at: Option<usize>,
    pub step_cost: Duration,
    pub stream_cost: Duration,
}

#[cfg(feature = "fake")]
impl Default for FakeIsolator {
    fn default() -> Self {
        Self {
            delay: 0,
            pace: 320,
            scale: 1.0,
            fail_at: None,
            end_at: None,
            step_cost: Duration::ZERO,
            stream_cost: Duration::ZERO,
        }
    }
}

#[cfg(feature = "fake")]
impl FakeIsolator {
    fn isolator(&self, streams: usize) -> voxasr_engine::isolate::Delay {
        let mut d = voxasr_engine::isolate::Delay::new(self.delay, streams)
            .paced(self.pace)
            .scaled(self.scale);
        if let Some(step) = self.fail_at {
            d = d.failing_at(step);
        }
        if let Some(step) = self.end_at {
            d = d.ending_at(step);
        }
        d
    }

    fn curve(&self, counts: &[usize]) -> Vec<Duration> {
        counts
            .iter()
            .map(|&n| self.step_cost + self.stream_cost * n as u32)
            .collect()
    }
}

#[cfg(feature = "fake")]
impl Default for FakeDevice {
    fn default() -> Self {
        Self {
            warm_up: Duration::ZERO,
            build: Duration::ZERO,
            fp8: true,
            step_cost: Duration::ZERO,
            row_cost: Duration::ZERO,
            fit: 64,
            built: None,
            script: None,
            isolator: FakeIsolator::default(),
        }
    }
}

/// Our own kernels on CUDA device `device`:
/// any of the model's lookaheads in FP8 or fp16. NVRTC compiles the kernels
/// with the CUDA headers in `cuda_include` and keeps them in `cubin_cache`.
#[derive(Debug, Clone)]
pub struct Cuda {
    pub device: usize,
    pub cuda_include: Option<PathBuf>,
    pub cubin_cache: PathBuf,
}

/// The backend a start runs, as `choose` picked it. It names no other: no
/// failure after the choice falls back.
#[derive(Debug, Clone)]
enum Chosen {
    Cuda {
        device: usize,
        cuda_include: PathBuf,
        cubin_cache: PathBuf,
        card: Card,
    },
    #[cfg(feature = "fake")]
    Fake(FakeDevice),
}

impl Chosen {
    /// The name /metrics and the start log give it.
    fn name(&self) -> &'static str {
        match self {
            Self::Cuda { .. } => "cuda",
            #[cfg(feature = "fake")]
            Self::Fake(_) => "fake",
        }
    }
}

/// A start's backend and why it runs that one, for the start log.
#[derive(Debug)]
struct Choice {
    chosen: Chosen,
    why: String,
}

/// An encoder precision the server runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// The package's FP8 encoders, their other layers in fp16.
    Fp8,
    /// The fp32 encoders in fp16.
    Fp16,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Fp16 => "fp16",
        }
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl From<voxasr_model::Precision> for Precision {
    fn from(p: voxasr_model::Precision) -> Self {
        match p {
            voxasr_model::Precision::Fp8 => Self::Fp8,
            voxasr_model::Precision::Fp16 => Self::Fp16,
        }
    }
}

/// Why a backend does not run a precision.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Cannot {
    /// Why, for the start log where auto runs another precision.
    reason: String,
    /// The refusal of an explicit `--precision`, naming what would run.
    refusal: String,
}

/// Where the cuda backend does not run `precision` on `card`: FP8 on a card
/// without it. `choose` takes no card below the fp16 kernels' floor.
fn cuda_cannot(precision: Precision, card: &Card) -> Option<Cannot> {
    match precision {
        Precision::Fp8
            if !voxasr_backend_cuda::backend::serves(
                card.capability,
                voxasr_model::Precision::Fp8,
            ) =>
        {
            let (name, (major, minor)) = (&card.name, card.capability);
            let needs = voxasr_backend_cuda::backend::needs(voxasr_model::Precision::Fp8);
            Some(Cannot {
                reason: format!(
                    "{name} is compute capability {major}.{minor}, and {needs}; it is not a card this project tests"
                ),
                refusal: format!(
                    "--precision fp8 on {name}, compute capability {major}.{minor}: {needs}; leave --precision out or give --precision fp16"
                ),
            })
        }
        _ => None,
    }
}

/// The cuda backend's precision for the server's `p`.
fn cuda_precision(p: Precision) -> voxasr_model::Precision {
    match p {
        Precision::Fp8 => voxasr_model::Precision::Fp8,
        Precision::Fp16 => voxasr_model::Precision::Fp16,
    }
}

fn cannot(chosen: &Chosen, precision: Precision) -> Option<Cannot> {
    match chosen {
        Chosen::Cuda { card, .. } => cuda_cannot(precision, card),
        #[cfg(feature = "fake")]
        Chosen::Fake(FakeDevice { fp8, .. }) => (precision == Precision::Fp8 && !fp8).then(|| Cannot {
            reason: "this fake backend stands for one without FP8".into(),
            refusal: "--precision fp8 with a fake backend that stands for one without FP8; leave --precision out or give --precision fp16".into(),
        }),
    }
}

/// The encoder precision a start runs, and what it came from.
#[derive(Debug, Clone, PartialEq)]
struct Running {
    /// None for `--precision auto`.
    asked: Option<Precision>,
    /// The manifest's.
    package: Option<voxasr_model::Precision>,
    running: Precision,
    /// Why auto runs another precision than the package's.
    instead: Option<String>,
    /// Where a release's FP8 scales came from.
    scales: Option<calibrate::Scales>,
}

/// An explicit precision as asked, never changed, and refused where `chosen`
/// does not run it; under auto the package's own, or fp16 where
/// `chosen` does not run that, and refused where it runs neither or the
/// manifest names none.
fn precision(
    asked: Option<Precision>,
    package: Option<voxasr_model::Precision>,
    chosen: &Chosen,
) -> Result<Running, Error> {
    let running = |running, instead| Running {
        asked,
        package,
        running,
        instead,
        scales: None,
    };
    if let Some(p) = asked {
        return match cannot(chosen, p) {
            Some(c) => Err(Error::Options(c.refusal)),
            None => Ok(running(p, None)),
        };
    }
    let own = Precision::from(package.ok_or_else(|| {
        Error::Options(format!(
            "{} names no precision, the package's own that --precision auto runs: start with --precision fp8 or --precision fp16",
            voxasr_model::MANIFEST
        ))
    })?);
    match (cannot(chosen, own), cannot(chosen, Precision::Fp16)) {
        (None, _) => Ok(running(own, None)),
        (Some(c), None) => Ok(running(Precision::Fp16, Some(c.reason))),
        (Some(c), Some(fp16)) => Err(Error::Options(format!(
            "the package's precision is {own}, as {} names it, and {}; nor does fp16 run: {}",
            voxasr_model::MANIFEST,
            c.reason,
            fp16.reason
        ))),
    }
}

/// A release folder's name for its clients: `<repository>@<commit>` where it
/// holds the record of a fetch of these very files, else its last
/// component. Never its path: clients are sent it in the model info.
fn folder_name(dir: &Path, hashes: &release::cache::Hashes) -> String {
    let record = std::fs::read(dir.join(hub::RECORD))
        .ok()
        .and_then(|b| serde_json::from_slice::<hub::Record>(&b).ok());
    match record {
        Some(r)
            if r.files.len() == hashes.0.len()
                && r.files
                    .iter()
                    .all(|(f, c)| hashes.0.get(f) == Some(&c.sha256)) =>
        {
            format!("{}@{}", r.repository, r.commit)
        }
        _ => dir
            .file_name()
            .map_or_else(|| "release".into(), |n| n.to_string_lossy().into_owned()),
    }
}

/// Why `--precision auto` runs a release in fp16.
const NO_SCALES: &str = "no FP8 activation scales are known for this release";

/// Why `--precision auto` runs a release in fp16 where its architecture's
/// FP8 is not its default.
const NOT_AUTO_FP8: &str = "this release's architecture runs fp16 under auto: its FP8 is more than 0.3 points over fp16 in some languages; --precision fp8 runs it in FP8";

/// A release's precision: FP8 only with its
/// activation scales, which auto then runs where `chosen` does; else fp16,
/// and an explicit FP8 refused. `scales` is Err with why there are none.
fn release_precision(
    asked: Option<Precision>,
    scales: Result<(), &str>,
    chosen: &Chosen,
) -> Result<Running, Error> {
    let running = |running, instead| Running {
        asked,
        package: None,
        running,
        instead,
        scales: None,
    };
    match (asked, scales) {
        (Some(Precision::Fp8), Err(why)) => Err(Error::Options(format!(
            "--precision fp8 on a release runs only with its FP8 activation scales: {why}; leave --precision out or give --precision fp16"
        ))),
        (Some(p), _) => match cannot(chosen, p) {
            Some(c) => Err(Error::Options(c.refusal)),
            None => Ok(running(p, None)),
        },
        (None, Err(why)) => Ok(running(Precision::Fp16, Some(why.into()))),
        (None, Ok(())) => match cannot(chosen, Precision::Fp8) {
            None => Ok(running(Precision::Fp8, None)),
            Some(c) => Ok(running(Precision::Fp16, Some(c.reason))),
        },
    }
}

/// What a start serves: a model, from a package or a release.
pub(crate) struct Loaded {
    pub(crate) model: voxasr_model::Model,
    /// What the model's id comes from: the manifest's bytes, or the release's
    /// file hashes.
    id: Vec<u8>,
    /// The package's `model`, or the release's name or folder.
    name: String,
    pub(crate) from: Origin,
}

pub(crate) enum Origin {
    Package(Box<Package>),
    /// The release's runtime file in the precision running.
    Release(PathBuf),
}

/// Where the model comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    Dir(PathBuf),
    /// Fetched into the cache and checked against its manifest.
    Url(String),
    /// A Hugging Face repository's release, fetched into the cache.
    Release(hub::Repo),
}

impl Source {
    /// A model maker's release, by name or folder, rather than a package: a
    /// folder holding config.json and no manifest.json is a release.
    fn is_release(&self) -> bool {
        match self {
            Self::Url(_) => false,
            Self::Release(_) => true,
            Self::Dir(dir) => {
                !dir.join(voxasr_model::MANIFEST).is_file() && dir.join(release::CONFIG).is_file()
            }
        }
    }

    fn shown(&self) -> String {
        match self {
            Self::Dir(dir) => dir.display().to_string(),
            Self::Url(url) => url.clone(),
            Self::Release(repo) => repo.to_string(),
        }
    }

    /// A URL; else `<owner>/<name>[@<revision>]` in Hugging Face's grammar;
    /// else a folder, which `./`, `../` or `/` makes of any name.
    pub fn parse(s: &str) -> Self {
        if s.contains("://") {
            Self::Url(s.to_owned())
        } else if let Some(repo) = hub::Repo::parse(s) {
            Self::Release(repo)
        } else {
            Self::Dir(s.into())
        }
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    /// `/v2/listen`'s turns.
    pub turns: TurnOptions,
    pub model: Source,
    /// Fetched packages and the cuda backend's compiled kernels: the cache
    /// volume.
    pub cache: PathBuf,
    /// FP8 calibration's audio, which must hold every file (the image's);
    /// None fetches it into `<cache>/datasets`.
    pub calibration_audio: Option<PathBuf>,
    /// Lookaheads to load, the first the default; empty loads 160 ms where
    /// the model lists it, else the release's default, alone.
    pub lookaheads: Vec<u32>,
    /// The most streams open at once; none sizes them from the card by the
    /// tick rule (`admission::Budget`'s rule).
    pub max_streams: Option<usize>,
    /// Admit by the tick rule as well as the slots; off, by the slots alone,
    /// for measuring the most streams a card holds, with voxasr-load at
    /// rising stream counts.
    pub tick_rule: bool,
    /// The cores the process may use, which the tick rule's host part
    /// divides by.
    pub cores: usize,
    /// The state slabs' rows beyond the streams, as a share of them, so the
    /// layout finds a packed block for each run. None is the
    /// backend's own: a quarter where the engine packs, none for a backend
    /// that steps rows by index, which refuses a share above 0.
    pub spare_rows: Option<f64>,
    pub listen: SocketAddr,
    /// Riva's gRPC API; `None` turns it off.
    pub grpc: Option<SocketAddr>,
    /// The encoder's precision; None is `--precision auto`, the package's
    /// own.
    pub precision: Option<Precision>,
    /// Certificate chain and key, PEM, for `wss://`.
    pub tls: Option<(PathBuf, PathBuf)>,
    /// Keys a client must present; empty accepts any.
    pub api_keys: Vec<String>,
    /// The card the cuda backend runs on; `Server::bind` reads it.
    pub device: Device,
    pub tick: Duration,
    /// A stream with no audio or message for this long is closed, and a
    /// file upload that sends nothing for this long is refused.
    pub idle_timeout: Duration,
    /// After a SIGTERM, how long new connects and files are still taken,
    /// readiness failing, before the drain (`Server::drain`'s lame-duck period).
    pub lame_duck: Duration,
    /// After the lame-duck period, how long live streams carry on before they
    /// are closed.
    pub drain_timeout: Duration,
    /// An utterance longer than this goes out as several finals.
    pub segment: Duration,
    /// The least silence a client may ask to end an utterance with, per
    /// lookahead. The endpointer counts blank labels, which fall between the
    /// pieces of one word too, so a shorter stop splits words across finals.
    /// None takes the default floors, a lookahead they do not name the
    /// larger either side (`floors::floor`).
    pub min_endpointing: Option<Floors>,
    /// The windows an endpoint's final waits for the next token, per
    /// lookahead; 0 holds none (`floors::Holds`).
    pub word_hold: Holds,
    /// How long to wait for another server's startup on the same cache.
    pub cache_lock_timeout: Duration,
    /// The most runs and state rows one step takes; the rest wait a tick.
    /// Rows: the engine's default, and on the cuda backend the range table's
    /// last top, which is also the most it takes.
    pub max_step_runs: usize,
    pub max_step_rows: Option<usize>,
    /// The largest file `POST /v1/audio/transcriptions` takes, in bytes.
    pub max_file_bytes: usize,
    /// Every stream's language, a locale the release's prompt dictionary gives,
    /// matched as `voxasr_engine::prompts::Prompts::id` matches; None for the
    /// release's default. Refused on a release without language prompts.
    pub language: Option<String>,
    /// `/v2/listen?isolate=true`'s isolator.
    pub isolator: isolator::IsolatorOptions,
}

/// `/v2/listen`'s turns.
#[derive(Debug, Clone)]
pub struct TurnOptions {
    /// A pause this long (the detector's silence while no token has come)
    /// makes the stream due for scoring.
    pub pause: Duration,
    /// While the pause lasts, due again this often.
    pub rescore: Duration,
    /// With no audio, message or ping for this long, a stream closes 1011.
    pub idle_timeout: Duration,
    pub scorer: Scorer,
    /// What the pause counts on; `/v2` is refused without one.
    pub vad: Option<Vad>,
    /// The level gate on the detector's speech state; off when `None`.
    pub gate: Option<voxasr_engine::voice::GateRule>,
}

impl Default for TurnOptions {
    fn default() -> Self {
        Self {
            pause: Duration::from_millis(160),
            rescore: Duration::from_millis(320),
            idle_timeout: Duration::from_secs(60),
            scorer: Scorer::Silence,
            vad: None,
            gate: None,
        }
    }
}

/// What says how likely a turn is over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scorer {
    /// 0 always: a turn ends at `eot_timeout_ms`.
    Silence,
    /// Smart Turn v3.2, `model` being `smart-turn-v3.2-gpu.onnx`: on VoxASR's
    /// kernels on the card the backend runs on; beside the fake backend, on
    /// ONNX Runtime's CPU provider from `ort_dylib`.
    SmartTurn {
        model: PathBuf,
        #[cfg(feature = "fake")]
        ort_dylib: Option<PathBuf>,
    },
    /// Half the pause in seconds, for tests.
    #[cfg(feature = "fake")]
    FakePause,
    /// No turn is over, and its warm-up recorded, for tests.
    #[cfg(feature = "fake")]
    Scripted(fake::Warming),
}

/// The voice detector a `/v2` pause counts on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vad {
    /// Silero VAD v6.2.3, `model` being its `silero_vad.onnx`: on VoxASR's
    /// kernels on the card the backend runs on; beside the fake backend, on
    /// ONNX Runtime's CPU provider from `ort_dylib`.
    Silero {
        model: PathBuf,
        #[cfg(feature = "fake")]
        ort_dylib: Option<PathBuf>,
    },
    /// Speech in every frame that is not digital silence, for tests.
    #[cfg(feature = "fake")]
    Level,
    /// Hears no speech, and its warm-up recorded, for tests.
    #[cfg(feature = "fake")]
    Scripted(fake::Warming),
}

/// What streams need, once the engine runs.
struct Serving {
    handle: Handle,
    /// One record per loaded lookahead, each protocol's `Setup` made from it
    /// at connect.
    lookaheads: BTreeMap<u32, Lookahead>,
    /// The model's lookaheads, loaded or not, which a client's names one of.
    served: Vec<u32>,
    default_ms: u32,
    /// Files run in the largest loaded lookahead.
    file_ms: u32,
    /// What Deepgram's model info is made from.
    package: PackageId,
    segment_s: f64,
    /// How many streams the engine takes, and why.
    sizing: Sizing,
    /// The release's language prompts, which each stream's language is looked
    /// up in by `voxasr_engine::prompts::Prompts::id`; None without them.
    prompts: Option<Arc<voxasr_engine::prompts::Prompts>>,
    /// The server's prompt, which a stream without a language takes.
    prompt: Option<u32>,
}

/// A loaded lookahead.
struct Lookahead {
    ms: u32,
    text: Arc<Text>,
    timeline: Timeline,
    /// Its endpointing floor (`floors::floor`), in ms.
    floor_ms: u32,
    /// The windows an endpoint's final waits for the next token
    /// (`floors::Holds`); 0 holds none.
    word_hold_windows: usize,
}

/// The package a server runs: its manifest's SHA-256 in hex, and its model.
struct PackageId {
    sha256: String,
    model: String,
}

/// What every handler shares.
struct State {
    serving: OnceLock<Serving>,
    /// SHA-256 of each accepted key.
    keys: Vec<[u8; 32]>,
    metrics: Arc<Metrics>,
    /// The engine runs, its engines warm, and no drain has begun.
    ready: AtomicBool,
    /// Set when draining streams must close.
    close_all: watch::Sender<bool>,
    sessions: AtomicUsize,
    ended: Notify,
    idle_timeout: Duration,
    turns: TurnOptions,
    max_file_bytes: usize,
}

/// A live session of a protocol, counted until dropped.
struct Live(Arc<State>, &'static str);

impl Live {
    fn new(state: Arc<State>, protocol: &'static str) -> Self {
        state.sessions.fetch_add(1, Ordering::SeqCst);
        state.metrics.session(protocol, 1);
        Self(state, protocol)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.0.metrics.session(self.1, -1);
        if self.0.sessions.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.0.ended.notify_waiters();
        }
    }
}

pub struct Server {
    addr: SocketAddr,
    state: Arc<State>,
    lame_duck: Duration,
    drain_timeout: Duration,
    stop_http: oneshot::Sender<()>,
    http: tokio::task::JoinHandle<std::io::Result<()>>,
    grpc: Option<Grpc>,
    stop_engine: Arc<AtomicBool>,
    engine: Option<JoinHandle<()>>,
}

/// Riva's gRPC listener: where it listens, and
/// its stop.
struct Grpc {
    addr: SocketAddr,
    stop: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<Result<(), tonic::transport::Error>>,
}

/// Listening, the engine not yet running: `/health` answers, and `/ready`
/// and connects wait for `ready`.
pub struct Starting {
    addr: SocketAddr,
    state: Arc<State>,
    lame_duck: Duration,
    drain_timeout: Duration,
    stop_http: oneshot::Sender<()>,
    http: tokio::task::JoinHandle<std::io::Result<()>>,
    grpc: Option<Grpc>,
    stop_engine: Arc<AtomicBool>,
    startup: tokio::task::JoinHandle<Result<JoinHandle<()>, Error>>,
    /// Start-up's stop, set by `stop` or when this is dropped, a ready
    /// server's included: nothing reads it once start-up has ended.
    stopping: StopOnDrop,
    stage: Arc<AtomicU8>,
}

/// How a start-up stopped before ready.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stopped {
    /// Every stage stopped at a point between its steps, and a backend built
    /// was dropped.
    Clean,
    /// A stage was still running at the bound and was left to the exit.
    Abandoned,
}

/// What `Starting::ready_or_stop` came to.
pub enum Start {
    Ready(Server),
    Stopped(Stopped),
}

/// Start-up's stages, for the stop's bound and its log lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Stage {
    Lock,
    Fetch,
    Load,
    Engine,
}

impl Stage {
    fn set(self, at: &AtomicU8) {
        at.store(self as u8, Ordering::SeqCst);
    }

    fn of(at: &AtomicU8) -> Self {
        match at.load(Ordering::SeqCst) {
            0 => Self::Lock,
            1 => Self::Fetch,
            2 => Self::Load,
            _ => Self::Engine,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Lock => "the cache lock",
            Self::Fetch => "the fetch",
            Self::Load => "opening the model",
            Self::Engine => "the engine",
        }
    }
}

/// How long a stop during a fetch waits for it: a stop ends a fetch within a
/// second, and a read that never returns holds no card.
const FETCH_STOP: Duration = Duration::from_millis(500);

/// `Err(Error::Stopped)` once `stop` is set: a point between start-up's steps.
fn going_on(stop: &AtomicBool) -> Result<(), Error> {
    match stop.load(Ordering::SeqCst) {
        true => Err(Error::Stopped),
        false => Ok(()),
    }
}

/// What the server needs of a backend beyond the engine's trait.
trait Served: Backend + Sized {
    /// Run every engine once, where building the backend has not.
    fn warm(&mut self) -> Result<(), Error>;
    /// Frames greedy search emitted at its symbol limit, so far.
    fn saturated(&self) -> u64;
    /// Group `group`'s step at each of `rows`, copies included, before any
    /// stream runs.
    fn curve(&mut self, group: usize, rows: &[usize]) -> Result<Vec<Duration>, Error>;
}

/// The steps a curve's point is the median of.
const CURVE_RUNS: usize = 5;

impl Served for CudaBackend {
    /// `CudaBackend::new` runs every bucket's graph once as it captures it.
    fn warm(&mut self) -> Result<(), Error> {
        Ok(())
    }

    fn saturated(&self) -> u64 {
        self.saturated
    }

    fn curve(&mut self, group: usize, rows: &[usize]) -> Result<Vec<Duration>, Error> {
        rows.iter()
            .map(|&r| {
                self.step_ms(group, r, CURVE_RUNS)
                    .map(|ms| Duration::from_secs_f64(ms / 1e3))
                    .map_err(|e| {
                        Error::Options(format!("timing group {group}'s step at {r} rows: {e}"))
                    })
            })
            .collect()
    }
}

#[cfg(feature = "fake")]
struct FakeServed(voxasr_engine::fake::Fake, FakeDevice);

#[cfg(feature = "fake")]
impl Drop for FakeServed {
    fn drop(&mut self) {
        if let Some(w) = &self.1.built {
            w.record("backend dropped", &[]);
        }
    }
}

#[cfg(feature = "fake")]
impl Backend for FakeServed {
    fn spec(&self) -> &voxasr_engine::backend::BackendSpec {
        self.0.spec()
    }

    fn step(
        &mut self,
        group: usize,
        runs: &[voxasr_engine::layout::Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), voxasr_engine::backend::BackendError> {
        self.0.step(group, runs, prompts, features, tokens)
    }
}

#[cfg(feature = "fake")]
impl Served for FakeServed {
    fn warm(&mut self) -> Result<(), Error> {
        std::thread::sleep(self.1.warm_up);
        Ok(())
    }

    fn saturated(&self) -> u64 {
        0
    }

    fn curve(&mut self, _group: usize, rows: &[usize]) -> Result<Vec<Duration>, Error> {
        let (step, row) = (self.1.step_cost, self.1.row_cost);
        Ok(rows
            .iter()
            .map(|&r| step + row * u32::try_from(r).unwrap_or(u32::MAX))
            .collect())
    }
}

impl Server {
    /// `bind`, then `ready`.
    pub async fn start(options: Options) -> Result<Self, Error> {
        Self::bind(options).await?.ready().await
    }

    /// Listen at once, then fetch and open the package, build the engine and
    /// warm it in the background.
    pub async fn bind(options: Options) -> Result<Starting, Error> {
        // Before the package, which can take a minute to fetch, read and check.
        let Choice { chosen, why } = choose(&options, voxasr_backend_cuda::backend::card)?;
        let backend = chosen.name();
        tracing::info!(backend, why, "the backend");
        // Without --lookahead the loaded one is the model's, known once it
        // is read, so startup checks it.
        floors_and_holds(&options)?;
        let tls = match &options.tls {
            Some((cert, key)) => Some(tls::config(cert, key)?),
            None => None,
        };
        let (close_all, _) = watch::channel(false);
        let state = Arc::new(State {
            serving: OnceLock::new(),
            keys: options
                .api_keys
                .iter()
                .map(|k| Sha256::digest(k.as_bytes()).into())
                .collect(),
            metrics: Arc::new(Metrics::new()),
            ready: AtomicBool::new(false),
            close_all,
            sessions: AtomicUsize::new(0),
            ended: Notify::new(),
            idle_timeout: options.idle_timeout,
            max_file_bytes: options.max_file_bytes,
            turns: options.turns.clone(),
        });
        state.metrics.backend(backend);
        let app = Router::new()
            .route("/v1/listen", get(deepgram::listen))
            .route("/v2/listen", get(flux::listen))
            .route("/v1/realtime", get(openai::realtime))
            .route(
                "/v1/audio/transcriptions",
                post(openai::file::transcriptions).layer(DefaultBodyLimit::max(
                    options
                        .max_file_bytes
                        .saturating_add(openai::file::FIELDS_BYTES),
                )),
            )
            .route("/health", get(|| async { "ok" }))
            .route("/ready", get(ready))
            .route("/metrics", get(metrics_text))
            .with_state(state.clone());
        let tcp = tokio::net::TcpListener::bind(options.listen).await?;
        let addr = tcp.local_addr()?;
        let (stop_http, stopped) = oneshot::channel::<()>();
        let shutdown = async move {
            let _ = stopped.await;
        };
        let grpc = match options.grpc {
            Some(at) => Some(grpc(at, tls.clone(), state.clone(), options.max_file_bytes).await?),
            None => None,
        };
        let http = match tls {
            Some(config) => tokio::spawn(
                axum::serve(tls::Listener::new(tcp, config), app)
                    .with_graceful_shutdown(shutdown)
                    .into_future(),
            ),
            None => tokio::spawn(
                axum::serve(tcp, app)
                    .with_graceful_shutdown(shutdown)
                    .into_future(),
            ),
        };
        let stop_engine = Arc::new(AtomicBool::new(false));
        let (lame_duck, drain_timeout) = (options.lame_duck, options.drain_timeout);
        let stopping = StopOnDrop(Arc::new(AtomicBool::new(false)));
        let stage = Arc::new(AtomicU8::new(Stage::Lock as u8));
        let startup = tokio::spawn(startup(
            options,
            chosen,
            state.clone(),
            stop_engine.clone(),
            Stopping {
                stop: stopping.0.clone(),
                stage: stage.clone(),
            },
        ));
        Ok(Starting {
            addr,
            state,
            lame_duck,
            drain_timeout,
            stop_http,
            http,
            grpc,
            stop_engine,
            startup,
            stopping,
            stage,
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Where Riva's gRPC API listens, when it does.
    pub fn grpc_addr(&self) -> Option<SocketAddr> {
        self.grpc.as_ref().map(|g| g.addr)
    }

    /// How many streams the server takes, and why (`sizing`).
    pub fn sizing(&self) -> &Sizing {
        &self
            .state
            .serving
            .get()
            .expect("a ready server is serving")
            .sizing
    }

    /// A SIGTERM's drain: readiness fails at
    /// once, and for the lame-duck period connects and files are still taken
    /// and served, since a load balancer sends to the server until its health
    /// check sees readiness fail. Then connects are refused, live streams carry
    /// on for the drain timeout, and each is closed as its protocol closes
    /// normally. Returns once every stream has ended, or a grace period after
    /// the closes, and the engine has stopped.
    pub async fn drain(mut self) {
        let s = &self.state;
        s.ready.store(false, Ordering::SeqCst);
        if !self.lame_duck.is_zero() {
            tracing::info!(
                seconds = self.lame_duck.as_secs_f64(),
                "lame duck: not ready, connects still taken"
            );
            tokio::time::sleep(self.lame_duck).await;
        }
        if let Some(serving) = s.serving.get() {
            serving.handle.drain();
        }
        tracing::info!(streams = s.sessions.load(Ordering::SeqCst), "draining");
        if !self.wait_sessions(self.drain_timeout).await {
            let _ = s.close_all.send(true);
            if !self.wait_sessions(GRACE).await {
                tracing::warn!(
                    streams = s.sessions.load(Ordering::SeqCst),
                    "streams still open after their close"
                );
            }
        }
        let _ = self.stop_http.send(());
        if tokio::time::timeout(GRACE, &mut self.http).await.is_err() {
            self.http.abort();
        }
        if let Some(mut g) = self.grpc.take() {
            let _ = g.stop.send(());
            if tokio::time::timeout(GRACE, &mut g.task).await.is_err() {
                g.task.abort();
            }
        }
        self.stop_engine.store(true, Ordering::SeqCst);
        if let Some(engine) = self.engine.take() {
            let _ = tokio::task::spawn_blocking(move || engine.join()).await;
        }
    }

    /// Whether every session ended within `limit`.
    async fn wait_sessions(&self, limit: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            let ended = self.state.ended.notified();
            if self.state.sessions.load(Ordering::SeqCst) == 0 {
                return true;
            }
            if tokio::time::timeout_at(deadline, ended).await.is_err() {
                return self.state.sessions.load(Ordering::SeqCst) == 0;
            }
        }
    }
}

impl Starting {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Where Riva's gRPC API listens, when it does.
    pub fn grpc_addr(&self) -> Option<SocketAddr> {
        self.grpc.as_ref().map(|g| g.addr)
    }

    /// Once the engine runs with every engine warm; `/ready` answers 200 from
    /// then on.
    pub async fn ready(mut self) -> Result<Server, Error> {
        let started = (&mut self.startup).await;
        self.started(started)
    }

    /// `ready`, unless `signal` comes first: then start-up stops as `stop`
    /// stops it, with `bound`.
    pub async fn ready_or_stop(
        mut self,
        signal: impl Future<Output = ()>,
        bound: Duration,
    ) -> Result<Start, Error> {
        tokio::select! {
            biased;
            started = &mut self.startup => self.started(started).map(Start::Ready),
            () = signal => Ok(Start::Stopped(self.stop(bound).await)),
        }
    }

    /// A stop before ready: each stage stops at its next point
    /// between steps, and a backend built is dropped. A stage still running
    /// at `bound` (a fetch's own, if shorter) is abandoned, and said to be.
    pub async fn stop(mut self, bound: Duration) -> Stopped {
        let t0 = Instant::now();
        self.stopping.0.store(true, Ordering::SeqCst);
        let stage = Stage::of(&self.stage);
        tracing::info!(stage = stage.name(), "stopping start-up");
        let bound = match stage {
            Stage::Fetch => bound.min(FETCH_STOP),
            _ => bound,
        };
        let deadline = tokio::time::Instant::now() + bound;
        let ended = match tokio::time::timeout_at(deadline, &mut self.startup).await {
            Err(_) => false,
            // Start-up ended before the stop reached it: its engine runs.
            Ok(Ok(Ok(engine))) => {
                self.stop_engine.store(true, Ordering::SeqCst);
                let joined = tokio::task::spawn_blocking(move || engine.join());
                tokio::time::timeout_at(deadline, joined).await.is_ok()
            }
            Ok(_) => true,
        };
        self.http.abort();
        if let Some(g) = &self.grpc {
            g.task.abort();
        }
        let seconds = t0.elapsed().as_secs_f64();
        match ended {
            true => {
                tracing::info!(seconds, "start-up stopped");
                Stopped::Clean
            }
            false => {
                tracing::warn!(
                    stage = Stage::of(&self.stage).name(),
                    seconds,
                    bound_s = bound.as_secs_f64(),
                    "start-up abandoned: a stage did not stop within the bound"
                );
                Stopped::Abandoned
            }
        }
    }

    fn started(
        self,
        started: Result<Result<JoinHandle<()>, Error>, tokio::task::JoinError>,
    ) -> Result<Server, Error> {
        let engine = match started {
            Ok(Ok(engine)) => engine,
            Ok(Err(e)) => {
                self.http.abort();
                if let Some(g) = &self.grpc {
                    g.task.abort();
                }
                return Err(e);
            }
            Err(e) => {
                self.http.abort();
                if let Some(g) = &self.grpc {
                    g.task.abort();
                }
                return Err(Error::Options(format!("startup: {e}")));
            }
        };
        self.state.ready.store(true, Ordering::SeqCst);
        Ok(Server {
            addr: self.addr,
            state: self.state,
            lame_duck: self.lame_duck,
            drain_timeout: self.drain_timeout,
            stop_http: self.stop_http,
            http: self.http,
            grpc: self.grpc,
            stop_engine: self.stop_engine,
            engine: Some(engine),
        })
    }
}

/// Riva's gRPC API on `at`, over TLS with the
/// HTTP port's certificate when it has one.
async fn grpc(
    at: SocketAddr,
    tls: Option<Arc<rustls::ServerConfig>>,
    state: Arc<State>,
    max_file_bytes: usize,
) -> Result<Grpc, Error> {
    use voxasr_riva::asr::riva_speech_recognition_server::RivaSpeechRecognitionServer;
    let tcp = tokio::net::TcpListener::bind(at).await?;
    let addr = tcp.local_addr()?;
    // A Recognize request carries its whole file.
    let service = RivaSpeechRecognitionServer::new(riva::Riva(state))
        .max_decoding_message_size(max_file_bytes.saturating_add(openai::file::FIELDS_BYTES));
    let (stop, stopped) = oneshot::channel::<()>();
    let shutdown = async move {
        let _ = stopped.await;
    };
    let router = tonic::transport::Server::builder().add_service(service);
    let task = match tls {
        Some(config) => {
            // gRPC is HTTP/2, which a TLS client asks for by ALPN.
            let mut config = (*config).clone();
            config.alpn_protocols = vec![b"h2".to_vec()];
            let listener = tls::Listener::new(tcp, Arc::new(config));
            let incoming = futures_util::stream::unfold(listener, |mut l| async move {
                let (io, _) = axum::serve::Listener::accept(&mut l).await;
                Some((Ok::<_, std::io::Error>(tls::Grpc(io)), l))
            });
            tokio::spawn(router.serve_with_incoming_shutdown(incoming, shutdown))
        }
        None => {
            let incoming = futures_util::stream::unfold(tcp, |tcp| async move {
                loop {
                    match tcp.accept().await {
                        Ok((io, _)) => return Some((Ok::<_, std::io::Error>(io), tcp)),
                        // Out of file descriptors and the like: back off.
                        Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
                    }
                }
            });
            tokio::spawn(router.serve_with_incoming_shutdown(incoming, shutdown))
        }
    };
    Ok(Grpc { addr, stop, task })
}

/// Holds `<cache>/.lock` until dropped, waiting while another server holds
/// it: servers sharing a cache fetch and build into it one at a time, and
/// the later ones then find what the first left there.
fn lock_cache(
    cache: &std::path::Path,
    timeout: Duration,
    stop: &AtomicBool,
) -> Result<std::fs::File, Error> {
    let at = cache.join(".lock");
    let io = |e: std::io::Error| Error::Options(format!("{}: {e}", at.display()));
    std::fs::create_dir_all(cache).map_err(io)?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&at)
        .map_err(io)?;
    let t0 = Instant::now();
    let mut said = Duration::ZERO;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => {}
            Err(std::fs::TryLockError::Error(e)) => return Err(io(e)),
        }
        going_on(stop)?;
        let waited = t0.elapsed();
        if waited >= timeout {
            return Err(Error::Options(format!(
                "{}: another server's startup on this cache still holds it after {} s",
                at.display(),
                timeout.as_secs()
            )));
        }
        if waited >= said {
            tracing::info!(
                lock = %at.display(),
                waited_s = waited.as_secs(),
                timeout_s = timeout.as_secs(),
                "waiting for another server's startup on the cache"
            );
            said = waited + LOCK_NOTICE;
        }
        std::thread::sleep(LOCK_POLL);
    }
}

/// Sets its flag when dropped.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// How often a server waiting on the cache lock tries it, and says so.
const LOCK_POLL: Duration = Duration::from_millis(250);
const LOCK_NOTICE: Duration = Duration::from_secs(30);

/// Start-up's stop and the stage it is in.
#[derive(Clone)]
struct Stopping {
    stop: Arc<AtomicBool>,
    stage: Arc<AtomicU8>,
}

/// The package, its setups and a running, warm engine, each step timed.
async fn startup(
    options: Options,
    chosen: Chosen,
    state: Arc<State>,
    stop: Arc<AtomicBool>,
    stopping: Stopping,
) -> Result<JoinHandle<()>, Error> {
    let t0 = Instant::now();
    // The cache is written by a fetch and by the cuda backend's kernel compiles.
    let writes_cache = matches!(options.model, Source::Url(_) | Source::Release(_))
        || matches!(chosen, Chosen::Cuda { .. })
        || (options.isolator.streams > 0 && options.isolator.weights.is_none());
    let lock = match writes_cache {
        true => {
            let (cache, timeout) = (options.cache.clone(), options.cache_lock_timeout);
            let stop = stopping.stop.clone();
            Some(
                tokio::task::spawn_blocking(move || lock_cache(&cache, timeout, &stop))
                    .await
                    .map_err(|e| Error::Options(format!("cache lock: {e}")))??,
            )
        }
        false => None,
    };
    let release = options.model.is_release();
    let (asked, picked) = (options.precision, chosen.clone());
    let (loaded, running) = match (&options.model, release) {
        (Source::Release(_), _) | (Source::Dir(_), true) => {
            let (source, cache) = (options.model.clone(), options.cache.clone());
            let (audio, at) = (options.calibration_audio.clone(), stopping.clone());
            tokio::task::spawn_blocking(move || {
                let stop = &*at.stop;
                Stage::Fetch.set(&at.stage);
                let files = release_files(&source, &cache, stop)?;
                going_on(stop)?;
                Stage::Load.set(&at.stage);
                let loaded = release_loaded(files, &cache, asked, &picked, audio, stop)?;
                going_on(stop)?;
                Ok::<_, Error>(loaded)
            })
            .await
            .map_err(|e| Error::Options(format!("open: {e}")))??
        }
        (source, _) => {
            let dir = match source {
                Source::Url(url) => {
                    let (url, cache, at) = (url.clone(), options.cache.clone(), stopping.clone());
                    Stage::Fetch.set(&at.stage);
                    let dir = tokio::task::spawn_blocking(move || {
                        fetch::Fetcher::native()?.package(&url, &cache, &at.stop)
                    })
                    .await
                    .map_err(|e| Error::Options(format!("fetch: {e}")))??;
                    going_on(&stopping.stop)?;
                    dir
                }
                Source::Dir(dir) if dir.is_dir() && !dir.join(voxasr_model::MANIFEST).exists() => {
                    return Err(Error::Options(format!(
                        "--model {}: neither a package, which holds {}, nor a release, which holds {}",
                        dir.display(),
                        voxasr_model::MANIFEST,
                        release::CONFIG
                    )));
                }
                Source::Dir(dir) => dir.clone(),
                Source::Release(_) => unreachable!("matched above"),
            };
            // A package lists 160 ms, which a start without --lookahead loads.
            let lookaheads = match options.lookaheads.is_empty() {
                true => vec![DEFAULT_LOOKAHEAD_MS],
                false => options.lookaheads.clone(),
            };
            Stage::Load.set(&stopping.stage);
            let loaded = tokio::task::spawn_blocking(move || {
                package_loaded(&dir, &lookaheads, asked, &picked)
            })
            .await
            .map_err(|e| Error::Options(format!("open: {e}")))??;
            going_on(&stopping.stop)?;
            loaded
        }
    };
    let (asked, package_precision) = (
        running.asked.map_or("auto", Precision::name),
        running
            .package
            .map_or("none", voxasr_model::Precision::name),
    );
    let precision_running = running.running.name();
    state
        .metrics
        .precision(asked, package_precision, precision_running);
    if let Some(calibrate::Scales::Calibrated { seconds, .. }) = &running.scales {
        state
            .metrics
            .startup("calibration", Duration::from_secs_f64(*seconds));
    }
    match (&running.instead, release, &running.scales) {
        (None, true, Some(from)) => tracing::info!(
            asked,
            running = precision_running,
            scales = from.shown(),
            "the encoder's precision"
        ),
        (None, _, _) => tracing::info!(
            asked,
            package = package_precision,
            running = precision_running,
            "the encoder's precision"
        ),
        (Some(why), true, _) => tracing::info!(
            asked,
            running = precision_running,
            why,
            "the encoder's precision"
        ),
        (Some(why), false, _) => tracing::warn!(
            asked,
            package = package_precision,
            running = precision_running,
            why,
            "the encoder runs fp16, not the package's precision"
        ),
    }
    state.metrics.startup("package", t0.elapsed());
    tracing::info!(
        model = %loaded.name,
        from = %options.model.shown(),
        seconds = t0.elapsed().as_secs_f64(),
        "model ready"
    );
    let mut options = options;
    options.lookaheads = chosen_lookaheads(&options.lookaheads, &loaded.model);
    let prompt =
        language_prompt(options.language.as_deref(), &loaded.model).map_err(Error::Options)?;
    let lookaheads = lookahead_records(&options, &loaded.model)?;
    let mut served: Vec<u32> = loaded
        .model
        .lookaheads
        .iter()
        .map(|l| l.lookahead_ms)
        .collect();
    served.sort_unstable();
    let default_ms = options.lookaheads[0];
    let file_ms = options
        .lookaheads
        .iter()
        .copied()
        .max()
        .unwrap_or(default_ms);
    let package = PackageId {
        sha256: Sha256::digest(&loaded.id)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
        model: loaded.name.clone(),
    };
    let prompts = loaded.model.prompt.clone().map(Arc::new);
    if options.isolator.streams > 0 {
        let (isolator, cache, at) = (
            options.isolator.clone(),
            options.cache.clone(),
            stopping.clone(),
        );
        Stage::Fetch.set(&at.stage);
        let path = tokio::task::spawn_blocking(move || {
            isolator::weights(&isolator, &cache, hub::Hub::from_env, &at.stop)
        })
        .await
        .map_err(|e| Error::Isolator(format!("the weights: {e}")))??;
        going_on(&stopping.stop)?;
        options.isolator.weights = Some(path);
    }
    Stage::Engine.set(&stopping.stage);
    let (handle, sizing, engine) = spawn_engine(
        &options,
        &chosen,
        loaded,
        running.running,
        state.metrics.clone(),
        stop,
        stopping.stop,
    )
    .await?;
    if let Some(&(lookahead_ms, capacity, file_cost)) =
        handle.admission().costs().iter().find(|c| c.0 == file_ms)
    {
        tracing::info!(
            lookahead_ms,
            file_cost,
            capacity,
            "files run in this lookahead, each counting as file_cost of its capacity in live streams"
        );
    }
    let _ = state.serving.set(Serving {
        handle,
        lookaheads,
        served,
        default_ms,
        file_ms,
        package,
        segment_s: options.segment.as_secs_f64(),
        sizing,
        prompts,
        prompt,
    });
    tracing::info!(seconds = t0.elapsed().as_secs_f64(), "engine running");
    drop(lock);
    Ok(engine)
}

/// The package in `dir`, its precision and the files its backend opens checked.
fn package_loaded(
    dir: &Path,
    lookaheads: &[u32],
    asked: Option<Precision>,
    chosen: &Chosen,
) -> Result<(Loaded, Running), Error> {
    let mut package = Package::open(dir)?;
    let running = precision(asked, package.manifest.precision, chosen)?;
    let t = Instant::now();
    let names = check(&mut package, chosen, lookaheads, running.running)?;
    let bytes: u64 = names
        .iter()
        .filter_map(|n| package.manifest.files.get(n))
        .map(|e| e.bytes)
        .sum();
    tracing::info!(
        files = names.len(),
        bytes,
        seconds = t.elapsed().as_secs_f64(),
        "the backend's package files checked"
    );
    let id = std::fs::read(dir.join(voxasr_model::MANIFEST))?;
    let loaded = Loaded {
        model: package.model(),
        id,
        name: package.manifest.model.clone(),
        from: Origin::Package(Box::new(package)),
    };
    Ok((loaded, running))
}

/// The release in `dir`, which `hashes` keys, read against what `chosen`
/// is built for; its runtime file in the precision running converted into
/// `cache` unless found there.
fn release_loaded(
    files: ReleaseFiles,
    cache: &Path,
    asked: Option<Precision>,
    chosen: &Chosen,
    audio: Option<PathBuf>,
    stop: &AtomicBool,
) -> Result<(Loaded, Running), Error> {
    let ReleaseFiles { dir, hashes, name } = files;
    let dir = dir.as_path();
    let refuse = |e: release::ReleaseError| Error::Options(format!("--model {name}: {e}"));
    let opened = release::Release::open(dir, &built_for(chosen)).map_err(refuse)?;
    let found = release_scales(
        &opened, dir, &hashes, cache, asked, chosen, audio, stop, None,
    );
    let mut running = release_precision(
        asked,
        found.as_ref().map(drop).map_err(String::as_str),
        chosen,
    )?;
    let scales = match (running.running, found) {
        (Precision::Fp8, Ok((s, from))) => {
            running.scales = Some(from);
            Some(s)
        }
        _ => None,
    };
    let t = Instant::now();
    let (path, made) = release::cache::runtime_file(
        cache,
        dir,
        &opened,
        &hashes,
        cuda_precision(running.running),
        scales.as_ref(),
    )
    .map_err(refuse)?;
    tracing::info!(
        file = %path.display(),
        made = match made {
            release::cache::Made::Converted => "converted",
            release::cache::Made::Found => "found",
        },
        seconds = t.elapsed().as_secs_f64(),
        "the runtime file"
    );
    let id = serde_json::to_vec(&hashes.0).expect("a map of strings serialises");
    let loaded = Loaded {
        model: opened.model,
        id,
        name,
        from: Origin::Release(path),
    };
    Ok((loaded, running))
}

/// What `chosen` reads a release against.
fn built_for(chosen: &Chosen) -> release::Built {
    match chosen {
        Chosen::Cuda { .. } => voxasr_backend_cuda::backend::BUILT_FOR,
        #[cfg(feature = "fake")]
        Chosen::Fake(_) => voxasr_model::synthetic::BUILT,
    }
}

/// A release's FP8 scales and where they came from, or why there are none:
/// none under auto where its architecture runs fp16; else the table's; else,
/// unless fp16 is asked or `chosen` runs no FP8, a scales file's or a
/// calibration's.
#[allow(clippy::too_many_arguments)]
fn release_scales(
    opened: &release::Release,
    dir: &Path,
    hashes: &release::cache::Hashes,
    cache: &Path,
    asked: Option<Precision>,
    chosen: &Chosen,
    audio: Option<PathBuf>,
    stop: &AtomicBool,
    keep: Option<&Path>,
) -> Result<(release::weights::ActivationScales, calibrate::Scales), String> {
    if asked.is_none() && !release::auto_runs_fp8(opened.architecture) {
        return Err(NOT_AUTO_FP8.to_owned());
    }
    let sha = hashes.0.get(release::WEIGHTS).cloned().unwrap_or_default();
    if let Some(s) = release::weights::known_scales(&sha) {
        return Ok((s, calibrate::Scales::Table));
    }
    // The fp16 runtime file calibration's backend runs, as a start in fp16 makes it.
    let fp16 = || {
        release::cache::runtime_file(
            cache,
            dir,
            opened,
            hashes,
            voxasr_model::Precision::Fp16,
            None,
        )
        .map(|(path, _)| path)
        .map_err(|e| e.to_string())
    };
    match (asked, cannot(chosen, Precision::Fp8)) {
        (Some(Precision::Fp16), _) => Err(NO_SCALES.to_owned()),
        (_, Some(c)) => Err(c.reason),
        _ => calibrate::scales(
            cache,
            &sha,
            &calibration_audio(
                chosen,
                audio,
                voxasr_model::calibration::Kind::of(opened.model.prompt.is_some()),
            ),
            calibration_maxima(chosen, &opened.model, Box::new(fp16)),
            stop,
            keep,
        )
        .map_err(|why| format!("calibration did not run: {why}")),
    }
}

/// A release's files: their folder, each one's SHA-256, and the name a
/// client is told.
struct ReleaseFiles {
    dir: PathBuf,
    hashes: release::cache::Hashes,
    name: String,
}

/// A release's files, fetched into `cache` or in their folder.
fn release_files(source: &Source, cache: &Path, stop: &AtomicBool) -> Result<ReleaseFiles, Error> {
    match source {
        Source::Release(repo) => {
            let fetched = hub::Hub::from_env()?.fetch(repo, cache, stop)?;
            let hashes = release::cache::Hashes(
                fetched
                    .record
                    .files
                    .iter()
                    .map(|(f, c)| (f.clone(), c.sha256.clone()))
                    .collect(),
            );
            let name = format!("{}@{}", fetched.record.repository, fetched.record.commit);
            Ok(ReleaseFiles {
                dir: fetched.dir,
                hashes,
                name,
            })
        }
        Source::Dir(dir) => {
            let t = Instant::now();
            let hashes = release::cache::hash_folder(dir)
                .map_err(|e| Error::Options(format!("--model {}: {e}", dir.display())))?;
            tracing::info!(
                dir = %dir.display(),
                seconds = t.elapsed().as_secs_f64(),
                "the release's files hashed"
            );
            let name = folder_name(dir, &hashes);
            Ok(ReleaseFiles {
                dir: dir.clone(),
                hashes,
                name,
            })
        }
        Source::Url(url) => Err(Error::Options(format!(
            "--model {url}: a package's URL, not a release"
        ))),
    }
}

/// `voxasr calibrate`: the release's FP8
/// scales into `cache`, as its first start makes them; where they are.
pub fn calibrate(
    model: &Source,
    cache: &Path,
    calibration_audio: Option<PathBuf>,
    device: Device,
    lock_timeout: Duration,
    maxima: Option<&Path>,
) -> Result<String, Error> {
    if !model.is_release() {
        return Err(Error::Options(format!(
            "--model {}: voxasr calibrate takes a release, and this is {}",
            model.shown(),
            match model {
                Source::Dir(d) if !d.join(voxasr_model::MANIFEST).is_file() => {
                    format!("no release: it holds no {}", release::CONFIG)
                }
                _ => "a package, whose FP8 scales are its own".into(),
            }
        )));
    }
    let chosen = match device {
        #[cfg(feature = "fake")]
        Device::Fake(fake) => Chosen::Fake(fake),
        Device::Cuda(cuda) => {
            let card = usable(cuda.device, voxasr_backend_cuda::backend::card).map_err(|why| {
                Error::Options(format!("calibration runs on the cuda backend: {why}"))
            })?;
            on_card(cuda, card)?.chosen
        }
    };
    let stop = AtomicBool::new(false);
    let _lock = lock_cache(cache, lock_timeout, &stop)?;
    let ReleaseFiles { dir, hashes, name } = release_files(model, cache, &stop)?;
    let opened = release::Release::open(&dir, &built_for(&chosen))
        .map_err(|e| Error::Options(format!("--model {name}: {e}")))?;
    let (_, from) = release_scales(
        &opened,
        &dir,
        &hashes,
        cache,
        Some(Precision::Fp8),
        &chosen,
        calibration_audio,
        &stop,
        maxima,
    )
    .map_err(|why| Error::Options(format!("--model {name}: {why}")))?;
    tracing::info!(model = %name, scales = from.shown(), "FP8 scales");
    Ok(from.shown())
}

/// The audio `chosen` calibrates on: the recordings `kind`'s windows name,
/// or the fake backend's own.
fn calibration_audio(
    chosen: &Chosen,
    given: Option<PathBuf>,
    kind: voxasr_model::calibration::Kind,
) -> calibrate::Audio {
    match chosen {
        #[cfg(feature = "fake")]
        Chosen::Fake(_) => calibrate::Audio {
            kind,
            given,
            wanted: fake::calibration_audio(),
            archives: Vec::new(),
        },
        _ => calibrate::Audio {
            kind,
            given,
            wanted: datasets::wanted(kind),
            archives: datasets::archives(kind).to_vec(),
        },
    }
}

/// How `chosen` takes each role's maximum on the calibration audio: the
/// cuda backend on the release's fp16 runtime file, which `fp16` makes,
/// with calibration's readings, at each lookahead in turn.
fn calibration_maxima<'a>(
    chosen: &Chosen,
    model: &'a voxasr_model::Model,
    fp16: Box<dyn FnOnce() -> Result<PathBuf, String> + 'a>,
) -> calibrate::Reader<'a> {
    match chosen {
        #[cfg(feature = "fake")]
        Chosen::Fake(_) => {
            drop(fp16);
            Box::new(move |dir, stop| {
                let mut out = calibrate::Maxima::default();
                for l in &model.lookaheads {
                    let backend = fake::scripted(model, 2, 2, &[l.lookahead_ms]);
                    out.merge(calibrate::lookahead_maxima(
                        model,
                        l.lookahead_ms,
                        &fake::calibration_windows(),
                        dir,
                        backend,
                        stop,
                    )?);
                }
                Ok(out)
            })
        }
        Chosen::Cuda {
            device,
            cuda_include,
            cubin_cache,
            ..
        } => {
            let (device, cuda_include, cubin_cache) =
                (*device, cuda_include.clone(), cubin_cache.clone());
            Box::new(move |dir, stop| {
                let file = fp16()?;
                let layers = model.encoder.cache_last_channel[0];
                let mut out = calibrate::Maxima::default();
                let kind = voxasr_model::calibration::Kind::of(model.prompt.is_some());
                for l in &model.lookaheads {
                    if stop.load(Ordering::SeqCst) {
                        return Err("stopped: the server is shutting down".into());
                    }
                    let windows = voxasr_model::calibration::windows(kind, l.lookahead_ms)
                        .ok_or_else(|| {
                            format!("no calibration windows at {} ms", l.lookahead_ms)
                        })?;
                    let runtime =
                        voxasr_model::runtime::Runtime::open(&file).map_err(|e| e.to_string())?;
                    let options = CudaOptions {
                        rows: Some(3),
                        tick: Duration::from_millis(20),
                        max_span: 3,
                        lookaheads: vec![l.lookahead_ms],
                        precision: voxasr_model::Precision::Fp16,
                        device,
                        cuda_include: cuda_include.clone(),
                        cubin_cache: cubin_cache.clone(),
                        max_step_rows: None,
                        buckets: Vec::new(),
                        margins: false,
                        instrument: true,
                    };
                    let t0 = Instant::now();
                    let backend =
                        CudaBackend::with(model, runtime, &options).map_err(|e| e.to_string())?;
                    let maxima = calibrate::lookahead_maxima(
                        model,
                        l.lookahead_ms,
                        windows,
                        dir,
                        backend,
                        stop,
                    )?;
                    let all = voxasr_model::calibration::of_roles(maxima.all, l.right, layers)?;
                    let by_audio = maxima
                        .by_audio
                        .into_iter()
                        .map(|(a, mut m)| {
                            m.retain(|k, _| all.contains_key(k));
                            (a, m)
                        })
                        .collect();
                    out.merge(calibrate::Maxima { all, by_audio });
                    tracing::info!(
                        lookahead_ms = l.lookahead_ms,
                        windows = windows.len(),
                        seconds = t0.elapsed().as_secs_f64(),
                        "a lookahead's maxima read"
                    );
                }
                Ok(out)
            })
        }
    }
}

/// How long closed streams get to send their last messages.
const GRACE: Duration = Duration::from_secs(10);

/// A start without `--lookahead` loads it where the model lists it.
const DEFAULT_LOOKAHEAD_MS: u32 = 160;

/// The prompt every stream takes: `language`'s, else the release's default;
/// None for a release without prompts, where `language` is refused. A locale is
/// matched as `voxasr_engine::prompts::Prompts::id` matches.
fn language_prompt(
    language: Option<&str>,
    model: &voxasr_model::Model,
) -> Result<Option<u32>, String> {
    match (&model.prompt, language) {
        (None, None) => Ok(None),
        (None, Some(l)) => Err(format!(
            "--language {l}: the model has no language prompts, so it takes no language"
        )),
        (Some(p), None) => Ok(Some(p.default)),
        (Some(p), Some(l)) => p.id(l).map(Some).ok_or_else(|| {
            format!("--language {l}: the model's prompt dictionary gives no prompt for it")
        }),
    }
}

/// The lookaheads a start loads: those `asked`, else 160 ms where `model`
/// lists it, else the release's default.
fn chosen_lookaheads(asked: &[u32], model: &voxasr_model::Model) -> Vec<u32> {
    if !asked.is_empty() {
        return asked.to_vec();
    }
    let listed = |ms: u32| model.lookahead(ms).is_some();
    let default = match (listed(DEFAULT_LOOKAHEAD_MS), model.default_lookahead_ms) {
        (true, _) | (false, None) => DEFAULT_LOOKAHEAD_MS,
        (false, Some(ms)) => ms,
    };
    vec![default]
}

/// Each of `options.lookaheads` has its endpointing floor and its word hold.
fn floors_and_holds(options: &Options) -> Result<(), Error> {
    for &ms in &options.lookaheads {
        floors::floor(options.min_endpointing.as_ref(), ms).ok_or_else(|| {
            Error::Options(format!(
                "no endpointing floor for the {ms} ms lookahead: give --min-endpointing-ms {ms}:<ms>, or one number for every lookahead"
            ))
        })?;
    }
    for &ms in &options.lookaheads {
        options.word_hold.of(ms).ok_or_else(|| {
            Error::Options(format!(
                "no word hold for the {ms} ms lookahead: give --word-hold-windows {ms}:<windows>, or one number for every lookahead"
            ))
        })?;
    }
    Ok(())
}

/// One record per loaded lookahead of `model`, each with its floor and hold;
/// refused where `model` lacks one, naming the model's, or where one has no
/// floor or hold.
fn lookahead_records(
    options: &Options,
    model: &voxasr_model::Model,
) -> Result<BTreeMap<u32, Lookahead>, Error> {
    let text = Arc::new(model.text());
    let mut records = BTreeMap::new();
    for &ms in &options.lookaheads {
        let look = model.lookahead(ms).ok_or_else(|| {
            let mut has: Vec<u32> = model.lookaheads.iter().map(|l| l.lookahead_ms).collect();
            has.sort_unstable();
            Error::Options(format!(
                "--lookahead {ms}: the model runs the {} ms lookaheads, any of them",
                and_list(&has)
            ))
        })?;
        records.insert(
            ms,
            Lookahead {
                ms,
                text: text.clone(),
                timeline: Timeline::new(look.framing(), model.features.hop_length),
                floor_ms: 0,
                word_hold_windows: 0,
            },
        );
    }
    floors_and_holds(options)?;
    for (&ms, l) in &mut records {
        let floor = floors::floor(options.min_endpointing.as_ref(), ms).unwrap_or_default();
        l.floor_ms = u32::try_from(floor.as_millis()).unwrap_or(u32::MAX);
        l.word_hold_windows = options.word_hold.of(ms).unwrap_or_default();
    }
    Ok(records)
}

/// `set` as prose: "80, 160 and 560".
fn and_list(set: &[u32]) -> String {
    let ms: Vec<String> = set.iter().map(u32::to_string).collect();
    match ms.split_last() {
        None => "no".into(),
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
    }
}

/// A step this long holds every stream for five ticks.
const SLOW_STEP: Duration = Duration::from_millis(100);

async fn ready(axum::extract::State(s): axum::extract::State<Arc<State>>) -> impl IntoResponse {
    if s.ready.load(Ordering::SeqCst) {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready")
    }
}

async fn metrics_text(
    axum::extract::State(s): axum::extract::State<Arc<State>>,
) -> impl IntoResponse {
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        s.metrics.text(),
    )
}

/// One lookahead of the package as `Results` and `Metadata` name it: the
/// model name a client asks for it by, the start of the manifest's SHA-256,
/// the package's model, and a UUID made of the two.
fn model(package: &PackageId, ms: u32) -> Model {
    let name = format!("voxasr-{ms}");
    let hex: String = Sha256::digest(format!("{} {name}", package.sha256))
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Model {
        uuid: format!(
            "{}-{}-{}-{}-{}",
            &hex[0..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..32]
        ),
        info: ModelInfo {
            name,
            version: package.sha256[..12].to_owned(),
            arch: package.model.clone(),
        },
    }
}

/// The global allocator the voxasr binary sets by the build's features:
/// "jemalloc", the default, or "system" without it.
pub fn allocator() -> &'static str {
    if cfg!(feature = "jemalloc") {
        "jemalloc"
    } else {
        "system"
    }
}

/// The state rows `max_streams` streams take: a spare share of their rows,
/// rounded up, and two rows for the engine's own use.
pub(crate) fn state_rows(max_streams: usize, spare_rows: f64) -> usize {
    max_streams
        + (max_streams as f64 * spare_rows).ceil() as usize
        + voxasr_backend_cuda::backend::ENGINE_ROWS
}

/// The spare share of state rows a backend holds: the share asked for, or a
/// quarter where none is. The cuda backend steps rows by index, so the engine
/// never moves a row to a spare one: it holds
/// none, and a share above 0 is refused.
fn spare_rows(chosen: &Chosen, asked: Option<f64>) -> Result<f64, Error> {
    match (chosen, asked) {
        (Chosen::Cuda { .. }, Some(share)) if share > 0.0 => Err(Error::Options(format!(
            "--spare-rows {share} on the cuda backend: it steps rows by index, so no row ever moves to a spare one and the slab holds a row a stream and two more; leave --spare-rows out"
        ))),
        (Chosen::Cuda { .. }, _) => Ok(0.0),
        #[cfg(feature = "fake")]
        (Chosen::Fake(_), share) => Ok(share.unwrap_or(0.25)),
    }
}

/// The state slabs' rows and the most a run spans: a run holds at most the
/// streams, so the spares widen the slabs alone, and the per-step buffers
/// keep to the span.
pub(crate) fn backend_rows(max_streams: usize, spare_rows: f64) -> (usize, usize) {
    (
        state_rows(max_streams, spare_rows),
        state_rows(max_streams, 0.0),
    )
}

/// The most streams whose state rows fit in `fit` rows.
pub(crate) fn streams_that_fit(fit: usize, spare_rows: f64) -> usize {
    let rows = |n: usize| state_rows(n, spare_rows);
    let own = voxasr_backend_cuda::backend::ENGINE_ROWS;
    let mut most = (fit.saturating_sub(own) as f64 / (1.0 + spare_rows)) as usize;
    while rows(most + 1) <= fit {
        most += 1;
    }
    while most > 0 && rows(most) > fit {
        most -= 1;
    }
    most
}

/// What `options` start on, `read` giving a CUDA device's card, and why:
/// the cuda backend on a card it runs on, and no such card a refusal naming
/// why. An option the backend refuses on
/// that card is refused.
fn choose(
    options: &Options,
    read: impl FnOnce(usize) -> Result<Card, voxasr_backend_cuda::backend::Error>,
) -> Result<Choice, Error> {
    let choice = match options.device.clone() {
        #[cfg(feature = "fake")]
        Device::Fake(fake) => Choice {
            chosen: Chosen::Fake(fake),
            why: "the fake backend".into(),
        },
        Device::Cuda(cuda) => {
            let card = usable(cuda.device, read).map_err(|why| {
                Error::Options(format!("no card the cuda backend runs on: {why}"))
            })?;
            on_card(cuda, card)?
        }
    };
    spare_rows(&choice.chosen, options.spare_rows)?;
    if let Some(c) = options.precision.and_then(|p| cannot(&choice.chosen, p)) {
        return Err(Error::Options(c.refusal));
    }
    Ok(choice)
}

/// CUDA device `device`'s card where the cuda backend runs on it: the driver
/// reads it, supports CUDA 13.0 or newer, and the card's compute capability
/// is at or above the fp16 kernels' floor. Why not, in the driver's or the
/// backend's words.
fn usable(
    device: usize,
    read: impl FnOnce(usize) -> Result<Card, voxasr_backend_cuda::backend::Error>,
) -> Result<Card, String> {
    use voxasr_backend_cuda::backend::{DRIVER_FLOOR, cuda_version};
    let card = read(device).map_err(|e| e.to_string())?;
    if card.driver < DRIVER_FLOOR {
        return Err(format!(
            "{}'s NVIDIA driver supports CUDA {}, and the cuda backend's CUDA 13 libraries need a driver at CUDA {} or newer",
            card.name,
            cuda_version(card.driver),
            cuda_version(DRIVER_FLOOR)
        ));
    }
    voxasr_backend_cuda::backend::served(card, voxasr_model::Precision::Fp16)
        .map_err(|e| e.to_string())
}

/// The cuda backend on `card`.
fn on_card(cuda: Cuda, card: Card) -> Result<Choice, Error> {
    let Cuda {
        device,
        cuda_include,
        cubin_cache,
    } = cuda;
    let cuda_include = cuda_include.ok_or_else(|| {
        Error::Options(
            "--cuda-include or VOXASR_CUDA_INCLUDE: the CUDA headers the cuda backend's kernels compile with".into(),
        )
    })?;
    let why = format!(
        "{}, compute capability {}.{}, CUDA device {device}, its driver at CUDA {}",
        card.name,
        card.capability.0,
        card.capability.1,
        voxasr_backend_cuda::backend::cuda_version(card.driver)
    );
    Ok(Choice {
        chosen: Chosen::Cuda {
            device,
            cuda_include,
            cubin_cache,
            card,
        },
        why,
    })
}

/// The cuda backend's start-up failure in the server's own flags, `given`
/// the `--max-streams` given. It holds no spare rows.
fn cuda_startup_error(e: voxasr_backend_cuda::backend::Error, given: Option<usize>) -> Error {
    use voxasr_backend_cuda::backend::{Error as Cuda, RESERVE};
    let reserve = RESERVE >> 30;
    match &e {
        Cuda::Rows { rows, fit, .. } => Error::Options(match given {
            Some(n) => format!(
                "{e}: --max-streams {n} asks for {rows} state rows, and the rows alone fit to --max-streams {}; the weights, step buffers and graphs need room too",
                streams_that_fit(*fit, 0.0)
            ),
            None => format!(
                "{e}: the card's memory less its {reserve} GiB reserve holds no stream at the build bound; the rows alone fit to {} streams, and --max-streams starts with fewer",
                streams_that_fit(*fit, 0.0)
            ),
        }),
        Cuda::Lookahead { runs, .. } => Error::Options(format!(
            "{e}: --lookahead of {} ms, any of them",
            and_list(runs)
        )),
        Cuda::NoRoom { loaded, .. } => {
            let ms: Vec<String> = loaded.iter().map(|(ms, _)| ms.to_string()).collect();
            let fewer = match given {
                Some(_) => "a smaller --max-streams".to_owned(),
                None => format!(
                    "--max-streams under the build bound, whose rows ran past the card's {reserve} GiB reserve"
                ),
            };
            let start = match ms.is_empty() {
                true => fewer,
                false => format!("--lookahead {} or {fewer}", ms.join(",")),
            };
            Error::Options(format!("{e}: start with {start}"))
        }
        Cuda::Card { .. } => Error::Options(format!("{e}; give --precision fp16")),
        Cuda::StepRows { most, .. } => {
            Error::Options(format!("{e}: --max-step-rows {most} at most"))
        }
        _ => Error::Options(e.to_string()),
    }
}

/// The lookaheads a backend loads, in its groups' order: the model's.
fn loaded(model: &voxasr_model::Model, wanted: &[u32]) -> Vec<u32> {
    model
        .lookaheads
        .iter()
        .map(|l| l.lookahead_ms)
        .filter(|ms| wanted.is_empty() || wanted.contains(ms))
        .collect()
}

/// Checks the package files a start on `chosen` at `lookaheads` in
/// `precision` reads: those its backend opens, by the backend's own
/// account, and only those. The files checked.
fn check(
    package: &mut Package,
    chosen: &Chosen,
    #[cfg_attr(
        not(feature = "fake"),
        expect(
            unused_variables,
            reason = "the cuda backend's one runtime file holds every lookahead"
        )
    )]
    lookaheads: &[u32],
    precision: Precision,
) -> Result<Vec<String>, Error> {
    Ok(match chosen {
        Chosen::Cuda { .. } => {
            voxasr_backend_cuda::backend::check(package, cuda_precision(precision))
                .map_err(|e| Error::Options(e.to_string()))?
                .into_iter()
                .collect()
        }
        #[cfg(feature = "fake")]
        Chosen::Fake(_) => {
            let names = fake::files(package, lookaheads);
            package.check(names.iter().map(String::as_str))?;
            names
        }
    })
}

/// The engine on its own thread, built there; its handle and how its
/// streams were sized once it runs.
async fn spawn_engine(
    options: &Options,
    chosen: &Chosen,
    loaded: Loaded,
    running: Precision,
    metrics: Arc<Metrics>,
    stop: Arc<AtomicBool>,
    stopping: Arc<AtomicBool>,
) -> Result<(Handle, Sizing, JoinHandle<()>), Error> {
    let (tx, rx) = oneshot::channel::<Result<(Handle, Sizing), Error>>();
    let spare = spare_rows(chosen, options.spare_rows)?;
    let (options, chosen) = (options.clone(), chosen.clone());
    let thread = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let model = &loaded.model;
            let mut config = Config::new(model.features(), model.filterbank.clone(), model.text());
            config.prompt = language_prompt(options.language.as_deref(), model)
                .expect("checked once the model was read");
            let given = options.max_streams;
            config.max_step_runs = options.max_step_runs;
            if let Some(rows) = options.max_step_rows {
                config.max_step_rows = rows;
            }
            config.tick = options.tick;
            let lookaheads = self::loaded(model, &options.lookaheads);
            let t0 = Instant::now();
            let turns = match going_on(&stopping).and_then(|()| turn_models(&options, &chosen)) {
                Ok(t) => t,
                Err(e) => return drop(tx.send(Err(e))),
            };
            let isolating = match going_on(&stopping)
                .and_then(|()| start_isolator(&options, &chosen, &metrics))
            {
                Ok(i) => i,
                Err(e) => return drop(tx.send(Err(e))),
            };
            if let Err(e) = going_on(&stopping) {
                return drop(tx.send(Err(e)));
            }
            tracing::info!(backend = chosen.name(), "building the backend");
            let at = Loop {
                options: &options,
                lookaheads: &lookaheads,
                metrics: &metrics,
                stop: &stop,
                stopping: &stopping,
            };
            match &chosen {
                Chosen::Cuda {
                    device,
                    cuda_include,
                    cubin_cache,
                    ..
                } => {
                    let precision = cuda_precision(running);
                    let asked = given.map(|n| backend_rows(n, spare));
                    let cuda = CudaOptions {
                        rows: asked.map(|(rows, _)| rows),
                        tick: options.tick,
                        max_span: asked.map_or(usize::MAX, |(_, span)| span),
                        lookaheads: options.lookaheads.clone(),
                        precision,
                        device: *device,
                        cuda_include: cuda_include.clone(),
                        cubin_cache: cubin_cache.clone(),
                        max_step_rows: options.max_step_rows,
                        buckets: Vec::new(),
                        margins: false,
                        instrument: false,
                    };
                    let backend = match &loaded.from {
                        Origin::Package(package) => CudaBackend::new(package, &cuda),
                        Origin::Release(file) => voxasr_model::runtime::Runtime::open(file)
                            .map_err(|e| voxasr_backend_cuda::backend::Error::Start(e.to_string()))
                            .and_then(|runtime| CudaBackend::with(model, runtime, &cuda)),
                    };
                    metrics.startup("engines", t0.elapsed());
                    match backend {
                        Ok(b) if stopping.load(Ordering::SeqCst) => dropped(b, tx),
                        Ok(b) => {
                            // A step past the backend's most rows has no graph: it waits a tick.
                            config.max_step_rows = b.spec().max_span;
                            metrics.state_rows(b.spec().rows);
                            let streams = streams_that_fit(b.spec().rows, 0.0);
                            let built = match (given, b.bound) {
                                (Some(n), _) => (n, Bound::MaxStreams),
                                (None, Some(CudaBound::Tops)) => (streams, Bound::Tops),
                                (None, _) => (streams, Bound::Memory),
                            };
                            run(config, b, built, turns, isolating, &at, tx)
                        }
                        Err(e) => drop(tx.send(Err(cuda_startup_error(e, given)))),
                    }
                }
                #[cfg(feature = "fake")]
                Chosen::Fake(device) => {
                    let built = match given {
                        Some(n) => (n, Bound::MaxStreams),
                        None => (device.fit, Bound::Memory),
                    };
                    let (rows, max_span) = backend_rows(built.0, spare);
                    metrics.state_rows(rows);
                    if let Some(w) = &device.built {
                        w.record("backend", &[rows]);
                    }
                    std::thread::sleep(device.build);
                    let served =
                        fake::served(&loaded, rows, max_span, &options.lookaheads).map(|b| {
                            match &device.script {
                                Some(s) => {
                                    voxasr_engine::fake::Fake::new(b.spec().clone(), s.clone())
                                }
                                None => b,
                            }
                        });
                    match served {
                        Ok(b) if stopping.load(Ordering::SeqCst) => dropped(b, tx),
                        Ok(b) => run(
                            config,
                            FakeServed(b, device.clone()),
                            built,
                            turns,
                            isolating,
                            &at,
                            tx,
                        ),
                        Err(e) => drop(tx.send(Err(e.into()))),
                    }
                }
            }
        })?;
    let started = rx
        .await
        .map_err(|_| Error::Options("the engine thread ended before it ran".into()));
    match started {
        Ok(Ok((handle, sizing))) => Ok((handle, sizing, thread)),
        // The thread holds the card until it returns, and an exit while it
        // still does can end in a segmentation fault.
        Ok(Err(e)) | Err(e) => {
            let joined = tokio::task::spawn_blocking(move || thread.join()).await;
            if !matches!(joined, Ok(Ok(()))) {
                tracing::error!("the engine thread panicked");
            }
            Err(e)
        }
    }
}

/// The isolator, opened, warmed and its curve timed.
struct Isolating {
    isolator: Box<dyn voxasr_engine::isolate::Isolate>,
    curve: Curve,
}

/// The isolator on the backend's card, warmed, and its time a tick timed at isolated counts up to
/// `--isolator-streams`, before the backend sizes itself on the card's memory left; none at 0. A count whose time
/// with the host's fixed part does not fit the tick is refused, naming the most that fit.
/// `options.isolator.weights` is the checked file by now.
fn start_isolator(
    options: &Options,
    chosen: &Chosen,
    metrics: &Metrics,
) -> Result<Option<Isolating>, Error> {
    let n = options.isolator.streams;
    let Some(weights) = options.isolator.weights.as_deref().filter(|_| n > 0) else {
        return Ok(None);
    };
    let t0 = Instant::now();
    let counts = sizing::isolator_counts(n);
    let failed = |e: String| Error::Isolator(e);
    let (isolator, warmed, times): (Box<dyn voxasr_engine::isolate::Isolate>, _, _) = match chosen {
        Chosen::Cuda { device, .. } => {
            use voxasr_backend_cuda::isolator::{batch, isolate};
            use voxasr_engine::isolate::Isolate;
            let ctx = turn_context(*device)?;
            // SAFETY: this context is the isolator's alone, and it uses every buffer on its one stream, so
            // cudarc's cross-stream events have nothing to order.
            #[allow(unsafe_code)]
            unsafe {
                ctx.disable_event_tracking()
            };
            let mut iso = isolate::Isolator::open(weights, &ctx, isolate::options(), n)
                .map_err(|e| failed(e.to_string()))?;
            let mut sizes: Vec<usize> = (1..=n).map(|k| batch::bucket(k, n)).collect();
            sizes.dedup();
            iso.warm(&sizes).map_err(failed)?;
            let warmed = t0.elapsed();
            let times = iso.curve(&counts).map_err(|e| failed(e.to_string()))?;
            (Box::new(iso), warmed, times)
        }
        #[cfg(feature = "fake")]
        Chosen::Fake(device) => (
            Box::new(device.isolator.isolator(n)),
            t0.elapsed(),
            device.isolator.curve(&counts),
        ),
    };
    let curve = Curve {
        top: n,
        points: counts.into_iter().zip(times).collect(),
    };
    let most = sizing::isolator_most(&curve, sizing::A, options.tick);
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    if most < n {
        return Err(failed(format!(
            "--isolator-streams {n}: its time a tick at {n} streams, {:.2} ms, and the host's {:.2} ms do not fit the {} ms tick; at most {most} fit",
            ms(curve.time(n)),
            ms(sizing::A),
            ms(options.tick),
        )));
    }
    metrics.startup("isolator", t0.elapsed());
    tracing::info!(
        streams = n,
        warm_s = warmed.as_secs_f64(),
        top_ms = ms(curve.time(n)),
        curve = ?curve.points,
        seconds = t0.elapsed().as_secs_f64(),
        "isolator ready"
    );
    Ok(Some(Isolating { isolator, curve }))
}

/// A backend built once start-up was stopped, dropped, and the stop sent.
fn dropped<B>(backend: B, started: oneshot::Sender<Result<(Handle, Sizing), Error>>) {
    drop(backend);
    tracing::info!("the backend dropped: start-up stopped");
    drop(started.send(Err(Error::Stopped)));
}

/// How many streams the engine takes, from `built`, the streams its backend
/// was built for and what set them: with the tick rule, each group's curve
/// is timed and the slots are the rule's count, or `built` where fewer or
/// given.
fn size<B: Served>(
    config: &Config,
    backend: &mut B,
    built: (usize, Bound),
    isolator: Option<&Curve>,
    options: &Options,
    stopping: &AtomicBool,
) -> Result<Sizing, Error> {
    let tick = options.tick;
    if !options.tick_rule {
        return Ok(Sizing {
            streams: built.0,
            bound: built.1,
            tick,
            rule: None,
        });
    }
    let spec = backend.spec().clone();
    let tops = sizing::tops(&spec, config.max_step_rows);
    let mut curves = Vec::new();
    for (g, (group, &top)) in spec.groups.iter().zip(&tops).enumerate() {
        going_on(stopping)?;
        let rows = sizing::curve_rows(top);
        let times = backend.curve(g, &rows)?;
        let points = rows.into_iter().zip(times).collect();
        curves.push((group.lookahead_ms, Curve { top, points }));
    }
    let mut rule = Rule::new(options.cores, curves);
    rule.isolator = isolator.cloned();
    let (streams, bound) = match built.1 {
        Bound::MaxStreams => built,
        _ => sizing::slots(built, &rule.budget(tick), &spec, config.features.hop_length),
    };
    let sizing = Sizing {
        streams,
        bound,
        tick,
        rule: Some(rule),
    };
    if streams == 0 {
        return Err(Error::Options(format!(
            "the tick rule admits no stream: {sizing}; give a longer --tick-ms"
        )));
    }
    Ok(sizing)
}

/// Threads a turn model takes on ONNX Runtime's CPU provider, beside the
/// fake backend.
#[cfg(feature = "fake")]
const TURN_CPU_THREADS: usize = 4;

/// Where the turn models run.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TurnPlace {
    /// VoxASR's kernels on the backend's card, compiled with its CUDA headers
    /// into its cubin cache.
    Card {
        device: usize,
        kernels: voxasr_turn::cuda::Kernels,
    },
    /// ONNX Runtime's CPU provider, beside the fake backend.
    #[cfg(feature = "fake")]
    OrtCpu { threads: usize },
}

impl TurnPlace {
    /// What the start log's `on` names.
    fn name(&self) -> String {
        match self {
            Self::Card { device, .. } => format!("cuda {device}"),
            #[cfg(feature = "fake")]
            Self::OrtCpu { .. } => "onnx runtime cpu".into(),
        }
    }
}

/// A turn model's place: the backend's card, with its headers and cubin
/// cache; beside the fake backend, ONNX Runtime's CPU provider.
fn turn_place(chosen: &Chosen) -> TurnPlace {
    match chosen {
        Chosen::Cuda {
            device,
            cuda_include,
            cubin_cache,
            ..
        } => TurnPlace::Card {
            device: *device,
            kernels: voxasr_turn::cuda::Kernels {
                include: cuda_include.clone(),
                cache: cubin_cache.clone(),
            },
        },
        #[cfg(feature = "fake")]
        Chosen::Fake(_) => TurnPlace::OrtCpu {
            threads: TURN_CPU_THREADS,
        },
    }
}

/// The backend's card's CUDA context, for the turn models' kernels.
fn turn_context(device: usize) -> Result<std::sync::Arc<cudarc::driver::CudaContext>, Error> {
    cudarc::driver::CudaContext::new(device)
        .map_err(|e| Error::Options(format!("the turn models on CUDA device {device}: {e}")))
}

/// ONNX Runtime from `ort_dylib`, for the turn models beside the fake backend.
#[cfg(feature = "fake")]
fn ort_beside_fake(ort_dylib: Option<&PathBuf>, what: &str) -> Result<(), Error> {
    let dylib = ort_dylib.ok_or_else(|| {
        Error::Options(format!(
            "--ort-dylib or ORT_DYLIB_PATH: the ONNX Runtime library, for {what} beside the fake backend"
        ))
    })?;
    voxasr_turn::init(dylib)?;
    Ok(())
}

/// Smart Turn where the backend runs.
fn smart_turn(
    model: &Path,
    #[cfg(feature = "fake")] ort_dylib: Option<&PathBuf>,
    chosen: &Chosen,
) -> Result<Box<dyn voxasr_engine::scorer::Scorer>, Error> {
    let place = turn_place(chosen);
    let refused = |e: voxasr_turn::Error| Error::Options(format!("the smart-turn scorer: {e}"));
    let t0 = Instant::now();
    let scorer: Box<dyn voxasr_engine::scorer::Scorer> = match &place {
        TurnPlace::Card { device, kernels } => Box::new(
            voxasr_turn::cuda::SmartTurn::open(model, turn_context(*device)?, kernels)
                .map_err(refused)?,
        ),
        #[cfg(feature = "fake")]
        TurnPlace::OrtCpu { threads } => {
            ort_beside_fake(ort_dylib, "--turn-scorer smart-turn")?;
            Box::new(
                voxasr_turn::SmartTurn::open(model, voxasr_turn::Device::Cpu { threads: *threads })
                    .map_err(refused)?,
            )
        }
    };
    tracing::info!(
        model = %model.display(),
        on = %place.name(),
        seconds = t0.elapsed().as_secs_f64(),
        "smart-turn scorer ready"
    );
    Ok(scorer)
}

/// Silero where the backend runs.
fn silero(
    model: &Path,
    #[cfg(feature = "fake")] ort_dylib: Option<&PathBuf>,
    chosen: &Chosen,
) -> Result<Box<dyn voxasr_engine::voice::Vad>, Error> {
    let place = turn_place(chosen);
    let refused = |e: voxasr_turn::Error| Error::Options(format!("the voice detector: {e}"));
    let t0 = Instant::now();
    let vad: Box<dyn voxasr_engine::voice::Vad> = match &place {
        TurnPlace::Card { device, kernels } => Box::new(
            voxasr_turn::cuda::Silero::open(model, turn_context(*device)?, kernels)
                .map_err(refused)?,
        ),
        #[cfg(feature = "fake")]
        TurnPlace::OrtCpu { threads } => {
            ort_beside_fake(ort_dylib, "--turn-vad")?;
            Box::new(
                voxasr_turn::Silero::open(model, voxasr_turn::Device::Cpu { threads: *threads })
                    .map_err(refused)?,
            )
        }
    };
    tracing::info!(
        model = %model.display(),
        on = %place.name(),
        seconds = t0.elapsed().as_secs_f64(),
        "voice detector ready"
    );
    Ok(vad)
}

/// The batch sizes the turn models run at before the server is ready: 1, each power of two below the stream
/// limit, and the limit. The first run of all carries most of the cost (seconds on a card); a size not run here
/// costs its first tick a few milliseconds.
fn warm_sizes(max_streams: usize) -> Vec<usize> {
    let mut out: Vec<usize> = std::iter::successors(Some(1usize), |b| b.checked_mul(2))
        .take_while(|&b| b < max_streams)
        .collect();
    out.push(max_streams.max(1));
    out
}

/// The turn models, opened, and the scorer warmed.
struct Turns {
    scorer: Box<dyn voxasr_engine::scorer::Scorer>,
    vad: Option<Box<dyn voxasr_engine::voice::Vad>>,
    /// How long the scorer's warm-up took.
    warmed: Duration,
}

/// The turn models opened and the scorer warmed, before the backend is built,
/// so the card's free memory its slab is sized from leaves out what the
/// scorer holds once warm. The scorer warms at the streams
/// given up to its batch, or its batch where none are; the voice detector
/// warms once the slots are known.
fn turn_models(options: &Options, chosen: &Chosen) -> Result<Turns, Error> {
    let scorer: Box<dyn voxasr_engine::scorer::Scorer> = match &options.turns.scorer {
        Scorer::Silence => Box::new(voxasr_engine::scorer::Silence),
        Scorer::SmartTurn {
            model,
            #[cfg(feature = "fake")]
            ort_dylib,
        } => smart_turn(
            model,
            #[cfg(feature = "fake")]
            ort_dylib.as_ref(),
            chosen,
        )?,
        #[cfg(feature = "fake")]
        Scorer::FakePause => Box::new(voxasr_engine::scorer::ByPause),
        #[cfg(feature = "fake")]
        Scorer::Scripted(w) => Box::new(fake::ScriptedScorer(w.clone())),
    };
    let vad: Option<Box<dyn voxasr_engine::voice::Vad>> = match &options.turns.vad {
        None => None,
        Some(Vad::Silero {
            model,
            #[cfg(feature = "fake")]
            ort_dylib,
        }) => Some(silero(
            model,
            #[cfg(feature = "fake")]
            ort_dylib.as_ref(),
            chosen,
        )?),
        #[cfg(feature = "fake")]
        Some(Vad::Level) => Some(Box::new(voxasr_engine::voice::Level)),
        #[cfg(feature = "fake")]
        Some(Vad::Scripted(w)) => Some(Box::new(fake::ScriptedVad(w.clone()))),
    };
    let batch = voxasr_turn::smart_turn::BATCH;
    let sizes = warm_sizes(options.max_streams.unwrap_or(batch).min(batch));
    let t0 = Instant::now();
    let mut scorer = scorer;
    scorer
        .warm(&sizes)
        .map_err(|e| Error::Options(format!("warming the turn models: {e}")))?;
    tracing::info!(seconds = t0.elapsed().as_secs_f64(), ?sizes, "scorer warm");
    Ok(Turns {
        scorer,
        vad,
        warmed: t0.elapsed(),
    })
}

/// What the engine thread's loop runs with.
struct Loop<'a> {
    options: &'a Options,
    lookaheads: &'a [u32],
    metrics: &'a Metrics,
    stop: &'a AtomicBool,
    /// Start-up's stop, seen between the steps before ready.
    stopping: &'a AtomicBool,
}

fn run<B: Served>(
    mut config: Config,
    mut backend: B,
    built: (usize, Bound),
    turns: Turns,
    isolating: Option<Isolating>,
    at: &Loop,
    started: oneshot::Sender<Result<(Handle, Sizing), Error>>,
) {
    let Loop {
        options,
        lookaheads,
        metrics,
        stop,
        stopping,
    } = *at;
    let t0 = Instant::now();
    if let Err(e) = backend.warm() {
        return drop(started.send(Err(e)));
    }
    metrics.startup("warm_up", t0.elapsed());
    tracing::info!(seconds = t0.elapsed().as_secs_f64(), "engines warm");
    if stopping.load(Ordering::SeqCst) {
        return dropped(backend, started);
    }
    let t0 = Instant::now();
    let curve = isolating.as_ref().map(|i| &i.curve);
    let sizing = match size(&config, &mut backend, built, curve, options, stopping) {
        Ok(s) => s,
        Err(Error::Stopped) => return dropped(backend, started),
        Err(e) => return drop(started.send(Err(e))),
    };
    metrics.startup("curve", t0.elapsed());
    tracing::info!(sizing = %sizing, "streams from the card");
    config.max_streams = sizing.streams;
    config.budget = sizing.rule.as_ref().map(|r| r.budget(options.tick));
    if isolating.is_some() {
        config.isolator_streams = Some(options.isolator.streams);
    }
    let (mut engine, handle) = match Engine::new(config, backend, Arc::new(SystemClock)) {
        Ok(e) => e,
        Err(e) => return drop(started.send(Err(e.into()))),
    };
    if stopping.load(Ordering::SeqCst) {
        return dropped(engine, started);
    }
    let Turns {
        scorer,
        mut vad,
        warmed,
    } = turns;
    let vad_sizes = warm_sizes(sizing.streams);
    let t0 = Instant::now();
    if let Some(Err(e)) = vad.as_mut().map(|v| v.warm(&vad_sizes)) {
        return drop(started.send(Err(Error::Options(format!("warming the turn models: {e}")))));
    }
    if stopping.load(Ordering::SeqCst) {
        return dropped(engine, started);
    }
    metrics.startup("turn_models", warmed + t0.elapsed());
    tracing::info!(
        seconds = t0.elapsed().as_secs_f64(),
        ?vad_sizes,
        "voice detector warm"
    );
    engine.set_scorer(scorer);
    if let Some(v) = vad {
        engine.set_vad(v);
    }
    if let Some(i) = isolating {
        engine.set_isolator(i.isolator);
    }
    engine.set_gate(options.turns.gate);
    let period = options.tick;
    let admission = handle.clone();
    if started.send(Ok((handle, sizing))).is_err() {
        return;
    }
    let mut start = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        let report = engine.tick();
        for st in report.steps.iter().filter(|st| st.took > SLOW_STEP) {
            tracing::warn!(
                group = st.group,
                members = st.members,
                rows = st.rows,
                runs = st.runs,
                copies = st.copies,
                ms = st.took.as_secs_f64() * 1e3,
                "slow step"
            );
        }
        metrics.observe(
            &report,
            lookaheads,
            &admission.admission().open().1,
            engine.backend().saturated(),
        );
        metrics.tick(&report);
        metrics.tick_rule(admission.admission(), lookaheads);
        let now = Instant::now();
        start = next_tick(start, period, now);
        std::thread::sleep(start.saturating_duration_since(now));
    }
}

#[cfg(test)]
mod tests;
