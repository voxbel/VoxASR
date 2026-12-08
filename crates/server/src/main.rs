use std::io::IsTerminal;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Args, Parser, Subcommand, ValueEnum};
use voxasr_server::{
    Cuda, Device, Floors, Holds, Options, Scorer, Server, Source, Start, Stopped, TurnOptions, Vad,
};

#[cfg(feature = "jemalloc")]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[derive(Parser)]
#[command(
    name = "voxasr",
    version,
    propagate_version = true,
    about = "Streaming speech recognition server"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the Deepgram /v1/listen and /v2/listen (Flux), OpenAI Realtime
    /// and file transcription, and NVIDIA Riva gRPC APIs.
    Serve(Box<Serve>),
    /// Calibrate a release's FP8 scales into the cache, as its first start
    /// does, to fill a cache before a deploy.
    Calibrate(Box<Calibrate>),
    /// Write the fake backend's package into a directory.
    #[cfg(feature = "fake")]
    #[command(hide = true)]
    FakePackage { dir: PathBuf },
    /// Fetch FP8 calibration's recordings of both kinds, LibriSpeech's and
    /// FLEURS's, into a directory, as the image build does.
    #[command(hide = true)]
    CalibrationAudio { dir: PathBuf },
}

#[derive(Args)]
struct Calibrate {
    /// The release: a Hugging Face release, `<owner>/<name>[@<revision>]`,
    /// fetched into the cache, or a release's folder.
    #[arg(long, env = "VOXASR_MODEL")]
    model: String,
    /// Where the scales go, with fetched releases and the compiled kernels.
    #[arg(long, env = "VOXASR_CACHE", default_value = "/cache")]
    cache: PathBuf,
    /// FP8 calibration's audio, a directory holding every recording the
    /// release's windows list: LibriSpeech's for the English release,
    /// FLEURS's for one with the language prompt (the image holds both).
    /// Default: <cache>/datasets, fetched from OpenSLR or Hugging Face.
    #[arg(long, env = "VOXASR_CALIBRATION_AUDIO")]
    calibration_audio: Option<PathBuf>,
    /// The card the cuda backend runs on.
    #[arg(long, env = "VOXASR_CUDA_DEVICE", default_value_t = 0)]
    cuda_device: usize,
    /// The CUDA headers NVRTC compiles the cuda backend's kernels with.
    #[arg(long, env = "VOXASR_CUDA_INCLUDE")]
    cuda_include: Option<PathBuf>,
    /// How long to wait for a server's startup on the same cache.
    #[arg(long, env = "VOXASR_CACHE_LOCK_TIMEOUT_S", default_value_t = 3600)]
    cache_lock_timeout_s: u64,
    /// Run on the scripted backend instead of a model.
    #[cfg(feature = "fake")]
    #[arg(long, hide = true)]
    fake: bool,
    /// Each role's maximum, as float32 bits, into this file too: for the
    /// path check on a GPU machine.
    #[arg(long, hide = true)]
    maxima: Option<PathBuf>,
}

impl Calibrate {
    fn run(self) -> Result<(), String> {
        let device = Device::Cuda(Cuda {
            device: self.cuda_device,
            cuda_include: self.cuda_include,
            cubin_cache: self.cache.join("cubins"),
        });
        #[cfg(feature = "fake")]
        let device = match self.fake {
            true => Device::Fake(Default::default()),
            false => device,
        };
        voxasr_server::calibrate(
            &Source::parse(&self.model),
            &self.cache,
            self.calibration_audio,
            device,
            Duration::from_secs(self.cache_lock_timeout_s),
            self.maxima.as_deref(),
        )
        .map(drop)
        .map_err(|e| e.to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum TurnScorer {
    /// No turn is over until its `eot_timeout_ms`.
    Silence,
    /// Smart Turn v3.2, on the backend's card.
    SmartTurn,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Precision {
    /// A package's own, from its manifest; for a release FP8 where its
    /// architecture's FP8 is its default (the English release; not Nemotron
    /// 3.5, which runs fp16 and does not calibrate), its scales from the cache
    /// or its first start's calibration, and fp16 if calibration cannot run;
    /// fp16 where the card cannot run FP8.
    Auto,
    /// FP8 encoders, their other layers in fp16, on a card with FP8 (compute
    /// capability 8.9 or newer): a package's FP8 files, or a release's
    /// weights with its scales, refused with none and no calibration.
    Fp8,
    /// The encoders in fp16, from a package's fp32 files or a release's
    /// weights.
    Fp16,
}

impl Precision {
    /// The precision asked for, None for the package's own.
    fn asked(self) -> Option<voxasr_server::Precision> {
        use voxasr_server::Precision as P;
        match self {
            Self::Auto => None,
            Self::Fp8 => Some(P::Fp8),
            Self::Fp16 => Some(P::Fp16),
        }
    }
}

#[derive(Args)]
struct Serve {
    /// The model: a Hugging Face release, `<owner>/<name>[@<revision>]`,
    /// fetched into the cache; a release's or a package's folder, an
    /// absolute path or one starting with ./ or ../; or a package's https URL.
    #[arg(long, env = "VOXASR_MODEL")]
    model: String,
    /// Fetched packages and releases, releases' runtime files and FP8 scales,
    /// calibration's audio unless --calibration-audio is given, and the cuda
    /// backend's compiled kernels.
    #[arg(long, env = "VOXASR_CACHE", default_value = "/cache")]
    cache: PathBuf,
    /// FP8 calibration's audio, a directory holding every recording the
    /// release's windows list: LibriSpeech's for the English release,
    /// FLEURS's for one with the language prompt (the image holds both).
    /// Default: <cache>/datasets, fetched from OpenSLR or Hugging Face at a
    /// release's first start.
    #[arg(long, env = "VOXASR_CALIBRATION_AUDIO")]
    calibration_audio: Option<PathBuf>,
    /// Lookaheads to load, in ms, any of the model's. The first is what a
    /// stream gets unless it asks with model=voxasr-<ms> or lookahead_ms.
    /// Default: 160 where the model lists it, else the release's
    /// default_num_lookahead_tokens.
    #[arg(long, env = "VOXASR_LOOKAHEAD", value_delimiter = ',')]
    lookahead: Vec<u32>,
    /// Streams open at once, and each lookahead's capacity in live streams. A
    /// running file holds one stream and counts as its speed-up against its
    /// lookahead's capacity (window over tick: 8 at 160 ms, 56 at 1120 ms at a
    /// 20 ms tick), up to the whole capacity. Default: as many as the tick rule
    /// admits on the card. Given, at most this many, and the tick rule still
    /// refuses a stream past its count.
    #[arg(long, env = "VOXASR_MAX_STREAMS")]
    max_streams: Option<usize>,
    /// Admit by the slots alone, with no tick rule: for measuring the most
    /// streams a card holds, with voxasr-load at rising stream counts.
    #[arg(long, env = "VOXASR_NO_TICK_RULE")]
    no_tick_rule: bool,
    /// State rows beyond the streams, as a share of them, a quarter unless
    /// told: with too few, a step's streams scatter over runs and the server
    /// falls behind. The cuda backend steps rows by index and holds none:
    /// with it a share above 0 is refused.
    #[arg(long, env = "VOXASR_SPARE_ROWS", value_parser = share)]
    spare_rows: Option<f64>,
    #[arg(long, env = "VOXASR_HOST", default_value = "0.0.0.0")]
    host: IpAddr,
    #[arg(long, env = "VOXASR_PORT", default_value_t = 8000)]
    port: u16,
    /// Riva's gRPC API, on --host; 0 turns it off. With --tls-cert and
    /// --tls-key, gRPC over TLS.
    #[arg(long, env = "VOXASR_GRPC_PORT", default_value_t = 50051)]
    grpc_port: u16,
    /// PEM certificate chain; with --tls-key, serves wss:// and https://.
    #[arg(long, env = "VOXASR_TLS_CERT", requires = "tls_key")]
    tls_cert: Option<PathBuf>,
    /// PEM private key.
    #[arg(long, env = "VOXASR_TLS_KEY", requires = "tls_cert")]
    tls_key: Option<PathBuf>,
    /// A key clients must present; repeat or separate with commas. Default: any key, or none.
    #[arg(
        long = "api-key",
        env = "VOXASR_API_KEYS",
        value_delimiter = ',',
        hide_env_values = true
    )]
    api_keys: Vec<String>,
    /// The card the cuda backend runs on: one with a driver at CUDA 13.0 or
    /// newer and compute capability 7.5 or newer, else the start is refused.
    #[arg(long, env = "VOXASR_CUDA_DEVICE", default_value_t = 0)]
    cuda_device: usize,
    /// The CUDA headers NVRTC compiles the cuda backend's kernels with.
    #[arg(long, env = "VOXASR_CUDA_INCLUDE")]
    cuda_include: Option<PathBuf>,
    /// The ONNX Runtime 1.31 library, for the turn models beside the fake
    /// backend.
    #[cfg(feature = "fake")]
    #[arg(long, env = "ORT_DYLIB_PATH")]
    ort_dylib: Option<PathBuf>,
    /// The encoder's precision.
    #[arg(long, env = "VOXASR_PRECISION", value_enum, default_value_t = Precision::Auto)]
    precision: Precision,
    #[arg(long, env = "VOXASR_TICK_MS", default_value_t = 20)]
    tick_ms: u64,
    /// The largest file POST /v1/audio/transcriptions takes, in MB
    /// (OpenAI's own upload limit by default); a larger one is refused as it
    /// arrives.
    #[arg(long, env = "VOXASR_MAX_FILE_MB", default_value_t = 25)]
    max_file_mb: usize,
    /// A stream with no audio or message for this long is closed, and a
    /// file upload that sends nothing for this long is refused.
    #[arg(long, env = "VOXASR_IDLE_TIMEOUT_MS", default_value_t = 10_000)]
    idle_timeout_ms: u64,
    /// On /v2/listen, a pause this long (the detector's silence while no token
    /// has come) makes the stream due for scoring.
    #[arg(long, env = "VOXASR_TURN_PAUSE_MS", default_value_t = 160)]
    turn_pause_ms: u64,
    /// While the pause lasts, due again this often.
    #[arg(long, env = "VOXASR_TURN_RESCORE_MS", default_value_t = 320)]
    turn_rescore_ms: u64,
    /// What scores a /v2/listen turn.
    #[arg(long, env = "VOXASR_TURN_SCORER", value_enum, default_value_t = TurnScorer::Silence)]
    turn_scorer: TurnScorer,
    /// smart-turn's model: `smart-turn-v3.2-gpu.onnx`. On the card only that
    /// release runs, checked by its SHA-256.
    #[arg(long, env = "VOXASR_SMART_TURN")]
    smart_turn: Option<PathBuf>,
    /// The voice detector /v2/listen's pause counts on: Silero VAD v6.2.3's
    /// `silero_vad.onnx`. On the card only that release runs, checked by its
    /// SHA-256. Without it /v2/listen is refused.
    #[arg(long, env = "VOXASR_TURN_VAD")]
    turn_vad: Option<PathBuf>,
    /// The level gate on --turn-vad's speech state, `MARGIN_DB/PERCENTILE/WINDOW_MS`:
    /// a frame more than MARGIN_DB under
    /// the PERCENTILE of the last WINDOW_MS of speech counts as silence. Off
    /// unless given.
    #[arg(long, env = "VOXASR_TURN_GATE")]
    turn_gate: Option<String>,
    /// On /v2/listen, a stream with no audio, message or ping for this long
    /// closes 1011.
    #[arg(long, env = "VOXASR_V2_IDLE_TIMEOUT_MS", default_value_t = 60_000)]
    v2_idle_timeout_ms: u64,
    /// On SIGTERM, how long new connects and files are still taken, with
    /// /ready failing, before the drain: longer than a load balancer's health
    /// check takes to drop the server, so it sends nothing to a closed port.
    #[arg(long, env = "VOXASR_LAME_DUCK_MS", default_value_t = 0)]
    lame_duck_ms: u64,
    /// After the lame-duck period, how long live streams carry on before they
    /// are closed.
    #[arg(long, env = "VOXASR_DRAIN_TIMEOUT_MS", default_value_t = 30_000)]
    drain_timeout_ms: u64,
    /// An utterance longer than this goes out as several finals.
    #[arg(long, env = "VOXASR_SEGMENT_MS", default_value_t = 10_000)]
    segment_ms: u64,
    /// The least endpointing a client gets, as <lookahead>:<ms> pairs or one
    /// number for every lookahead; a smaller request is raised to it. The
    /// endpointer counts blank labels, which fall between the pieces of a
    /// word, where Deepgram's endpointing counts silence. Default:
    /// 80:480,160:320,560:400,1120:640, a lookahead it does not name taking
    /// the larger floor either side, or the nearest end's.
    #[arg(long, env = "VOXASR_MIN_ENDPOINTING_MS")]
    min_endpointing_ms: Option<String>,
    /// The windows of audio an endpoint's final waits for the next token, as
    /// <lookahead>:<windows> pairs or one number for every lookahead. A token
    /// that continues a word withdraws the end, so no final ends inside a
    /// word; each window adds its lookahead to every endpoint's final.
    #[arg(long, env = "VOXASR_WORD_HOLD_WINDOWS", default_value = Holds::DEFAULT)]
    word_hold_windows: String,
    /// Every stream's language, as a locale (`de-DE`) or a language (`de`)
    /// of the release's prompt dictionary; unset, the release's default
    /// (`auto` for nemotron-3.5). Refused on a release without language
    /// prompts.
    #[arg(long, env = "VOXASR_LANGUAGE")]
    language: Option<String>,
    /// How long to wait for another server's startup on the same cache: its
    /// package fetch and the cuda backend's kernel compiles.
    #[arg(long, env = "VOXASR_CACHE_LOCK_TIMEOUT_S", default_value_t = 3600)]
    cache_lock_timeout_s: u64,
    /// The most runs one step takes, each its own call into the model; the
    /// rest of a step's streams wait a tick, the longest waiting first.
    #[arg(long, env = "VOXASR_MAX_STEP_RUNS", default_value_t = 16)]
    max_step_runs: usize,
    /// The most state rows one step runs; the rest wait a tick. By default
    /// 1,024, and on the cuda backend the range table's last top, the most it
    /// takes.
    #[arg(long, env = "VOXASR_MAX_STEP_ROWS")]
    max_step_rows: Option<usize>,
    /// Run on the scripted backend instead of a model.
    #[cfg(feature = "fake")]
    #[arg(long, hide = true)]
    fake: bool,
    /// /v2/listen's voice detector hears every frame that is not digital
    /// silence as speech, so a pure tone is speech without a model.
    #[cfg(feature = "fake")]
    #[arg(long, hide = true)]
    fake_level_vad: bool,
    /// How long the scripted backend's build takes, with no stop point inside.
    #[cfg(feature = "fake")]
    #[arg(long, hide = true, default_value_t = 0)]
    fake_build_ms: u64,
    /// How long a stop before ready waits for start-up's stages to stop
    /// before it abandons them: the 5 s a stop before ready exits within,
    /// less room for the exit.
    #[arg(
        long,
        env = "VOXASR_STARTUP_STOP_MS",
        hide = true,
        default_value_t = 4500
    )]
    startup_stop_ms: u64,
}

/// `--turn-gate`'s `MARGIN_DB/PERCENTILE/WINDOW_MS`.
fn gate_rule(spec: &str) -> Result<voxasr_engine::voice::GateRule, String> {
    let bad = || format!("--turn-gate {spec}: want MARGIN_DB/PERCENTILE/WINDOW_MS, as 10/90/5000");
    let parts: Vec<&str> = spec.split('/').collect();
    let [margin, percentile, window] = parts[..] else {
        return Err(bad());
    };
    let rule = voxasr_engine::voice::GateRule {
        margin_db: margin.parse().map_err(|_| bad())?,
        percentile: percentile.parse().map_err(|_| bad())?,
        window_ms: window.parse().map_err(|_| bad())?,
    };
    let frame_ms = (voxasr_engine::voice::FRAME * 1000 / 16_000) as u64;
    if rule.margin_db > 0.0
        && rule.percentile > 0.0
        && rule.percentile <= 100.0
        && rule.window_ms >= frame_ms
    {
        Ok(rule)
    } else {
        Err(bad())
    }
}

/// The command line `args`.
fn parse<I, T>(args: I) -> Result<Cli, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    Cli::try_parse_from(args)
}

/// A share, at least 0.
fn share(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Ok(v),
        _ => Err(format!("{s:?} is not a share at least 0, such as 0.25")),
    }
}

impl Serve {
    fn options(self) -> Result<Options, String> {
        let device = self.device()?;
        let vad = self.vad()?;
        Ok(Options {
            model: Source::parse(&self.model),
            cache: self.cache,
            calibration_audio: self.calibration_audio,
            lookaheads: self.lookahead,
            max_streams: self.max_streams,
            tick_rule: !self.no_tick_rule,
            cores: std::thread::available_parallelism().map_or(1, usize::from),
            spare_rows: self.spare_rows,
            listen: SocketAddr::new(self.host, self.port),
            grpc: (self.grpc_port != 0).then(|| SocketAddr::new(self.host, self.grpc_port)),
            precision: self.precision.asked(),
            tls: self.tls_cert.zip(self.tls_key),
            api_keys: self.api_keys,
            device,
            tick: Duration::from_millis(self.tick_ms),
            idle_timeout: Duration::from_millis(self.idle_timeout_ms),
            lame_duck: Duration::from_millis(self.lame_duck_ms),
            drain_timeout: Duration::from_millis(self.drain_timeout_ms),
            segment: Duration::from_millis(self.segment_ms),
            min_endpointing: self
                .min_endpointing_ms
                .as_deref()
                .map(Floors::parse)
                .transpose()?,
            word_hold: Holds::parse(&self.word_hold_windows)?,
            cache_lock_timeout: Duration::from_secs(self.cache_lock_timeout_s),
            max_step_runs: self.max_step_runs,
            max_step_rows: self.max_step_rows,
            max_file_bytes: self.max_file_mb << 20,
            language: self.language,
            turns: TurnOptions {
                pause: Duration::from_millis(self.turn_pause_ms),
                rescore: Duration::from_millis(self.turn_rescore_ms),
                idle_timeout: Duration::from_millis(self.v2_idle_timeout_ms),
                scorer: match self.turn_scorer {
                    TurnScorer::Silence => Scorer::Silence,
                    TurnScorer::SmartTurn => Scorer::SmartTurn {
                        model: self.smart_turn.clone().ok_or(
                            "--smart-turn or VOXASR_SMART_TURN: the model, for --turn-scorer smart-turn",
                        )?,
                        #[cfg(feature = "fake")]
                        ort_dylib: self.ort_dylib.clone(),
                    },
                },
                vad,
                gate: match (&self.turn_gate, &self.turn_vad) {
                    (None, _) => None,
                    (Some(_), None) => {
                        return Err("--turn-gate gates --turn-vad's speech state: give --turn-vad".into());
                    }
                    (Some(spec), Some(_)) => Some(gate_rule(spec)?),
                },
            },
        })
    }

    fn vad(&self) -> Result<Option<Vad>, String> {
        #[cfg(feature = "fake")]
        if self.fake_level_vad {
            if self.turn_vad.is_some() {
                return Err(
                    "--fake-level-vad and --turn-vad are each a voice detector: give one".into(),
                );
            }
            return Ok(Some(Vad::Level));
        }
        Ok(self.turn_vad.as_ref().map(|model| Vad::Silero {
            model: model.clone(),
            #[cfg(feature = "fake")]
            ort_dylib: self.ort_dylib.clone(),
        }))
    }

    fn device(&self) -> Result<Device, String> {
        #[cfg(feature = "fake")]
        if self.fake {
            return Ok(Device::Fake(voxasr_server::FakeDevice {
                build: Duration::from_millis(self.fake_build_ms),
                ..Default::default()
            }));
        }
        Ok(Device::Cuda(Cuda {
            device: self.cuda_device,
            cuda_include: self.cuda_include.clone(),
            cubin_cache: self.cache.join("cubins"),
        }))
    }
}

/// How long a blocking thread still running at exit (a fetch, a check)
/// is given to see the stop and return.
const SHUTDOWN: Duration = Duration::from_millis(500);

fn main() -> ExitCode {
    let cli = parse(std::env::args_os()).unwrap_or_else(|e| e.exit());
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_ansi(std::io::stderr().is_terminal())
        .with_writer(std::io::stderr)
        .init();
    let result = match cli.command {
        Command::Serve(s) => {
            let bound = Duration::from_millis(s.startup_stop_ms);
            s.options().and_then(|o| {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                let served = runtime.block_on(serve(o, bound));
                if served == Ok(Some(Stopped::Abandoned)) {
                    exit_now();
                }
                // Dropping the runtime would wait for every blocking thread, a
                // fetch on a stalled read among them.
                runtime.shutdown_timeout(SHUTDOWN);
                served.map(drop)
            })
        }
        #[cfg(feature = "fake")]
        Command::FakePackage { dir } => {
            voxasr_server::fake::write_package(&dir).map_err(|e| e.to_string())
        }
        Command::Calibrate(c) => c.run(),
        Command::CalibrationAudio { dir } => {
            use voxasr_model::calibration::Kind;
            use voxasr_server::datasets;
            voxasr_server::fetch::Fetcher::native_with(datasets::TIMEOUTS)
                .and_then(|f| {
                    [Kind::LibriSpeech, Kind::Fleurs]
                        .iter()
                        .try_for_each(|&kind| {
                            datasets::fetch(
                                &f,
                                datasets::archives(kind),
                                &datasets::wanted(kind),
                                &dir,
                                &std::sync::atomic::AtomicBool::new(false),
                            )
                        })
                })
                .map_err(|e| e.to_string())
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// Exits 0 at once, with no atexit handler or static destructor run: a stage
/// abandoned at the stop's bound may still be inside the CUDA driver, which
/// those tear down under it.
fn exit_now() -> ! {
    #[allow(unsafe_code)]
    // SAFETY: `_exit` ends the process; nothing after it runs, and every log
    // line is already written, stderr being unbuffered.
    unsafe {
        libc::_exit(0)
    }
}

/// The server until it drains, or start-up until it stops: `Some` when a
/// signal came before ready.
async fn serve(options: Options, bound: Duration) -> Result<Option<Stopped>, String> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut term = signal(SignalKind::terminate()).map_err(|e| e.to_string())?;
    let mut int = signal(SignalKind::interrupt()).map_err(|e| e.to_string())?;
    let starting = Server::bind(options).await.map_err(|e| e.to_string())?;
    let addr = starting.addr();
    let grpc = starting
        .grpc_addr()
        .map_or_else(|| "off".to_owned(), |a| a.to_string());
    tracing::info!(%addr, %grpc, "listening");
    let signal = async {
        tokio::select! {
            _ = term.recv() => tracing::info!(signal = "SIGTERM", "signal before ready"),
            _ = int.recv() => tracing::info!(signal = "SIGINT", "signal before ready"),
        }
    };
    let server = match starting.ready_or_stop(signal, bound).await {
        Ok(Start::Ready(server)) => server,
        Ok(Start::Stopped(stopped)) => return Ok(Some(stopped)),
        Err(e) => return Err(e.to_string()),
    };
    tracing::info!(%addr, allocator = voxasr_server::allocator(), %grpc, "ready");
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
    server.drain().await;
    tracing::info!("drained");
    Ok(None)
}

#[cfg(test)]
mod cli {
    use super::*;

    /// The global allocator is the one the build's features name, and it serves
    /// the process's allocations.
    #[test]
    fn the_server_allocates_with_the_allocator_its_features_name() {
        let want = if cfg!(feature = "jemalloc") {
            "jemalloc"
        } else {
            "system"
        };
        assert_eq!(voxasr_server::allocator(), want);
        let block = vec![7u8; 64 << 20];
        #[cfg(feature = "jemalloc")]
        #[allow(unsafe_code)]
        {
            use std::ffi::c_void;
            let (mut epoch, mut allocated) = (1u64, 0usize);
            let (mut epoch_len, mut allocated_len) = (size_of::<u64>(), size_of::<usize>());
            // SAFETY: each name is a NUL-terminated jemalloc control, and each
            // pointer and length are a live local of the control's type.
            let rc = unsafe {
                let epoch_ptr = (&raw mut epoch).cast::<c_void>();
                tikv_jemalloc_sys::mallctl(
                    c"epoch".as_ptr(),
                    epoch_ptr,
                    &raw mut epoch_len,
                    epoch_ptr,
                    size_of::<u64>(),
                ) | tikv_jemalloc_sys::mallctl(
                    c"stats.allocated".as_ptr(),
                    (&raw mut allocated).cast::<c_void>(),
                    &raw mut allocated_len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(rc, 0, "jemalloc's controls refused");
            assert!(
                allocated >= block.len(),
                "jemalloc counts {allocated} bytes allocated with {} live",
                block.len()
            );
        }
        drop(block);
    }

    /// The image build's step: calibration's audio into the directory given.
    #[test]
    fn calibration_audio_takes_its_directory() {
        let cli = parse(["voxasr", "calibration-audio", "/opt/x"]).unwrap();
        let Command::CalibrationAudio { dir } = cli.command else {
            panic!("calibration-audio")
        };
        assert_eq!(dir, PathBuf::from("/opt/x"));
        assert!(
            parse(["voxasr", "calibration-audio"]).is_err(),
            "a directory is needed"
        );
    }

    /// `voxasr serve`'s --spare-rows with `extra`, or clap's refusal.
    fn spare_rows(extra: &[&str]) -> Result<Option<f64>, clap::Error> {
        let args = ["voxasr", "serve", "--model", "m"];
        let cli = parse(args.iter().chain(extra))?;
        let Command::Serve(serve) = cli.command else {
            panic!("serve")
        };
        Ok(serve.spare_rows)
    }

    #[test]
    fn spare_rows_are_the_backends_own_unless_told_and_never_negative() {
        assert_eq!(spare_rows(&[]).unwrap(), None);
        assert_eq!(spare_rows(&["--spare-rows", "0"]).unwrap(), Some(0.0));
        assert_eq!(spare_rows(&["--spare-rows", "0.5"]).unwrap(), Some(0.5));
        // With `=`, clap hands "-0.1" to the parser rather than taking it for a flag.
        for bad in ["-0.1", "NaN", "inf", "a quarter"] {
            let arg = format!("--spare-rows={bad}");
            assert!(spare_rows(&[&arg]).is_err(), "{arg}");
        }
    }

    fn max_step_rows(extra: &[&str]) -> Option<usize> {
        let args = ["voxasr", "serve", "--model", "m"];
        let cli = parse(args.iter().chain(extra)).unwrap();
        let Command::Serve(serve) = cli.command else {
            panic!("serve")
        };
        serve.max_step_rows
    }

    #[test]
    fn max_step_rows_is_the_backends_own_unless_told() {
        assert_eq!(max_step_rows(&[]), None);
        assert_eq!(max_step_rows(&["--max-step-rows", "256"]), Some(256));
    }

    /// `voxasr serve`'s options with `extra`.
    fn served(extra: &[&str]) -> voxasr_server::Options {
        let args = ["voxasr", "serve", "--model", "m", "--cache", "/c"];
        let Command::Serve(serve) = parse(args.iter().chain(extra)).unwrap().command else {
            panic!("serve")
        };
        serve.options().unwrap()
    }

    #[test]
    fn streams_come_from_the_card_by_the_tick_rule_unless_told() {
        let o = served(&[]);
        assert_eq!((o.max_streams, o.tick_rule), (None, true));
        assert_eq!(
            o.cores,
            std::thread::available_parallelism().map_or(1, usize::from)
        );
        let o = served(&["--max-streams", "64", "--no-tick-rule"]);
        assert_eq!((o.max_streams, o.tick_rule), (Some(64), false));
    }

    fn word_hold(extra: &[&str]) -> Result<Holds, String> {
        let args = ["voxasr", "serve", "--model", "m", "--cache", "/c"];
        let cli = parse(args.iter().chain(extra)).map_err(|e| e.to_string())?;
        let Command::Serve(serve) = cli.command else {
            panic!("serve")
        };
        serve.options().map(|o| o.word_hold)
    }

    #[test]
    fn word_hold_windows_holds_none_unless_told_and_reaches_the_options() {
        let none = word_hold(&[]).unwrap();
        for lookahead in [80, 160, 560, 1120] {
            assert_eq!(none.of(lookahead), Some(0), "{lookahead} ms");
        }
        let h = word_hold(&["--word-hold-windows", "80:2,160:1"]).unwrap();
        assert_eq!((h.of(80), h.of(160), h.of(560)), (Some(2), Some(1), None));
        assert_eq!(
            word_hold(&["--word-hold-windows", "3"]).unwrap().of(560),
            Some(3)
        );
        for bad in ["1.5", "80:", "x"] {
            assert!(word_hold(&["--word-hold-windows", bad]).is_err(), "{bad}");
        }
    }

    /// What `voxasr serve` with `args` after `--model m --cache /c` asks to
    /// run on, or why not.
    fn device(args: &[&str]) -> Result<Device, String> {
        let base = ["voxasr", "serve", "--model", "m", "--cache", "/c"];
        let cli = parse(base.iter().chain(args)).unwrap();
        let Command::Serve(serve) = cli.command else {
            panic!("serve")
        };
        serve.device()
    }

    /// The server picks the backend:
    /// `--backend` is an unknown option, and so is `--cudart`, which ONNX
    /// Runtime's CUDA provider alone read.
    #[test]
    fn no_backend_option_is_taken() {
        for args in [
            &["--backend", "cuda"][..],
            &["--backend", "ort"],
            &["--backend=cuda"],
            &["--cudart", "c"],
        ] {
            let base = ["voxasr", "serve", "--model", "m"];
            let e = parse(base.iter().chain(args))
                .err()
                .unwrap_or_else(|| panic!("{args:?} parsed"));
            assert_eq!(
                e.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{args:?}: {e}"
            );
        }
    }

    /// The CPU path is gone: `--device` is an unknown option, `fp32` no
    /// `--precision`, and no option reads `VOXASR_DEVICE`.
    #[test]
    fn the_cpu_paths_options_are_refused() {
        let base = ["voxasr", "serve", "--model", "m"];
        for args in [
            &["--device", "cuda"][..],
            &["--device", "cpu"],
            &["--device", "auto"],
            &["--device=cuda"],
        ] {
            let e = parse(base.iter().chain(args))
                .err()
                .unwrap_or_else(|| panic!("{args:?} parsed"));
            assert_eq!(
                e.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{args:?}: {e}"
            );
        }
        for args in [&["--precision", "fp32"][..], &["--precision=fp32"]] {
            let e = parse(base.iter().chain(args))
                .err()
                .unwrap_or_else(|| panic!("{args:?} parsed"));
            assert_eq!(
                e.kind(),
                clap::error::ErrorKind::InvalidValue,
                "{args:?}: {e}"
            );
        }
        let cli = <Cli as clap::CommandFactory>::command();
        for command in cli.get_subcommands() {
            let envs: Vec<_> = command
                .get_arguments()
                .filter_map(|a| a.get_env())
                .collect();
            assert!(
                !envs.iter().any(|e| *e == "VOXASR_DEVICE"),
                "{}: {envs:?}",
                command.get_name()
            );
        }
    }

    #[test]
    fn no_tensorrt_option_is_taken() {
        for flag in [
            "--no-tensorrt",
            "--trt-profiles=1-8:4",
            "--trt-context-memory-sharing",
            "--trt-state-fp16=false",
        ] {
            let args = ["voxasr", "serve", "--model", "m", flag];
            assert!(parse(args).is_err(), "{flag} parsed");
        }
    }

    /// The cuda backend on `--cuda-device`'s card, device 0 unless told, with
    /// its headers and the cache's cubins.
    #[test]
    fn the_server_runs_on_the_cuda_devices_card() {
        for (args, want) in [
            (&["--cuda-include", "/inc"][..], 0),
            (&["--cuda-include", "/inc", "--cuda-device", "1"], 1),
        ] {
            match device(args).unwrap() {
                Device::Cuda(Cuda {
                    device,
                    cuda_include,
                    cubin_cache,
                }) => assert_eq!(
                    (device, cuda_include, cubin_cache),
                    (want, Some("/inc".into()), "/c/cubins".into()),
                    "{args:?}"
                ),
                #[cfg(feature = "fake")]
                d => panic!("cuda: {d:?}"),
            }
        }
    }

    /// What `voxasr serve` with `args` after `--model m --cache /c` asks
    /// the encoder's precision to be, None for the package's own.
    fn precision(args: &[&str]) -> Option<voxasr_server::Precision> {
        let base = ["voxasr", "serve", "--model", "m", "--cache", "/c"];
        let cli = parse(base.iter().chain(args)).unwrap();
        let Command::Serve(serve) = cli.command else {
            panic!("serve")
        };
        serve.precision.asked()
    }

    /// Auto, the package's own, unless told.
    #[test]
    fn the_precision_is_the_packages_own_unless_told() {
        use voxasr_server::Precision as P;
        assert_eq!(precision(&[]), None);
        for (flag, want) in [
            ("auto", None),
            ("fp8", Some(P::Fp8)),
            ("fp16", Some(P::Fp16)),
        ] {
            assert_eq!(precision(&["--precision", flag]), want, "{flag}");
        }
    }

    /// The help says which card the server needs.
    #[test]
    fn the_help_names_the_card_the_cuda_backend_needs() {
        use clap::CommandFactory;
        let mut cli = Cli::command();
        let help = cli
            .find_subcommand_mut("serve")
            .expect("serve")
            .render_long_help()
            .to_string();
        let card = help
            .split("--cuda-device <CUDA_DEVICE>")
            .nth(1)
            .expect("--cuda-device in the help");
        let card = &card[..card.find("\n      --").unwrap_or(card.len())];
        for part in [
            "CUDA 13.0 or newer",
            "compute capability 7.5 or newer",
            "refused",
            "[default: 0]",
        ] {
            assert!(card.contains(part), "{part:?} missing from {card}");
        }
    }

    /// `voxasr serve` with `extra`: its /v2 turn options, or the refusal.
    fn turns(extra: &[&str]) -> Result<voxasr_server::TurnOptions, String> {
        let args = ["voxasr", "serve", "--model", "m"];
        let cli = parse(args.iter().chain(extra)).map_err(|e| e.to_string())?;
        let Command::Serve(serve) = cli.command else {
            panic!("serve")
        };
        serve.options().map(|o| o.turns)
    }

    /// `--ort-dylib` is a `fake` build's: a default build refuses it as any
    /// unknown flag, and a smart-turn start parses without it.
    #[test]
    fn onnx_runtimes_library_is_a_fake_builds_flag() {
        let with = ["voxasr", "serve", "--model", "m", "--ort-dylib", "o"];
        assert_eq!(parse(with).is_ok(), cfg!(feature = "fake"));
        match turns(&["--turn-scorer", "smart-turn", "--smart-turn", "s"]) {
            Ok(voxasr_server::TurnOptions {
                scorer: Scorer::SmartTurn { model, .. },
                ..
            }) => assert_eq!(model, PathBuf::from("s")),
            other => panic!("smart-turn: {other:?}"),
        }
    }

    /// `--fake-level-vad` is a `fake` build's: it gives /v2 the level detector,
    /// and is refused beside `--turn-vad` and with `--turn-gate`.
    #[test]
    fn the_level_detector_is_a_fake_builds_flag() {
        let with = ["voxasr", "serve", "--model", "m", "--fake-level-vad"];
        assert_eq!(parse(with).is_ok(), cfg!(feature = "fake"));
        #[cfg(feature = "fake")]
        {
            assert_eq!(turns(&["--fake-level-vad"]).unwrap().vad, Some(Vad::Level));
            let e = turns(&["--fake-level-vad", "--turn-vad", "v"]).unwrap_err();
            assert!(
                e.contains("--fake-level-vad") && e.contains("--turn-vad"),
                "{e}"
            );
            let e = turns(&["--fake-level-vad", "--turn-gate", "10/90/5000"]).unwrap_err();
            assert!(e.contains("--turn-gate"), "{e}");
        }
    }

    /// The level gate is off unless given,
    /// and only on a detector's speech state.
    #[test]
    fn the_level_gate_is_off_unless_given_and_needs_the_detector() {
        assert_eq!(turns(&["--turn-vad", "v"]).unwrap().gate, None);
        assert_eq!(
            turns(&["--turn-vad", "v", "--turn-gate", "10/90/5000"])
                .unwrap()
                .gate,
            Some(voxasr_engine::voice::GateRule {
                margin_db: 10.0,
                percentile: 90.0,
                window_ms: 5_000,
            })
        );
        let e = turns(&["--turn-gate", "10/90/5000"]).unwrap_err();
        assert!(e.contains("--turn-vad"), "{e}");
        for bad in [
            "10/90",
            "x/90/5000",
            "0/90/5000",
            "10/0/5000",
            "10/101/5000",
            "10/90/31",
            "10/90/5000/1",
        ] {
            let e = turns(&["--turn-vad", "v", "--turn-gate", bad]).unwrap_err();
            assert!(e.contains("--turn-gate"), "{bad}: {e}");
        }
    }
}
