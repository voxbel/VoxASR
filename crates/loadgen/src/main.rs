use std::path::PathBuf;
use std::time::Duration;

use clap::Parser;
use voxasr_engine::framing::Framing;
use voxasr_loadgen::{Config, Listen, Riva, clips, run};

/// Streams at real time against a server's /v1/listen, /v2/listen or Riva's
/// gRPC StreamingRecognize; prints a JSON report.
#[derive(Parser)]
#[command(name = "voxasr-load", version)]
struct Args {
    /// The server, host:port.
    #[arg(long)]
    addr: std::net::SocketAddr,
    #[arg(long)]
    streams: usize,
    #[arg(long, default_value_t = 60)]
    seconds: u64,
    /// Streams start at random times within this many seconds, and each
    /// stops --seconds after it started: the run takes both.
    #[arg(long, default_value_t = 5)]
    ramp_seconds: u64,
    /// Mean call length in seconds; calls come and go on every lane.
    #[arg(long)]
    churn_seconds: Option<u64>,
    /// Mean seconds between each call's Deepgram Finalize messages; the
    /// report times each to its answer.
    #[arg(long)]
    finalize_seconds: Option<f64>,
    /// A share of the streams, above 0 and at most 1, that close in one
    /// instant half the run's length after the ramp; the rest run on.
    #[arg(long, value_parser = share)]
    mass_close: Option<f64>,
    /// A directory of 16 kHz linear16 .s16 clips.
    #[arg(long)]
    clips: PathBuf,
    /// Send 8 kHz mu-law.
    #[arg(long)]
    telephony: bool,
    /// The audio each message carries, in ms.
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u64).range(1..=1000))]
    chunk_ms: u64,
    #[arg(long, default_value = "model=voxasr-160")]
    query: String,
    /// The lookahead's framing, as the package's meta.json gives it:
    /// first,window,shift,frames. Riva's lane times no windows.
    #[arg(long, required_unless_present = "riva")]
    framing: Option<String>,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Stream to `/v2/listen`, Flux's turns, with --query as Flux's
    /// parameters, in place of `/v1/listen`.
    #[arg(long, conflicts_with = "finalize_seconds")]
    v2: bool,
    /// Stream through Riva's gRPC StreamingRecognize, in place of
    /// `/v1/listen`; --query is not sent.
    #[arg(long, conflicts_with_all = ["finalize_seconds", "v2"])]
    riva: bool,
    /// Riva's language_code.
    #[arg(long, default_value = "en-US", requires = "riva")]
    language_code: String,
    /// Riva's model; empty, the server's choice.
    #[arg(long, default_value = "", requires = "riva")]
    riva_model: String,
}

/// A share above 0 and at most 1.
fn share(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v > 0.0 && v <= 1.0 => Ok(v),
        _ => Err(format!(
            "{s:?} is not a share above 0 and at most 1, such as 0.5"
        )),
    }
}

#[tokio::main]
async fn main() {
    let a = Args::parse();
    // Riva's lane reads no framing; any valid one stands in.
    let f: Vec<usize> = a
        .framing
        .as_deref()
        .unwrap_or("25,25,16,2")
        .split(',')
        .map(|x| x.trim().parse().expect("framing: four whole numbers"))
        .collect();
    let [first, window, shift, frames] = f[..] else {
        panic!("framing: first,window,shift,frames");
    };
    let config = Config {
        listen: match (a.v2, a.riva) {
            (true, _) => Listen::V2,
            (_, true) => Listen::Riva,
            _ => Listen::V1,
        },
        addr: a.addr,
        query: a.query,
        streams: a.streams,
        duration: Duration::from_secs(a.seconds),
        ramp: Duration::from_secs(a.ramp_seconds),
        churn: a.churn_seconds.map(Duration::from_secs),
        finalize: a.finalize_seconds.map(Duration::from_secs_f64),
        mass_close: a.mass_close,
        clips: clips(&a.clips).expect("the clips"),
        telephony: a.telephony,
        chunk: Duration::from_millis(a.chunk_ms),
        riva: Riva {
            language_code: a.language_code,
            model: a.riva_model,
            stop_ms: None,
            punctuation: false,
        },
        framing: Framing::new(first, window, shift, frames).expect("a framing"),
        hop: 160,
        win: 400,
        seed: a.seed,
    };
    assert!(
        !config.clips.is_empty(),
        "no .s16 clips in {}",
        a.clips.display()
    );
    let report = run(config).await;
    println!("{}", serde_json::to_string(&report).expect("serialises"));
}
