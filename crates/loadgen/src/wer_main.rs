use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use voxasr_audio::Encoding;
use voxasr_loadgen::wer::{
    Endpointing, Errors, Splits, characters, decode, errors, hold, listen, normalise,
    probe_connect, splits, stream_query, transcribe, transcribe_realtime,
};
use voxasr_loadgen::{Riva, finishes, riva, spill};

/// Word error rate on a public set through a server's streaming protocol.
/// Reads the manifest tools/wer/prepare.py writes.
#[derive(Parser)]
#[command(name = "voxasr-wer", version)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Audio {
    /// 16 kHz linear16, the manifest's `s16` files.
    Linear16,
    /// 8 kHz G.711 mu-law, the manifest's `ulaw` files.
    Mulaw,
}

impl Audio {
    fn encoding(self) -> (Encoding, u32, &'static str) {
        match self {
            Audio::Linear16 => (Encoding::Linear16, 16_000, "linear16"),
            Audio::Mulaw => (Encoding::Mulaw, 8_000, "mulaw"),
        }
    }

    fn path(self, u: &Utterance, root: &Path) -> PathBuf {
        root.join(match self {
            Audio::Linear16 => &u.s16,
            Audio::Mulaw => &u.ulaw,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum WordEnd {
    Audio,
    Emitted,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Protocol {
    /// Deepgram's `/v1/listen`, ended by `CloseStream`.
    Listen,
    /// OpenAI Realtime transcription, ended by the server's idle timeout.
    Realtime,
    /// Riva's gRPC StreamingRecognize, ended by the stream's end, at the
    /// server's own endpointing unless `--endpointing` gives a stop.
    Riva,
}

#[derive(Subcommand)]
enum Command {
    /// Each utterance's bytes as the server decodes them, 16 kHz float32
    /// little-endian, to `<out>/<id>.f32`: what NeMo is given.
    Decode {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, value_enum)]
        audio: Audio,
        #[arg(long)]
        out: PathBuf,
    },
    /// Every utterance streamed through the protocol's API, `concurrency` at
    /// a time, as fast as the server takes them; one JSON line per utterance
    /// with its finals.
    Stream {
        #[arg(long)]
        addr: std::net::SocketAddr,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, value_enum)]
        audio: Audio,
        /// The lookahead the model's name carries, for listen and realtime.
        #[arg(long)]
        lookahead_ms: Option<u32>,
        /// Deepgram's `endpointing`, Realtime's `server_vad` silence, or
        /// Riva's `endpointing_config.stop_history`: `false`, `unset` (none
        /// asked, so the server's own stop), or a stop time in ms. `false`
        /// and `unset` send Riva no `endpointing_config`.
        #[arg(long, default_value = "false")]
        endpointing: Endpointing,
        #[arg(long, value_enum, default_value_t = Protocol::Listen)]
        protocol: Protocol,
        /// Riva's language_code.
        #[arg(long, default_value = "en-US")]
        language_code: String,
        /// `/v1/listen`'s `language`: a locale, or `multi` for the release's
        /// `auto`. None: no `language` in the query, so the server's.
        #[arg(long)]
        language: Option<String>,
        /// Riva's model; empty, the server's choice.
        #[arg(long, default_value = "")]
        riva_model: String,
        /// The audio each message carries, in ms.
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u64).range(1..=1000))]
        chunk_ms: u64,
        #[arg(long, default_value_t = 256)]
        concurrency: usize,
        /// Only the first `limit` utterances.
        #[arg(long)]
        limit: Option<usize>,
        /// Send at this many times real time; none: as fast as the server
        /// takes the audio.
        #[arg(long)]
        pace: Option<f64>,
        /// Keep each final whole in `results`, with `arrived_s`, its arrival in
        /// seconds from the start of the sending: `/v1/listen`'s `Results`
        /// message, words, their times and the model; Riva's transcript and
        /// words with their times in seconds. Not for realtime.
        #[arg(long)]
        results: bool,
        /// Riva's `enable_automatic_punctuation`; only for riva.
        #[arg(long)]
        punctuation: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Each utterance through the engine in this process on ONNX Runtime's
    /// CPU provider, at each endpointing in turn: where its endpointer
    /// decided, in the audio (`fires_ms`), and its finals. One JSON line per
    /// utterance to `<out>-<ms>.jsonl`. A client's `speech_final` comes later
    /// by the tick and the compute, and its `Results` end at the last word.
    Endpoints {
        /// An unpacked package's directory.
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ort_dylib: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, value_enum)]
        audio: Audio,
        #[arg(long, default_value_t = 160)]
        lookahead_ms: u32,
        /// Stop times in ms, comma separated.
        #[arg(long, required = true, value_delimiter = ',')]
        endpointing: Vec<u32>,
        #[arg(long, default_value_t = 16)]
        concurrency: usize,
        /// The output files' prefix.
        #[arg(long)]
        out: PathBuf,
    },
    /// Word and character error rates of transcripts (JSON lines with `id`
    /// and either `finals` or `text`) against the manifest's references. The
    /// character rate aligns the normalised text's characters, spaces
    /// dropped.
    Score {
        #[arg(long)]
        manifest: PathBuf,
        /// Only the manifest's utterances of this set.
        #[arg(long)]
        set: Option<String>,
        #[arg(long)]
        hypotheses: PathBuf,
    },
    /// Words endpointing split across two finals: a stream run with
    /// endpointing on against one with it off.
    Splits {
        #[arg(long)]
        on: PathBuf,
        #[arg(long)]
        off: PathBuf,
    },
    /// A new /v1/listen connect every `every_ms`, each sending CloseStream at
    /// once, until the `until` file appears or `max_seconds` pass: what new
    /// clients get through a rollout. One JSON line each to `out`, its start
    /// time in `at`; exit 0 only if every one got 101 and a 1000 close.
    Probe {
        #[arg(long)]
        addr: std::net::SocketAddr,
        #[arg(long, default_value_t = 1000)]
        every_ms: u64,
        #[arg(long)]
        until: PathBuf,
        #[arg(long, default_value_t = 3600)]
        max_seconds: u64,
        #[arg(long, default_value_t = 160)]
        lookahead_ms: u32,
        #[arg(long)]
        out: PathBuf,
    },
    /// Whether a `Finalize` asked `after_ms` after a word's end keeps the
    /// word and its punctuation, with `trail_ms` of zeros sent
    /// before the `Finalize` (each value in turn). Each utterance's linear16
    /// clip is streamed whole for its words' times; then, for each word
    /// before a pause of `min_pause_ms` and the last word, a session sends
    /// the clip up to that cut, the zeros and the `Finalize`, then
    /// `CloseStream`, at `pace` times real time, one session at a time.
    /// Anything after the answer spilled from it. One JSON line per cut and
    /// trail to `out`, a summary per trail on stdout; exit 1 if any spilled.
    Spill {
        #[arg(long)]
        addr: std::net::SocketAddr,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, default_value_t = 160)]
        lookahead_ms: u32,
        #[arg(long, default_value_t = 160)]
        after_ms: u32,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        trail_ms: Vec<u32>,
        #[arg(long, default_value_t = 300)]
        min_pause_ms: u32,
        /// Where a word ends: in the audio, where the last quiet run of
        /// `after_ms` and 40 ms more starts before the next word's emitted
        /// start (frames under the clip's quietest tenth plus
        /// `above_floor_db`), as a caller's silence detection sees it; or
        /// where the server's `words[]` put its end, which can trail the
        /// audio or come before it.
        #[arg(long, value_enum, default_value_t = WordEnd::Audio)]
        end: WordEnd,
        #[arg(long, default_value_t = 20.0)]
        above_floor_db: f64,
        #[arg(long, default_value_t = 1.0)]
        pace: f64,
        /// Only the first `limit` utterances.
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Whether finalizing at every pause, as a client that finalizes at every
    /// pause does, costs words around the finishes. Each
    /// utterance's linear16 clip is streamed whole twice, `concurrency` clips
    /// at a time, with interim results on and endpointing off:
    /// with no `Finalize`, and with one `after_ms` into every run of 20 ms
    /// frames under the clip's quietest tenth plus `above_floor_db` that
    /// follows speech and lasts `min_pause_ms` (default `after_ms`), at
    /// least `after_ms`. Per finish, the edits within
    /// `around` reference words of it in each stream, where it falls by the
    /// stream with no `Finalize`. One JSON line per clip to `out`, a summary
    /// on stdout; exit 1 if a session failed or a `Finalize` went unanswered.
    Finishes {
        #[arg(long)]
        addr: std::net::SocketAddr,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, default_value_t = 160)]
        lookahead_ms: u32,
        #[arg(long, default_value_t = 160)]
        after_ms: u32,
        #[arg(long)]
        min_pause_ms: Option<u32>,
        #[arg(long, default_value_t = 20.0)]
        above_floor_db: f64,
        #[arg(long, default_value_t = 2)]
        around: usize,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        /// Send at this many times real time; none: as fast as the server
        /// takes the audio.
        #[arg(long)]
        pace: Option<f64>,
        /// Only the first `limit` utterances.
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        out: PathBuf,
    },
    /// One stream through /v1/listen held open across a rollout: a 16 kHz
    /// linear16 clip and a second of silence, again and again at real time,
    /// until the `until` file appears or `max_seconds` pass; then CloseStream,
    /// and up to 30 s for the server's close.
    /// Writes what came back to `out`; exit 0 for its own normal close with
    /// finals and no error.
    Hold {
        #[arg(long)]
        addr: std::net::SocketAddr,
        #[arg(long)]
        audio: PathBuf,
        #[arg(long)]
        until: PathBuf,
        #[arg(long, default_value_t = 3600)]
        max_seconds: u64,
        #[arg(long, default_value_t = 160)]
        lookahead_ms: u32,
        #[arg(long, default_value_t = 300)]
        endpointing: u32,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Deserialize)]
struct Utterance {
    id: String,
    set: String,
    text: String,
    s16: String,
    ulaw: String,
    samples: usize,
}

#[derive(Serialize, Deserialize)]
struct Hypothesis {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finals: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    results: Option<Vec<serde_json::Value>>,
}

impl Hypothesis {
    fn whole(&self) -> String {
        match (&self.finals, &self.text) {
            (Some(f), _) => f
                .iter()
                .filter(|f| !f.trim().is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join(" "),
            (None, Some(t)) => t.clone(),
            (None, None) => String::new(),
        }
    }
}

fn lines<T: for<'de> Deserialize<'de>>(path: &Path) -> Vec<T> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(n, l)| {
            serde_json::from_str(l)
                .unwrap_or_else(|e| panic!("{} line {}: {e}", path.display(), n + 1))
        })
        .collect()
}

fn manifest(path: &Path) -> (Vec<Utterance>, PathBuf) {
    let root = path.parent().unwrap_or(Path::new(".")).to_owned();
    (lines(path), root)
}

fn by_id(path: &Path) -> BTreeMap<String, Hypothesis> {
    lines::<Hypothesis>(path)
        .into_iter()
        .map(|h| (h.id.clone(), h))
        .collect()
}

/// The `endpoints` command.
#[allow(clippy::too_many_arguments)]
async fn endpoints(
    model: &Path,
    ort_dylib: &Path,
    m: &Path,
    audio: Audio,
    lookahead_ms: u32,
    stops: &[u32],
    concurrency: usize,
    out: &Path,
) {
    use voxasr_backend_ort::{Options, OrtBackend};
    use voxasr_engine::engine::{Config, Event};
    use voxasr_loadgen::fires::{RATE, Stream, fires, run};

    let (utterances, root) = manifest(m);
    let (encoding, rate, _) = audio.encoding();
    let mut package = voxasr_model::Package::open(model).expect("the package");
    voxasr_backend_ort::check(&mut package, &[lookahead_ms]).expect("its files");
    let framing = package.framing(
        package
            .lookahead(lookahead_ms)
            .expect("the package has the lookahead"),
    );
    let features = package.features();
    let streams: Vec<Stream> = stops
        .iter()
        .flat_map(|&ms| utterances.iter().map(move |u| (ms, u)))
        .map(|(ms, u)| {
            let path = audio.path(u, &root);
            Stream {
                id: format!("{ms}/{}", u.id),
                audio: Box::new(move || {
                    let bytes =
                        std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                    decode(encoding, rate, &bytes).map_err(|e| e.to_string())
                }),
                endpointing_ms: ms,
            }
        })
        .collect();
    let ort_dylib = ort_dylib.to_owned();
    let t0 = Instant::now();
    let got = run(
        move || {
            OrtBackend::init(&ort_dylib).map_err(|e| e.to_string())?;
            let mut config = Config::new(
                package.features(),
                package.filterbank.clone(),
                package.text(),
            );
            config.max_streams = concurrency;
            // The server's rows at its default spare share: a quarter, and two.
            let rows = concurrency + concurrency.div_ceil(4) + 2;
            let backend = OrtBackend::new(
                &package,
                &Options {
                    rows,
                    max_span: concurrency + 2,
                    lookaheads: vec![lookahead_ms],
                },
            )
            .map_err(|e| e.to_string())?;
            Ok((config, backend))
        },
        lookahead_ms,
        streams,
        concurrency,
    )
    .await
    .expect("every stream to its close");
    let mut files: BTreeMap<u32, String> = BTreeMap::new();
    let mut ends = 0;
    for (id, events) in &got {
        let (ms, id) = id.split_once('/').expect("ms/id");
        let fired: Vec<f64> = fires(events, framing, features.hop_length, features.win_length)
            .iter()
            .map(|&s| s as f64 * 1000.0 / RATE as f64)
            .collect();
        ends += fired.len();
        let finals: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                Event::Final { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let line = serde_json::json!({"id": id, "fires_ms": fired, "finals": finals});
        files
            .entry(ms.parse().expect("a stop"))
            .or_default()
            .push_str(&(line.to_string() + "\n"));
    }
    for (ms, text) in &files {
        let mut name = out.as_os_str().to_owned();
        name.push(format!("-{ms}.jsonl"));
        std::fs::write(&name, text).unwrap();
    }
    println!(
        "{}",
        serde_json::json!({"streams": got.len(), "endpoints": ends, "seconds": t0.elapsed().as_secs_f64()})
    );
}

#[tokio::main]
async fn main() {
    match Args::parse().command {
        Command::Decode {
            manifest: m,
            audio,
            out,
        } => {
            let (utterances, root) = manifest(&m);
            let (encoding, rate, _) = audio.encoding();
            std::fs::create_dir_all(&out).unwrap();
            let t0 = Instant::now();
            for u in &utterances {
                let bytes = std::fs::read(audio.path(u, &root)).unwrap();
                let x = decode(encoding, rate, &bytes).unwrap();
                let le: Vec<u8> = x.iter().flat_map(|s| s.to_le_bytes()).collect();
                std::fs::write(out.join(format!("{}.f32", u.id)), le).unwrap();
            }
            println!(
                "{}",
                serde_json::json!({"decoded": utterances.len(), "seconds": t0.elapsed().as_secs_f64()})
            );
        }
        Command::Endpoints {
            model,
            ort_dylib,
            manifest: m,
            audio,
            lookahead_ms,
            endpointing,
            concurrency,
            out,
        } => {
            endpoints(
                &model,
                &ort_dylib,
                &m,
                audio,
                lookahead_ms,
                &endpointing,
                concurrency,
                &out,
            )
            .await
        }
        Command::Stream {
            addr,
            manifest: m,
            audio,
            lookahead_ms,
            endpointing,
            protocol,
            language_code,
            language,
            riva_model,
            chunk_ms,
            concurrency,
            limit,
            pace,
            results,
            punctuation,
            out,
        } => {
            assert!(
                !results || matches!(protocol, Protocol::Listen | Protocol::Riva),
                "--results needs --protocol listen or riva"
            );
            assert!(
                !punctuation || matches!(protocol, Protocol::Riva),
                "--punctuation needs --protocol riva"
            );
            assert!(
                language.is_none() || matches!(protocol, Protocol::Listen),
                "--language needs --protocol listen"
            );
            let lookahead_ms = match protocol {
                Protocol::Riva => 0,
                _ => lookahead_ms.expect("--lookahead-ms, for --protocol listen and realtime"),
            };
            let riva = Arc::new(Riva {
                language_code,
                model: riva_model,
                stop_ms: endpointing.riva_stop_ms(),
                punctuation,
            });
            let (mut utterances, root) = manifest(&m);
            utterances.truncate(limit.unwrap_or(usize::MAX));
            let (encoding, rate, name) = audio.encoding();
            let bytes_per_sample = if matches!(audio, Audio::Linear16) {
                2
            } else {
                1
            };
            let chunk = rate as usize * bytes_per_sample * chunk_ms as usize / 1000;
            let interval = pace.map_or(std::time::Duration::ZERO, |p| {
                std::time::Duration::from_secs_f64(chunk_ms as f64 / 1000.0 / p)
            });
            let query = Arc::new(stream_query(
                name,
                rate,
                lookahead_ms,
                endpointing,
                language.as_deref(),
            ));
            let audio_seconds: f64 = utterances.iter().map(|u| u.samples as f64 / 16_000.0).sum();
            let gate = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
            let t0 = Instant::now();
            let mut tasks = tokio::task::JoinSet::new();
            for u in &utterances {
                let bytes = std::fs::read(audio.path(u, &root)).unwrap();
                let (gate, query, id, riva) =
                    (gate.clone(), query.clone(), u.id.clone(), riva.clone());
                tasks.spawn(async move {
                    let _permit = gate.acquire_owned().await.expect("open");
                    let mut kept = None;
                    let finals = match protocol {
                        Protocol::Listen if results => {
                            listen(addr, &query, &bytes, chunk, interval)
                                .await
                                .map(|r| {
                                    let finals = r
                                        .iter()
                                        .map(|v| {
                                            v["channel"]["alternatives"][0]["transcript"]
                                                .as_str()
                                                .unwrap_or_default()
                                                .to_owned()
                                        })
                                        .collect();
                                    kept = Some(r);
                                    finals
                                })
                        }
                        Protocol::Listen => transcribe(addr, &query, &bytes, chunk, interval).await,
                        Protocol::Realtime => {
                            transcribe_realtime(
                                addr,
                                lookahead_ms,
                                encoding,
                                rate,
                                endpointing,
                                &bytes,
                                chunk,
                                interval,
                            )
                            .await
                        }
                        Protocol::Riva if results => {
                            riva::results(addr, &riva, encoding, rate, &bytes, chunk, interval)
                                .await
                                .map(|r| {
                                    let finals = r
                                        .iter()
                                        .map(|v| {
                                            v["transcript"].as_str().unwrap_or_default().to_owned()
                                        })
                                        .collect();
                                    kept = Some(r);
                                    finals
                                })
                        }
                        Protocol::Riva => {
                            riva::transcribe(addr, &riva, encoding, rate, &bytes, chunk, interval)
                                .await
                        }
                    };
                    match finals {
                        Ok(finals) => Hypothesis {
                            id,
                            finals: Some(finals),
                            text: None,
                            error: None,
                            results: kept,
                        },
                        Err(e) => Hypothesis {
                            id,
                            finals: None,
                            text: None,
                            error: Some(e),
                            results: None,
                        },
                    }
                });
            }
            let mut got = BTreeMap::new();
            while let Some(h) = tasks.join_next().await {
                let h = h.expect("a stream task");
                got.insert(h.id.clone(), h);
            }
            let failed = got.values().filter(|h| h.error.is_some()).count();
            let text: String = got
                .values()
                .map(|h| serde_json::to_string(h).unwrap() + "\n")
                .collect();
            std::fs::write(&out, text).unwrap();
            let seconds = t0.elapsed().as_secs_f64();
            println!(
                "{}",
                serde_json::json!({
                    "utterances": got.len(), "failed": failed, "seconds": seconds,
                    "audio_seconds": audio_seconds, "real_time_factor": audio_seconds / seconds,
                })
            );
            if failed > 0 {
                std::process::exit(1);
            }
        }
        Command::Score {
            manifest: m,
            set,
            hypotheses,
        } => {
            let (mut utterances, _) = manifest(&m);
            utterances.retain(|u| set.as_ref().is_none_or(|s| &u.set == s));
            let hyps = by_id(&hypotheses);
            let mut total = Errors::default();
            let mut chars = Errors::default();
            let mut missing = 0;
            let mut digits = 0;
            for u in &utterances {
                let h = hyps.get(&u.id);
                if h.is_none_or(|h| h.error.is_some()) {
                    missing += 1;
                }
                let hyp = normalise(&h.map(Hypothesis::whole).unwrap_or_default());
                digits += hyp
                    .iter()
                    .filter(|w| w.chars().any(|c| c.is_ascii_digit()))
                    .count();
                let reference = normalise(&u.text);
                chars += errors(&characters(&reference), &characters(&hyp));
                total += errors(&reference, &hyp);
            }
            println!(
                "{}",
                serde_json::json!({
                    "utterances": utterances.len(), "missing": missing, "words": total.words,
                    "substitutions": total.substitutions, "deletions": total.deletions,
                    "insertions": total.insertions, "wer": total.wer(),
                    "characters": chars.words, "character_substitutions": chars.substitutions,
                    "character_deletions": chars.deletions, "character_insertions": chars.insertions,
                    "cer": chars.wer(),
                    "hypothesis_words_with_digits": digits,
                })
            );
            if missing > 0 {
                std::process::exit(1);
            }
        }
        Command::Spill {
            addr,
            manifest: m,
            lookahead_ms,
            after_ms,
            trail_ms,
            min_pause_ms,
            end,
            above_floor_db,
            pace,
            limit,
            out,
        } => {
            use std::io::Write;
            let (mut utterances, root) = manifest(&m);
            utterances.truncate(limit.unwrap_or(usize::MAX));
            // Interim results on and endpointing off, so only a `Finalize` ends a segment.
            let query = format!(
                "encoding=linear16&sample_rate=16000&channels=1&model=voxasr-{lookahead_ms}&interim_results=true&endpointing=false"
            );
            let interval = std::time::Duration::from_secs_f64(0.02 / pace);
            let after = f64::from(after_ms) / 1000.0;
            let mut file = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
            // Each utterance's audio and its cuts: the word, and where its
            // speech ends.
            let mut whole = Vec::new();
            let mut skipped = 0;
            for u in &utterances {
                let bytes = std::fs::read(Audio::Linear16.path(u, &root)).unwrap();
                let finals = listen(addr, &query, &bytes, 640, interval)
                    .await
                    .unwrap_or_else(|e| panic!("{}: {e}", u.id));
                let words = spill::words(&finals);
                let samples: Vec<i16> = bytes
                    .chunks_exact(2)
                    .map(|b| i16::from_le_bytes([b[0], b[1]]))
                    .collect();
                let levels = spill::levels(&samples);
                let clip_s = samples.len() as f64 / 16_000.0;
                let mode = match end {
                    WordEnd::Audio => spill::WordEnd::Audio,
                    WordEnd::Emitted => spill::WordEnd::Emitted,
                };
                let min_pause = f64::from(min_pause_ms) / 1000.0;
                let mut at = Vec::new();
                for cut in spill::cut_points(
                    &words,
                    &levels,
                    clip_s,
                    after,
                    min_pause,
                    mode,
                    above_floor_db,
                ) {
                    match cut {
                        spill::Cut::At { word, end_s } => at.push((word, end_s)),
                        spill::Cut::Skipped {
                            word,
                            end_s,
                            next_speech_s,
                        } => {
                            skipped += 1;
                            let v = serde_json::json!({"id": u.id, "word_index": word,
                                "word": words[word].punctuated, "end": words[word].end,
                                "speech_end_s": end_s, "next_speech_s": next_speech_s,
                                "skipped": "no pause of after_ms after the word, or speech within it"});
                            writeln!(file, "{v}").unwrap();
                        }
                    }
                }
                whole.push((u.id.clone(), bytes, words, at));
            }
            let mut failed = false;
            for &trail in &trail_ms {
                let (mut n, mut spilled, mut not_last, mut puncts, mut puncts_missing) =
                    (0, 0, 0, 0, 0);
                for (id, bytes, words, at) in &whole {
                    for &(k, ended) in at {
                        let w = &words[k];
                        let cut = ((ended + after) * 16_000.0).round() as usize * 2;
                        let mut audio = bytes[..cut.min(bytes.len())].to_vec();
                        audio.resize(cut, 0);
                        let timeout = std::time::Duration::from_secs_f64(
                            (cut as f64 / 32_000.0 + f64::from(trail) / 1000.0) / pace + 30.0,
                        );
                        let mut v = serde_json::json!({"id": id, "trail_ms": trail, "word_index": k,
                            "word": w.punctuated, "end": w.end, "speech_end_s": ended,
                            "cut_s": cut as f64 / 32_000.0});
                        n += 1;
                        match spill::finalize_at(
                            addr, &query, &audio, trail, 640, interval, timeout,
                        )
                        .await
                        {
                            Ok(f) => {
                                let o = spill::outcome(w, &f.answer, &f.after);
                                spilled += usize::from(o.lost());
                                not_last += usize::from(!o.word_kept);
                                puncts += usize::from(o.punct.is_some());
                                puncts_missing += usize::from(!o.punct_kept);
                                failed |= o.lost();
                                v["answer"] = f.answer.into();
                                v["after"] = f.after.into();
                                v["server_cut_s"] = f.cut_s.into();
                                v["lost"] = o.lost().into();
                                v["outcome"] = serde_json::to_value(&o).unwrap();
                            }
                            Err(e) => {
                                spilled += 1;
                                failed = true;
                                v["error"] = e.into();
                            }
                        }
                        writeln!(file, "{v}").unwrap();
                        file.flush().unwrap();
                    }
                }
                println!(
                    "{}",
                    serde_json::json!({"trail_ms": trail, "after_ms": after_ms, "cuts": n, "skipped": skipped,
                        "spilled": spilled, "word_not_last": not_last, "punctuation": puncts,
                        "punctuation_missing": puncts_missing})
                );
            }
            file.flush().unwrap();
            if failed {
                std::process::exit(1);
            }
        }
        Command::Finishes {
            addr,
            manifest: m,
            lookahead_ms,
            after_ms,
            min_pause_ms,
            above_floor_db,
            around,
            concurrency,
            pace,
            limit,
            out,
        } => {
            let (mut utterances, root) = manifest(&m);
            utterances.truncate(limit.unwrap_or(usize::MAX));
            // Interim results on and endpointing off, so only a `Finalize` ends a segment.
            let query = Arc::new(format!(
                "encoding=linear16&sample_rate=16000&channels=1&model=voxasr-{lookahead_ms}&interim_results=true&endpointing=false"
            ));
            let min_pause_ms = min_pause_ms.unwrap_or(after_ms);
            assert!(
                min_pause_ms >= after_ms,
                "--min-pause-ms {min_pause_ms} is shorter than --after-ms {after_ms}: the Finalize would land after the pause"
            );
            let settings = Arc::new(finishes::Settings {
                after_s: f64::from(after_ms) / 1000.0,
                min_pause_s: f64::from(min_pause_ms) / 1000.0,
                above_db: above_floor_db,
                around,
                interval: pace.map_or(std::time::Duration::ZERO, |p| {
                    std::time::Duration::from_secs_f64(0.02 / p)
                }),
                ..finishes::Settings::default()
            });
            let gate = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
            let t0 = Instant::now();
            let mut tasks = tokio::task::JoinSet::new();
            for (k, u) in utterances.iter().enumerate() {
                let bytes = std::fs::read(Audio::Linear16.path(u, &root)).unwrap();
                let (gate, query, settings) = (gate.clone(), query.clone(), settings.clone());
                let (id, text) = (u.id.clone(), u.text.clone());
                tasks.spawn(async move {
                    let _permit = gate.acquire_owned().await.expect("open");
                    let r = finishes::check_clip(addr, &query, &id, &text, &bytes, &settings).await;
                    (k, id, r)
                });
            }
            let mut got = Vec::new();
            while let Some(r) = tasks.join_next().await {
                got.push(r.expect("a clip task"));
            }
            got.sort_by_key(|(k, _, _)| *k);
            let mut summary = finishes::Summary::default();
            let mut text = String::new();
            for (_, id, r) in &got {
                let line = match r {
                    Ok(c) => {
                        summary.add(c);
                        serde_json::to_value(c).unwrap()
                    }
                    Err(e) => {
                        summary.fail();
                        serde_json::json!({"id": id, "error": e})
                    }
                };
                text += &format!("{line}\n");
            }
            std::fs::write(&out, text).unwrap();
            let mut v = serde_json::to_value(&summary).unwrap();
            v["wer_whole"] = summary.whole.wer().into();
            v["wer_finalized"] = summary.finalized.wer().into();
            v["seconds"] = t0.elapsed().as_secs_f64().into();
            println!("{v}");
            if !summary.complete() {
                std::process::exit(1);
            }
        }
        Command::Probe {
            addr,
            every_ms,
            until,
            max_seconds,
            lookahead_ms,
            out,
        } => {
            let query = Arc::new(format!(
                "encoding=linear16&sample_rate=16000&model=voxasr-{lookahead_ms}&interim_results=false"
            ));
            let start = tokio::time::Instant::now();
            let mut tasks = tokio::task::JoinSet::new();
            let mut k = 0u32;
            while !until.exists() && start.elapsed() < std::time::Duration::from_secs(max_seconds) {
                let at = now_rfc3339();
                let query = query.clone();
                tasks.spawn(async move {
                    let p = probe_connect(addr, &query, std::time::Duration::from_secs(10)).await;
                    let mut v = serde_json::to_value(&p).unwrap();
                    v["at"] = at.into();
                    v["ok"] = p.ok().into();
                    v
                });
                k += 1;
                tokio::time::sleep_until(start + std::time::Duration::from_millis(every_ms) * k)
                    .await;
            }
            let mut lines = Vec::new();
            while let Some(v) = tasks.join_next().await {
                lines.push(v.expect("a probe task"));
            }
            lines.sort_by(|a, b| a["at"].as_str().cmp(&b["at"].as_str()));
            let bad = lines.iter().filter(|v| v["ok"] != true).count();
            let text: String = lines.iter().map(|v| format!("{v}\n")).collect();
            std::fs::write(&out, text).unwrap();
            println!(
                "{}",
                serde_json::json!({"probes": lines.len(), "not_ok": bad})
            );
            if bad > 0 {
                std::process::exit(1);
            }
        }
        Command::Hold {
            addr,
            audio,
            until,
            max_seconds,
            lookahead_ms,
            endpointing,
            out,
        } => {
            let mut bytes = std::fs::read(&audio).unwrap();
            bytes.extend(std::iter::repeat_n(0u8, 32_000));
            let query = format!(
                "encoding=linear16&sample_rate=16000&model=voxasr-{lookahead_ms}&interim_results=false&endpointing={endpointing}"
            );
            let held = hold(
                addr,
                &query,
                &bytes,
                640,
                std::time::Duration::from_millis(20),
                || until.exists(),
                std::time::Duration::from_secs(max_seconds),
                std::time::Duration::from_secs(30),
            )
            .await
            .unwrap_or_else(|e| panic!("connect: {e}"));
            let mut v = serde_json::to_value(&held).unwrap();
            v["ok"] = held.ok().into();
            std::fs::write(&out, format!("{v}\n")).unwrap();
            println!(
                "{}",
                serde_json::json!({"ok": held.ok(), "finals": held.finals.len(), "seconds": held.seconds,
                                   "closed_by_client": held.closed_by_client, "close": held.close})
            );
            if !held.ok() {
                std::process::exit(1);
            }
        }
        Command::Splits { on, off } => {
            let (on, off) = (by_id(&on), by_id(&off));
            let mut total = Splits::default();
            let (mut compared, mut differ) = (0, Vec::new());
            for (id, h) in &on {
                let (Some(finals), Some(whole)) = (&h.finals, off.get(id).map(Hypothesis::whole))
                else {
                    differ.push(id.clone());
                    continue;
                };
                match splits(finals, &whole) {
                    Some(s) => {
                        compared += 1;
                        total += s;
                    }
                    None => differ.push(id.clone()),
                }
            }
            println!(
                "{}",
                serde_json::json!({
                    "utterances": on.len(), "compared": compared, "boundaries": total.boundaries,
                    "split": total.split, "not_compared": differ.len(),
                    "not_compared_ids": differ.iter().take(20).collect::<Vec<_>>(),
                })
            );
        }
    }
}

/// Now in UTC, to the millisecond, as RFC 3339.
fn now_rfc3339() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let (secs, ms) = (now.as_secs() as i64, now.subsec_millis());
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Days since 1970-01-01 to a civil date (Howard Hinnant's days_from_civil, inverted).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{ms:03}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}
