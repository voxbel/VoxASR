//! The cuda backend through the engine: a stream's tokens are the same alone
//! and batched, and are the model's, on the four LibriSpeech clips
//! backend-ort's GPU tests use.
//!
//! Environment, besides the gpu binary's:
//! - `VOXASR_CUBIN_CACHE`: where compiled kernels are kept.
//! - For the fp32 reference on ONNX Runtime's CPU provider: `ORT_DYLIB_PATH`,
//!   as backend-ort's box tests take it.
//! - `VOXASR_FROM_RELEASE` set: the parity comparisons run the backend from
//!   NVIDIA's release in `VOXASR_RELEASE`, its runtime file in `VOXASR_RUNTIME_CACHE`, against the package's
//!   references.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use std::sync::Mutex;
use voxasr_backend_cuda::backend::{CudaBackend, Error, Options};
use voxasr_backend_cuda::ranges::Ranges;
use voxasr_backend_ort::OrtBackend;

use voxasr_engine::backend::{Backend, BackendError, BackendSpec, Instrumented, Readings};
use voxasr_engine::clock::{Clock, ManualClock};
use voxasr_engine::engine::{Cause, Config, Engine, Event, Input, Session, StreamConfig, Token};
use voxasr_engine::layout::Run;
use voxasr_model::runtime::Runtime;
use voxasr_model::{Model, Package, Precision};

const PER_TICK: usize = 320;

fn need(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set; see the module docs"))
}

/// The package, the files a cuda start in either precision opens checked:
/// the lookahead groups' tests run in FP8 whatever
/// `VOXASR_PRECISION` asks.
fn package() -> Package {
    let mut p = Package::open(need("VOXASR_PACKAGE")).unwrap();
    for precision in [Precision::Fp8, Precision::Fp16] {
        voxasr_backend_cuda::backend::check(&mut p, precision).unwrap();
    }
    p
}

/// The set is what the backend opens: in a directory holding only the
/// files its start checks (and the manifest), linked to the package's, the
/// backend starts, so it opened no other package file.
#[test]
fn the_backend_opens_no_package_file_its_start_did_not_check() {
    for precision in super::precisions() {
        let dir = PathBuf::from(need("VOXASR_PACKAGE"));
        let mut p = Package::open(&dir).unwrap();
        let options = cuda_options(160, precision, 8, 8, None);
        let set = voxasr_backend_cuda::backend::check(&mut p, precision).unwrap();
        let file = p
            .runtime_file(precision)
            .expect("the precision's runtime file");
        assert_eq!(
            set,
            std::collections::BTreeSet::from([file.to_owned()]),
            "a cuda start opens its precision's runtime file alone"
        );
        let only = tempfile::tempdir().unwrap();
        for name in set
            .iter()
            .map(String::as_str)
            .chain(voxasr_model::READ_AT_OPEN)
            .chain([voxasr_model::MANIFEST])
        {
            std::os::unix::fs::symlink(dir.join(name), only.path().join(name)).unwrap();
        }
        let mut p = Package::open(only.path()).expect("a file nobody reads may be missing");
        voxasr_backend_cuda::backend::check(&mut p, precision).unwrap();
        if let Err(e) = CudaBackend::new(&p, &options) {
            panic!("the backend opened a file its start did not check: {e}");
        }
        // And it needs each of them: with one out of the directory and the check,
        // it does not start.
        for f in &set {
            let only = tempfile::tempdir().unwrap();
            for name in voxasr_model::READ_AT_OPEN
                .into_iter()
                .chain([voxasr_model::MANIFEST])
                .chain(set.iter().map(String::as_str).filter(|n| n != f))
            {
                std::os::unix::fs::symlink(dir.join(name), only.path().join(name)).unwrap();
            }
            let mut p = Package::open(only.path()).unwrap();
            p.check(set.iter().map(String::as_str).filter(|n| n != f))
                .unwrap();
            assert!(
                CudaBackend::new(&p, &options).is_err(),
                "started without {f}"
            );
        }
    }
}

/// backend-ort's LibriSpeech clips: id and audio.
pub(super) fn clips() -> Vec<(String, Vec<f32>)> {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../backend-ort/tests/fixtures/librispeech");
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("clips.json")).unwrap()).unwrap();
    index
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let id = c["id"].as_str().unwrap().to_owned();
            let bytes = std::fs::read(dir.join(format!("{id}.s16"))).unwrap();
            let audio = bytes
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
                .collect();
            (id, audio)
        })
        .collect()
}

pub(super) fn cuda_options(
    ms: u32,
    precision: Precision,
    rows: usize,
    max_span: usize,
    buckets: Option<Vec<usize>>,
) -> Options {
    Options {
        rows: Some(rows),
        tick: Duration::from_millis(20),
        max_span,
        lookaheads: vec![ms],
        precision,
        device: 0,
        cuda_include: need("VOXASR_CUDA_INCLUDE").into(),
        cubin_cache: need("VOXASR_CUBIN_CACHE").into(),
        max_step_rows: None,
        buckets: buckets.map(|b| vec![(ms, b)]).unwrap_or_default(),
        margins: false,
        instrument: false,
    }
}

/// The backend's buckets in the range of this card's table at `ms` in
/// `precision` that holds 8 rows, so a step alone and in company runs the
/// same algorithms.
pub(super) fn one_range(ms: u32, precision: Precision) -> Option<Vec<usize>> {
    let tops = super::tops(&Ranges::of(&super::device().0, ms, precision).unwrap());
    let r = voxasr_backend_cuda::ranges::range(tops, 8);
    let low = if r == 0 { 1 } else { tops[r - 1] + 1 };
    Some(
        voxasr_backend_cuda::backend::buckets(tops[r])
            .into_iter()
            .filter(|&b| b >= low)
            .collect(),
    )
}

/// One stream: the tick it opens on and its audio.
type Stream<'a> = (usize, &'a [f32]);

/// Each stream opens on its tick at `ms`, sends 20 ms a tick, and closes;
/// every final's tokens per stream, on an engine with `slots` streams over
/// the backend `make` builds for its rows and span.
fn run_with<B: Backend>(
    model: &Model,
    ms: u32,
    streams: &[Stream],
    slots: usize,
    make: impl FnOnce(usize, usize) -> B,
) -> Vec<Vec<Token>> {
    let at: Vec<u32> = streams.iter().map(|_| ms).collect();
    run_at(model, &at, streams, slots, make)
}

/// `run_with`, stream `i` at lookahead `ms[i]`.
fn run_at<B: Backend>(
    model: &Model,
    ms: &[u32],
    streams: &[Stream],
    slots: usize,
    make: impl FnOnce(usize, usize) -> B,
) -> Vec<Vec<Token>> {
    run_prompted(model, ms, streams, &vec![None; streams.len()], slots, make)
}

/// `run_at`, stream `i` at language prompt `prompts[i]`; None takes the
/// model's default where it has the prompt.
pub(super) fn run_prompted<B: Backend>(
    model: &Model,
    ms: &[u32],
    streams: &[Stream],
    prompts: &[Option<u32>],
    slots: usize,
    make: impl FnOnce(usize, usize) -> B,
) -> Vec<Vec<Token>> {
    let mut config = Config::new(model.features(), model.filterbank.clone(), model.text());
    config.max_streams = slots;
    config.prompt = model.prompt.as_ref().map(|p| p.default);
    let rows = slots + 2;
    let backend = make(rows, rows);
    let clock = Arc::new(ManualClock::new());
    let (mut engine, handle) = Engine::new(config, backend, clock.clone()).unwrap();
    let mut sessions: Vec<Option<Session>> = streams.iter().map(|_| None).collect();
    let mut tokens: Vec<Vec<Token>> = streams.iter().map(|_| Vec::new()).collect();
    let mut closed = vec![false; streams.len()];
    for tick in 0.. {
        for (i, &(start, audio)) in streams.iter().enumerate() {
            if tick == start {
                sessions[i] = Some(
                    handle
                        .open(StreamConfig {
                            lookahead_ms: ms[i],
                            endpointing_ms: None,
                            background: false,
                            turn_audio: false,
                            isolate: false,
                            word_hold_windows: 0,
                            prompt: prompts[i],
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

fn cuda_run(
    package: &Package,
    ms: u32,
    precision: Precision,
    streams: &[Stream],
    slots: usize,
    buckets: Option<Vec<usize>>,
) -> Vec<Vec<Token>> {
    run_with(&package.model(), ms, streams, slots, |rows, span| {
        CudaBackend::new(package, &cuda_options(ms, precision, rows, span, buckets)).unwrap()
    })
}

/// Each clip in two halves on `slots` slots, staggered: slots are reused
/// and most steps carry only some of the live streams.
fn joining_and_leaving(clips: &[(String, Vec<f32>)], slots: usize) -> Vec<Stream<'_>> {
    let halves = clips.iter().flat_map(|c| {
        let (a, b) = c.1.split_at(c.1.len() / 2);
        [a, b]
    });
    let mut streams = Vec::new();
    let mut busy = vec![0usize; slots];
    for (k, h) in halves.enumerate() {
        let slot = k % slots;
        let start = busy[slot] + 3 + k;
        busy[slot] = start + h.len().div_ceil(PER_TICK) + 30;
        streams.push((start, h));
    }
    streams
}

#[test]
fn batched_clips_equal_each_clip_alone_within_a_range() {
    let (package, clips) = (package(), clips());
    for (ms, precision) in super::runs() {
        eprintln!("{ms} ms in {precision}");
        let streams: Vec<Stream> = clips.iter().map(|c| (0, &c.1[..])).collect();
        let together = cuda_run(
            &package,
            ms,
            precision,
            &streams,
            clips.len(),
            one_range(ms, precision),
        );
        for ((id, audio), got) in clips.iter().zip(&together) {
            assert!(got.len() > 30, "{id}: {} tokens", got.len());
            let alone = cuda_run(
                &package,
                ms,
                precision,
                &[(0, audio)],
                clips.len(),
                one_range(ms, precision),
            )
            .remove(0);
            assert_eq!(got, &alone, "{id}");
        }
    }
}

#[test]
fn clips_that_join_and_leave_equal_each_alone_within_a_range() {
    let (package, clips) = (package(), clips());
    for (ms, precision) in super::runs() {
        eprintln!("{ms} ms in {precision}");
        let streams = joining_and_leaving(&clips, 2);
        let together = cuda_run(
            &package,
            ms,
            precision,
            &streams,
            2,
            one_range(ms, precision),
        );
        for (k, ((_, h), got)) in streams.iter().zip(&together).enumerate() {
            let alone = cuda_run(
                &package,
                ms,
                precision,
                &[(0, h)],
                2,
                one_range(ms, precision),
            )
            .remove(0);
            assert_eq!(got, &alone, "half {k}");
        }
    }
}

fn ort() {
    static INIT: Once = Once::new();
    INIT.call_once(|| OrtBackend::init(Path::new(&need("ORT_DYLIB_PATH"))).unwrap());
}

/// Member 0's features, tokens and margins at one step, and calibration's
/// readings on an instrumented backend.
pub(super) struct Recorded {
    pub(super) features: Vec<f32>,
    pub(super) tokens: Vec<i32>,
    margins: Vec<f32>,
    readings: Readings,
}

/// The cuda backend keeping member 0's features, tokens and margins each step.
struct Recording {
    inner: CudaBackend,
    steps: Arc<Mutex<Vec<Recorded>>>,
}

impl Backend for Recording {
    fn spec(&self) -> &BackendSpec {
        self.inner.spec()
    }

    fn step(
        &mut self,
        group: usize,
        runs: &[Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), BackendError> {
        self.inner.step(group, runs, prompts, features, tokens)?;
        let spec = self.inner.spec();
        let framing = &spec.groups[0].framing;
        let (per, feats) = (
            framing.frames() * spec.symbols,
            spec.n_mels * framing.window(),
        );
        self.steps.lock().unwrap().push(Recorded {
            features: features[..feats].to_vec(),
            tokens: tokens[..per].to_vec(),
            margins: self.inner.margins()[..per].to_vec(),
            readings: self.inner.readings(),
        });
        Ok(())
    }
}

/// Any backend, keeping member 0's tokens each step.
struct Taking<B> {
    inner: B,
    steps: Arc<Mutex<Vec<Vec<i32>>>>,
}

impl<B: Backend> Backend for Taking<B> {
    fn spec(&self) -> &BackendSpec {
        self.inner.spec()
    }

    fn step(
        &mut self,
        group: usize,
        runs: &[Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), BackendError> {
        self.inner.step(group, runs, prompts, features, tokens)?;
        let spec = self.inner.spec();
        let per = spec.groups[0].framing.frames() * spec.symbols;
        self.steps.lock().unwrap().push(tokens[..per].to_vec());
        Ok(())
    }
}

/// One clip alone at `ms` through the package's fp32 encoder and greedy
/// search on ONNX Runtime's CPU provider: its tokens and member 0's tokens a
/// step.
fn ort_run(package: &Package, ms: u32, audio: &[f32]) -> (Vec<Token>, Vec<Vec<i32>>) {
    ort();
    let steps = Arc::new(Mutex::new(Vec::new()));
    let tokens = run_with(&package.model(), ms, &[(0, audio)], 1, |rows, span| {
        Taking {
            inner: {
                let options = voxasr_backend_ort::Options {
                    rows,
                    max_span: span,
                    lookaheads: vec![ms],
                };
                let mut package = package.clone();
                voxasr_backend_ort::check(&mut package, &options.lookaheads).unwrap();
                OrtBackend::new(&package, &options).unwrap()
            },
            steps: steps.clone(),
        }
    })
    .remove(0);
    let steps = std::mem::take(&mut *steps.lock().unwrap());
    (tokens, steps)
}

/// Each decision at which two runs' tokens a step differ, as (frame, symbol,
/// a's token, b's). A frame's walk ends at its first blank on either side;
/// after a clip's first difference the two prediction states differ.
pub(super) fn differences(
    a: &[Vec<i32>],
    b: &[Vec<i32>],
    symbols: usize,
    blank: i32,
) -> Vec<(usize, usize, i32, i32)> {
    assert_eq!(
        a.len(),
        b.len(),
        "the two runs took different numbers of steps"
    );
    let frames = a.first().map_or(0, |t| t.len() / symbols);
    let mut out = Vec::new();
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        for t in 0..frames {
            for s in 0..symbols {
                let (p, q) = (x[t * symbols + s], y[t * symbols + s]);
                if p != q {
                    out.push((k * frames + t, s, p, q));
                }
                if p != q || p == blank {
                    break;
                }
            }
        }
    }
    out
}

/// One clip at `ms` through our backend, member 0's features, tokens and
/// margins kept each step.
pub(super) struct Compared {
    pub(super) ours: Vec<Token>,
    pub(super) steps: Vec<Recorded>,
}

/// What the parity comparisons run: the package, or with
/// `VOXASR_FROM_RELEASE` set the release's model and runtime file.
fn compare(package: &Package, ms: u32, precision: Precision, audio: &[f32]) -> Compared {
    match from_release() {
        false => compare_model(&package.model(), ms, precision, audio, || {
            package.runtime(precision).unwrap().unwrap()
        }),
        true => {
            let (model, file) = super::release::served(precision);
            compare_model(&model, ms, precision, audio, || {
                Runtime::open(&file).unwrap()
            })
        }
    }
}

pub(super) fn from_release() -> bool {
    std::env::var_os("VOXASR_FROM_RELEASE").is_some()
}

/// One clip at `ms` through our backend on `model`, its parameters from
/// `runtime`.
pub(super) fn compare_model(
    model: &Model,
    ms: u32,
    precision: Precision,
    audio: &[f32],
    runtime: impl FnOnce() -> Runtime,
) -> Compared {
    compare_instrumented(model, ms, precision, audio, runtime, false)
}

/// `compare_model`, with calibration's readings where `instrument` is set.
fn compare_instrumented(
    model: &Model,
    ms: u32,
    precision: Precision,
    audio: &[f32],
    runtime: impl FnOnce() -> Runtime,
    instrument: bool,
) -> Compared {
    compare_prompted(model, ms, precision, audio, None, runtime, instrument)
}

/// `compare_instrumented` at language prompt `prompt`.
pub(super) fn compare_prompted(
    model: &Model,
    ms: u32,
    precision: Precision,
    audio: &[f32],
    prompt: Option<u32>,
    runtime: impl FnOnce() -> Runtime,
    instrument: bool,
) -> Compared {
    let steps = Arc::new(Mutex::new(Vec::new()));
    let ours = run_prompted(model, &[ms], &[(0, audio)], &[prompt], 1, |rows, span| {
        Recording {
            inner: CudaBackend::with(
                model,
                runtime(),
                &Options {
                    margins: true,
                    instrument,
                    ..cuda_options(ms, precision, rows, span, None)
                },
            )
            .unwrap(),
            steps: steps.clone(),
        }
    })
    .remove(0);
    let steps = std::mem::take(&mut *steps.lock().unwrap());
    Compared { ours, steps }
}

/// The package's key as the recorded fixtures name it: its manifest's SHA-256.
fn package_key(package: &Package) -> String {
    let manifest = std::fs::read(package.path(voxasr_model::MANIFEST).unwrap()).unwrap();
    Sha256::digest(manifest)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// How the CPU provider's reference at `ms` is recorded, for a test that finds it stale.
fn record(ms: u32) -> String {
    format!(
        "record it again: probe_margins_for_onnx_runtimes_side with VOXASR_LOOKAHEAD={ms} and \
         VOXASR_MARGINS_OUT=DIR, then tools/cuda/ort_margins.py --package PKG --dump DIR --ms {ms} \
         --record crates/backend-cuda/tests/fixtures/cpu-fp8-tokens-{ms}.json --threads 16 (about 30 minutes)"
    )
}

/// FNV-1a, 64 bits, as tools/cuda/ort_margins.py hashes a clip's features.
fn fnv64(bytes: &[u8]) -> String {
    let h = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{h:016x}")
}

/// A clip's id, its features' hash and its tokens a step, as
/// tools/cuda/ort_margins.py records each.
type ClipTokens = (String, String, Vec<Vec<i32>>);

fn recorded_clips(v: &serde_json::Value) -> Vec<ClipTokens> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let steps = c["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| {
                    t.as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_i64().unwrap() as i32)
                        .collect()
                })
                .collect();
            (
                c["id"].as_str().unwrap().to_owned(),
                c["features"].as_str().unwrap().to_owned(),
                steps,
            )
        })
        .collect()
}

fn fixture(name: &str, how: String) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}"));
    serde_json::from_slice(
        &std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}; {how}", path.display())),
    )
    .unwrap()
}

/// TensorRT builds' tokens a step of ONNX Runtime's former TensorRT path in
/// a precision, recorded for each clip (tests/fixtures/trt-<precision>-tokens-<ms>.json),
/// and in FP8 the FP8 graph's on ONNX Runtime's CPU provider, threads pinned
/// (tests/fixtures/cpu-fp8-tokens-<ms>.json): each with its package key and
/// each clip's features' hash.
struct Reference {
    /// The CPU provider's package key and clips, in FP8.
    cpu: Option<(String, Vec<ClipTokens>)>,
    trt_package: String,
    builds: Vec<Vec<ClipTokens>>,
}

/// How TensorRT's builds at `ms` in `precision` are recorded, for a test
/// that finds them stale: on a GPU machine, where tools/cuda runs TensorRT
/// outside the image and the server.
fn record_trt(ms: u32, precision: Precision) -> String {
    format!(
        "record them again on a GPU machine: probe_margins_for_onnx_runtimes_side with \
         VOXASR_LOOKAHEAD={ms}, VOXASR_PRECISION={precision} and VOXASR_MARGINS_OUT=DIR, then \
         tools/cuda/ort_margins.py --package PKG --dump DIR --ms {ms} --precision {precision} \
         --rebuild 3 --record-trt crates/backend-cuda/tests/fixtures/trt-{precision}-tokens-{ms}.json"
    )
}

fn reference(ms: u32, precision: Precision) -> Reference {
    let trt = fixture(
        &format!("trt-{precision}-tokens-{ms}.json"),
        record_trt(ms, precision),
    );
    let n = trt["builds"].as_u64().unwrap();
    let cpu = (precision == Precision::Fp8).then(|| {
        let cpu = fixture(&format!("cpu-fp8-tokens-{ms}.json"), record(ms));
        (
            cpu["package"].as_str().unwrap().to_owned(),
            recorded_clips(&cpu["clips"]),
        )
    });
    Reference {
        cpu,
        trt_package: trt["package"].as_str().unwrap().to_owned(),
        builds: (0..n)
            .map(|i| recorded_clips(&trt[format!("build{i}")]))
            .collect(),
    }
}

/// Over the four clips at each lookahead, our tokens differ from the fp32
/// encoder's (ONNX Runtime's CPU provider) at no more decisions than the
/// FP8 paths do: the larger of 1.2 times the FP8 graph's on ONNX Runtime's
/// CPU provider, threads pinned, and the worst of three TensorRT FP8 builds
/// (the recorded fixtures, tools/cuda/ort_margins.py). TensorRT's own builds
/// differ from each other, so the bar takes its worst. Every count is printed, and which
/// term set the bar; WER, not this, decides accuracy.
#[test]
fn each_clip_is_no_further_from_the_fp32_encoder_than_the_fp8_paths_today() {
    against_the_fp32_encoder(Precision::Fp8);
}

/// In fp16, no more decisions than
/// the worst of three TensorRT fp16 builds of the fp32 encoder, recorded.
/// Every count is printed.
#[test]
fn each_clip_in_fp16_is_no_further_from_the_fp32_encoder_than_tensorrts_fp16_builds() {
    against_the_fp32_encoder(Precision::Fp16);
}

/// Each lookahead of `super::runs()` in `precision`: the clips' decisions
/// against the fp32 encoder, ours against the bar.
fn against_the_fp32_encoder(precision: Precision) {
    let (package, clips) = (package(), clips());
    let key = package_key(&package);
    let (blank, symbols) = (package.meta.decoder.blank, package.meta.decoder.symbols);
    let mut past = Vec::new();
    for ms in super::runs_of(precision) {
        eprintln!("{ms} ms in {precision}");
        let reference = reference(ms, precision);
        assert_eq!(
            &reference.trt_package,
            &key,
            "{ms} ms in {precision}: TensorRT's builds are for another package; {}",
            record_trt(ms, precision)
        );
        if let Some((cpu_package, _)) = &reference.cpu {
            assert_eq!(
                cpu_package,
                &key,
                "{ms} ms: the CPU provider's reference is for another package; {}",
                record(ms)
            );
        }
        let (mut ours_total, mut cpu_total) = (0, 0);
        let mut built_total = vec![0; reference.builds.len()];
        for (id, audio) in &clips {
            let c = compare(&package, ms, precision, audio);
            let features: Vec<u8> = c
                .steps
                .iter()
                .flat_map(|r| r.features.iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            let hash = fnv64(&features);
            let find = |set: &[ClipTokens], what: &str| -> Vec<Vec<i32>> {
                let (_, h, steps) = set
                    .iter()
                    .find(|(c, _, _)| c == id)
                    .unwrap_or_else(|| panic!("{ms} ms, {id}: not in {what}"));
                if from_release() && h != &hash {
                    eprintln!(
                        "{ms} ms, {id}: the release's features are not those {what} was recorded on"
                    );
                } else {
                    assert_eq!(
                        h, &hash,
                        "{ms} ms, {id}: the engine's features are not those {what} was recorded on"
                    );
                }
                steps.clone()
            };
            let (_, fp32) = ort_run(&package, ms, audio);
            let ours: Vec<Vec<i32>> = c.steps.iter().map(|r| r.tokens.clone()).collect();
            let to_fp32 = differences(&ours, &fp32, symbols, blank).len();
            let cpu_to_fp32 = reference.cpu.as_ref().map(|(_, clips)| {
                let cpu = find(clips, "the CPU provider's reference");
                differences(&cpu, &fp32, symbols, blank).len()
            });
            let built: Vec<usize> = reference
                .builds
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let steps = find(b, &format!("TensorRT build {i}"));
                    differences(&steps, &fp32, symbols, blank).len()
                })
                .collect();
            let cpu_said =
                cpu_to_fp32.map_or(String::new(), |n| format!(", the CPU provider's FP8 {n}"));
            eprintln!(
                "{id}: decisions against the fp32 encoder: ours {to_fp32}{cpu_said}, TensorRT's recorded {precision} builds {built:?}"
            );
            ours_total += to_fp32;
            cpu_total += cpu_to_fp32.unwrap_or(0);
            for (t, b) in built_total.iter_mut().zip(&built) {
                *t += b;
            }
        }
        let trt_worst = built_total.iter().copied().max().unwrap();
        let cpu_bar = reference.cpu.as_ref().map(|_| 1.2 * cpu_total as f64);
        let (bar, by) = match cpu_bar {
            Some(cpu_bar) if cpu_bar >= trt_worst as f64 => {
                (cpu_bar, "1.2 times the CPU provider's FP8 graph")
            }
            _ => (trt_worst as f64, "the worst TensorRT build"),
        };
        let cpu_said = cpu_bar.map_or(String::new(), |_| {
            format!(", the CPU provider's FP8 {cpu_total}")
        });
        eprintln!(
            "{ms} ms in {precision} over the clips, decisions against the fp32 encoder: ours {ours_total}{cpu_said}, TensorRT's {precision} builds {built_total:?} recorded; the bar {bar:.1}, set by {by}"
        );
        if ours_total as f64 > bar {
            past.push(format!(
                "{ms} ms in {precision}: {ours_total} decisions, past {bar:.1} ({by})"
            ));
        }
    }
    assert!(
        past.is_empty(),
        "our tokens differ from the fp32 encoder's past the recorded paths': {past:?}"
    );
}

/// Each clip's run on our backend for tools/cuda/ort_margins.py, which runs
/// ONNX Runtime's paths on the recorded features on a GPU machine, under
/// `VOXASR_MARGINS_OUT`: `<id>.f32` member 0's features a step and
/// `<id>.json` our tokens, and our tokens and margins a step.
#[test]
#[ignore = "a probe: writes each clip's run on our backend for ort_margins.py"]
fn probe_margins_for_onnx_runtimes_side() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    let (package, clips) = (package(), clips());
    let out = PathBuf::from(need("VOXASR_MARGINS_OUT"));
    std::fs::create_dir_all(&out).unwrap();
    let pairs = |t: &[Token]| {
        t.iter()
            .map(|t| [t.frame as i64, t.id as i64])
            .collect::<Vec<_>>()
    };
    for (id, audio) in &clips {
        let c = compare(&package, ms, precision, audio);
        let features: Vec<u8> = c
            .steps
            .iter()
            .flat_map(|r| r.features.iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        std::fs::write(out.join(format!("{id}.f32")), features).unwrap();
        let steps: Vec<_> = c
            .steps
            .iter()
            .map(|r| serde_json::json!({"tokens": r.tokens, "margins": r.margins}))
            .collect();
        let spec = serde_json::json!({
            "steps": steps,
            "ours": pairs(&c.ours),
        });
        std::fs::write(
            out.join(format!("{id}.json")),
            serde_json::to_vec(&spec).unwrap(),
        )
        .unwrap();
        eprintln!("{id}: {} steps", c.steps.len());
    }
}

#[test]
fn rows_past_the_cards_memory_are_refused_within_seconds_and_the_card_still_runs() {
    let (package, clips) = (package(), clips());
    for (ms, precision) in super::runs() {
        eprintln!("{ms} ms in {precision}");
        // About 4 MB a row: past 1 TiB.
        let rows = (1usize << 40) / (4 << 20);
        for _ in 0..2 {
            let t0 = Instant::now();
            let e = CudaBackend::new(&package, &cuda_options(ms, precision, rows, 64, None))
                .err()
                .expect("1 TiB of state rows fit on the card");
            let took = t0.elapsed();
            eprintln!("{rows} rows: {e} ({took:?})");
            assert!(
                matches!(e, Error::Rows { rows: r, fit, .. } if r == rows && fit < rows),
                "{e}"
            );
            assert!(took.as_secs() < 10, "refused after {took:?}");
        }
        let (id, audio) = &clips[0];
        let got = cuda_run(&package, ms, precision, &[(0, audio)], 1, None).remove(0);
        assert!(got.len() > 30, "{id}: {} tokens", got.len());
    }
}

/// The start-up memory check in fp16: a start at the fit the
/// check printed gets past the state slab, so it starts or a group's own
/// allocation after the slab is what does not fit; one row past the fit is
/// refused by the check, naming the precision and the group. The card to
/// itself: the start at the fit takes all of it.
#[test]
fn a_start_at_the_checks_fit_gets_past_the_slab_and_one_past_it_is_refused() {
    let package = package();
    // About 4 MB a row: past 1 TiB.
    let past = (1usize << 40) / (4 << 20);
    for (ms, precision) in super::runs() {
        let fit =
            match CudaBackend::new(&package, &cuda_options(ms, precision, past, 64, None)).err() {
                Some(Error::Rows { fit, .. }) => fit,
                e => panic!("{ms} ms in {precision}: {past} rows: {e:?}"),
            };
        match CudaBackend::new(&package, &cuda_options(ms, precision, fit, 64, None)) {
            Ok(_) => eprintln!("{ms} ms in {precision}: {fit} rows, the check's fit: started"),
            Err(e @ Error::NoRoom { .. }) => {
                eprintln!("{ms} ms in {precision}: {fit} rows, the check's fit: past the slab: {e}")
            }
            Err(e) => panic!("{ms} ms in {precision}: a start at the check's fit, {fit} rows: {e}"),
        }
        let e = CudaBackend::new(&package, &cuda_options(ms, precision, fit + 1, 64, None))
            .err()
            .expect("one row past the check's fit started");
        let msg = e.to_string();
        assert!(
            matches!(e, Error::Rows { .. })
                && msg.contains(&format!("the {ms} ms group's in {precision}")),
            "{ms} ms in {precision}: one row past the fit: {msg}"
        );
    }
}

/// The step through the backend (copies in, graph launch, tokens out) at
/// 184 and 200 rows: in each of three passes, alternating which goes first,
/// a fresh backend's median of 50 steps after 10 with every row's state
/// already started, and its graph alone. The same graph's time moves by
/// about 5% between backends and runs with the SM clock, so each pass is
/// reported and the passes' median is the figure. Needs the card to itself.
#[test]
fn step_time_through_the_backend_at_184_and_200_rows() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    let package = package();
    let mut by_rows: Vec<(usize, Vec<(f64, f64)>)> = vec![(184, vec![]), (200, vec![])];
    for pass in 0..3 {
        let order: Vec<usize> = if pass % 2 == 0 {
            vec![0, 1]
        } else {
            vec![1, 0]
        };
        for k in order {
            let n = by_rows[k].0;
            let mut b =
                CudaBackend::new(&package, &cuda_options(ms, precision, n, n, None)).unwrap();
            let spec = b.spec().clone();
            let window = spec.groups[0].framing.window();
            let frames = spec.groups[0].framing.frames();
            let features = vec![0.01f32; n * spec.n_mels * window];
            let mut tokens = vec![spec.blank; n * frames * spec.symbols];
            let run = |first: bool| Run {
                start: 0,
                len: n,
                read: 0,
                members: (0..n).map(|r| (r, r)).collect(),
                copies: vec![],
                inits: if first { (0..n).collect() } else { vec![] },
            };
            b.step(0, &[run(true)], &[], &features, &mut tokens)
                .unwrap();
            let mut times = Vec::new();
            for i in 0..60 {
                let t0 = Instant::now();
                b.step(0, &[run(false)], &[], &features, &mut tokens)
                    .unwrap();
                if i >= 10 {
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            times.sort_by(f64::total_cmp);
            let (graph, bucket) = b.graph_ms(0, n, 50).unwrap();
            eprintln!(
                "pass {pass}, {n} rows: {:.3} ms a step through the backend (median of 50; min {:.3}, max {:.3}); the graph alone {graph:.3} ms at bucket {bucket}; bucket list {:?}; started in {:.1} s, graphs {} MB",
                times[25],
                times[0],
                times[49],
                b.buckets(0),
                b.start_seconds,
                b.graph_bytes >> 20
            );
            by_rows[k].1.push((times[25], graph));
        }
    }
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    for (n, passes) in by_rows {
        let step = median(passes.iter().map(|p| p.0).collect());
        let graph = median(passes.iter().map(|p| p.1).collect());
        let spread = |f: fn(&(f64, f64)) -> f64| {
            let v: Vec<f64> = passes.iter().map(f).collect();
            (
                v.iter().copied().fold(f64::MAX, f64::min),
                v.iter().copied().fold(0.0, f64::max),
            )
        };
        let (s0, s1) = spread(|p| p.0);
        let (g0, g1) = spread(|p| p.1);
        eprintln!(
            "{n} rows, passes' median: {step:.3} ms a step through the backend ({s0:.3} to {s1:.3}), the graph alone {graph:.3} ({g0:.3} to {g1:.3}), the copies and host {:.3} (each pass's step less its graph)",
            median(passes.iter().map(|p| p.0 - p.1).collect())
        );
    }
}

/// Admission's step curve on a backend
/// sized from the card, every lookahead in one backend and each group timed
/// in turn on the same rows, as a server times them at start: each
/// group's step through the backend at 1,
/// 64, 128, ... rows and at its top, the median of 5, rises with the rows
/// within 5%, and each point is at least the graph alone at that many rows
/// within 5%, since the copies add to it: about 1% at 64 rows, under the
/// noise of two medians of 5.
#[test]
fn a_backend_sized_from_the_card_times_a_curve_that_rises_with_the_rows() {
    let package = package();
    for precision in super::precisions() {
        let options = Options {
            rows: None,
            lookaheads: super::lookaheads(),
            ..cuda_options(160, precision, 0, usize::MAX, None)
        };
        let t0 = Instant::now();
        let mut b = CudaBackend::new(&package, &options).unwrap();
        let bound = b
            .bound
            .expect("a backend sized from the card names its bound");
        eprintln!(
            "{precision}: {} rows by {bound:?}, started in {:.1} s",
            b.spec().rows,
            t0.elapsed().as_secs_f64()
        );
        let saturated = b.saturated;
        for g in 0..b.spec().groups.len() {
            let ms = b.spec().groups[g].lookahead_ms;
            let top = *b.buckets(g).last().expect("a bucket");
            let mut rows = vec![1];
            rows.extend((64..top).step_by(64));
            rows.push(top);
            let mut last = (0, 0.0);
            for n in rows {
                let step = b.step_ms(g, n, 5).unwrap();
                let (graph, _) = b.graph_ms(g, n, 5).unwrap();
                eprintln!(
                    "{ms} ms in {precision}: {n} rows, {step:.3} ms, the graph alone {graph:.3}"
                );
                assert!(
                    step >= graph * 0.95,
                    "{ms} ms in {precision}: {n} rows step in {step:.3} ms, under the graph's {graph:.3}"
                );
                assert!(
                    step >= last.1 * 0.95,
                    "{ms} ms in {precision}: {n} rows step in {step:.3} ms, {} in {:.3}",
                    last.0,
                    last.1
                );
                last = (n, step);
            }
        }
        assert_eq!(
            b.saturated, saturated,
            "{precision}: the timing counted frames saturated on silence"
        );
    }
}

/// Where in a state row byte `at` falls.
fn part(l: &voxasr_backend_cuda::state::Layout, at: usize) -> String {
    if at < l.meta {
        let (layer, off) = (at / l.layer, at % l.layer);
        let what = if off < l.v {
            "K ring"
        } else if off < l.conv {
            "V ring"
        } else {
            "convolution ring"
        };
        return format!("layer {layer}'s {what}, byte {off}");
    }
    if at < l.greedy {
        return format!("the heads and length, byte {}", at - l.meta);
    }
    format!("greedy search's state, f32 {}", (at - l.greedy) / 4)
}

/// One stream's row alone and the same stream's input at another state row
/// in company, each company four members short of a bucket of the one range
/// and padded to it (the range's first two buckets of 8 rows or more and
/// its last, as many as it has): its state is the same bytes after every
/// step, as its tokens are (batched equals alone within a range).
#[test]
fn a_rows_state_is_the_same_bytes_alone_and_in_company() {
    let package = package();
    for (ms, precision) in super::runs() {
        eprintln!("{ms} ms in {precision}");
        let buckets = one_range(ms, precision).unwrap();
        let rows = *buckets.last().unwrap();
        let mut sizes: Vec<usize> = buckets.iter().filter(|&&b| b >= 8).map(|b| b - 4).collect();
        if sizes.len() > 3 {
            sizes.drain(2..sizes.len() - 1);
        }
        let steps = 40;
        let at = |n: usize| buckets[voxasr_backend_cuda::backend::bucket(&buckets, n).unwrap()];
        let crossed: Vec<usize> = sizes.iter().map(|&n| at(n)).collect();
        assert!(
            crossed.windows(2).all(|w| w[0] < w[1])
                && crossed
                    .first()
                    .is_some_and(|&b| at(1) < b || crossed.len() > 1),
            "alone and in company of {sizes:?}, the steps must run more than one bucket of {buckets:?}, each company its own: {} and {crossed:?}",
            at(1)
        );
        eprintln!(
            "  alone at {} rows, in company of {sizes:?} at {crossed:?}",
            at(1)
        );
        let mut alone = CudaBackend::new(
            &package,
            &cuda_options(ms, precision, rows, rows, Some(buckets.clone())),
        )
        .unwrap();
        let spec = alone.spec().clone();
        let per = spec.n_mels * spec.groups[0].framing.window();
        let per_tok = spec.groups[0].framing.frames() * spec.symbols;
        let mut seed = 7u64;
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((seed >> 33) % 2001) as f32 / 200.0 - 5.0
                })
                .collect()
        };
        // The stream sits at row 5 alone, at row 2 in company, as member 0; the
        // other members on rows spread through the slab, out of order.
        let others: Vec<usize> = (0..rows).rev().filter(|&r| r != 2).collect();
        let mut company: Vec<(Vec<usize>, CudaBackend)> = sizes
            .iter()
            .map(|&n| {
                let place: Vec<usize> = std::iter::once(2)
                    .chain(others.iter().copied().step_by(rows / n).take(n - 1))
                    .collect();
                assert_eq!(place.len(), n);
                let b = CudaBackend::new(
                    &package,
                    &cuda_options(ms, precision, rows, rows, Some(buckets.clone())),
                )
                .unwrap();
                (place, b)
            })
            .collect();
        let run = |members: &[usize], first: bool| Run {
            start: 0,
            len: rows,
            read: 0,
            members: members.iter().copied().enumerate().collect(),
            copies: vec![],
            inits: if first { members.to_vec() } else { vec![] },
        };
        for k in 0..steps {
            let mine = noise(per);
            let mut t1 = vec![spec.blank; per_tok];
            alone
                .step(0, &[run(&[5], k == 0)], &[], &mine, &mut t1)
                .unwrap();
            let a = alone.state_row(5).unwrap();
            for (place, b) in &mut company {
                let n = place.len();
                let mut theirs = mine.clone();
                theirs.extend(noise((n - 1) * per));
                let mut tn = vec![spec.blank; n * per_tok];
                b.step(0, &[run(place, k == 0)], &[], &theirs, &mut tn)
                    .unwrap();
                let c = b.state_row(2).unwrap();
                if let Some(first) = a.iter().zip(&c).position(|(x, y)| x != y) {
                    let d = a.iter().zip(&c).filter(|(x, y)| x != y).count();
                    panic!(
                        "step {k}, in company of {n}: {d} bytes differ, the first in {}",
                        part(alone.layout(0), first)
                    );
                }
                assert_eq!(t1, tn[..per_tok], "step {k}'s tokens in company of {n}");
            }
        }
    }
}

/// A row whose init runs holds a new stream's state, whatever it held: the
/// package's g, h and c (init_state.bin) and every ring, head and length
/// zero. The init runs in a step that does not step the row.
#[test]
fn an_initialised_row_holds_a_new_streams_state() {
    let package = package();
    for (ms, precision) in super::runs() {
        eprintln!("{ms} ms in {precision}");
        let rows = 8;
        let mut b = CudaBackend::new(
            &package,
            &cuda_options(ms, precision, rows, rows, one_range(ms, precision)),
        )
        .unwrap();
        let spec = b.spec().clone();
        let per = spec.n_mels * spec.groups[0].framing.window();
        let per_tok = spec.groups[0].framing.frames() * spec.symbols;
        let features = vec![0.3f32; 2 * per];
        let mut tokens = vec![spec.blank; 2 * per_tok];
        let run = |members: Vec<(usize, usize)>, inits: Vec<usize>| Run {
            start: 0,
            len: rows,
            read: 0,
            members,
            copies: vec![],
            inits,
        };
        for k in 0..5 {
            let inits = if k == 0 { vec![0, 7] } else { vec![] };
            b.step(
                0,
                &[run(vec![(0, 0), (1, 7)], inits)],
                &[],
                &features,
                &mut tokens,
            )
            .unwrap();
        }
        let before = b.state_row(7).unwrap();
        b.step(
            0,
            &[run(vec![(0, 0)], vec![7])],
            &[],
            &features[..per],
            &mut tokens[..per_tok],
        )
        .unwrap();
        let got = b.state_row(7).unwrap();
        let l = *b.layout(0);
        let hidden = package.meta.decoder.pred_hidden;
        let mut want = vec![0u8; l.row];
        for (k, at) in [l.greedy, l.h(0), l.h(1), l.c(0), l.c(1)]
            .into_iter()
            .enumerate()
        {
            for (j, v) in package.init_state[k * hidden..(k + 1) * hidden]
                .iter()
                .enumerate()
            {
                want[at + 4 * j..at + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        assert_ne!(
            before, want,
            "row 7 held a new stream's state before its init"
        );
        if let Some(first) = got.iter().zip(&want).position(|(x, y)| x != y) {
            let n = got.iter().zip(&want).filter(|(x, y)| x != y).count();
            panic!(
                "after its init row 7 differs from a new stream's state in {n} bytes, the first in {}",
                part(&l, first)
            );
        }
    }
}

/// A probe, run by name: each clip alone twice and the four together twice,
/// every difference listed.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_batched_against_alone() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    let (package, clips) = (package(), clips());
    let streams: Vec<Stream> = clips.iter().map(|c| (0, &c.1[..])).collect();
    let first = |a: &[Token], b: &[Token]| {
        a.iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .map(|i| {
                format!(
                    "at token {i}: {:?} against {:?}",
                    &a[i..(i + 3).min(a.len())],
                    &b[i..(i + 3).min(b.len())]
                )
            })
            .unwrap_or_else(|| {
                if a.len() == b.len() {
                    "equal".into()
                } else {
                    format!("lengths {} and {}", a.len(), b.len())
                }
            })
    };
    let together = [
        cuda_run(
            &package,
            ms,
            precision,
            &streams,
            clips.len(),
            one_range(ms, precision),
        ),
        cuda_run(
            &package,
            ms,
            precision,
            &streams,
            clips.len(),
            one_range(ms, precision),
        ),
    ];
    for (i, (id, audio)) in clips.iter().enumerate() {
        let a1 = cuda_run(
            &package,
            ms,
            precision,
            &[(0, audio)],
            clips.len(),
            one_range(ms, precision),
        )
        .remove(0);
        let a2 = cuda_run(
            &package,
            ms,
            precision,
            &[(0, audio)],
            clips.len(),
            one_range(ms, precision),
        )
        .remove(0);
        eprintln!(
            "{id}: alone twice {}; together twice {}; together and alone {}",
            first(&a1, &a2),
            first(&together[0][i], &together[1][i]),
            first(&together[0][i], &a1)
        );
    }
}

/// A probe, run by name: one stream alone against the same stream in company
/// as `case` places it each step: (its position, the members' rows, copies).
/// A step's placing of the stream: its position, the members' rows, the copies.
type Placing = (usize, Vec<usize>, Vec<(usize, usize, usize)>);

fn state_probe(ms: u32, precision: Precision, case: &str, place: &dyn Fn(usize) -> Placing) {
    let package = package();
    let (rows, steps) = (12, 40);
    let mut alone = CudaBackend::new(
        &package,
        &cuda_options(ms, precision, rows, rows, one_range(ms, precision)),
    )
    .unwrap();
    let mut company = CudaBackend::new(
        &package,
        &cuda_options(ms, precision, rows, rows, one_range(ms, precision)),
    )
    .unwrap();
    let spec = alone.spec().clone();
    let per = spec.n_mels * spec.groups[0].framing.window();
    let per_tok = spec.groups[0].framing.frames() * spec.symbols;
    let mut seed = 7u64;
    let mut noise = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 33) % 2001) as f32 / 200.0 - 5.0
            })
            .collect()
    };
    let mut started: Vec<usize> = Vec::new();
    for k in 0..steps {
        let mine = noise(per);
        let (pos, members, copies) = place(k);
        let mut feats = noise(members.len() * per);
        feats[pos * per..(pos + 1) * per].copy_from_slice(&mine);
        let inits: Vec<usize> = members
            .iter()
            .copied()
            .filter(|r| !started.contains(r) && !copies.iter().any(|c| c.2 == *r))
            .collect();
        started.extend(&inits);
        started.extend(copies.iter().map(|c| c.2));
        let (mut t1, mut tn) = (
            vec![spec.blank; per_tok],
            vec![spec.blank; members.len() * per_tok],
        );
        let one = Run {
            start: 0,
            len: rows,
            read: 0,
            members: vec![(0, 5)],
            copies: vec![],
            inits: if k == 0 { vec![5] } else { vec![] },
        };
        alone.step(0, &[one], &[], &mine, &mut t1).unwrap();
        let many = Run {
            start: 0,
            len: rows,
            read: 0,
            members: members.iter().copied().enumerate().collect(),
            copies,
            inits,
        };
        company.step(0, &[many], &[], &feats, &mut tn).unwrap();
        let (a, c) = (
            alone.state_row(5).unwrap(),
            company.state_row(members[pos]).unwrap(),
        );
        if let Some(at) = a.iter().zip(&c).position(|(x, y)| x != y) {
            let n = a.iter().zip(&c).filter(|(x, y)| x != y).count();
            eprintln!(
                "{case}: step {k}: {n} bytes differ, the first in {}",
                part(alone.layout(0), at)
            );
            return;
        }
        if t1 != tn[pos * per_tok..(pos + 1) * per_tok] {
            eprintln!("{case}: step {k}: tokens differ");
            return;
        }
    }
    eprintln!("{case}: the same bytes for {steps} steps");
}

#[test]
#[ignore = "a probe: run it by name"]
fn probe_state_alone_and_in_company() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    state_probe(ms, precision, "member 1 of 4", &|_| {
        (1, vec![0, 2, 6, 3], vec![])
    });
    state_probe(ms, precision, "member 0 of 6 (bucket 8)", &|_| {
        (0, vec![2, 0, 6, 3, 7, 8], vec![])
    });
    state_probe(ms, precision, "4 then 6 members", &|k| {
        if k % 3 == 0 {
            (0, vec![2, 0, 6, 3, 7, 8], vec![])
        } else {
            (0, vec![2, 0, 6, 3], vec![])
        }
    });
    state_probe(ms, precision, "moved by a copy at step 10", &|k| {
        if k < 10 {
            (0, vec![2, 0, 6], vec![])
        } else if k == 10 {
            (0, vec![4, 0, 6], vec![(2, 0, 4)])
        } else {
            (0, vec![4, 0, 6], vec![])
        }
    });
}

/// Reported, run by name, with the card to itself: the bucket spacing's
/// trade. The step's graph time at every count
/// from 1 to 7 and every 8 rows to 512, the start time a graph adds, and
/// for each spacing the padding a step of each of those counts pays (the
/// graph time at its bucket over the graph time at its own count), worst
/// and mean, beside its graphs and their start time.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_bucket_spacing() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    let package = package();
    let most = 512;
    let counts: Vec<usize> = (1..8).chain((8..=most).step_by(8)).collect();
    let one = CudaBackend::new(
        &package,
        &cuda_options(ms, precision, most, most, Some(vec![most])),
    )
    .unwrap();
    let base = one.start_seconds;
    drop(one);
    let mut b = CudaBackend::new(
        &package,
        &cuda_options(ms, precision, most, most, Some(counts.clone())),
    )
    .unwrap();
    let per_graph = (b.start_seconds - base) / (counts.len() - 1) as f64;
    eprintln!(
        "{} graphs: start {:.1} s against {base:.1} s for one, {:.0} ms a graph; graphs {} MB",
        counts.len(),
        b.start_seconds,
        per_graph * 1e3,
        b.graph_bytes >> 20
    );
    let spec = b.spec().clone();
    let per = spec.n_mels * spec.groups[0].framing.window();
    let per_tok = spec.groups[0].framing.frames() * spec.symbols;
    let features = vec![0.01f32; most * per];
    let mut tokens = vec![spec.blank; most * per_tok];
    let all = Run {
        start: 0,
        len: most,
        read: 0,
        members: (0..most).map(|r| (r, r)).collect(),
        copies: vec![],
        inits: (0..most).collect(),
    };
    b.step(0, std::slice::from_ref(&all), &[], &features, &mut tokens)
        .unwrap();
    // A full cache, as a served stream's after 35 steps.
    for _ in 0..40 {
        let run = Run {
            inits: vec![],
            ..all.clone()
        };
        b.step(0, &[run], &[], &features, &mut tokens).unwrap();
    }
    let t: Vec<f64> = counts
        .iter()
        .map(|&c| b.graph_ms(0, c, 30).unwrap().0)
        .collect();
    eprintln!(
        "graph ms by rows: {}",
        counts
            .iter()
            .zip(&t)
            .map(|(c, v)| format!("{c}: {v:.3}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let at = |n: usize| t[counts.iter().position(|&c| c == n).unwrap()];
    let spacings: Vec<(&str, Vec<usize>)> = vec![
        (
            "the backend's buckets",
            voxasr_backend_cuda::backend::buckets(most),
        ),
        (
            "every 16 rows",
            counts
                .iter()
                .copied()
                .filter(|c| c % 16 == 0 || *c == 1)
                .collect(),
        ),
        (
            "every 32 rows",
            counts
                .iter()
                .copied()
                .filter(|c| c % 32 == 0 || *c == 1)
                .collect(),
        ),
        (
            "every 64 rows",
            counts
                .iter()
                .copied()
                .filter(|c| c % 64 == 0 || *c == 1)
                .collect(),
        ),
        ("powers of two", vec![1, 2, 4, 8, 16, 32, 64, 128, 256, 512]),
    ];
    for (name, list) in spacings {
        let over: Vec<f64> = counts
            .iter()
            .map(|&n| {
                let b = list[voxasr_backend_cuda::backend::bucket(&list, n).unwrap()];
                at(b) / at(n) - 1.0
            })
            .collect();
        let worst = over.iter().copied().fold(0.0, f64::max);
        let mean = over.iter().sum::<f64>() / over.len() as f64;
        eprintln!(
            "{name}: {} graphs, about {:.1} s of start; padding worst {:.1}%, mean {:.1}% over the counts above",
            list.len(),
            list.len() as f64 * per_graph,
            worst * 100.0,
            mean * 100.0
        );
    }
}

/// The 184-row graph in a backend sized for 184 rows and in one sized for
/// 512 with a 184-row bucket, each alone, timed every 10 steps of constant
/// features up to 120.
#[test]
#[ignore = "a probe: the step time's dependence on the backend's rows and its state"]
fn probe_step_time_by_capacity() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    let package = package();
    let n = 184;
    for (rows, buckets) in [(n, None), (512, Some(vec![n, 512])), (n, None)] {
        let mut b =
            CudaBackend::new(&package, &cuda_options(ms, precision, rows, rows, buckets)).unwrap();
        let spec = b.spec().clone();
        let framing = &spec.groups[0].framing;
        let features = vec![0.01f32; rows * spec.n_mels * framing.window()];
        let mut tokens = vec![spec.blank; rows * framing.frames() * spec.symbols];
        for step in 0..=120 {
            let run = Run {
                start: 0,
                len: rows,
                read: 0,
                members: (0..rows).map(|r| (r, r)).collect(),
                copies: vec![],
                inits: if step == 0 {
                    (0..rows).collect()
                } else {
                    vec![]
                },
            };
            b.step(0, &[run], &[], &features, &mut tokens).unwrap();
            if step % 20 == 0 {
                let (ms, bucket) = b.graph_ms(0, n, 50).unwrap();
                eprintln!(
                    "after {} steps: backend of {rows} rows, {n} members: {ms:.3} ms at bucket {bucket}",
                    step + 1
                );
            }
        }
    }
}

/// Start time and graph memory for a backend of `VOXASR_MOST_ROWS` rows and
/// span, a graph every 8 rows up to the most rows a step runs (at most the
/// range table's last top): one size a process, as graph memory is the
/// card's free memory before and after the capture, which a backend dropped
/// earlier in the process leaves pooled.
#[test]
#[ignore = "a probe: start time and graph memory by the most rows"]
fn probe_start_by_most_rows() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    let package = package();
    let most: usize = need("VOXASR_MOST_ROWS").parse().unwrap();
    let b = CudaBackend::new(&package, &cuda_options(ms, precision, most, most, None)).unwrap();
    eprintln!(
        "{most} rows: steps of at most {}, {} graphs, started in {:.2} s, graphs {} MB",
        b.spec().max_span,
        b.buckets(0).len(),
        b.start_seconds,
        b.graph_bytes >> 20
    );
}

/// `VOXASR_ROWS` rows stepped 271 times on a backend with that one bucket,
/// for an nsys trace that tools/cuda/step_parts.py splits by part: with the
/// graph's run as it is captured, 272 runs of every kernel.
#[test]
#[ignore = "a probe: our step's kernels by part under nsys"]
fn probe_step_kernels() {
    let ms = super::search_ms();
    let precision = super::search_precision();
    let package = package();
    let n: usize = need("VOXASR_ROWS").parse().unwrap();
    let mut b =
        CudaBackend::new(&package, &cuda_options(ms, precision, n, n, Some(vec![n]))).unwrap();
    let spec = b.spec().clone();
    let framing = &spec.groups[0].framing;
    let features = vec![0.01f32; n * spec.n_mels * framing.window()];
    let mut tokens = vec![spec.blank; n * framing.frames() * spec.symbols];
    for step in 0..271 {
        let run = Run {
            start: 0,
            len: n,
            read: 0,
            members: (0..n).map(|r| (r, r)).collect(),
            copies: vec![],
            inits: if step == 0 { (0..n).collect() } else { vec![] },
        };
        b.step(0, &[run], &[], &features, &mut tokens).unwrap();
    }
}

#[path = "groups.rs"]
mod groups;

/// Calibration's instrument leaves the fp16
/// encoder as it serves: with its readings and without, at each lookahead,
/// each clip's tokens and every decision's margin at every step are bit for
/// bit the same.
#[test]
fn the_instrument_leaves_the_fp16_encoder_as_it_serves() {
    let (package, clips) = (package(), clips());
    let model = package.model();
    for &ms in &super::lookaheads() {
        for (name, audio) in &clips[..2] {
            let run = |instrument| {
                compare_instrumented(
                    &model,
                    ms,
                    Precision::Fp16,
                    audio,
                    || package.runtime(Precision::Fp16).unwrap().unwrap(),
                    instrument,
                )
            };
            let (plain, read) = (run(false), run(true));
            assert_eq!(plain.ours, read.ours, "{ms} ms, {name}: tokens");
            assert_eq!(
                plain.steps.len(),
                read.steps.len(),
                "{ms} ms, {name}: steps"
            );
            for (k, (a, b)) in plain.steps.iter().zip(&read.steps).enumerate() {
                assert_eq!(a.tokens, b.tokens, "{ms} ms, {name}, step {k}: tokens");
                let bits = |m: &[f32]| m.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&a.margins),
                    bits(&b.margins),
                    "{ms} ms, {name}, step {k}: margins"
                );
                assert!(
                    a.readings == Readings::default(),
                    "no readings without the instrument"
                );
            }
        }
    }
}

/// A NaN in layer 0's first norm reads NaN in every role of every layer
/// at every step, the core's among them, for calibration to refuse;
/// `pre_out`, `p` and `pos`, ahead of it, stay finite. The NaN goes in a
/// weight because one in the audio never reaches the encoder: pre.cu's
/// first ReLU is an fmaxf, which makes it 0.
#[test]
fn a_nan_in_layer_0_reads_nan_in_every_role_after_it() {
    use voxasr_model::runtime::{self, Runtime};
    let (package, clips) = (package(), clips());
    let model = package.model();
    let layers = model.encoder.cache_last_channel[0];
    let fp16 = package.runtime(Precision::Fp16).unwrap().unwrap();
    let gain = "layers.0.norm_feed_forward1.weight";
    let arrays: Vec<(String, runtime::Dtype, Vec<usize>, Vec<u8>)> = fp16
        .names()
        .map(|n| {
            let (dtype, shape, bytes) = fp16.array(n).unwrap();
            let mut bytes = bytes.to_vec();
            if n == gain {
                assert_eq!(dtype, runtime::Dtype::F16, "{gain}");
                bytes[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
            }
            (n.to_owned(), dtype, shape.to_vec(), bytes)
        })
        .collect();
    assert!(
        arrays.iter().any(|a| a.0 == gain),
        "{gain} in the fp16 file"
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nan.fp16.safetensors");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    runtime::write(
        &mut out,
        arrays
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice())),
        fp16.metadata(),
    )
    .unwrap();
    drop(out);
    drop(arrays);
    for &ms in &super::lookaheads() {
        let c = compare_instrumented(
            &model,
            ms,
            Precision::Fp16,
            &clips[0].1,
            || Runtime::open(&path).unwrap(),
            true,
        );
        assert!(!c.steps.is_empty(), "{ms} ms: no step");
        for (k, s) in c.steps.iter().enumerate() {
            let r = &s.readings;
            let mut finite: Vec<&str> = Vec::new();
            for l in 0..layers {
                for role in voxasr_backend_cuda::layer16::ROLES16 {
                    if !r.maxima[&format!("layers.{l}.{role}")].is_nan() {
                        finite.push(role);
                    }
                }
            }
            finite.sort_unstable();
            finite.dedup();
            assert!(
                finite.is_empty(),
                "{ms} ms, step {k}: roles read finite: {finite:?}"
            );
            assert!(
                r.maxima["pre_out"].is_finite()
                    && r.maxima["pos"].is_finite()
                    && (0..layers).all(|l| r.maxima[&format!("layers.{l}.p")].is_finite()),
                "{ms} ms, step {k}: pre_out, pos and p"
            );
        }
    }
}

/// The instrument's readings at each step: every layer's roles, each
/// finite and not negative; the attention input's the largest of its own
/// frames, of which there are as many as the step's encoder frames; `p` and
/// `pos`, which no audio moves, the same at every step; the core's above 0
/// past the 80 ms lookahead, whose core the FP8 file leaves in fp16.
#[test]
fn the_instruments_readings_hold_every_role_at_every_step() {
    let (package, clips) = (package(), clips());
    let model = package.model();
    let layers = model.encoder.cache_last_channel[0];
    for &ms in &super::lookaheads() {
        let c = compare_instrumented(
            &model,
            ms,
            Precision::Fp16,
            &clips[0].1,
            || package.runtime(Precision::Fp16).unwrap().unwrap(),
            true,
        );
        let frames = model
            .lookaheads
            .iter()
            .find(|l| l.lookahead_ms == ms)
            .unwrap()
            .framing()
            .frames();
        let first = &c.steps[0].readings;
        for (k, s) in c.steps.iter().enumerate() {
            let r = &s.readings;
            assert!(
                r.maxima.values().all(|m| m.is_finite() && *m >= 0.0),
                "{ms} ms, step {k}: {:?}",
                r.maxima
            );
            assert!(r.maxima["pre_out"] > 0.0);
            assert_eq!(
                r.maxima["pos"], first.maxima["pos"],
                "{ms} ms, step {k}: pos"
            );
            for l in 0..layers {
                for role in voxasr_backend_cuda::layer16::ROLES16 {
                    assert!(
                        r.maxima.contains_key(&format!("layers.{l}.{role}")),
                        "{ms} ms, step {k}: layer {l} {role}"
                    );
                }
                let p = format!("layers.{l}.p");
                assert_eq!(r.maxima[&p], first.maxima[&p], "{ms} ms, step {k}: {p}");
                let f = &r.frames[&format!("layers.{l}.kv_in")];
                assert_eq!(f.len(), frames, "{ms} ms, step {k}: layer {l} frames");
                assert_eq!(
                    f.iter().copied().fold(0f32, f32::max),
                    r.maxima[&format!("layers.{l}.att_in")],
                    "{ms} ms, step {k}: layer {l} att_in"
                );
                if ms > 80 {
                    for role in ["q_u", "q_v", "k", "v", "ac", "prob"] {
                        assert!(
                            r.maxima[&format!("layers.{l}.{role}")] > 0.0,
                            "{ms} ms, step {k}: layer {l} {role}"
                        );
                    }
                }
            }
            assert!(
                r.unfilled.is_empty(),
                "the attention's products have no bias"
            );
        }
    }
}
