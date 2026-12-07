//! The backend on ONNX Runtime's CPU provider with the tiny graphs from
//! tools/fixtures/tiny_graphs.py. Needs ORT_DYLIB_PATH: the ONNX Runtime
//! 1.31 library.

use std::collections::BTreeMap;
use std::sync::{Arc, Once};

use sha2::{Digest, Sha256};
use voxasr_engine::clock::{Clock, ManualClock};
use voxasr_engine::engine::{Config, Engine, Event, Input, StreamConfig};
use voxasr_engine::layout::Layout;

use super::*;

const N_MELS: usize = 128;
const WINDOW: usize = 25;
const FRAMES: usize = 2;
const SYMBOLS: usize = 3;
const BLANK: i32 = 1024;

fn ort() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let path = std::env::var("ORT_DYLIB_PATH")
            .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library these tests run on");
        OrtBackend::init(Path::new(&path)).unwrap();
    });
}

fn fixture(name: &str) -> Vec<u8> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/").to_owned() + name;
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn le(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

const INIT_STATE: [f32; 6] = [0.25, -0.75, 0.0, 1.0, 2.0, -2.0];

/// A package around the tiny graphs, with the engine's filterbank fixture.
fn tiny_package() -> (tempfile::TempDir, Package) {
    tiny_package_with(&[])
}

/// The tiny package with `extra` files listed besides.
fn tiny_package_with(extra: &[(&'static str, &[u8])]) -> (tempfile::TempDir, Package) {
    tiny_package_of(&[160], extra)
}

/// The tiny package with a lookahead of the tiny graphs at each of `ms`, in
/// that order, and `extra` files listed besides.
fn tiny_package_of(ms: &[u32], extra: &[(&'static str, &[u8])]) -> (tempfile::TempDir, Package) {
    let encoders: Vec<(u32, &str)> = ms.iter().map(|&ms| (ms, "tiny_encoder.onnx")).collect();
    tiny_package_encoders(&encoders, extra)
}

/// The tiny package with a lookahead at each `(ms, encoder graph)`, in that
/// order, and `extra` files listed besides.
fn tiny_package_encoders(
    encoders: &[(u32, &str)],
    extra: &[(&'static str, &[u8])],
) -> (tempfile::TempDir, Package) {
    let dir = tempfile::tempdir().unwrap();
    let mut files: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    let meta = serde_json::json!({
        "features": {"n_fft": 512, "win_length": 400, "hop_length": 160, "n_mels": N_MELS, "preemph": 0.97, "log_guard": 5.960_464_5e-8},
        "encoder": {"cache_last_channel": [2, 3, 4], "cache_last_time": [2, 4, 2]},
        "decoder": {"blank": BLANK, "symbols": SYMBOLS, "pred_hidden": 2, "pred_layers": 1, "enc_dim": 3},
        "punctuation": ["."],
        "lookaheads": encoders.iter().map(|(ms, encoder)| serde_json::json!({
            "lookahead_ms": ms, "right": 1,
            "framing": {"first": 25, "window": WINDOW, "shift": 16, "frames": FRAMES},
            "encoder": encoder, "greedy": "tiny_greedy.onnx"
        })).collect::<Vec<_>>()
    });
    files.insert("meta.json", serde_json::to_vec(&meta).unwrap());
    let tokens: String = (0..=1024).map(|i| format!("\u{2581}w{i} {i}\n")).collect();
    files.insert("tokens.txt", tokens.into_bytes());
    let fb = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../engine/tests/fixtures/mel_fb.bin"
    ))
    .unwrap();
    files.insert("mel_fb.bin", fb);
    files.insert("init_state.bin", le(&INIT_STATE));
    files.insert("tiny_encoder.onnx", fixture("tiny_encoder.onnx"));
    files.insert("tiny_greedy.onnx", fixture("tiny_greedy.onnx"));
    for (name, bytes) in extra {
        files.insert(name, bytes.to_vec());
    }
    let mut listed = serde_json::Map::new();
    for (name, bytes) in &files {
        std::fs::write(dir.path().join(name), bytes).unwrap();
        let sha256: String = Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        listed.insert(
            (*name).to_owned(),
            serde_json::json!({"bytes": bytes.len(), "sha256": sha256}),
        );
    }
    let manifest =
        serde_json::json!({"format": 1, "model": "tiny", "licence": "none", "files": listed});
    std::fs::write(
        dir.path().join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let package = Package::open(dir.path()).unwrap();
    (dir, package)
}

/// The backend as a start builds it: its files checked (`Package::check`'s rule), then made.
fn started(package: &Package, options: &Options) -> Result<OrtBackend, Error> {
    let mut package = package.clone();
    crate::check(&mut package, &options.lookaheads)?;
    OrtBackend::new(&package, options)
}

fn backend(package: &Package, rows: usize, max_span: usize) -> OrtBackend {
    ort();
    started(
        package,
        &Options {
            rows,
            max_span,
            lookaheads: vec![],
        },
    )
    .unwrap()
}

/// One stream's state as the tiny graphs define it.
#[derive(Clone, Debug, PartialEq)]
struct Model {
    channel: Vec<f32>,
    time: Vec<f32>,
    len: i64,
    g: [f32; 2],
    h: [f32; 2],
    c: [f32; 2],
}

impl Model {
    fn start() -> Self {
        let s = INIT_STATE;
        Self {
            channel: vec![0.0; 24],
            time: vec![0.0; 16],
            len: 0,
            g: [s[0], s[1]],
            h: [s[2], s[3]],
            c: [s[4], s[5]],
        }
    }

    /// One window: the tokens the graphs give, `[FRAMES, SYMBOLS]`.
    fn step(&mut self, window: &[f32]) -> Vec<i32> {
        let m = window.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let chmax = self
            .channel
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let tmax = self.time.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let base = ((m + chmax) + tmax) + self.len as f32;
        let enc = |d: usize, f: usize| base + (d as f32 * 0.25 + f as f32 * 0.125);
        let state = (
            self.g[0] + self.g[1],
            self.h[0] + self.h[1],
            self.c[0] + self.c[1],
        );
        let mut tokens = Vec::new();
        for f in 0..FRAMES {
            let v = ((enc(0, f) + state.0) + state.1) + state.2;
            tokens.push(((v.abs() * 16.0).floor() as i64 % 997) as i32);
            tokens.extend([BLANK; SYMBOLS - 1]);
        }
        for x in &mut self.channel {
            *x = *x * 0.5 + m;
        }
        for x in &mut self.time {
            *x = *x * 0.25 + m;
        }
        self.len += 1;
        let (first, last) = (enc(0, 0), enc(0, FRAMES - 1));
        self.g = self.g.map(|x| x + last);
        self.h = self.h.map(|x| x * 0.5 + first);
        self.c = self.c.map(|x| x * 0.25 + last);
        tokens
    }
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

    fn window(&mut self) -> Vec<f32> {
        (0..N_MELS * WINDOW)
            .map(|_| self.below(1 << 20) as f32 / (1 << 16) as f32 - 8.0)
            .collect()
    }
}

#[test]
fn steps_through_copies_starts_and_holes_give_the_graphs_arithmetic() {
    let (_dir, package) = tiny_package();
    let (streams, max_span) = (10, 3);
    let slots = streams;
    let rows = slots + 2;
    let mut b = backend(&package, rows, max_span);
    let mut layout = Layout::new(slots, rows, max_span);
    let mut model: Vec<Option<Model>> = vec![None; slots];
    let mut rng = Rng(0x5eed);
    let (mut runs_seen, mut copies, mut holes) = (0, 0, 0);
    for tick in 0..300 {
        for (s, m) in model.iter_mut().enumerate().take(streams) {
            match m {
                None if rng.below(3) == 0 => {
                    layout.reset(s);
                    *m = Some(Model::start());
                }
                Some(_) if rng.below(25) == 0 => {
                    layout.release(s);
                    *m = None;
                }
                _ => {}
            }
        }
        let step: Vec<usize> = (0..streams)
            .filter(|&s| model[s].is_some() && rng.below(2) == 0)
            .collect();
        if step.is_empty() {
            continue;
        }
        let runs = layout.plan(&step).unwrap();
        runs_seen += runs.len();
        copies += runs.iter().map(|r| r.copies.len()).sum::<usize>();
        holes += runs.iter().map(|r| r.len - r.members.len()).sum::<usize>();
        let windows: Vec<Vec<f32>> = step.iter().map(|_| rng.window()).collect();
        let features: Vec<f32> = windows.concat();
        let mut tokens = vec![BLANK; step.len() * FRAMES * SYMBOLS];
        b.step(0, &runs, &[], &features, &mut tokens).unwrap();
        for (pos, &s) in step.iter().enumerate() {
            let want = model[s].as_mut().unwrap().step(&windows[pos]);
            let got = &tokens[pos * FRAMES * SYMBOLS..(pos + 1) * FRAMES * SYMBOLS];
            assert_eq!(got, &want[..], "tick {tick}, slot {s} at position {pos}");
        }
    }
    assert!(
        runs_seen > 300 && copies > 20 && holes > 20,
        "{runs_seen} runs, {copies} copies, {holes} holes"
    );
}

#[test]
fn the_cache_length_moves_with_its_row() {
    let (_dir, package) = tiny_package();
    let mut b = backend(&package, 6, 6);
    let mut layout = Layout::new(4, 6, 6);
    let mut model = [
        Model::start(),
        Model::start(),
        Model::start(),
        Model::start(),
    ];
    let mut rng = Rng(7);
    let mut step =
        |b: &mut OrtBackend, layout: &mut Layout, slots: &[usize], model: &mut [Model]| {
            let runs = layout.plan(slots).unwrap();
            let windows: Vec<Vec<f32>> = slots.iter().map(|_| rng.window()).collect();
            let mut tokens = vec![BLANK; slots.len() * FRAMES * SYMBOLS];
            b.step(0, &runs, &[], &windows.concat(), &mut tokens)
                .unwrap();
            for (pos, &s) in slots.iter().enumerate() {
                assert_eq!(
                    tokens[pos * FRAMES * SYMBOLS..(pos + 1) * FRAMES * SYMBOLS],
                    model[s].step(&windows[pos])[..],
                    "slot {s}"
                );
            }
            runs
        };
    (0..4).for_each(|s| layout.reset(s));
    // Slot 0 runs ahead, so its cache length differs from the others'.
    for _ in 0..5 {
        step(&mut b, &mut layout, &[0], &mut model);
    }
    step(&mut b, &mut layout, &[1, 2, 3], &mut model);
    step(&mut b, &mut layout, &[1, 2, 3], &mut model);
    // Stepping with the others makes slot 0 a copy into their run.
    let runs = step(&mut b, &mut layout, &[1, 2, 3, 0], &mut model);
    assert!(
        runs.iter().any(|r| !r.copies.is_empty()),
        "slot 0 was copied: {runs:?}"
    );
    assert_eq!(model[0].len, 6);
    step(&mut b, &mut layout, &[0, 1, 2, 3], &mut model);
}

/// Every event of each of `streams` through one engine on the tiny backend.
fn engine_events(
    package: &Package,
    streams: &[(usize, Vec<f32>, Option<usize>)],
) -> Vec<Vec<Event>> {
    let mut config = Config::new(
        package.features(),
        package.filterbank.clone(),
        package.text(),
    );
    config.max_streams = 8;
    let backend = backend(package, config.max_streams + 2, 4);
    let clock = Arc::new(ManualClock::new());
    let (mut engine, handle) = Engine::new(config, backend, clock.clone()).unwrap();
    let mut sessions: Vec<Option<voxasr_engine::engine::Session>> =
        streams.iter().map(|_| None).collect();
    let mut events: Vec<Vec<Event>> = streams.iter().map(|_| Vec::new()).collect();
    for tick in 0..400 {
        for (i, (start, audio, finish)) in streams.iter().enumerate() {
            if tick == *start {
                sessions[i] = Some(
                    handle
                        .open(StreamConfig {
                            lookahead_ms: 160,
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
            let k = tick.wrapping_sub(*start);
            let chunks: Vec<&[f32]> = audio.chunks(320).collect();
            if k < chunks.len() {
                s.input
                    .try_send((clock.now(), Input::Audio(chunks[k].to_vec())))
                    .unwrap();
                if Some(k) == *finish {
                    s.input
                        .try_send((clock.now(), Input::Finish { tail: vec![] }))
                        .unwrap();
                }
            } else if k == chunks.len() {
                s.input
                    .try_send((clock.now(), Input::Close { tail: vec![] }))
                    .unwrap();
            }
        }
        engine.tick();
        for (i, s) in sessions.iter_mut().enumerate() {
            if let Some(s) = s {
                while let Ok(e) = s.events.try_recv() {
                    events[i].push(e);
                }
            }
        }
        if events
            .iter()
            .all(|e| matches!(e.last(), Some(Event::Closed)))
        {
            return events;
        }
    }
    panic!("not every stream closed");
}

#[test]
fn the_engine_on_this_backend_gives_each_stream_what_it_gets_alone() {
    let (_dir, package) = tiny_package();
    let mut rng = Rng(11);
    let streams: Vec<(usize, Vec<f32>, Option<usize>)> = (0..6)
        .map(|i| {
            let n = 8000 + rng.below(16_000) as usize;
            let audio: Vec<f32> = (0..n)
                .map(|j| ((j * (i + 3)) as f32 * 0.01).sin() * 0.3)
                .collect();
            (
                rng.below(20) as usize,
                audio,
                (i % 2 == 0).then_some(10 + i),
            )
        })
        .collect();
    let together = engine_events(&package, &streams);
    for (i, s) in streams.iter().enumerate() {
        let mut alone = s.clone();
        alone.0 = 0;
        assert_eq!(
            together[i],
            engine_events(&package, &[alone]).remove(0),
            "stream {i}"
        );
        assert!(
            together[i]
                .iter()
                .any(|e| matches!(e, Event::Partial { .. })),
            "stream {i} has tokens"
        );
    }
}

#[test]
fn warming_runs_every_session_and_leaves_the_rows_as_new() {
    let (_dir, package) = tiny_package();
    let mut b = backend(&package, 6, 4);
    // One session per group on the CPU provider, the one range 1 to 4.
    assert_eq!(b.warm().unwrap(), 1);
    let mut layout = Layout::new(4, 6, 4);
    let mut model = vec![Model::start(); 4];
    let mut rng = Rng(11);
    (0..4).for_each(|s| layout.reset(s));
    for _ in 0..3 {
        let slots = [0, 1, 2, 3];
        let runs = layout.plan(&slots).unwrap();
        let windows: Vec<Vec<f32>> = slots.iter().map(|_| rng.window()).collect();
        let mut tokens = vec![BLANK; slots.len() * FRAMES * SYMBOLS];
        b.step(0, &runs, &[], &windows.concat(), &mut tokens)
            .unwrap();
        for (pos, &s) in slots.iter().enumerate() {
            assert_eq!(
                tokens[pos * FRAMES * SYMBOLS..(pos + 1) * FRAMES * SYMBOLS],
                model[s].step(&windows[pos])[..],
                "slot {s}"
            );
        }
    }
}

#[test]
fn a_failures_message_is_one_line_whatever_its_cause_ends_with() {
    for cause in [
        "CUBLAS failure 3: initialization error ; expr=cublasCreate(&h);\n",
        "bad graph\n",
    ] {
        let msg = lookahead_failed(1120, cause.into(), &[160]).to_string();
        assert!(!msg.contains('\n'), "{msg:?}");
    }
}

#[test]
fn lookaheads_load_in_the_order_asked_and_step_in_the_packages() {
    ort();
    let (_dir, package) = tiny_package_of(&[160, 560], &[]);
    let b = started(
        &package,
        &Options {
            rows: 6,
            max_span: 4,
            lookaheads: vec![560, 160],
        },
    )
    .unwrap();
    let loaded: Vec<u32> = b.loaded().iter().map(|l| l.lookahead_ms).collect();
    assert_eq!(loaded, [560, 160]);
    assert!(b.loaded().iter().all(|l| l.runs == 1));
    let groups: Vec<u32> = b.spec().groups.iter().map(|g| g.lookahead_ms).collect();
    assert_eq!(groups, [160, 560]);
    for (i, ms) in groups.iter().enumerate() {
        assert_eq!(
            (b.groups[i].lookahead_ms, b.owner.sessions[i].lookahead_ms),
            (*ms, *ms),
            "group {i}'s buffers and sessions are its own lookahead's"
        );
    }
}

/// The tiny package's lookaheads at 160, 560 and 80 ms, 560's encoder
/// `broken`, a file that is not a graph; the error from loading them in
/// that order.
fn second_of_three_fails(broken: &'static str) -> Error {
    ort();
    let (_dir, package) = tiny_package_encoders(
        &[
            (160, "tiny_encoder.onnx"),
            (560, broken),
            (80, "tiny_encoder.onnx"),
        ],
        // A ModelProto with an IR version and no graph: the start's check
        // reads it through, and ONNX Runtime refuses it as it loads.
        &[(broken, b"\x08\x08")],
    );
    let options = Options {
        rows: 6,
        max_span: 4,
        lookaheads: vec![160, 560, 80],
    };
    match started(&package, &options) {
        Ok(_) => panic!("560 ms has no graph"),
        Err(e) => e,
    }
}

/// A graph's weights files are read from it at the check, so one that is
/// not a protobuf is refused there, naming it, before any lookahead loads.
#[test]
fn a_graph_that_is_not_a_protobuf_is_refused_at_the_start_check() {
    let (_dir, mut package) = tiny_package_encoders(
        &[(160, "tiny_encoder.onnx"), (560, "broken.onnx")],
        &[("broken.onnx", b"not a graph")],
    );
    let options = Options {
        rows: 6,
        max_span: 4,
        lookaheads: vec![160, 560],
    };
    let msg = crate::check(&mut package, &options.lookaheads)
        .unwrap_err()
        .to_string();
    assert!(msg.starts_with("broken.onnx: not an ONNX model"), "{msg}");
}

#[test]
fn a_lookahead_that_fails_after_another_loaded_names_both() {
    let msg = second_of_three_fails("broken.onnx").to_string();
    for part in ["560 ms lookahead", "loaded before it: 160 ms)"] {
        assert!(msg.contains(part), "{part:?} in {msg:?}");
    }
}

/// 160 ms on the encoder that keeps its weights outside, 560 ms on the one
/// that keeps them in.
fn package_with_weights_outside() -> (tempfile::TempDir, Package) {
    tiny_package_encoders(
        &[(160, "tiny_encoder_ext.onnx"), (560, "tiny_encoder.onnx")],
        &[
            ("tiny_encoder_ext.onnx", &fixture("tiny_encoder_ext.onnx")),
            ("tiny_encoder_ext.data", &fixture("tiny_encoder_ext.data")),
        ],
    )
}

fn cpu(lookaheads: Vec<u32>) -> Options {
    Options {
        rows: 6,
        max_span: 4,
        lookaheads,
    }
}

/// `Package::check`'s rule: a start checks each lookahead it loads, its graphs and the
/// files they keep weights in, and no other file.
#[test]
fn a_start_checks_the_graphs_it_loads_and_the_weights_they_keep_outside() {
    let (_dir, package) = package_with_weights_outside();
    let set = |lookaheads: Vec<u32>| {
        let mut p = package.clone();
        let mut got: Vec<String> = crate::check(&mut p, &lookaheads)
            .unwrap()
            .into_iter()
            .collect();
        got.sort();
        got
    };
    assert_eq!(
        set(vec![160]),
        [
            "tiny_encoder_ext.data",
            "tiny_encoder_ext.onnx",
            "tiny_greedy.onnx"
        ]
    );
    assert_eq!(set(vec![560]), ["tiny_encoder.onnx", "tiny_greedy.onnx"]);
    assert_eq!(
        set(vec![]),
        [
            "tiny_encoder.onnx",
            "tiny_encoder_ext.data",
            "tiny_encoder_ext.onnx",
            "tiny_greedy.onnx"
        ]
    );
}

#[test]
fn a_corrupt_file_no_loaded_lookahead_opens_does_not_stop_its_start() {
    let (dir, package) = package_with_weights_outside();
    let flip = |name: &str| {
        let path = dir.path().join(name);
        let mut b = std::fs::read(&path).unwrap();
        b[0] ^= 1;
        std::fs::write(&path, b).unwrap();
    };
    flip("tiny_encoder.onnx");
    let mut p = package.clone();
    crate::check(&mut p, &[160]).expect("160 ms opens no tiny_encoder.onnx");
    let mut p = package.clone();
    let e = crate::check(&mut p, &[560]).unwrap_err().to_string();
    assert!(e.starts_with("tiny_encoder.onnx does not match"), "{e}");
    flip("tiny_encoder_ext.data");
    let mut p = package.clone();
    let e = crate::check(&mut p, &[160]).unwrap_err().to_string();
    assert!(e.starts_with("tiny_encoder_ext.data does not match"), "{e}");
}

/// The set is what the backend opens: in a directory holding only the
/// files its start checks (and the manifest), the backend starts, so it
/// opened no other package file, ONNX Runtime's reads of the weights
/// included.
#[test]
fn the_backend_opens_no_package_file_its_start_did_not_check() {
    ort();
    let (dir, package) = package_with_weights_outside();
    for lookaheads in [vec![160], vec![560], vec![]] {
        let options = cpu(lookaheads.clone());
        let mut p = package.clone();
        let set = crate::check(&mut p, &options.lookaheads).unwrap();
        let only = tempfile::tempdir().unwrap();
        for name in set
            .iter()
            .map(String::as_str)
            .chain(voxasr_model::READ_AT_OPEN)
            .chain([voxasr_model::MANIFEST])
        {
            std::fs::copy(dir.path().join(name), only.path().join(name)).unwrap();
        }
        let mut p = Package::open(only.path()).expect("a file nobody reads may be missing");
        crate::check(&mut p, &options.lookaheads).unwrap();
        OrtBackend::new(&p, &options).unwrap_or_else(|e| {
            panic!("{lookaheads:?}: the backend opened a file its start did not check: {e}")
        });
    }
}

/// The tiny package at 160 ms with an encoder at each precision and state
/// (copies of tiny_encoder.onnx), named in its meta.json and manifest.
fn package_with_every_encoder() -> (tempfile::TempDir, Package) {
    let variants = [
        ("encoder_fp8", "tiny_encoder.fp8.onnx"),
        ("encoder_s16", "tiny_encoder.s16.onnx"),
        ("encoder_fp8_s16", "tiny_encoder.fp8.s16.onnx"),
    ];
    let graph = fixture("tiny_encoder.onnx");
    let (dir, _) = tiny_package_encoders(&[(160, "tiny_encoder.onnx")], &[]);
    let path = |name: &str| dir.path().join(name);
    let mut meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path("meta.json")).unwrap()).unwrap();
    for (field, name) in variants {
        meta["lookaheads"][0][field] = name.into();
        std::fs::write(path(name), &graph).unwrap();
    }
    std::fs::write(path("meta.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path("manifest.json")).unwrap()).unwrap();
    for name in variants.map(|v| v.1).into_iter().chain(["meta.json"]) {
        let bytes = std::fs::read(path(name)).unwrap();
        let sha256: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        manifest["files"][name] = serde_json::json!({"bytes": bytes.len(), "sha256": sha256});
    }
    std::fs::write(
        path("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let package = Package::open(dir.path()).unwrap();
    (dir, package)
}

/// A start checks the fp32 encoder and the greedy graph, the two it runs,
/// and no other encoder the package names: the FP8 and fp16-state graphs
/// stay unopened.
#[test]
fn a_start_checks_the_fp32_encoder_and_the_greedy_graph_alone() {
    let (_dir, package) = package_with_every_encoder();
    let mut p = package.clone();
    let set: Vec<String> = crate::check(&mut p, &[160]).unwrap().into_iter().collect();
    assert_eq!(set, ["tiny_encoder.onnx", "tiny_greedy.onnx"]);
    for other in [
        "tiny_encoder.s16.onnx",
        "tiny_encoder.fp8.onnx",
        "tiny_encoder.fp8.s16.onnx",
    ] {
        assert!(p.path(other).is_err(), "{other} opened");
    }
}
