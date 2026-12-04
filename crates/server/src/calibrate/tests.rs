use std::sync::atomic::AtomicBool;

use super::*;

fn steps() -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/tests/fixtures/steps.flac"))
        .unwrap()
}

/// The fake backend's audio, which must be the fixture its SHA-256 names.
fn audio(given: Option<PathBuf>) -> Audio {
    Audio {
        kind: calibration::Kind::LibriSpeech,
        given,
        wanted: crate::fake::calibration_audio(),
        archives: Vec::new(),
    }
}

fn with_audio() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(d.path().join("synthetic")).unwrap();
    std::fs::write(d.path().join("synthetic/steps.flac"), steps()).unwrap();
    d
}

const SHA: &str = "bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473";

fn maxima() -> BTreeMap<String, f32> {
    BTreeMap::from([("r1.pos".to_owned(), 1.5f32)])
}

#[test]
fn the_fake_backends_audio_is_the_audio_crates_stepped_tone() {
    assert!(datasets::present(
        with_audio().path(),
        &crate::fake::calibration_audio()
    ));
}

/// A given directory must hold every file; `<cache>/datasets` with no
/// archive to fetch from says what it lacks too.
#[test]
fn the_audio_is_a_directory_holding_every_file_or_what_it_lacks_is_said() {
    let (cache, stop) = (tempfile::tempdir().unwrap(), AtomicBool::new(false));
    let full = with_audio();
    assert_eq!(
        audio(Some(full.path().into())).dir(cache.path(), &stop),
        Ok(full.path().to_path_buf())
    );
    let empty = tempfile::tempdir().unwrap();
    let e = audio(Some(empty.path().into()))
        .dir(cache.path(), &stop)
        .unwrap_err();
    assert!(
        e.contains(&empty.path().display().to_string()) && e.contains("lacks 1 of its 1 files"),
        "{e}"
    );
    let e = audio(None).dir(cache.path(), &stop).unwrap_err();
    assert!(
        e.contains("datasets") && e.contains("lacks 1 of its 1 files"),
        "{e}"
    );
    std::fs::create_dir_all(cache.path().join("datasets/synthetic")).unwrap();
    std::fs::write(cache.path().join("datasets/synthetic/steps.flac"), steps()).unwrap();
    assert_eq!(
        audio(None).dir(cache.path(), &stop),
        Ok(cache.path().join("datasets"))
    );
}

/// A calibration writes its scales; a later call takes them and asks the
/// backend for nothing.
#[test]
fn a_calibration_is_written_and_then_taken() {
    let (cache, stop, a) = (
        tempfile::tempdir().unwrap(),
        AtomicBool::new(false),
        with_audio(),
    );
    let a = audio(Some(a.path().into()));
    let (s, from) = scales(
        cache.path(),
        SHA,
        &a,
        Box::new(|_, _| {
            Ok(Maxima {
                all: maxima(),
                by_audio: BTreeMap::new(),
            })
        }),
        &stop,
        None,
    )
    .unwrap();
    assert_eq!(s, calibration::scales(&maxima()).unwrap());
    let file = calibration::scales_path(cache.path(), SHA);
    assert!(
        matches!(&from, Scales::Calibrated { file: f, .. } if *f == file),
        "{from:?}"
    );
    let (again, from) = scales(
        cache.path(),
        SHA,
        &a,
        Box::new(|_, _| panic!("no calibration with the scales cached")),
        &stop,
        None,
    )
    .unwrap();
    assert_eq!((again, from), (s, Scales::Cache(file)));
}

/// A scales file not of this calibration is calibrated over; a backend's
/// failure leaves no file and says why.
#[test]
fn a_file_not_taken_is_calibrated_over_and_a_failure_writes_nothing() {
    let (cache, stop, a) = (
        tempfile::tempdir().unwrap(),
        AtomicBool::new(false),
        with_audio(),
    );
    let a = audio(Some(a.path().into()));
    let file = calibration::scales_path(cache.path(), SHA);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, b"{}").unwrap();
    let (_, from) = scales(
        cache.path(),
        SHA,
        &a,
        Box::new(|_, _| {
            Ok(Maxima {
                all: maxima(),
                by_audio: BTreeMap::new(),
            })
        }),
        &stop,
        None,
    )
    .unwrap();
    assert!(matches!(from, Scales::Calibrated { .. }), "{from:?}");
    assert!(
        calibration::read_scales(cache.path(), SHA, calibration::Kind::LibriSpeech)
            .unwrap()
            .is_some()
    );
    let other = tempfile::tempdir().unwrap();
    let e = scales(
        other.path(),
        SHA,
        &a,
        Box::new(|_, _| Err("the card is gone".into())),
        &stop,
        None,
    )
    .unwrap_err();
    assert_eq!(e, "the card is gone");
    assert!(!calibration::scales_path(other.path(), SHA).exists());
}

/// A given directory's file under its name with other bytes is not the
/// file: the directory lacks it.
#[test]
fn a_given_directory_holding_other_bytes_lacks_the_file() {
    let (cache, stop, given) = (
        tempfile::tempdir().unwrap(),
        AtomicBool::new(false),
        with_audio(),
    );
    std::fs::write(given.path().join("synthetic/steps.flac"), b"other bytes").unwrap();
    let e = audio(Some(given.path().into()))
        .dir(cache.path(), &stop)
        .unwrap_err();
    assert!(e.contains("lacks 1 of its 1 files"), "{e}");
}

/// A given directory lacking a file is not fetched into, archives or not.
#[test]
fn a_given_directory_is_never_fetched_into() {
    let (cache, stop) = (tempfile::tempdir().unwrap(), AtomicBool::new(false));
    let empty = tempfile::tempdir().unwrap();
    let a = Audio {
        kind: calibration::Kind::LibriSpeech,
        given: Some(empty.path().into()),
        wanted: crate::fake::calibration_audio(),
        // Nothing listens on port 1.
        archives: vec![Archive {
            set: "synthetic",
            urls: &["https://127.0.0.1:1/synthetic.tar.gz"],
            bytes: 1,
            sha256: "",
        }],
    };
    let e = a.dir(cache.path(), &stop).unwrap_err();
    assert!(e.contains("lacks 1 of its 1 files"), "{e}");
}

/// One step's readings: `kv_in`'s new frames, `k` on an unfilled slot,
/// and `maxima`.
fn step(maxima: &[(&str, f32)], frames: &[f32], unfilled: f32) -> Readings {
    Readings {
        maxima: maxima.iter().map(|&(r, m)| (r.to_owned(), m)).collect(),
        frames: BTreeMap::from([("layers.0.kv_in".to_owned(), frames.to_vec())]),
        unfilled: BTreeMap::from([("layers.0.k".to_owned(), unfilled)]),
    }
}

/// A NaN read anywhere, a step's maximum, a frame of the window's or of
/// the cache's, an unfilled slot or either side of a merge, is a NaN to
/// the rule, which refuses it naming the role.
#[test]
fn a_nan_reading_reaches_the_rules_refusal() {
    let refused = |m: &BTreeMap<String, f32>, role: &str| {
        let e = calibration::scales(m).unwrap_err();
        assert!(e.contains(role), "{e}");
    };
    let nan = f32::NAN;
    let role = "r1.pre_out";
    let of = |m: f32| Maxima {
        all: BTreeMap::from([(role.to_owned(), m)]),
        by_audio: BTreeMap::from([("mulaw", BTreeMap::from([(role.to_owned(), m)]))]),
    };
    for (a, b) in [(1.0, nan), (nan, 1.0)] {
        let mut m = of(a);
        m.merge(of(b));
        assert!(
            m.all[role].is_nan() && m.by_audio["mulaw"][role].is_nan(),
            "{a} then {b}: {m:?}"
        );
        refused(&m.all, role);
    }
    let mut m = Maxima::default();
    m.merge(of(nan));
    assert!(m.all[role].is_nan(), "into nothing: {m:?}");

    let kv = "layers.0.kv_in";
    for steps in [
        vec![step(&[], &[nan, 1.0], 0.0)],
        vec![step(&[], &[nan, 1.0], 0.0), step(&[], &[1.0, 1.0], 0.0)],
    ] {
        let w = steps.len() - 1;
        let read = at_window(&steps, w, 2, 4);
        assert!(read[kv].is_nan(), "window {w}: {read:?}");
        refused(&read, kv);
    }
    for (m, u, what) in [
        (1.0, nan, "an unfilled slot"),
        (nan, 0.0, "a step's maximum"),
    ] {
        let read = at_window(&[step(&[("layers.0.k", m)], &[1.0], u)], 0, 1, 4);
        assert!(read["layers.0.k"].is_nan(), "{what}: {read:?}");
        refused(&read, "layers.0.k");
    }
}

/// The cache spanning role at a window reads the `left` encoder frames
/// before the window's own and not one more: two frames a step and a cache
/// of four, so window 3's own are frames 6 and 7 and the cache holds 2 to 5.
#[test]
fn the_cache_span_holds_its_left_frames_and_not_one_more() {
    let (frames, left) = (2, 4);
    let with_hot = |hot: usize| {
        let steps: Vec<_> = (0..4)
            .map(|s| {
                let fs: Vec<f32> = (0..frames)
                    .map(|i| if s * frames + i == hot { 9.0 } else { 1.0 })
                    .collect();
                step(&[], &fs, 0.0)
            })
            .collect();
        at_window(&steps, 3, frames, left)["layers.0.kv_in"]
    };
    for (hot, want) in [(7, 9.0), (6, 9.0), (5, 9.0), (2, 9.0), (1, 1.0), (0, 1.0)] {
        assert_eq!(with_hot(hot), want, "the largest on frame {hot}");
    }
}

mod driver {
    use voxasr_engine::fake::stand_in_value;
    use voxasr_engine::features::{Filterbank, Scratch, Stream};
    use voxasr_model::calibration::{Audio as Encoded, Window};

    use super::*;

    fn model() -> voxasr_model::Model {
        let d = tempfile::tempdir().unwrap();
        voxasr_model::synthetic::write_release(d.path());
        voxasr_model::release::Release::open(d.path(), &voxasr_model::synthetic::BUILT)
            .unwrap()
            .model
    }

    fn steps_dir() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("synthetic")).unwrap();
        std::fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/tests/fixtures/steps.flac"),
            d.path().join("synthetic/steps.flac"),
        )
        .unwrap();
        d
    }

    fn at(window: usize, audio: Encoded) -> Window {
        Window {
            id: "steps".into(),
            set: "synthetic".into(),
            audio,
            window,
        }
    }

    /// Every feature frame of `samples` as the engine's features compute
    /// them, each a frame's stand-in value: its largest.
    fn frames(model: &voxasr_model::Model, samples: &[f32]) -> Vec<f32> {
        let fb = Filterbank::new(model.features(), &model.filterbank);
        let (mut s, mut scratch) = (Stream::default(), Scratch::new(&fb));
        s.accept(samples);
        s.compute(&fb, &mut scratch);
        let n_mels = model.features.n_mels;
        (0..s.frames_computed())
            .map(|i| {
                s.frame(i, n_mels)
                    .iter()
                    .fold(0f32, |p, &x| p.max(stand_in_value(x)))
            })
            .collect()
    }

    fn run(
        model: &voxasr_model::Model,
        ms: u32,
        windows: &[Window],
        dir: &Path,
    ) -> Result<BTreeMap<String, f32>, String> {
        let backend = crate::fake::scripted(model, 2, 2, &[ms]);
        lookahead_maxima(model, ms, windows, dir, backend, &AtomicBool::new(false)).map(|m| m.all)
    }

    /// At window `k`: `pre_out` is the largest over its feature frames, the
    /// attention input over its new ones, and the cache spanning role over
    /// its new ones and those of the encoder frames the cache holds before
    /// it, `left` of them or as many as there are.
    #[test]
    fn each_window_is_read_at_its_own_step_and_the_cache_spans_its_frames() {
        let (model, dir) = (model(), steps_dir());
        let l = *model
            .lookaheads
            .iter()
            .find(|l| l.lookahead_ms == 160)
            .unwrap();
        let f = l.framing();
        let (sub, shift) = (f.subsampling(), f.subsampling() * f.frames());
        let left = model.encoder.cache_last_channel[1];
        let samples = utterance(dir.path(), &at(0, Encoded::Linear16)).unwrap();
        let feats = frames(&model, &samples);
        let max = |r: std::ops::Range<isize>| {
            r.map(|i| feats[usize::try_from(i).unwrap()])
                .fold(0f32, f32::max)
        };
        for k in 1..=14 {
            let got = run(&model, 160, &[at(k, Encoded::Linear16)], dir.path()).unwrap();
            let end = f.end(k) as isize;
            let new = end - shift as isize;
            let first_new = f.end(0) as isize - shift as isize;
            let cached_from = (new - (left * sub) as isize).max(first_new);
            let r = l.right;
            assert_eq!(
                got[&format!("r{r}.pre_out")],
                max(f.start(k)..end),
                "window {k}"
            );
            assert_eq!(
                got[&format!("r{r}.layers.0.att_in")],
                max(new..end),
                "window {k}"
            );
            assert_eq!(
                got[&format!("r{r}.layers.0.kv_in")],
                max(cached_from..end),
                "window {k}"
            );
            // Until `left` frames have gone by, the cache holds unfilled slots.
            let k_role = got[&format!("r{r}.layers.0.k")];
            match k * f.frames() < left {
                true => assert_eq!(k_role, voxasr_engine::fake::UNFILLED, "window {k}"),
                false => assert_eq!(k_role, max(new..end), "window {k}"),
            }
        }
        assert!(
            left == 2 * f.frames(),
            "windows 1 and 2 sit either side of a full cache"
        );
    }

    /// Several windows give each role its largest reading over them.
    #[test]
    fn windows_give_each_role_its_largest() {
        let (model, dir) = (model(), steps_dir());
        let ws = [
            at(2, Encoded::Linear16),
            at(6, Encoded::Linear16),
            at(4, Encoded::Mulaw),
        ];
        let all = run(&model, 160, &ws, dir.path()).unwrap();
        let each: Vec<_> = ws
            .iter()
            .map(|w| run(&model, 160, std::slice::from_ref(w), dir.path()).unwrap())
            .collect();
        for (role, &m) in &all {
            let top = each.iter().map(|e| e[role]).fold(0f32, f32::max);
            assert_eq!(m, top, "{role}");
        }
        assert_eq!(all.len(), 4, "{all:?}");
    }

    /// The mu-law utterance is the tone through 8 kHz G.711 and back: each
    /// 80 ms step's level within a decibel of the linear16 one's.
    #[test]
    fn the_mulaw_utterance_keeps_each_steps_level() {
        let dir = steps_dir();
        let lin = utterance(dir.path(), &at(0, Encoded::Linear16)).unwrap();
        let mu = utterance(dir.path(), &at(0, Encoded::Mulaw)).unwrap();
        assert!(
            lin.len().abs_diff(mu.len()) < 400,
            "{} and {}",
            lin.len(),
            mu.len()
        );
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        for s in 1..lin.len() / 1280 - 1 {
            let (a, b) = (
                rms(&lin[s * 1280 + 160..(s + 1) * 1280 - 160]),
                rms(&mu[s * 1280 + 160..(s + 1) * 1280 - 160]),
            );
            let db = 20.0 * (b / a).log10();
            assert!(db.abs() < 1.0, "step {s}: {db:.2} dB");
        }
    }

    #[test]
    fn a_window_past_its_utterance_is_refused_naming_it() {
        let (model, dir) = (model(), steps_dir());
        let e = run(&model, 160, &[at(500, Encoded::Linear16)], dir.path()).unwrap_err();
        assert!(e.contains("synthetic/steps") && e.contains("500"), "{e}");
    }

    #[test]
    fn a_set_stop_ends_the_driver() {
        let (model, dir) = (model(), steps_dir());
        let backend = crate::fake::scripted(&model, 2, 2, &[160]);
        let e = lookahead_maxima(
            &model,
            160,
            &[at(1, Encoded::Linear16)],
            dir.path(),
            backend,
            &AtomicBool::new(true),
        )
        .unwrap_err();
        assert!(e.contains("stopped"), "{e}");
    }
}

/// With a file to keep them in, a calibration writes each role's maximum
/// there as its float32 bits.
#[test]
fn a_calibration_keeps_its_maxima_where_asked() {
    let (cache, stop, a) = (
        tempfile::tempdir().unwrap(),
        AtomicBool::new(false),
        with_audio(),
    );
    let a = audio(Some(a.path().into()));
    let kept = cache.path().join("maxima.json");
    scales(
        cache.path(),
        SHA,
        &a,
        Box::new(|_, _| {
            Ok(Maxima {
                all: maxima(),
                by_audio: BTreeMap::new(),
            })
        }),
        &stop,
        Some(&kept),
    )
    .unwrap();
    let bits: BTreeMap<String, u32> =
        serde_json::from_slice(&std::fs::read(&kept).unwrap()).unwrap();
    assert_eq!(
        bits,
        BTreeMap::from([("r1.pos".to_owned(), 1.5f32.to_bits())])
    );
}

/// The kept maxima: every role's over all windows, and beside it each
/// encoding's alone, whose larger is the whole's.
#[test]
fn the_kept_maxima_are_split_by_encoding_too() {
    use voxasr_model::calibration::{Audio as Encoded, Window};
    let d = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_release(d.path());
    let model = voxasr_model::release::Release::open(d.path(), &voxasr_model::synthetic::BUILT)
        .unwrap()
        .model;
    let dir = with_audio();
    let ws: Vec<Window> = [(Encoded::Linear16, 3), (Encoded::Mulaw, 5)]
        .map(|(audio, window)| Window {
            id: "steps".into(),
            set: "synthetic".into(),
            audio,
            window,
        })
        .to_vec();
    let backend = crate::fake::scripted(&model, 2, 2, &[160]);
    let m = lookahead_maxima(
        &model,
        160,
        &ws,
        dir.path(),
        backend,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(
        m.by_audio.keys().copied().collect::<Vec<_>>(),
        ["linear16", "mulaw"]
    );
    for (role, &all) in &m.all {
        let each = m.by_audio.values().map(|e| e[role]).fold(0f32, f32::max);
        assert_eq!(all, each, "{role}");
    }
    let (cache, stop) = (tempfile::tempdir().unwrap(), AtomicBool::new(false));
    let a = audio(Some(dir.path().into()));
    let kept = cache.path().join("maxima.json");
    let m2 = m.clone();
    scales(
        cache.path(),
        SHA,
        &a,
        Box::new(move |_, _| Ok(m2)),
        &stop,
        Some(&kept),
    )
    .unwrap();
    for (name, want) in [
        ("maxima.json", &m.all),
        ("maxima.linear16.json", &m.by_audio["linear16"]),
        ("maxima.mulaw.json", &m.by_audio["mulaw"]),
    ] {
        let bits: BTreeMap<String, u32> =
            serde_json::from_slice(&std::fs::read(cache.path().join(name)).unwrap()).unwrap();
        let got: BTreeMap<String, f32> = bits
            .into_iter()
            .map(|(k, b)| (k, f32::from_bits(b)))
            .collect();
        assert_eq!(&got, want, "{name}");
    }
}

/// The path report's first stage, the fp16 path alone: NeMo's own
/// window features (tools/cuda/nemo_windows.py) stepped through the
/// instrumented fp16 backend, its caches carried by its own steps, read at
/// each sample's window as calibration reads it, kept as `voxasr calibrate
/// --maxima` keeps them, for tools/cuda/path_report.py:
///
///     VOXASR_PACKAGE=<package> VOXASR_NEMO_WINDOWS=<dir> VOXASR_MAXIMA=<file> \
///         VOXASR_CUDA_INCLUDE=<dir> VOXASR_CUBIN_CACHE=<dir> cargo nextest run -p voxasr-server \
///         --all-features --run-ignored only -E 'test(probe_nemo_windows_)'
#[test]
#[ignore = "a probe: the path report's first stage, on a GPU machine"]
fn probe_nemo_windows_through_the_instrumented_backend() {
    use voxasr_engine::backend::{Backend, Instrumented};
    use voxasr_engine::layout::Run;
    let need =
        |k: &str| PathBuf::from(std::env::var_os(k).unwrap_or_else(|| panic!("{k} is not set")));
    let mut package = voxasr_model::Package::open(need("VOXASR_PACKAGE")).unwrap();
    voxasr_backend_cuda::backend::check(&mut package, voxasr_model::Precision::Fp16).unwrap();
    let model = package.model();
    let (windows, keep) = (need("VOXASR_NEMO_WINDOWS"), need("VOXASR_MAXIMA"));
    let left = model.encoder.cache_last_channel[1];
    let mut all = Maxima::default();
    for l in &model.lookaheads {
        let options = voxasr_backend_cuda::backend::Options {
            rows: Some(3),
            tick: std::time::Duration::from_millis(20),
            max_span: 3,
            lookaheads: vec![l.lookahead_ms],
            precision: voxasr_model::Precision::Fp16,
            device: 0,
            cuda_include: need("VOXASR_CUDA_INCLUDE"),
            cubin_cache: need("VOXASR_CUBIN_CACHE"),
            max_step_rows: None,
            buckets: Vec::new(),
            margins: false,
            instrument: true,
        };
        let runtime = package
            .runtime(voxasr_model::Precision::Fp16)
            .unwrap()
            .unwrap();
        let mut backend =
            voxasr_backend_cuda::backend::CudaBackend::with(&model, runtime, &options).unwrap();
        let dir = windows.join(l.lookahead_ms.to_string());
        let feats = voxasr_backend_cuda::Blob::open(&dir).unwrap();
        let samples: Vec<voxasr_model::calibration::Window> =
            serde_json::from_slice(&std::fs::read(dir.join("samples.json")).unwrap()).unwrap();
        let spec = backend.spec().clone();
        let tokens_per = l.framing().frames() * spec.symbols;
        let t0 = std::time::Instant::now();
        for (i, w) in samples.iter().enumerate() {
            let (f, shape) = feats.f32s(&format!("f{i}")).unwrap();
            let per = shape[1] * shape[2];
            assert_eq!(shape[0], w.window + 1, "sample {i}");
            let mut steps = Vec::new();
            for k in 0..shape[0] {
                let run = Run {
                    start: 0,
                    len: 1,
                    read: 0,
                    members: vec![(0, 0)],
                    copies: Vec::new(),
                    inits: if k == 0 { vec![0] } else { Vec::new() },
                };
                let mut tokens = vec![spec.blank; tokens_per];
                backend
                    .step(0, &[run], &[], &f[k * per..(k + 1) * per], &mut tokens)
                    .unwrap();
                steps.push(backend.readings());
            }
            let read = at_window(&steps, w.window, l.framing().frames(), left);
            let named: BTreeMap<String, f32> = read
                .into_iter()
                .map(|(role, m)| (format!("r{}.{role}", l.right), m))
                .collect();
            let kept =
                voxasr_model::calibration::roles(l.right, model.encoder.cache_last_channel[0]);
            let named: BTreeMap<String, f32> = named
                .into_iter()
                .filter(|(k, _)| kept.contains(k))
                .collect();
            all.merge(Maxima {
                all: named.clone(),
                by_audio: BTreeMap::from([(audio_name(w.audio), named)]),
            });
        }
        eprintln!(
            "{} ms: {} samples in {:.1} s",
            l.lookahead_ms,
            samples.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    let write = |path: &Path, m: &BTreeMap<String, f32>| {
        let bits: BTreeMap<&String, u32> = m.iter().map(|(k, v)| (k, v.to_bits())).collect();
        std::fs::write(path, serde_json::to_vec_pretty(&bits).unwrap()).unwrap();
    };
    write(&keep, &all.all);
    for (audio, m) in &all.by_audio {
        write(&keep.with_extension(format!("{audio}.json")), m);
    }
}

/// A FLEURS window's recording is its float WAV rounded to 16 bits, to
/// nearest and clipped, as a client would send it.
#[test]
fn a_fleurs_recording_is_its_float_samples_rounded_to_16_bits() {
    let x: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.37).sin() * 1.2).collect();
    let mut fmt = Vec::new();
    for v in [3u16, 1] {
        fmt.extend(v.to_le_bytes());
    }
    fmt.extend(16_000u32.to_le_bytes());
    fmt.extend(64_000u32.to_le_bytes());
    for v in [4u16, 32, 0] {
        fmt.extend(v.to_le_bytes());
    }
    let data: Vec<u8> = x.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut wav = b"RIFF\0\0\0\0WAVE".to_vec();
    for (id, c) in [
        (b"fmt ", fmt),
        (b"fact", 1600u32.to_le_bytes().to_vec()),
        (b"data", data),
    ] {
        wav.extend(id);
        wav.extend((c.len() as u32).to_le_bytes());
        wav.extend(&c);
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("en_us")).unwrap();
    std::fs::write(dir.path().join("en_us/1.wav"), &wav).unwrap();
    let w = calibration::Window {
        id: "1.wav".into(),
        set: "en_us".into(),
        audio: calibration::Audio::Linear16,
        window: 0,
    };
    let got = utterance(dir.path(), &w).unwrap();
    let want: Vec<f32> = x
        .iter()
        .map(|&v| f32::from((v * 32768.0).round().clamp(-32768.0, 32767.0) as i16) / 32768.0)
        .collect();
    assert_eq!(&got[..want.len()], &want[..]);
    assert!(got[want.len()..].iter().all(|&v| v == 0.0));
    let w = calibration::Window {
        id: "2.wav".into(),
        ..w
    };
    assert!(utterance(dir.path(), &w).unwrap_err().contains("2.wav"));
}
