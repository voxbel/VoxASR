use super::*;
use sha2::{Digest, Sha256};

/// A small package: four pieces and the blank, a 2-mel filterbank over an
/// 8-point FFT, a prediction network of width 2 and one layer, and graphs
/// that are only bytes.
struct Fixture {
    dir: tempfile::TempDir,
    files: BTreeMap<String, Vec<u8>>,
    meta: serde_json::Value,
    format: u32,
    /// The manifest's `precision`, absent where None.
    precision: Option<serde_json::Value>,
}

fn le(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Fixture {
    fn new() -> Self {
        let meta = serde_json::json!({
            "features": {"n_fft": 8, "win_length": 6, "hop_length": 2, "n_mels": 2, "preemph": 0.97, "log_guard": 5.960_464_5e-8},
            "encoder": {"cache_last_channel": [2, 3, 4], "cache_last_time": [2, 4, 2]},
            "decoder": {"blank": 4, "symbols": 10, "pred_hidden": 2, "pred_layers": 1, "enc_dim": 3},
            "punctuation": [".", ","],
            "lookaheads": [{
                "lookahead_ms": 160, "right": 1,
                "framing": {"first": 25, "window": 25, "shift": 16, "frames": 2},
                "encoder": "encoder-r1.onnx", "greedy": "greedy-r1.onnx"
            }]
        });
        let mut files = BTreeMap::new();
        files.insert(
            TOKENS.to_owned(),
            "<unk> 0\n\u{2581}a 1\nb 2\n. 3\n<blk> 4\n"
                .as_bytes()
                .to_vec(),
        );
        files.insert(
            FILTERBANK.to_owned(),
            le(&(0..10).map(|i| i as f32 / 10.0).collect::<Vec<_>>()),
        );
        files.insert(INIT_STATE.to_owned(), le(&[0.5, -0.5, 1.0, 2.0, 3.0, 4.0]));
        files.insert("encoder-r1.onnx".to_owned(), b"an encoder".to_vec());
        files.insert("greedy-r1.onnx".to_owned(), b"a greedy search".to_vec());
        Self {
            dir: tempfile::tempdir().unwrap(),
            files,
            meta,
            format: FORMAT,
            precision: Some("fp8".into()),
        }
    }

    /// Every file and a manifest listing them all.
    /// The package, in a directory of its own inside the temporary one.
    fn write(&self) -> PathBuf {
        let dir = self.dir.path().join("pkg");
        std::fs::create_dir_all(&dir).unwrap();
        let mut listed = serde_json::Map::new();
        let meta = serde_json::to_vec(&self.meta).unwrap();
        for (name, bytes) in self.files.iter().chain([(&META.to_owned(), &meta)]) {
            // A name outside the package is listed, never written.
            if crate::inside(name).is_some() {
                std::fs::write(dir.join(name), bytes).unwrap();
            }
            let sha256: String = Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            listed.insert(
                name.clone(),
                serde_json::json!({"bytes": bytes.len(), "sha256": sha256}),
            );
        }
        let mut manifest = serde_json::json!({
            "format": self.format,
            "model": "nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a",
            "licence": "NVIDIA Open Model License",
            "files": listed,
        });
        if let Some(p) = &self.precision {
            manifest["precision"] = p.clone();
        }
        std::fs::write(dir.join(MANIFEST), serde_json::to_vec(&manifest).unwrap()).unwrap();
        dir
    }
}

fn open(f: &Fixture) -> Result<Package, PackageError> {
    Package::open(f.write())
}

#[test]
fn a_sealed_package_opens_with_what_was_written() {
    let f = Fixture::new();
    let p = open(&f).unwrap();
    assert_eq!(p.pieces, ["<unk>", "\u{2581}a", "b", ".", "<blk>"]);
    assert_eq!(p.filterbank.len(), 10);
    assert_eq!(p.filterbank[3], 0.3);
    assert_eq!(p.init_state, [0.5, -0.5, 1.0, 2.0, 3.0, 4.0]);
    let l = p.lookahead(160).unwrap().clone();
    assert_eq!(p.framing(&l), Framing::new(25, 25, 16, 2).unwrap());
    let mut p = p;
    p.check([l.encoder.as_str()]).unwrap();
    assert_eq!(
        p.path(&l.encoder).unwrap(),
        f.dir.path().join("pkg/encoder-r1.onnx")
    );
    assert_eq!(p.features().n_mels, 2);
    assert_eq!(p.text().segment(&[1, 2, 3]), "ab.");
    assert!(p.lookahead(560).is_none());
}

/// The model a package gives is its metadata, tokens, filterbank and state.
#[test]
fn a_package_gives_the_model_its_files_hold() {
    let p = open(&every_lookahead()).unwrap();
    let m = p.model();
    assert_eq!(
        (&m.features, &m.encoder, &m.decoder, &m.punctuation),
        (
            &p.meta.features,
            &p.meta.encoder,
            &p.meta.decoder,
            &p.meta.punctuation
        )
    );
    let framings: Vec<(u32, usize, FramingSpec)> = p
        .meta
        .lookaheads
        .iter()
        .map(|l| (l.lookahead_ms, l.right, l.framing))
        .collect();
    let got: Vec<(u32, usize, FramingSpec)> = m
        .lookaheads
        .iter()
        .map(|l| (l.lookahead_ms, l.right, l.framing))
        .collect();
    assert_eq!(got, framings);
    assert_eq!(
        (&m.pieces, &m.filterbank, &m.init_state),
        (&p.pieces, &p.filterbank, &p.init_state)
    );
}

/// The files the package reads itself: checked at open.
const READ_AT_OPEN: [&str; 4] = [META, TOKENS, FILTERBANK, INIT_STATE];

/// Flips one bit of `name`'s first byte in `dir`; the good bytes.
fn corrupt(dir: &Path, name: &str) -> Vec<u8> {
    let path = dir.join(name);
    let good = std::fs::read(&path).unwrap();
    let mut bad = good.clone();
    bad[0] ^= 1;
    std::fs::write(&path, &bad).unwrap();
    good
}

#[test]
fn a_changed_byte_in_a_file_the_package_reads_is_refused_at_open() {
    let f = Fixture::new();
    let dir = f.write();
    for name in READ_AT_OPEN {
        let good = corrupt(&dir, name);
        assert!(
            matches!(Package::open(&dir), Err(PackageError::Hash { file }) if file == name),
            "{name}"
        );
        std::fs::write(dir.join(name), &good).unwrap();
    }
    assert!(Package::open(&dir).is_ok());
}

/// `Package::check`'s rule: a file the server does not read is not checked at start, and
/// one it reads is, when its backend asks for it.
#[test]
fn a_changed_byte_in_a_graph_is_refused_only_where_it_is_checked() {
    let f = Fixture::new();
    let dir = f.write();
    corrupt(&dir, "encoder-r1.onnx");
    let mut p = Package::open(&dir).expect("open reads no graph");
    p.check(["greedy-r1.onnx"])
        .expect("the other graph is whole");
    assert!(
        matches!(p.check(["encoder-r1.onnx"]), Err(PackageError::Hash { file }) if file == "encoder-r1.onnx")
    );
}

#[test]
fn a_listed_file_of_another_size_or_missing_is_refused_when_checked() {
    let f = Fixture::new();
    let dir = f.write();
    let path = dir.join("encoder-r1.onnx");
    std::fs::write(&path, b"an encoder!").unwrap();
    let mut p = Package::open(&dir).expect("open reads no graph");
    assert!(matches!(
        p.check(["encoder-r1.onnx"]),
        Err(PackageError::Size {
            got: 11,
            want: 10,
            ..
        })
    ));
    std::fs::remove_file(&path).unwrap();
    let mut p = Package::open(&dir).expect("a missing graph nobody reads");
    assert!(matches!(
        p.check(["encoder-r1.onnx"]),
        Err(PackageError::Io { path: at, .. }) if at == path
    ));
    std::fs::remove_file(dir.join(INIT_STATE)).unwrap();
    assert!(matches!(Package::open(&dir), Err(PackageError::Io { .. })));
}

/// A backend opens package files through `path`, so one that opens a file
/// its start did not check fails there.
#[test]
fn a_path_is_given_only_for_a_file_checked_at_start() {
    let f = Fixture::new();
    let mut p = open(&f).unwrap();
    for name in READ_AT_OPEN.into_iter().chain([MANIFEST]) {
        assert!(p.path(name).is_ok(), "{name}");
    }
    assert!(
        matches!(p.path("encoder-r1.onnx"), Err(PackageError::Unchecked(n)) if n == "encoder-r1.onnx")
    );
    p.check(["encoder-r1.onnx"]).unwrap();
    assert!(p.path("encoder-r1.onnx").is_ok());
    assert!(matches!(
        p.path("greedy-r1.onnx"),
        Err(PackageError::Unchecked(_))
    ));
    assert!(matches!(p.check(["nope.onnx"]), Err(PackageError::Unlisted(n)) if n == "nope.onnx"));
}

/// The files are hashed several at once; the error names the same file
/// whatever order the threads finish in: the first bad one by name.
#[test]
fn of_several_bad_files_check_names_the_first_by_name() {
    let mut f = Fixture::new();
    for i in 0..40 {
        f.files
            .insert(format!("w{i:02}.bin"), vec![i as u8; 4096 + i]);
    }
    let dir = f.write();
    let names: Vec<String> = (0..40).map(|i| format!("w{i:02}.bin")).collect();
    let all = || names.iter().map(String::as_str).rev();
    let mut p = Package::open(&dir).unwrap();
    p.check(all()).unwrap();
    for bad in ["w31.bin", "w07.bin", "w23.bin"] {
        corrupt(&dir, bad);
    }
    let mut p = Package::open(&dir).unwrap();
    for _ in 0..5 {
        assert!(
            matches!(p.check(all()), Err(PackageError::Hash { file }) if file == "w07.bin"),
            "the first by name"
        );
    }
}

#[test]
fn a_file_the_metadata_names_must_be_listed() {
    let mut f = Fixture::new();
    f.meta["lookaheads"][0]["greedy"] = "greedy-r13.onnx".into();
    assert!(matches!(open(&f), Err(PackageError::Unlisted(name)) if name == "greedy-r13.onnx"));
    let mut f = Fixture::new();
    f.files.remove(INIT_STATE);
    assert!(matches!(open(&f), Err(PackageError::Unlisted(name)) if name == INIT_STATE));
}

#[test]
fn a_listed_path_outside_the_package_is_refused() {
    let mut f = Fixture::new();
    f.files.insert("../escape".to_owned(), b"x".to_vec());
    assert!(matches!(open(&f), Err(PackageError::Outside(name)) if name == "../escape"));
    assert!(
        !f.dir.path().join("escape").exists(),
        "the fixture wrote outside its package"
    );
}

#[test]
fn another_format_is_refused() {
    let mut f = Fixture::new();
    f.format = 2;
    assert!(matches!(open(&f), Err(PackageError::Format { got: 2 })));
}

#[test]
fn tokens_must_be_numbered_in_order_with_the_blank_last() {
    let mut f = Fixture::new();
    f.files
        .insert(TOKENS.to_owned(), b"<unk> 0\nb 2\n".to_vec());
    assert!(matches!(
        open(&f),
        Err(PackageError::Tokens { line: 2, .. })
    ));
    let mut f = Fixture::new();
    f.meta["decoder"]["blank"] = 3.into();
    assert!(matches!(
        open(&f),
        Err(PackageError::Blank {
            blank: 3,
            tokens: 5
        })
    ));
}

#[test]
fn a_piece_may_hold_a_space() {
    let mut f = Fixture::new();
    f.files.insert(
        TOKENS.to_owned(),
        "<unk> 0\na b 1\nc 2\n. 3\n<blk> 4\n".as_bytes().to_vec(),
    );
    assert_eq!(open(&f).unwrap().pieces[1], "a b");
}

#[test]
fn a_filterbank_or_starting_state_of_the_wrong_size_is_refused() {
    let mut f = Fixture::new();
    f.files.insert(FILTERBANK.to_owned(), le(&[0.0; 9]));
    assert!(matches!(
        open(&f),
        Err(PackageError::Floats {
            file: FILTERBANK,
            got: 9,
            want: 10
        })
    ));
    let mut f = Fixture::new();
    f.meta["decoder"]["pred_layers"] = 2.into();
    assert!(matches!(
        open(&f),
        Err(PackageError::Floats {
            file: INIT_STATE,
            got: 6,
            want: 10
        })
    ));
}

/// At right context R, 8(R+1) new feature frames behind 9 pre-encode frames,
/// R+1 encoder frames out, a stream's first window too. The fixture with each
/// of the four lookaheads, framed so, in the package's order.
fn every_lookahead() -> Fixture {
    let mut f = Fixture::new();
    let mut lookaheads = Vec::new();
    for (ms, r) in [(80u32, 0usize), (160, 1), (560, 6), (1120, 13)] {
        let shift = 8 * (r + 1);
        lookaheads.push(serde_json::json!({
            "lookahead_ms": ms, "right": r,
            "framing": {"first": shift, "window": shift + 9, "shift": shift, "frames": r + 1},
            "encoder": format!("encoder-r{r}.onnx"), "greedy": format!("greedy-r{r}.onnx"),
        }));
        f.files
            .insert(format!("encoder-r{r}.onnx"), format!("encoder {r}").into());
        f.files
            .insert(format!("greedy-r{r}.onnx"), format!("greedy {r}").into());
    }
    f.meta["lookaheads"] = lookaheads.into();
    f
}

#[test]
fn a_package_with_every_lookahead_gives_each_its_framing_and_graphs() {
    let p = open(&every_lookahead()).unwrap();
    for (ms, r) in [(80u32, 0usize), (160, 1), (560, 6), (1120, 13)] {
        let l = p.lookahead(ms).unwrap();
        let shift = 8 * (r + 1);
        let framing = p.framing(l);
        assert_eq!(
            framing,
            Framing::new(shift, shift + 9, shift, r + 1).unwrap(),
            "{ms} ms"
        );
        assert_eq!(
            framing.start(0),
            -9,
            "{ms} ms: nine pre-encode frames of zeros"
        );
        assert_eq!(
            (l.encoder.as_str(), l.greedy.as_str()),
            (
                format!("encoder-r{r}.onnx").as_str(),
                format!("greedy-r{r}.onnx").as_str()
            )
        );
    }
}

#[test]
fn a_lookahead_may_name_an_fp8_encoder_the_manifest_lists() {
    let mut f = Fixture::new();
    f.meta["lookaheads"][0]["encoder_fp8"] = "encoder-r1.fp8.onnx".into();
    f.files
        .insert("encoder-r1.fp8.onnx".to_owned(), b"an fp8 encoder".to_vec());
    let p = open(&f).unwrap();
    let l = p.lookahead(160).unwrap();
    assert_eq!(l.encoder_fp8.as_deref(), Some("encoder-r1.fp8.onnx"));
    let mut f = Fixture::new();
    f.meta["lookaheads"][0]["encoder_fp8"] = "encoder-r1.fp8.onnx".into();
    assert!(matches!(open(&f), Err(PackageError::Unlisted(n)) if n == "encoder-r1.fp8.onnx"));
    let f = Fixture::new();
    assert_eq!(open(&f).unwrap().lookahead(160).unwrap().encoder_fp8, None);
}

#[test]
fn a_lookahead_may_name_fp16_state_encoders_the_manifest_lists() {
    let mut f = Fixture::new();
    f.meta["lookaheads"][0]["encoder_fp8"] = "encoder-r1.fp8.onnx".into();
    f.meta["lookaheads"][0]["encoder_s16"] = "encoder-r1.s16.onnx".into();
    f.meta["lookaheads"][0]["encoder_fp8_s16"] = "encoder-r1.fp8.s16.onnx".into();
    for name in [
        "encoder-r1.fp8.onnx",
        "encoder-r1.s16.onnx",
        "encoder-r1.fp8.s16.onnx",
    ] {
        f.files.insert(name.to_owned(), b"a graph".to_vec());
    }
    let p = open(&f).unwrap();
    let l = p.lookahead(160).unwrap();
    assert_eq!(l.encoder_s16.as_deref(), Some("encoder-r1.s16.onnx"));
    assert_eq!(
        l.encoder_fp8_s16.as_deref(),
        Some("encoder-r1.fp8.s16.onnx")
    );
    for key in ["encoder_s16", "encoder_fp8_s16"] {
        let mut g = Fixture::new();
        g.meta["lookaheads"][0][key] = "unlisted.onnx".into();
        assert!(
            matches!(open(&g), Err(PackageError::Unlisted(n)) if n == "unlisted.onnx"),
            "{key}"
        );
    }
    let l = open(&Fixture::new())
        .unwrap()
        .lookahead(160)
        .unwrap()
        .clone();
    assert_eq!((l.encoder_s16, l.encoder_fp8_s16), (None, None));
}

#[test]
fn lookaheads_must_be_listed_once_each_with_a_framing_that_steps() {
    let mut f = Fixture::new();
    let l = f.meta["lookaheads"][0].clone();
    f.meta["lookaheads"] = serde_json::json!([l.clone(), l]);
    assert!(matches!(open(&f), Err(PackageError::Twice(160))));
    let mut f = Fixture::new();
    f.meta["lookaheads"][0]["framing"]["frames"] = 3.into();
    assert!(matches!(
        open(&f),
        Err(PackageError::Framing {
            lookahead_ms: 160,
            ..
        })
    ));
    let mut f = Fixture::new();
    f.meta["lookaheads"] = serde_json::json!([]);
    assert!(matches!(open(&f), Err(PackageError::NoLookahead)));
}

#[test]
fn metadata_with_a_field_this_loader_does_not_know_is_refused() {
    let mut f = Fixture::new();
    f.meta["decoder"]["symbolz"] = 10.into();
    assert!(matches!(
        open(&f),
        Err(PackageError::Json { file: META, .. })
    ));
}

#[test]
fn punctuation_that_text_cannot_use_is_refused() {
    let mut f = Fixture::new();
    f.meta["punctuation"] = serde_json::json!([".."]);
    assert!(matches!(open(&f), Err(PackageError::Punctuation(_))));
}

#[test]
fn a_file_in_the_package_the_manifest_leaves_out_is_refused() {
    // A graph reads its external weights by path: ONNX Runtime would open
    // encoder-r1.data without the loader having checked it.
    let f = Fixture::new();
    let dir = f.write();
    std::fs::write(dir.join("encoder-r1.data"), b"weights nobody hashed").unwrap();
    assert!(
        matches!(Package::open(&dir), Err(PackageError::Unknown(name)) if name == "encoder-r1.data")
    );
    std::fs::remove_file(dir.join("encoder-r1.data")).unwrap();
    std::fs::create_dir(dir.join("nested")).unwrap();
    std::fs::write(dir.join("nested/extra.bin"), b"x").unwrap();
    assert!(
        matches!(Package::open(&dir), Err(PackageError::Unknown(name)) if name == "nested/extra.bin")
    );
}

fn runtime_fixture() -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/runtime-small.safetensors"),
    )
    .unwrap()
}

#[test]
fn a_package_may_name_a_runtime_file_a_precision_the_manifest_lists() {
    let mut f = Fixture::new();
    f.meta["runtime"] =
        serde_json::json!({"fp8": "runtime.fp8.safetensors", "fp16": "runtime.fp16.safetensors"});
    f.files
        .insert("runtime.fp8.safetensors".to_owned(), runtime_fixture());
    f.files
        .insert("runtime.fp16.safetensors".to_owned(), runtime_fixture());
    let mut p = open(&f).unwrap();
    assert_eq!(
        p.runtime_file(Precision::Fp16),
        Some("runtime.fp16.safetensors")
    );
    p.check(["runtime.fp16.safetensors"]).unwrap();
    let r = p
        .runtime(Precision::Fp16)
        .unwrap()
        .expect("named in meta.json");
    assert_eq!(r.f32("one").unwrap().data, [7.0]);
    assert!(
        matches!(p.runtime(Precision::Fp8), Err(PackageError::Unchecked(n)) if n == "runtime.fp8.safetensors"),
        "a precision's file is mapped only once checked"
    );
    let mut f = Fixture::new();
    f.meta["runtime"] =
        serde_json::json!({"fp8": "runtime.fp8.safetensors", "fp16": "runtime.fp16.safetensors"});
    f.files
        .insert("runtime.fp8.safetensors".to_owned(), runtime_fixture());
    assert!(
        matches!(open(&f), Err(PackageError::Unlisted(n)) if n == "runtime.fp16.safetensors"),
        "every precision's file must be listed"
    );
    let p = open(&Fixture::new()).unwrap();
    assert!(p.runtime(Precision::Fp8).unwrap().is_none());
    assert_eq!(p.runtime_file(Precision::Fp8), None);
}

#[test]
fn a_runtime_file_named_alone_is_the_fp8_one() {
    // Packages exported before the fp16 file name their one file, the FP8 one.
    let mut f = Fixture::new();
    f.meta["runtime"] = "runtime.safetensors".into();
    f.files
        .insert("runtime.safetensors".to_owned(), runtime_fixture());
    let mut p = open(&f).unwrap();
    assert_eq!(p.runtime_file(Precision::Fp8), Some("runtime.safetensors"));
    assert_eq!(p.runtime_file(Precision::Fp16), None);
    p.check(["runtime.safetensors"]).unwrap();
    assert!(p.runtime(Precision::Fp8).unwrap().is_some());
    assert!(p.runtime(Precision::Fp16).unwrap().is_none());
    let mut f = Fixture::new();
    f.meta["runtime"] = "runtime.safetensors".into();
    assert!(matches!(open(&f), Err(PackageError::Unlisted(n)) if n == "runtime.safetensors"));
}

#[test]
fn a_runtime_file_that_does_not_open_is_an_error_from_the_package() {
    let mut f = Fixture::new();
    f.meta["runtime"] = serde_json::json!({"fp8": "runtime.fp8.safetensors"});
    f.files
        .insert("runtime.fp8.safetensors".to_owned(), b"short".to_vec());
    let mut p = open(&f).unwrap();
    p.check(["runtime.fp8.safetensors"]).unwrap();
    assert!(matches!(
        p.runtime(Precision::Fp8),
        Err(PackageError::Runtime(runtime::RuntimeError::Format { .. }))
    ));
}

#[test]
fn the_manifest_names_the_packages_own_precision_or_none() {
    let mut f = Fixture::new();
    for (named, want) in [("fp8", Precision::Fp8), ("fp16", Precision::Fp16)] {
        f.precision = Some(named.into());
        assert_eq!(open(&f).unwrap().manifest.precision, Some(want), "{named}");
    }
    f.precision = None;
    assert_eq!(open(&f).unwrap().manifest.precision, None);
    for unknown in [
        serde_json::json!("fp4"),
        serde_json::json!("FP8"),
        serde_json::json!(8),
    ] {
        f.precision = Some(unknown.clone());
        assert!(
            matches!(open(&f), Err(PackageError::Json { file: MANIFEST, .. })),
            "{unknown}"
        );
    }
    assert_eq!(Precision::Fp8.to_string(), "fp8");
    assert_eq!(Precision::Fp16.to_string(), "fp16");
}

/// Reported, run by name: SHA-256's rate on this CPU, over 512 MiB held in
/// memory four times, by ring (what a start checks with) and by sha2, and whether the
/// CPU has SHA extensions. Compare `openssl speed -evp sha256` or `openssl
/// dgst -sha256` on a file in the page cache.
#[test]
#[ignore = "a probe: run it by name"]
fn probe_sha256_rates() {
    let buf: Vec<u8> = (0..1u32 << 27)
        .flat_map(|i| (i.wrapping_mul(2_654_435_761)).to_le_bytes())
        .collect();
    let rounds = 4;
    let rate = |f: &dyn Fn(&[u8])| {
        let t = std::time::Instant::now();
        for _ in 0..rounds {
            f(&buf);
        }
        (rounds * buf.len()) as f64 / t.elapsed().as_secs_f64() / 1e6
    };
    let ring = rate(&|b| {
        std::hint::black_box(ring::digest::digest(&ring::digest::SHA256, b));
    });
    let sha2 = rate(&|b| {
        std::hint::black_box(Sha256::digest(b));
    });
    let sha_ni = std::fs::read_to_string("/proc/cpuinfo")
        .map(|c| c.split_whitespace().any(|w| w == "sha_ni"))
        .unwrap_or(false);
    eprintln!(
        "SHA-256 over {} MiB x {rounds}: ring {ring:.0} MB/s, sha2 {sha2:.0} MB/s; sha_ni {sha_ni}",
        buf.len() >> 20
    );
}
