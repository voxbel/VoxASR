//! The multilingual release on the FLEURS
//! clips, in fp16 and in FP8 at each of its lookaheads, each clip at its own
//! language and at `auto`: held to NeMo's fp32 references by the decisions
//! that differ, summed per lookahead. In fp16, within 1.2 times NeMo's own
//! fp16's and at least 2; in FP8, within 1.2 times the card's `MEASURED`
//! counts, its scales file pinned there by its SHA-256. The references are
//! tools/fixtures/reference.py's, beside the clips. Environment, besides the gpu binary's: `VOXASR_RELEASE_3_5`, the
//! release at `MODEL`'s revision, `VOXASR_RUNTIME_CACHE`, and
//! `VOXASR_SCALES_CACHE`, a server cache holding the release's scales from
//! its first start's calibration on FLEURS.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use sha2::{Digest, Sha256};
use voxasr_backend_cuda::backend::BUILT_FOR;
use voxasr_model::calibration;
use voxasr_model::release::{self, Release, WEIGHTS};
use voxasr_model::runtime::Runtime;
use voxasr_model::{Model, Precision};

const MODEL: &str =
    "nvidia/nemotron-3.5-asr-streaming-0.6b@ea30d66debe3740a08b573244286791d423d6b3e";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fleurs")
}

struct Clip {
    id: String,
    language: String,
    audio: Vec<f32>,
}

fn clips() -> Vec<Clip> {
    let dir = fixtures();
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("clips.json")).unwrap()).unwrap();
    index
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let id = c["id"].as_str().unwrap().to_owned();
            let bytes = std::fs::read(dir.join(format!("{id}.s16"))).unwrap();
            Clip {
                language: c["language"].as_str().unwrap().to_owned(),
                audio: bytes
                    .chunks_exact(2)
                    .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
                    .collect(),
                id,
            }
        })
        .collect()
}

/// The release's model and its fp16 runtime file, read once a process.
fn served() -> &'static (Model, PathBuf) {
    static SERVED: OnceLock<(Model, PathBuf)> = OnceLock::new();
    SERVED.get_or_init(|| {
        let dir = std::env::var("VOXASR_RELEASE_3_5")
            .expect("VOXASR_RELEASE_3_5 is not set; see the module docs");
        super::release::read_served_at(&dir, Precision::Fp16)
    })
}

/// The release's FP8 runtime file, from the scales its first start
/// calibrated on FLEURS, read once a process.
fn served_fp8() -> &'static PathBuf {
    static SERVED: OnceLock<PathBuf> = OnceLock::new();
    SERVED.get_or_init(|| {
        let dir = std::env::var("VOXASR_RELEASE_3_5")
            .expect("VOXASR_RELEASE_3_5 is not set; see the module docs");
        let cache = std::env::var("VOXASR_SCALES_CACHE")
            .expect("VOXASR_SCALES_CACHE is not set; see the module docs");
        let release = Release::open(&dir, &BUILT_FOR).unwrap();
        let hashes = release::cache::hash_folder(Path::new(&dir)).unwrap();
        let sha = &hashes.0[WEIGHTS];
        let scales = calibration::read_scales(Path::new(&cache), sha, calibration::Kind::Fleurs)
            .unwrap()
            .unwrap_or_else(|| panic!("{cache}: no FLEURS scales for the release {sha}"));
        let path = calibration::scales_path(Path::new(&cache), sha);
        let pin: String = Sha256::digest(std::fs::read(&path).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        match measured() {
            Some(m) => assert_eq!(
                pin,
                m.scales_sha256,
                "{}: the scales calibrated on {} differ from those at {}",
                path.display(),
                m.card,
                m.at
            ),
            None => eprintln!("{}: SHA-256 {pin}, no pin for this card", path.display()),
        }
        let runtime = std::env::var("VOXASR_RUNTIME_CACHE")
            .expect("VOXASR_RUNTIME_CACHE is not set; see the module docs");
        let (file, made) = release::cache::runtime_file(
            Path::new(&runtime),
            Path::new(&dir),
            &release,
            &hashes,
            Precision::Fp8,
            Some(&scales),
        )
        .unwrap();
        eprintln!(
            "the release's FP8 runtime file, {made:?}: {}",
            file.display()
        );
        file
    })
}

/// A reference file's tokens, [id, frame] each, per clip and language.
type Runs = BTreeMap<String, BTreeMap<String, Vec<(i32, usize)>>>;

/// reference-<ms>ms<suffix>.json, held to `MODEL` and `ms`: its tokens, and
/// the prompt index NeMo resolved each language to.
fn reference(ms: u32, suffix: &str) -> (Runs, BTreeMap<String, u32>) {
    let path = fixtures().join(format!("reference-{ms}ms{suffix}.json"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}; write it with tools/fixtures/reference.py",
            path.display()
        )
    });
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["model"], MODEL, "{}: another model", path.display());
    assert_eq!(
        v["lookahead_ms"],
        ms,
        "{}: another lookahead",
        path.display()
    );
    (
        serde_json::from_value(v["clips"].clone()).unwrap(),
        serde_json::from_value(v["prompts"].clone()).unwrap(),
    )
}

/// `tokens` as the decisions of `steps` steps of `frames` frames, as a
/// step's tokens are recorded: per frame, its tokens and then a blank where
/// there are fewer than `symbols`.
fn decisions(
    tokens: &[(i32, usize)],
    steps: usize,
    frames: usize,
    symbols: usize,
    blank: i32,
) -> Vec<Vec<i32>> {
    let mut out = vec![vec![blank; frames * symbols]; steps];
    let mut taken = vec![0; steps * frames];
    for &(id, frame) in tokens {
        assert!(
            frame < steps * frames,
            "a token at frame {frame}, past the {} frames run",
            steps * frames
        );
        let s = &mut taken[frame];
        assert!(
            *s < symbols,
            "frame {frame} holds more than {symbols} tokens"
        );
        out[frame / frames][(frame % frames) * symbols + *s] = id;
        *s += 1;
    }
    out
}

#[test]
fn decisions_puts_each_frames_tokens_before_its_blank() {
    let got = decisions(&[(7, 0), (8, 0), (9, 3)], 2, 2, 3, 0);
    assert_eq!(got, vec![vec![7, 8, 0, 0, 0, 0], vec![0, 0, 0, 9, 0, 0]]);
}

/// The lookaheads the release streams at, or those of them
/// `VOXASR_LOOKAHEADS` names.
fn lookaheads(model: &Model) -> Vec<u32> {
    let all = model.lookaheads.iter().map(|l| l.lookahead_ms);
    match std::env::var("VOXASR_LOOKAHEADS") {
        Err(_) => all.collect(),
        Ok(v) => {
            eprintln!("VOXASR_LOOKAHEADS={v}: these lookaheads only");
            all.filter(|ms| v.split(',').any(|a| a.trim() == ms.to_string()))
                .collect()
        }
    }
}

/// Per lookahead: ours and NeMo's own fp16 against NeMo's fp32, summed over
/// the clips at their own language and at `auto`, each clip's counts
/// printed; ours within the bar.
#[test]
fn each_lookahead_is_no_further_from_nemos_fp32_than_its_fp16_bar() {
    let (model, file) = served();
    within_the_bar(model, file, Precision::Fp16);
}

/// A card's measured FP8 run of 3.5.
/// `decisions` are FP8's against NeMo's fp32 per lookahead over the clips.
/// FP8 sits about ten times further from fp32 than fp16, as the English
/// release's FP8 and ONNX Runtime's and TensorRT's FP8 paths do. Scales
/// from a quarter to 16 times the calibrated ones keep the count within about
/// 20%, so it catches heavy clipping and a broken kernel, not a wrong scale. `scales_sha256` is the scales file the
/// card's first start calibrates, which catches any change to the scales or
/// the rule; a change meant to move them updates it. WER decides accuracy.
struct Measured {
    card: &'static str,
    at: &'static str,
    scales_sha256: &'static str,
    decisions: [(u32, usize); 4],
}

const MEASURED: &[Measured] = &[Measured {
    card: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    at: "2026-12-01, driver 580.178.04",
    scales_sha256: "afc312d1df2e71aca76729e71b9eb77d4798bcc43a069e32a1c788f956fe6c09",
    decisions: [(80, 228), (320, 284), (560, 269), (1120, 338)],
}];

/// This card's `MEASURED` entry, None for a card not measured yet.
fn measured() -> Option<&'static Measured> {
    let name = super::device().0.name().unwrap();
    MEASURED.iter().find(|m| m.card == name)
}

/// As in fp16, from the scales calibrated on FLEURS, within 1.2 times the
/// card's measured counts; a card with none prints its counts with no bar.
#[test]
fn each_lookahead_in_fp8_is_no_further_from_nemos_fp32_than_the_bar() {
    let (model, _) = served();
    within_the_bar(model, served_fp8(), Precision::Fp8);
}

/// The most decisions `precision` may differ by at `ms`, NeMo's fp16 giving
/// `nemo` there; None in FP8 on a card not measured.
fn bar(precision: Precision, ms: u32, nemo: usize) -> Option<f64> {
    match precision {
        Precision::Fp16 => Some((1.2 * nemo as f64).max(2.0)),
        Precision::Fp8 => measured().map(|m| {
            let (_, n) = m
                .decisions
                .iter()
                .find(|(at, _)| *at == ms)
                .unwrap_or_else(|| panic!("{ms} ms: no FP8 count measured on {}", m.card));
            1.2 * *n as f64
        }),
    }
}

fn within_the_bar(model: &Model, file: &Path, precision: Precision) {
    let prompts = model
        .prompt
        .as_ref()
        .expect("the release has no language prompt");
    let (blank, symbols) = (model.decoder.blank, model.decoder.symbols);
    let clips = clips();
    let mut over = Vec::new();
    for ms in lookaheads(model) {
        let ((fp32, fp32_prompts), (fp16, fp16_prompts)) =
            (reference(ms, ""), reference(ms, "-fp16"));
        let (mut ours_total, mut nemo_total) = (0, 0);
        for clip in &clips {
            for language in [clip.language.as_str(), "auto"] {
                let prompt = prompts
                    .id(language)
                    .unwrap_or_else(|| panic!("{language}: not in the release's dictionary"));
                for (what, nemo) in [("fp32", &fp32_prompts), ("fp16", &fp16_prompts)] {
                    assert_eq!(
                        nemo.get(language),
                        Some(&prompt),
                        "{ms} ms, {language}: NeMo's {what} references ran another prompt than the release's dictionary gives"
                    );
                }
                let c = super::backend::compare_prompted(
                    model,
                    ms,
                    precision,
                    &clip.audio,
                    Some(prompt),
                    || Runtime::open(file).unwrap(),
                    false,
                );
                let ours: Vec<Vec<i32>> = c.steps.iter().map(|r| r.tokens.clone()).collect();
                let frames = ours.first().map_or(0, |t| t.len() / symbols);
                let theirs = |runs: &Runs, what: &str| {
                    let tokens = runs
                        .get(&clip.id)
                        .and_then(|r| r.get(language))
                        .unwrap_or_else(|| {
                            panic!("{ms} ms, {} at {language}: not in {what}", clip.id)
                        });
                    decisions(tokens, ours.len(), frames, symbols, blank)
                };
                let want = theirs(&fp32, "NeMo's fp32 references");
                let ours_n = super::backend::differences(&ours, &want, symbols, blank).len();
                let nemo_n = super::backend::differences(
                    &theirs(&fp16, "NeMo's fp16 references"),
                    &want,
                    symbols,
                    blank,
                )
                .len();
                eprintln!(
                    "{ms} ms, {} at {language}: decisions against NeMo's fp32: ours in {precision:?} {ours_n}, NeMo's fp16 {nemo_n}",
                    clip.id
                );
                ours_total += ours_n;
                nemo_total += nemo_n;
            }
        }
        let bar = bar(precision, ms, nemo_total);
        eprintln!(
            "{ms} ms: ours in {precision:?} {ours_total}, NeMo's fp16 {nemo_total}, the bar {}",
            bar.map_or("none, this card is not measured".to_owned(), |b| b
                .to_string())
        );
        if let Some(bar) = bar
            && ours_total as f64 > bar
        {
            over.push(format!(
                "{ms} ms: ours in {precision:?} {ours_total} over the bar {bar}"
            ));
        }
    }
    assert!(over.is_empty(), "{}", over.join("; "));
}

/// Two members of one step at different prompts, each row its own: a German
/// clip at de-DE beside a Japanese one at ja-JP, from the same tick, at each
/// lookahead; each stream's tokens are those of its run alone, and differ
/// from its run alone at the other's prompt. Every run has the same rows and
/// the buckets of one range, as batched equals alone only within a range.
#[test]
fn two_members_at_different_prompts_each_give_their_run_alones_tokens() {
    use voxasr_backend_cuda::backend::CudaBackend;
    let (model, file) = served();
    let prompts = model
        .prompt
        .as_ref()
        .expect("the release has no language prompt");
    let clips = clips();
    let pick = |id: &str| clips.iter().find(|c| c.id == id).expect(id);
    let (de, ja) = (pick("de_de-1660"), pick("ja_jp-1662"));
    let at = [prompts.id("de-DE"), prompts.id("ja-JP")];
    assert!(at.iter().all(Option::is_some) && at[0] != at[1], "{at:?}");
    for ms in lookaheads(model) {
        let run = |streams: &[(usize, &[f32])], at: &[Option<u32>]| {
            super::backend::run_prompted(
                model,
                &vec![ms; streams.len()],
                streams,
                at,
                2,
                |rows, span| {
                    CudaBackend::with(
                        model,
                        Runtime::open(file).unwrap(),
                        &super::backend::cuda_options(
                            ms,
                            Precision::Fp16,
                            rows,
                            span,
                            super::backend::one_range(ms, Precision::Fp16),
                        ),
                    )
                    .unwrap()
                },
            )
        };
        let together = run(&[(0, &de.audio), (0, &ja.audio)], &at);
        let alone = [
            run(&[(0, &de.audio)], &at[..1]),
            run(&[(0, &ja.audio)], &at[1..]),
        ];
        let swapped = [
            run(&[(0, &de.audio)], &at[1..]),
            run(&[(0, &ja.audio)], &at[..1]),
        ];
        for (i, (got, want)) in together.iter().zip(alone.iter().map(|a| &a[0])).enumerate() {
            assert!(!want.is_empty(), "{ms} ms: stream {i} alone gave no tokens");
            assert_ne!(
                &swapped[i][0], want,
                "{ms} ms: stream {i} alone gives the same tokens at the other's prompt"
            );
            assert_eq!(
                got, want,
                "{ms} ms: stream {i} beside the other differs from its run alone"
            );
        }
    }
}

/// A server times each lookahead's step before any stream runs: on a
/// release with prompts that step needs one per member.
#[test]
fn a_step_on_the_release_is_timed_at_one_row_and_at_all() {
    use voxasr_backend_cuda::backend::CudaBackend;
    use voxasr_engine::backend::Backend;
    let (model, file) = served();
    for ms in lookaheads(model) {
        let mut b = CudaBackend::with(
            model,
            Runtime::open(file).unwrap(),
            &super::backend::cuda_options(
                ms,
                Precision::Fp16,
                4,
                4,
                super::backend::one_range(ms, Precision::Fp16),
            ),
        )
        .unwrap();
        let rows = b.spec().rows;
        for n in [1, rows] {
            let step = b.step_ms(0, n, 2);
            assert!(
                step.as_ref().is_ok_and(|&t| t > 0.0),
                "{ms} ms at {n} rows: {step:?}"
            );
        }
    }
}

/// `voxasr_model::release::punctuation` over 3.5's pieces gives these 17
/// marks and none of its tags.
#[test]
fn the_releases_punctuation_is_its_seventeen_marks() {
    let (model, _) = served();
    let mut marks: Vec<char> = model.punctuation.concat().chars().collect();
    marks.sort_unstable();
    assert_eq!(marks.iter().collect::<String>(), "!\",-.?·¿،؟।⁇、。〜，？");
    assert!(model.punctuation.iter().all(|m| !m.starts_with('<')));
}
