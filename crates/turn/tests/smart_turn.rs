//! The smart-turn scorer against Smart Turn's own path: features against transformers'
//! `WhisperFeatureExtractor`, probabilities against `tools/fixtures/smart_turn.py`, both in
//! `tests/fixtures/reference.json` (`tools/fixtures/smart_turn_reference.py`), on public LibriSpeech
//! windows. Batching runs through `tiny_turn.onnx` (`tools/fixtures/tiny_turn.py`). Needs
//! ORT_DYLIB_PATH: the ONNX Runtime 1.31 library.

#![cfg(feature = "ort")]

use std::path::{Path, PathBuf};
use std::sync::Once;

use serde_json::Value;
use voxasr_engine::scorer::{Ask, Scorer};
use voxasr_turn::Device;
use voxasr_turn::features::{FRAMES, N_MELS, SAMPLES, Whisper};
use voxasr_turn::smart_turn::{SmartTurn, window};

fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let path = std::env::var("ORT_DYLIB_PATH")
            .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library these tests run on");
        ort::init_from(path).expect("ONNX Runtime").commit();
    });
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn reference() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("reference.json")).unwrap()).unwrap()
}

/// A reference window's audio: its clip's samples `from..to`, at 16 kHz.
fn audio(w: &Value) -> Vec<f32> {
    let clip = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../backend-ort/tests/fixtures/librispeech")
        .join(format!("{}.s16", w["clip"].as_str().unwrap()));
    let bytes = std::fs::read(clip).unwrap();
    let (from, to) = (
        w["from"].as_u64().unwrap() as usize,
        w["to"].as_u64().unwrap() as usize,
    );
    bytes[2 * from..2 * to]
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
        .collect()
}

/// Every reference window's features at the reference's frames, within 2e-4 of transformers'.
#[test]
fn features_are_whisper_feature_extractors() {
    let r = reference();
    let frames: Vec<usize> = r["frames"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_u64().unwrap() as usize)
        .collect();
    let whisper = Whisper::new();
    let mut worst = 0.0f32;
    for (i, w) in r["windows"].as_array().unwrap().iter().enumerate() {
        let got = whisper.log_mel(&window(&audio(w)));
        for (k, &t) in frames.iter().enumerate() {
            let want = &w["features"][k];
            for m in 0..N_MELS {
                let d = (got[m * FRAMES + t] - want[m].as_f64().unwrap() as f32).abs();
                worst = worst.max(d);
                assert!(d < 2e-4, "window {i}, frame {t}, mel {m}: off by {d}");
            }
        }
    }
    eprintln!("features: largest difference {worst:e}");
}

/// A turn shorter than 8 s gets zeros in front; a longer one is heard by its last 8 s.
#[test]
fn a_turn_is_its_last_8_s_with_zeros_in_front() {
    let short: Vec<f32> = (0..100).map(|i| i as f32).collect();
    let w = window(&short);
    assert_eq!(w.len(), SAMPLES);
    assert!(w[..SAMPLES - 100].iter().all(|&x| x == 0.0));
    assert_eq!(&w[SAMPLES - 100..], &short[..]);
    let long: Vec<f32> = (0..SAMPLES + 50).map(|i| i as f32).collect();
    assert_eq!(window(&long), &long[50..]);
    assert_eq!(window(&[]), vec![0.0; SAMPLES]);
}

fn ask(audio: Vec<f32>) -> Ask {
    Ask {
        stream: 1,
        pause_ms: 160,
        audio,
    }
}

/// The tiny graph's answer for one turn: sigmoid of its features' mean.
fn tiny(audio: &[f32]) -> f32 {
    let f = Whisper::new().log_mel(&window(audio));
    let mean = f.iter().map(|&v| f64::from(v)).sum::<f64>() / f.len() as f64;
    (1.0 / (1.0 + (-mean).exp())) as f32
}

/// Every ask of a call in one run, answered in order, each from its own turn's audio.
#[test]
fn a_batch_is_scored_in_one_run_each_ask_from_its_own_audio() {
    init();
    let r = reference();
    let turns: Vec<Vec<f32>> = r["windows"].as_array().unwrap().iter().map(audio).collect();
    let mut scorer =
        SmartTurn::open(&fixture("tiny_turn.onnx"), Device::Cpu { threads: 1 }).unwrap();
    let asked: Vec<Ask> = turns.iter().cloned().map(ask).collect();
    let got = scorer.score(&asked);
    assert_eq!(got.len(), turns.len());
    for (i, (g, t)) in got.iter().zip(&turns).enumerate() {
        let want = tiny(t);
        assert!((g - want).abs() < 1e-5, "ask {i}: {g} against {want}");
    }
    let distinct: std::collections::BTreeSet<u32> = got.iter().map(|p| p.to_bits()).collect();
    assert_eq!(
        distinct.len(),
        got.len(),
        "the asks' answers are not their own: {got:?}"
    );
    assert_eq!(scorer.score(&[]), Vec::<f32>::new());
}

/// A server runs the scorer at the batch sizes it will see before it is ready: the
/// runs are the model's alone and leave the next ask's answer as it was.
#[test]
fn warming_runs_each_size_and_leaves_the_answers_as_they_were() {
    init();
    let turn: Vec<f32> = audio(&reference()["windows"][0]);
    let mut scorer =
        SmartTurn::open(&fixture("tiny_turn.onnx"), Device::Cpu { threads: 1 }).unwrap();
    assert_eq!(
        scorer.batch_sizes(),
        [0usize; 0],
        "a model fresh from open has run"
    );
    scorer.warm(&[1, 2, 5]).unwrap();
    assert_eq!(scorer.batch_sizes(), [1, 2, 5]);
    let got = scorer.score(&[ask(turn.clone())]);
    assert!((got[0] - tiny(&turn)).abs() < 1e-5, "{got:?}");
    assert_eq!(scorer.batch_sizes(), [1, 2, 5]);
}
