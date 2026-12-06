//! `Whisper::log_mel`'s bits, pinned: a digest of its output over the public LibriSpeech windows of
//! `tests/fixtures/reference.json` and windows of silence, clicks and noise, as the feature step gave them before it
//! ran across the pool. Its other tests compare a batch with `log_mel` at the same commit, so a change to the per-frame
//! arithmetic moves both sides of those; this one fails.

use std::path::Path;

use serde_json::Value;
use voxasr_turn::features::{SAMPLES, Whisper};
use voxasr_turn::smart_turn::window;

/// FNV-1a over each value's bits, little-endian.
fn digest(values: &[f32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn windows() -> Vec<Vec<f32>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let r: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("tests/fixtures/reference.json")).unwrap(),
    )
    .unwrap();
    let mut out: Vec<Vec<f32>> = r["windows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| {
            let clip = dir
                .join("../backend-ort/tests/fixtures/librispeech")
                .join(format!("{}.s16", w["clip"].as_str().unwrap()));
            let bytes = std::fs::read(clip).unwrap();
            let (from, to) = (
                w["from"].as_u64().unwrap() as usize,
                w["to"].as_u64().unwrap() as usize,
            );
            let audio: Vec<f32> = bytes[2 * from..2 * to]
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
                .collect();
            window(&audio)
        })
        .collect();
    out.push(vec![0.0f32; SAMPLES]);
    for at in [0, SAMPLES - 1, 100 * 160, 700 * 160 + 80] {
        let mut w = vec![0.0f32; SAMPLES];
        w[at] = 0.9;
        out.push(w);
    }
    let mut seed = 7u64;
    out.push(
        (0..SAMPLES)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect(),
    );
    out
}

/// Each window's `log_mel` digest, in order, the same bits as before the step was split across the pool.
#[test]
fn log_mel_keeps_its_bits() {
    let whisper = Whisper::new();
    let got: Vec<String> = windows()
        .iter()
        .map(|w| format!("{:016x}", digest(&whisper.log_mel(w))))
        .collect();
    let want = [
        "58e910e1336b3325",
        "5e78348029190fc2",
        "b2e208ce81a3cbae",
        "6e1daad793bc37db",
        "4e655dd68953c14e",
        "fbdc2900a7c35cec",
        "58e910e1336b3325",
        "e4aa489aea3735d6",
        "e6acb3b89a3950cc",
        "9174cf220ec92d1a",
        "ea3de77759fe4d1a",
        "0885be05ab050bfd",
    ];
    assert_eq!(got, want);
}
