//! Smart Turn's features for a batch of 8 s turns against each one's own `log_mel`, bit for bit: the public
//! LibriSpeech windows of `tests/fixtures/reference.json`, and windows that put the peak, the floor and the block
//! edges where a batch could get them wrong.

use std::path::Path;

use serde_json::Value;
use voxasr_turn::features::{FRAMES, N_MELS, SAMPLES, Whisper};
use voxasr_turn::smart_turn::{features, window};

/// The reference windows' audio, each its clip's samples `from..to`.
fn reference_windows() -> Vec<Vec<f32>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let r: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("tests/fixtures/reference.json")).unwrap(),
    )
    .unwrap();
    r["windows"]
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
        .collect()
}

/// Windows whose peak and floor fall in one place: silence, a single click at each end and at a block's
/// edge, and a tone that only starts in the last frames.
fn edge_windows() -> Vec<Vec<f32>> {
    let mut out = vec![vec![0.0f32; SAMPLES]];
    for at in [0, SAMPLES - 1, 100 * 160, 100 * 160 - 1, 700 * 160 + 80] {
        let mut w = vec![0.0f32; SAMPLES];
        w[at] = 0.9;
        out.push(w);
    }
    let mut late = vec![0.0f32; SAMPLES];
    for (i, v) in late[SAMPLES - 4000..].iter_mut().enumerate() {
        *v = 0.3 * (i as f32 * 0.07).sin();
    }
    out.push(late);
    out
}

fn assert_bits(whisper: &Whisper, windows: &[Vec<f32>]) {
    let refs: Vec<&[f32]> = windows.iter().map(Vec::as_slice).collect();
    let got = features(whisper, &refs);
    let per = N_MELS * FRAMES;
    assert_eq!(got.len(), windows.len() * per, "{} windows", windows.len());
    for (i, w) in windows.iter().enumerate() {
        let want = whisper.log_mel(w);
        let have = &got[i * per..(i + 1) * per];
        if let Some(k) = (0..per).find(|&k| have[k].to_bits() != want[k].to_bits()) {
            panic!(
                "window {i} of {}: mel {}, frame {}: {} in the batch, {} alone",
                windows.len(),
                k / FRAMES,
                k % FRAMES,
                have[k],
                want[k]
            );
        }
    }
}

/// Each reference window alone, all of them together, and each size up to 17 from them repeated: each window's
/// features are its own `log_mel`'s bits.
#[test]
fn a_batch_gives_each_window_its_own_log_mel_bits() {
    let whisper = Whisper::new();
    let windows = reference_windows();
    for w in &windows {
        assert_bits(&whisper, std::slice::from_ref(w));
    }
    for n in 2..=17 {
        let batch: Vec<Vec<f32>> = windows.iter().cycle().take(n).cloned().collect();
        assert_bits(&whisper, &batch);
    }
}

/// Silence, clicks at the ends and at a block's edge, and a tone in the last frames, alone and mixed with the
/// reference windows: each window's floor is its own peak's.
#[test]
fn a_windows_peak_and_floor_are_its_own_wherever_they_fall() {
    let whisper = Whisper::new();
    let edges = edge_windows();
    assert_bits(&whisper, &edges);
    let mut mixed = reference_windows();
    mixed.extend(edges);
    assert_bits(&whisper, &mixed);
}

/// An empty batch has no features.
#[test]
fn no_windows_no_features() {
    assert!(features(&Whisper::new(), &[]).is_empty());
}

/// Turns shorter than a window, exactly one and longer, alone and together: each one's features are the
/// `log_mel` bits of its last 8 s, zeros in front of a short one.
#[test]
fn a_turns_features_are_its_windows_log_mel_bits_whatever_its_length() {
    let whisper = Whisper::new();
    let audio: Vec<f32> = (0..SAMPLES + 7_000)
        .map(|i| 0.3 * (i as f32 * 0.011).sin() + if i % 977 == 0 { 0.5 } else { 0.0 })
        .collect();
    let turns: Vec<&[f32]> = vec![
        &audio[..SAMPLES / 3],
        &audio[..SAMPLES],
        &audio[3_000..3_000 + SAMPLES],
        &audio[..],
        &audio[..1],
    ];
    let per = N_MELS * FRAMES;
    for n in 1..=turns.len() {
        let got = features(&whisper, &turns[..n]);
        assert_eq!(got.len(), n * per);
        for (i, turn) in turns[..n].iter().enumerate() {
            let tail = &turn[turn.len().saturating_sub(SAMPLES)..];
            let mut w = vec![0.0f32; SAMPLES - tail.len()];
            w.extend_from_slice(tail);
            let want = whisper.log_mel(&w);
            let same = got[i * per..(i + 1) * per]
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "turn {i} of {n}, {} samples", turn.len());
        }
    }
}
