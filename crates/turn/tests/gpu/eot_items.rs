//! `voxasr_turn::eot_bench::hear`, as `examples/eot_items.rs` runs it, on our kernels with the released
//! models: one item's Smart Turn probability against its audio sliced here, and its Silero frames against
//! `cuda::Silero` over the same row a frame a call, as server ticks hand them over.

use std::path::{Path, PathBuf};

use cudarc::driver::CudaContext;
use voxasr_engine::voice::{FRAME, Frame, Vad};
use voxasr_turn::cuda::{Silero, SmartTurn};
use voxasr_turn::eot_bench::{TAIL_FRAMES, hear};

use super::kernels;

fn env_path(var: &str) -> PathBuf {
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("{var} names the released model")))
}

/// Two LibriSpeech fixture clips with 1 s of digital silence between them, as one row at 16 kHz.
fn row() -> Vec<f32> {
    let clip = |name: &str| -> Vec<f32> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../backend-ort/tests/fixtures/librispeech")
            .join(format!("{name}.s16"));
        std::fs::read(path)
            .unwrap()
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
            .collect()
    };
    let mut row = clip("121-123852-0000");
    row.extend(std::iter::repeat_n(0.0, 16_000));
    row.extend(clip("237-126133-0000"));
    row
}

#[test]
fn an_item_is_heard_as_its_slice_and_its_rows_detector_frames() {
    let card = std::env::var("VOXASR_CUDA_DEVICE").map_or(0, |d| d.parse().unwrap());
    let ctx = CudaContext::new(card).unwrap();
    let mut turn =
        SmartTurn::open(&env_path("VOXASR_SMART_TURN"), ctx.clone(), &kernels()).unwrap();
    let mut vad = Silero::open(&env_path("VOXASR_SILERO_VAD"), ctx.clone(), &kernels()).unwrap();
    vad.warm(&[1]).unwrap();
    let row = row();
    // a turn from 1.5 s to 10.25 s, past Smart Turn's 8 s, and one under it
    let items = [(1_500, 10_250), (300, 2_000)];
    let got = hear(&mut turn, &mut vad, 7, &row, &items).unwrap();

    let slices: Vec<&[f32]> = vec![&row[24_000..164_000], &row[4_800..32_000]];
    let want = turn.probabilities(&slices).unwrap();
    assert_eq!(got[0].smart_turn.to_bits(), want[0].to_bits());
    assert_eq!(got[1].smart_turn.to_bits(), want[1].to_bits());

    let mut frames = Vec::new();
    for c in row.chunks_exact(FRAME) {
        frames.extend(
            vad.probabilities(&[Frame {
                stream: 9,
                audio: c.to_vec(),
            }])
            .unwrap(),
        );
    }
    vad.forget(&[9]);
    // 10,250 ms is 164,000 samples: 320 whole frames
    assert_eq!(got[0].silero.len(), TAIL_FRAMES);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got[0].silero), bits(&frames[320 - TAIL_FRAMES..320]));
    // 2,000 ms is 32,000 samples: 62 whole frames, fewer than 5 s
    assert_eq!(bits(&got[1].silero), bits(&frames[..62]));
    assert!(
        frames[..62].iter().any(|&p| p > 0.5),
        "the row's speech is heard"
    );
}
