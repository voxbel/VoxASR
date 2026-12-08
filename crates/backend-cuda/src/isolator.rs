// Ports inworld-voice-isolation 1.0.0's model.py and streaming.py: see src/isolator/NOTICE.
//! Inworld's Voice Isolator on our own kernels: the realtime checkpoint, its products
//! on cuBLASLt in bf16 and its blocks as CUDA kernels, checked against float64 readings of the reference's own
//! modules (tools/isolator).

pub mod batch;
pub mod check;
pub mod check_batch;
pub mod check_capacity;
pub mod check_fir;
pub mod check_stream;
pub mod fir;
pub mod fp8;
pub mod isolate;
pub mod levels;
pub mod model;
pub mod run;
pub mod stream;
pub mod weights;

/// The checkpoint's architecture, as its metadata gives it.
pub const WIDTH: usize = 512;
pub const HEADS: usize = 8;
pub const HEAD: usize = WIDTH / HEADS;
pub const BANDS: usize = 46;
pub const BLOCKS: usize = 7;
/// Mamba's inner width (expand 2), its state, its convolution and its step's rank (ceil(512 / 16)).
pub const INNER: usize = 2 * WIDTH;
pub const STATE: usize = 16;
pub const CONV: usize = 4;
pub const DT_RANK: usize = 32;
pub const FFN: usize = 4 * WIDTH;
pub const N_FFT: usize = 2048;
pub const HOP: usize = 480;
pub const SAMPLE_RATE: usize = 48_000;
pub const BINS: usize = N_FFT / 2 + 1;
/// (width Hz, up to Hz) pairs of the band plan.
pub const BAND_PLAN: [(usize, usize); 5] = [
    (100, 1000),
    (250, 4000),
    (500, 8000),
    (1000, 16000),
    (2000, 24000),
];

/// The package's `model.band_edges`: bin ranges [start, end) of the bands, each plan entry's width up to its
/// limit, the last band holding whatever bins remain. Python's `round` is to nearest even.
pub fn band_edges() -> Vec<(usize, usize)> {
    let hz_per_bin = SAMPLE_RATE as f64 / N_FFT as f64;
    let round = |x: f64| {
        let r = x.round();
        if (x - x.trunc()).abs() == 0.5 && r as i64 % 2 != 0 {
            r - x.signum()
        } else {
            r
        }
    };
    let mut edges = Vec::new();
    let mut start = 0;
    for &(width_hz, upto_hz) in &BAND_PLAN {
        let width = (round(width_hz as f64 / hz_per_bin) as usize).max(1);
        let upto = (round(upto_hz as f64 / hz_per_bin) as usize).min(BINS);
        while start < upto {
            let end = (start + width).min(upto);
            edges.push((start, end));
            start = end;
        }
    }
    if start < BINS {
        edges.push((start, BINS));
    }
    edges
}

/// Whether block `i` is an attention block (the others are Mamba blocks): T, M, T, M, T, M, T.
pub fn is_attention(i: usize) -> bool {
    i.is_multiple_of(2)
}
