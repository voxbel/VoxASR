//! Whisper's log-mel features as Smart Turn's authors compute them: transformers'
//! `WhisperFeatureExtractor` on its numpy path (`audio_utils.spectrogram`), with `do_normalize`.

use std::sync::Arc;

use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};

pub const RATE: usize = 16_000;
/// Smart Turn's window: 8 s.
pub const SAMPLES: usize = 8 * RATE;
pub const N_MELS: usize = 80;
/// Frames in `SAMPLES`: the centred STFT's 801 less its last.
pub const FRAMES: usize = SAMPLES / HOP;
/// Frames one task of [`Whisper::log_mels`] computes: an eighth of a window, so even one window spreads over eight
/// threads, and a thread that shares its core with another task holds up a block, not a whole window.
const BLOCK: usize = 100;
const BLOCKS: usize = FRAMES / BLOCK;
const _: () = assert!(BLOCKS * BLOCK == FRAMES);
const N_FFT: usize = 400;
const HOP: usize = 160;
const BINS: usize = N_FFT / 2 + 1;

/// One mel filter: the first FFT bin it covers and its weights from there.
struct Filter {
    first: usize,
    weights: Vec<f64>,
}

pub struct Whisper {
    window: Vec<f32>,
    filters: Vec<Filter>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl Default for Whisper {
    fn default() -> Self {
        Self::new()
    }
}

impl Whisper {
    pub fn new() -> Self {
        // `window_function(400, "hann")`: periodic.
        let window = (0..N_FFT)
            .map(|n| {
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()) as f32
            })
            .collect();
        Self {
            window,
            filters: filters(),
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT),
        }
    }

    /// `[N_MELS, FRAMES]`, row-major, of exactly `SAMPLES` of audio.
    pub fn log_mel(&self, audio: &[f32]) -> Vec<f32> {
        assert_eq!(audio.len(), SAMPLES, "a window is 8 s");
        let x = normalise(audio);
        let mut out = vec![0.0f32; N_MELS * FRAMES];
        let peak = self.frames(&x, 0, &mut out);
        floored(&mut out, peak);
        out
    }

    /// [`Whisper::log_mel`] of each of `windows`, `[n][N_MELS][FRAMES]`, its bits the same: each window's frames
    /// in blocks of [`BLOCK`] across rayon's pool, then each window's floor from its own peak.
    pub fn log_mels(&self, windows: &[&[f32]]) -> Vec<f32> {
        let per = N_MELS * FRAMES;
        let xs: Vec<Vec<f32>> = windows
            .par_iter()
            .map(|w| {
                assert_eq!(w.len(), SAMPLES, "a window is 8 s");
                normalise(w)
            })
            .collect();
        let blocks: Vec<(Vec<f32>, f32)> = (0..xs.len() * BLOCKS)
            .into_par_iter()
            .map(|i| {
                let mut block = vec![0.0f32; N_MELS * BLOCK];
                let peak = self.frames(&xs[i / BLOCKS], i % BLOCKS * BLOCK, &mut block);
                (block, peak)
            })
            .collect();
        let mut out = vec![0.0f32; xs.len() * per];
        out.par_chunks_mut(per)
            .zip(blocks.par_chunks(BLOCKS))
            .for_each(|(dst, blocks)| {
                let peak = blocks.iter().map(|b| b.1).fold(f32::NEG_INFINITY, f32::max);
                for (b, (block, _)) in blocks.iter().enumerate() {
                    for m in 0..N_MELS {
                        dst[m * FRAMES + b * BLOCK..][..BLOCK]
                            .copy_from_slice(&block[m * BLOCK..][..BLOCK]);
                    }
                }
                floored(dst, peak);
            });
        out
    }

    /// The log10 mel energies of the normalised window `x`'s frames `from..`, as many as fill `out`
    /// (`[N_MELS][out.len() / N_MELS]`); their largest.
    fn frames(&self, x: &[f32], from: usize, out: &mut [f32]) -> f32 {
        let len = out.len() / N_MELS;
        // `center=True`, `pad_mode="reflect"`.
        let pad = N_FFT / 2;
        let at = |i: isize| -> f32 {
            let n = x.len() as isize;
            let j = if i < 0 {
                -i
            } else if i >= n {
                2 * (n - 1) - i
            } else {
                i
            };
            x[j as usize]
        };
        let mut frame = vec![0.0f32; N_FFT];
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0.0f64; BINS];
        let mut peak = f32::NEG_INFINITY;
        for (j, t) in (from..from + len).enumerate() {
            let start = (t * HOP) as isize - pad as isize;
            for (k, v) in frame.iter_mut().enumerate() {
                *v = at(start + k as isize) * self.window[k];
            }
            self.fft
                .process_with_scratch(&mut frame, &mut spectrum, &mut scratch)
                .expect("sizes from the plan");
            for (p, c) in power.iter_mut().zip(&spectrum) {
                // The numpy path keeps the spectrum as complex64.
                let (re, im) = (f64::from(c.re), f64::from(c.im));
                *p = re * re + im * im;
            }
            for (m, f) in self.filters.iter().enumerate() {
                let mel: f64 = f
                    .weights
                    .iter()
                    .zip(&power[f.first..])
                    .map(|(w, p)| w * p)
                    .sum();
                let v = mel.max(1e-10).log10() as f32;
                out[m * len + j] = v;
                peak = peak.max(v);
            }
        }
        peak
    }
}

/// Whisper's dynamic range and scale: each value at least `peak` less 8, then `(v + 4) / 4`.
fn floored(out: &mut [f32], peak: f32) {
    let floor = peak - 8.0;
    for v in out {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
}

/// Zero mean and unit variance over the window, as `zero_mean_unit_var_norm` with every sample attended.
fn normalise(audio: &[f32]) -> Vec<f32> {
    let n = audio.len() as f64;
    let mean = audio.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let var = audio
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / n;
    let scale = (var + 1e-7).sqrt();
    audio
        .iter()
        .map(|&x| ((f64::from(x) - mean) / scale) as f32)
        .collect()
}

/// `mel_filter_bank(201, 80, 0, 8000, 16000, norm="slaney", mel_scale="slaney")`.
fn filters() -> Vec<Filter> {
    let hz_to_mel = |f: f64| {
        if f >= 1000.0 {
            15.0 + (f / 1000.0).ln() * (27.0 / 6.4f64.ln())
        } else {
            3.0 * f / 200.0
        }
    };
    let mel_to_hz = |m: f64| {
        if m >= 15.0 {
            1000.0 * ((6.4f64.ln() / 27.0) * (m - 15.0)).exp()
        } else {
            200.0 * m / 3.0
        }
    };
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(8000.0));
    let edges: Vec<f64> = (0..N_MELS + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64))
        .collect();
    let freqs: Vec<f64> = (0..BINS)
        .map(|k| 8000.0 * k as f64 / (BINS - 1) as f64)
        .collect();
    (0..N_MELS)
        .map(|m| {
            let (left, centre, right) = (edges[m], edges[m + 1], edges[m + 2]);
            let norm = 2.0 / (right - left);
            let w: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let down = (f - left) / (centre - left);
                    let up = (right - f) / (right - centre);
                    down.min(up).max(0.0) * norm
                })
                .collect();
            let first = w.iter().position(|&v| v > 0.0).unwrap_or(0);
            let last = w.iter().rposition(|&v| v > 0.0).map_or(first, |i| i + 1);
            Filter {
                first,
                weights: w[first..last].to_vec(),
            }
        })
        .collect()
}
