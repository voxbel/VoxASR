//! Whisper's log-mel features as Smart Turn's authors compute them: transformers'
//! `WhisperFeatureExtractor` on its numpy path (`audio_utils.spectrogram`), with `do_normalize`.

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

pub const RATE: usize = 16_000;
/// Smart Turn's window: 8 s.
pub const SAMPLES: usize = 8 * RATE;
pub const N_MELS: usize = 80;
/// Frames in `SAMPLES`: the centred STFT's 801 less its last.
pub const FRAMES: usize = SAMPLES / HOP;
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
        let mut out = vec![0.0f32; N_MELS * FRAMES];
        let mut peak = f32::NEG_INFINITY;
        for t in 0..FRAMES {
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
                out[m * FRAMES + t] = v;
                peak = peak.max(v);
            }
        }
        let floor = peak - 8.0;
        for v in &mut out {
            *v = (v.max(floor) + 4.0) / 4.0;
        }
        out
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
