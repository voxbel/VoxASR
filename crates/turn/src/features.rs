//! Whisper's log-mel features as Smart Turn's authors compute them: transformers'
//! `WhisperFeatureExtractor` on its numpy path (`audio_utils.spectrogram`), with `do_normalize`.

use std::sync::Arc;

use std::borrow::Cow;

use rayon::prelude::*;
use realfft::{RealFftPlanner, RealToComplex};

pub const RATE: usize = 16_000;
/// Smart Turn's window: 8 s.
pub const SAMPLES: usize = 8 * RATE;
pub const N_MELS: usize = 80;
/// Frames in `SAMPLES`: the centred STFT's 801 less its last.
pub const FRAMES: usize = SAMPLES / HOP;
/// The most blocks [`Whisper::log_mels`] splits a window into: an eighth of a window, 100 frames, the least one task
/// computes.
const MAX_BLOCKS: usize = 8;
const _: () = assert!(FRAMES.is_multiple_of(MAX_BLOCKS));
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
        let peak = self.frames::<FRAMES>(&x, 0, &mut out);
        floored(&mut out, peak);
        out
    }

    /// [`Whisper::log_mel`] of each of `windows`, `[n][N_MELS][FRAMES]`, its bits the same, across rayon's pool:
    /// each window in as many blocks of frames as give the pool a task a thread (see [`blocks`]), then each window's
    /// floor from its own peak.
    pub fn log_mels(&self, windows: &[&[f32]]) -> Vec<f32> {
        let n = windows.len();
        self.log_mels_of(n, blocks(n, rayon::current_num_threads()), |i| {
            Cow::Borrowed(windows[i])
        })
    }

    /// [`Whisper::log_mels`] of the `n` windows `window(i)` makes, each in `blocks` blocks, a divisor of
    /// [`MAX_BLOCKS`]. A window is made, normalised and, whole, computed in one task.
    pub(crate) fn log_mels_of<'a>(
        &self,
        n: usize,
        blocks: usize,
        window: impl Fn(usize) -> Cow<'a, [f32]> + Sync,
    ) -> Vec<f32> {
        assert!(MAX_BLOCKS.is_multiple_of(blocks), "{blocks} blocks");
        let normalised = |i: usize| {
            let w = window(i);
            assert_eq!(w.len(), SAMPLES, "a window is 8 s");
            normalise(&w)
        };
        let per = N_MELS * FRAMES;
        let mut out = vec![0.0f32; n * per];
        if blocks == 1 {
            out.par_chunks_mut(per).enumerate().for_each(|(i, dst)| {
                let peak = self.frames::<FRAMES>(&normalised(i), 0, dst);
                floored(dst, peak);
            });
            return out;
        }
        let len = FRAMES / blocks;
        let xs: Vec<Vec<f32>> = (0..n).into_par_iter().map(normalised).collect();
        let parts: Vec<(Vec<f32>, f32)> = (0..n * blocks)
            .into_par_iter()
            .map(|i| {
                let mut part = vec![0.0f32; N_MELS * len];
                let (x, from) = (&xs[i / blocks], i % blocks * len);
                let peak = match blocks {
                    2 => self.frames::<{ FRAMES / 2 }>(x, from, &mut part),
                    4 => self.frames::<{ FRAMES / 4 }>(x, from, &mut part),
                    _ => self.frames::<{ FRAMES / 8 }>(x, from, &mut part),
                };
                (part, peak)
            })
            .collect();
        out.par_chunks_mut(per)
            .zip(parts.par_chunks(blocks))
            .for_each(|(dst, parts)| {
                let peak = parts.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
                for (b, (part, _)) in parts.iter().enumerate() {
                    for m in 0..N_MELS {
                        dst[m * FRAMES + b * len..][..len].copy_from_slice(&part[m * len..][..len]);
                    }
                }
                floored(dst, peak);
            });
        out
    }

    /// The log10 mel energies of the normalised window `x`'s frames `from..from + LEN` into `out`
    /// (`[N_MELS][LEN]`); their largest.
    fn frames<const LEN: usize>(&self, x: &[f32], from: usize, out: &mut [f32]) -> f32 {
        let len = LEN;
        assert_eq!(out.len(), N_MELS * LEN);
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

/// The blocks each of `n` windows is split into on a pool of `threads`: the most of 1, 2, 4 and 8 that leave a
/// thread for each task. A window on one thread is slower when its core's other hardware thread
/// runs another, and a step takes as long as its slowest window: with fewer windows than threads, which threads run
/// them decides the step's time. More tasks than threads leave some threads two, and splitting costs a copy, so a
/// batch with a window a thread keeps windows whole.
pub(crate) fn blocks(n: usize, threads: usize) -> usize {
    let fit = threads / n.max(1);
    [8, 4, 2].into_iter().find(|&k| k <= fit).unwrap_or(1)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Windows of noise, silence and a click on a block's edge.
    fn windows() -> Vec<Vec<f32>> {
        let mut seed = 7u64;
        let mut out: Vec<Vec<f32>> = (0..5)
            .map(|_| {
                (0..SAMPLES)
                    .map(|_| {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
                    })
                    .collect()
            })
            .collect();
        out.push(vec![0.0; SAMPLES]);
        let mut click = vec![0.0f32; SAMPLES];
        click[FRAMES / 2 * HOP] = 0.9;
        out.push(click);
        out
    }

    /// Each window's bits are its own `log_mel`'s whatever blocks it is split into.
    #[test]
    fn every_split_gives_each_windows_log_mel_bits() {
        let whisper = Whisper::new();
        let windows = windows();
        let refs: Vec<&[f32]> = windows.iter().map(Vec::as_slice).collect();
        let per = N_MELS * FRAMES;
        for blocks in [1, 2, 4, 8] {
            let got = whisper.log_mels_of(refs.len(), blocks, |i| Cow::Borrowed(refs[i]));
            for (i, w) in windows.iter().enumerate() {
                let want = whisper.log_mel(w);
                let same = got[i * per..(i + 1) * per]
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "window {i} in {blocks} blocks");
            }
        }
    }

    /// As many tasks as threads at most, as many as 8 blocks a window allow; whole windows once there is one a
    /// thread.
    #[test]
    fn the_blocks_never_give_the_pool_more_tasks_than_threads() {
        for (n, threads, want) in [
            (0, 48, 8),
            (1, 48, 8),
            (6, 48, 8),
            (7, 48, 4),
            (12, 48, 4),
            (13, 48, 2),
            (16, 48, 2),
            (24, 48, 2),
            (25, 48, 1),
            (32, 48, 1),
            (48, 48, 1),
            (256, 48, 1),
            (4, 8, 2),
            (8, 8, 1),
            (1, 1, 1),
        ] {
            assert_eq!(blocks(n, threads), want, "{n} windows on {threads} threads");
        }
    }
}
