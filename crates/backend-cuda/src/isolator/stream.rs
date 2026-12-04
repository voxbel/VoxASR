// Ports inworld-voice-isolation 1.0.0's streaming.py: see src/isolator/NOTICE.
//! One isolator stream's arithmetic that needs no card: the
//! analysis and synthesis matrices, the bands' packing, the package's windows and the samples' bookkeeping.

use super::{BINS, HOP, N_FFT, band_edges};

/// Frames a tick: the engine's 20 ms tick, and the frames a step at the runtime's default.
pub const FRAMES: usize = 2;
/// The most frames a step: 4 every second tick, the package's block_frames.
pub const MOST_FRAMES: usize = 4;
/// The decoder's output for frame t is read at frame t + LOOKAHEAD.
pub const LOOKAHEAD: usize = 2;
/// The package's windows: 600 frames, the last 200 a crossfade into the next lane.
pub const WINDOW: u64 = 600;
pub const CROSSFADE: u64 = 200;
/// The main lane's history (it lives at most 800 frames) and the crossfade lane's.
pub const MAIN_SLOTS: usize = 800;
pub const FADE_SLOTS: usize = 200;
/// Each band's encoder input and decoder output, padded to the widest band's (85 bins).
pub const ENC_IN: usize = 170;
pub const DEC_OUT: usize = 340;
/// The residual's bound, of the bin's magnitude (the checkpoint's correction_bound).
pub const CORRECTION_BOUND: f32 = 0.5;
/// A spectrum's components: each bin's real and imaginary parts.
pub const COMPONENTS: usize = 2 * BINS;

/// torch.hann_window(N_FFT): periodic, 0.5 - 0.5 cos(2 pi n / N).
pub fn hann() -> Vec<f64> {
    (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / N_FFT as f64).cos())
        .collect()
}

/// cos and sin of 2 pi k n / N, from k n mod N so the angle stays exact.
fn twiddle(k: usize, n: usize) -> (f64, f64) {
    let a = std::f64::consts::TAU * ((k * n) % N_FFT) as f64 / N_FFT as f64;
    (a.cos(), a.sin())
}

/// The analysis, the Hann window and then torch.fft.rfft, as one matrix [COMPONENTS][N_FFT] in the products'
/// layout (W[m][k]): component 2k is bin k's real part, sum of x[n] w[n] cos, and 2k + 1 its imaginary part,
/// less the sum of x[n] w[n] sin. Built in float64, rounded once.
pub fn dft_matrix() -> Vec<f32> {
    let w = hann();
    let mut m = vec![0f32; COMPONENTS * N_FFT];
    for k in 0..BINS {
        for (n, wn) in w.iter().enumerate() {
            let (c, s) = twiddle(k, n);
            m[2 * k * N_FFT + n] = (wn * c) as f32;
            m[(2 * k + 1) * N_FFT + n] = (-wn * s) as f32;
        }
    }
    m
}

/// torch.fft.irfft(spectrum, n=N_FFT) and then the Hann window, as one matrix [N_FFT][COMPONENTS] (W[m][k]):
/// x[n] = w[n] / N (X0 + X_{N/2} (-1)^n + 2 sum over 0 < k < N/2 of (Re X_k cos - Im X_k sin)). irfft reads
/// neither the first nor the last bin's imaginary part.
pub fn idft_matrix() -> Vec<f32> {
    let w = hann();
    let mut m = vec![0f32; N_FFT * COMPONENTS];
    for (n, wn) in w.iter().enumerate() {
        for k in 0..BINS {
            let (c, s) = twiddle(k, n);
            let edge = k == 0 || k == BINS - 1;
            let scale = wn * if edge { 1.0 } else { 2.0 } / N_FFT as f64;
            m[n * COMPONENTS + 2 * k] = (scale * c) as f32;
            m[n * COMPONENTS + 2 * k + 1] = if edge { 0.0 } else { (-scale * s) as f32 };
        }
    }
    m
}

/// Each band's components: (first, count), its bins' real and imaginary parts in turn (the encoder's input,
/// `components[:, :, start:end].flatten(2)`), and the decoder's 4 outputs per bin.
pub fn band_components() -> Vec<(usize, usize)> {
    band_edges()
        .into_iter()
        .map(|(start, end)| (2 * start, 2 * (end - start)))
        .collect()
}

/// Frames computable once `total` samples have arrived: every frame whose window ends by then
/// (Stream.push: (total - n_fft / 2) // hop + 1, none before the first).
pub fn computable(total: u64) -> u64 {
    let half = (N_FFT / 2) as u64;
    if total < half {
        0
    } else {
        (total - half) / HOP as u64 + 1
    }
}

/// Samples released once `emitted` frames are synthesized (Stream.push: up to emitted x hop - n_fft / 2).
pub fn released(emitted: u64) -> u64 {
    (emitted * HOP as u64).saturating_sub((N_FFT / 2) as u64)
}

/// Where a frame falls in the stream's windows (Stream._windowed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    /// The main lane's age, in frames: its rotary position and its history slot.
    pub main_age: usize,
    /// In a crossfade, the second lane's age and its weight in the blend.
    pub second: Option<(usize, f32)>,
    /// The second lane becomes the main lane after this frame.
    pub swap_after: bool,
}

/// `frame`'s place, with the package's windows or (`windows` false) in a plain stream.
pub fn at(frame: u64, windows: bool) -> At {
    if !windows {
        return At {
            main_age: frame as usize,
            second: None,
            swap_after: false,
        };
    }
    let (k, w) = (frame / WINDOW, frame % WINDOW);
    let start = WINDOW - CROSSFADE;
    // The first lane starts at frame 0; each later one at its window's crossfade, 200 frames before it.
    let main_age = if k == 0 { w } else { w + CROSSFADE };
    let second = (w >= start).then(|| {
        let weight = ((w - start + 1) as f32 / CROSSFADE as f32).clamp(0.0, 1.0);
        ((w - start) as usize, weight)
    });
    At {
        main_age: main_age as usize,
        second,
        swap_after: w == WINDOW - 1,
    }
}

/// The steps that take the stream from `done` frames to `upto`: (first frame, count), at most `most` each, none
/// crossing a crossfade's start or a window's end (Stream._advance and _next_cut).
pub fn steps(done: u64, upto: u64, windows: bool, most: usize) -> Vec<(u64, usize)> {
    let mut out = Vec::new();
    let mut f = done;
    while f < upto {
        let cut = if windows {
            let start = f - f % WINDOW;
            let fade = start + WINDOW - CROSSFADE;
            if f < fade { fade } else { start + WINDOW }
        } else {
            f + most as u64
        };
        let count = (most as u64).min(upto - f).min(cut - f);
        out.push((f, count as usize));
        f += count;
    }
    out
}

// A block of 4 aligned at a lane's start never meets a cut.
const _: () = assert!(
    WINDOW.is_multiple_of(MOST_FRAMES as u64)
        && (WINDOW - CROSSFADE).is_multiple_of(MOST_FRAMES as u64)
);

/// How far one phase may lead the other before a joining stream is shifted: one row bucket, so a tick's work stays
/// within a bucket of even.
pub const PHASE_MARGIN: usize = crate::backend::SPACING;

/// The streams on each phase at 4 frames a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Phases([usize; 2]);

impl Phases {
    /// The phase of a stream whose first tick is batch tick `tick`: the tick's parity, so its blocks are aligned and
    /// never meet a cut, unless that phase leads the other by PHASE_MARGIN streams; then the other, shifted.
    pub fn join(&mut self, tick: u64) -> u64 {
        let own = (tick % 2) as usize;
        let phase = if self.0[own] >= self.0[1 - own] + PHASE_MARGIN {
            1 - own
        } else {
            own
        };
        self.0[phase] += 1;
        phase as u64
    }

    /// A stream given `phase` whatever the counts.
    pub fn join_on(&mut self, phase: u64) -> u64 {
        self.0[phase as usize] += 1;
        phase
    }

    pub fn leave(&mut self, phase: u64) {
        self.0[phase as usize] -= 1;
    }

    pub fn counts(&self) -> [usize; 2] {
        self.0
    }
}

/// A stream's blocks at batch tick `tick`, from `done` frames to the `upto` computable. At 2 frames a step it steps
/// every tick; at 4 only on ticks of its `phase` (0 or 1, Phases::join), taking every computable frame in blocks
/// of at most 4 (the package's _advance at block_frames = 4).
pub fn step_blocks(
    tick: u64,
    phase: u64,
    done: u64,
    upto: u64,
    frames: usize,
    windows: bool,
) -> Vec<(u64, usize)> {
    if frames == MOST_FRAMES && tick % 2 != phase {
        return Vec::new();
    }
    steps(done, upto, windows, frames)
}

#[cfg(test)]
mod tests;
