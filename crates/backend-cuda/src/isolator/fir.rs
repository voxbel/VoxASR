//! The isolator's resampling FIRs: one prototype,
//! a Kaiser-windowed sinc at 48 kHz, for 16 kHz to 48 kHz before the analysis and back after the release
//! (tools/isolator/fir.py is the float64 reading, held to soxr's very high quality chain the reference runs).
//! - Up: y[3n + p] = 3 sum_k h[3k + p] x[n - k].
//! - Down: y[n] = sum_j h[j] x[3n - j].
//!
//! Each is causal and delays by DELAY_OUT samples at 48 kHz.

pub const N_TAPS: usize = 241;
pub const CUTOFF_HZ: f64 = 7600.0;
pub const BETA: f64 = 12.0;
pub const FACTOR: usize = 3;
pub const RATE_OUT: f64 = 48000.0;
pub const DELAY_OUT: usize = (N_TAPS - 1) / 2;
/// The 16 kHz samples the up FIR reads before a stream's newest.
pub const UP_TAIL: usize = (N_TAPS - 1) / FACTOR;
/// The 48 kHz samples the down FIR reads before an output's own.
pub const DOWN_TAIL: usize = N_TAPS - 1;

/// The prototype in float64: sinc at CUTOFF_HZ times a Kaiser window of BETA, symmetric, unit gain at DC.
pub fn taps() -> Vec<f64> {
    let c = 2.0 * CUTOFF_HZ / RATE_OUT;
    let mid = (N_TAPS - 1) as f64 / 2.0;
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        }
    };
    let h: Vec<f64> = (0..N_TAPS)
        .map(|i| {
            let r = 2.0 * i as f64 / (N_TAPS - 1) as f64 - 1.0;
            c * sinc(c * (i as f64 - mid)) * bessel_i0(BETA * (1.0 - r * r).max(0.0).sqrt())
                / bessel_i0(BETA)
        })
        .collect();
    let h: Vec<f64> = (0..N_TAPS)
        .map(|i| (h[i] + h[N_TAPS - 1 - i]) / 2.0)
        .collect();
    let sum: f64 = h.iter().sum();
    h.into_iter().map(|v| v / sum).collect()
}

/// The prototype as the kernels hold it, each tap rounded to fp32.
pub fn taps_f32() -> Vec<f32> {
    taps().into_iter().map(|v| v as f32).collect()
}

/// The modified Bessel function of the first kind, order 0, by its power series.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..200 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-18 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests;
