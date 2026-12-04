//! 16 kHz to 8 kHz, for telephone audio made as the WER harness made its with
//! sox: the resampler's polyphase Kaiser-windowed sinc (resample.rs) with its
//! cutoff at 0.94 of 4 kHz. Output sample `m` sits at input sample `2m`, the
//! input taken as zero beyond its ends.

use std::sync::OnceLock;

use crate::resample::{Filter, ROLLOFF};

/// The one phase decimating by two takes.
fn filter() -> &'static Filter {
    static FILTER: OnceLock<Filter> = OnceLock::new();
    FILTER.get_or_init(|| Filter::design(ROLLOFF * 8000.0 / (2.0 * 16_000.0), 1))
}

/// `input` at 16 kHz, at 8 kHz.
pub fn to_8k(input: &[f32]) -> Vec<f32> {
    let f = filter();
    let row = f.row(0);
    let half = f.taps / 2;
    (0..input.len().div_ceil(2))
        .map(|m| {
            // Tap j weighs input sample 2m + j + 1 - half.
            let first = (2 * m + 1).saturating_sub(half);
            let skip = (half - 1).saturating_sub(2 * m);
            row[skip..]
                .iter()
                .zip(input.get(first..).unwrap_or(&[]))
                .map(|(&c, &x)| f64::from(c) * f64::from(x))
                .sum::<f64>() as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The filter's gain at `hz` of a 16 kHz input, in dB, from its taps.
    fn gain_db(hz: f64) -> f64 {
        let f = filter();
        let half = (f.taps / 2) as f64;
        let w = 2.0 * std::f64::consts::PI * hz / 16_000.0;
        let (mut re, mut im) = (0.0, 0.0);
        for (j, &c) in f.row(0).iter().enumerate() {
            let t = j as f64 + 1.0 - half;
            re += f64::from(c) * (w * t).cos();
            im -= f64::from(c) * (w * t).sin();
        }
        20.0 * re.hypot(im).log10()
    }

    fn tone(hz: f64, seconds: f64) -> Vec<f32> {
        (0..(16_000.0 * seconds) as usize)
            .map(|k| (2.0 * std::f64::consts::PI * hz * k as f64 / 16_000.0).sin() as f32 * 0.5)
            .collect()
    }

    /// `y`'s amplitude at `hz` of 8 kHz audio, by least squares.
    fn amplitude(y: &[f32], hz: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * hz / 8000.0;
        let (mut ss, mut cc, mut sc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (k, &v) in y.iter().enumerate() {
            let (s, c) = (w * k as f64).sin_cos();
            ss += s * s;
            cc += c * c;
            sc += s * c;
            ys += f64::from(v) * s;
            yc += f64::from(v) * c;
        }
        let det = ss * cc - sc * sc;
        ((ys * cc - yc * sc) / det).hypot((yc * ss - ys * sc) / det)
    }

    #[test]
    fn the_passband_to_3400_hz_is_flat_within_a_thousandth_of_a_db() {
        let gains: Vec<f64> = (0..=3400).map(|hz| gain_db(f64::from(hz))).collect();
        let (lo, hi) = gains
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), &g| (l.min(g), h.max(g)));
        assert!(hi - lo < 0.001, "ripple {} dB", hi - lo);
        assert!(lo.abs() < 0.001 && hi.abs() < 0.001, "{lo} to {hi} dB");
    }

    #[test]
    fn the_stopband_from_4100_hz_is_down_90_db() {
        let worst = (4100..=8000)
            .map(|hz| gain_db(f64::from(hz)))
            .fold(f64::MIN, f64::max);
        assert!(worst < -90.0, "{worst} dB");
    }

    #[test]
    fn half_the_amplitude_passes_at_the_cutoff() {
        let g = gain_db(0.94 * 4000.0);
        assert!((g - 20.0 * 0.5f64.log10()).abs() < 0.05, "{g} dB");
    }

    #[test]
    fn a_tone_in_the_passband_keeps_its_level_and_one_past_the_stopband_edge_is_gone() {
        let n = 16_000 * 2;
        let y = to_8k(&tone(1000.0, 2.0));
        assert_eq!(y.len(), n / 2);
        // Clear of both ends, where every tap saw real input.
        let settled = &y[100..y.len() - 100];
        assert!((amplitude(settled, 1000.0) - 0.5).abs() < 1e-4);
        let gone = to_8k(&tone(5000.0, 2.0));
        let peak = gone[100..gone.len() - 100]
            .iter()
            .fold(0f32, |m, &v| m.max(v.abs()));
        assert!(f64::from(peak) < 0.5 * 10f64.powf(-88.0 / 20.0), "{peak}");
    }

    #[test]
    fn an_odd_input_gives_the_sample_at_its_last_even_index_and_dc_passes() {
        let y = to_8k(&[0.25; 301]);
        assert_eq!(y.len(), 151);
        // Input sample 150, clear of both ends by more than the filter's reach.
        assert!((y[75] - 0.25).abs() < 1e-6, "{}", y[75]);
    }

    #[test]
    fn an_impulse_at_input_sample_2k_peaks_at_output_sample_k() {
        for k in [40usize, 41, 100] {
            let mut x = vec![0.0f32; 400];
            x[2 * k] = 1.0;
            let y = to_8k(&x);
            let peak = (0..y.len())
                .max_by(|&a, &b| y[a].abs().total_cmp(&y[b].abs()))
                .unwrap();
            assert_eq!(peak, k);
            assert!((y[k - 3] - y[k + 3]).abs() < 1e-7, "symmetric about it");
        }
    }
}
