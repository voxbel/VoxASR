//! Streaming rational resampling to 16 kHz with a polyphase Kaiser-windowed
//! sinc.
//!
//! Output sample `m` sits at input time `m * down / up`; it is computed from
//! the input samples within `taps / 2` of that time, so it goes out once the
//! input has reached that far. The output is time-aligned with the input:
//! there is no group delay, only that latency. Before the first sample the
//! input is taken as zero.

use std::sync::{Arc, OnceLock};

/// The engine's sample rate.
pub const RATE: u32 = 16_000;

/// The longest tail any listed rate owes, in 16 kHz samples. The engine's
/// wait bound for a finish assumes no longer a tail: with it, a finish runs
/// at most two windows past those its audio completed.
pub const MAX_TAIL: usize = 80;

/// The input rates a stream may have.
pub const RATES: [u32; 9] = [
    8000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
];

/// The cutoff, as a share of the lower rate's Nyquist frequency.
pub(crate) const ROLLOFF: f64 = 0.94;
/// Zero crossings of the sinc on each side of the centre.
const ZERO_CROSSINGS: f64 = 32.0;
/// Kaiser window shape: about 90 dB of stopband attenuation.
const BETA: f64 = 9.0;

/// One phase per row, `taps` coefficients each; tap `j` weighs input sample
/// `i + j + 1 - taps / 2` for an output at input time `i + phase / up`.
pub(crate) struct Filter {
    pub(crate) taps: usize,
    coef: Vec<f32>,
}

impl Filter {
    fn new(from: u32, up: u64) -> Self {
        Self::design(
            ROLLOFF * f64::from(from.min(RATE)) / (2.0 * f64::from(from)),
            up,
        )
    }

    /// Cutoff `nu`, in cycles per input sample, over `up` phases.
    pub(crate) fn design(nu: f64, up: u64) -> Self {
        let half = (ZERO_CROSSINGS / (2.0 * nu)).ceil() as usize;
        let taps = 2 * half;
        let mut coef = Vec::with_capacity(up as usize * taps);
        for p in 0..up {
            let frac = p as f64 / up as f64;
            let row: Vec<f64> = (0..taps)
                .map(|j| {
                    let t = frac - (j as f64 + 1.0 - half as f64);
                    2.0 * nu * sinc(2.0 * nu * t) * kaiser(t / half as f64)
                })
                .collect();
            let sum: f64 = row.iter().sum();
            coef.extend(row.iter().map(|c| (c / sum) as f32));
        }
        Self { taps, coef }
    }

    pub(crate) fn row(&self, phase: u64) -> &[f32] {
        let p = phase as usize;
        &self.coef[p * self.taps..(p + 1) * self.taps]
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Unnormalised: each phase is scaled to unit gain once built.
fn kaiser(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        return 0.0;
    }
    bessel_i0(BETA * (1.0 - x * x).sqrt())
}

/// The modified Bessel function of the first kind, order 0, by its series.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-17 {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

/// One filter per listed rate, built on first use and shared by every
/// stream at that rate.
fn filter(k: usize, up: u64) -> Arc<Filter> {
    static FILTERS: [OnceLock<Arc<Filter>>; RATES.len()] = [const { OnceLock::new() }; RATES.len()];
    FILTERS[k]
        .get_or_init(|| Arc::new(Filter::new(RATES[k], up)))
        .clone()
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// One stream's resampling from its own rate to [`RATE`].
pub struct Resampler {
    /// `None` at 16 kHz, where samples pass through untouched.
    filter: Option<Arc<Filter>>,
    up: u64,
    down: u64,
    /// Input samples from absolute index `base`.
    history: Vec<f32>,
    base: u64,
    received: u64,
    /// The next output sample.
    next: u64,
}

impl Resampler {
    /// A resampler from one of [`RATES`], or none.
    pub fn new(from: u32) -> Option<Self> {
        let g = gcd(u64::from(from), u64::from(RATE));
        let (up, down) = (u64::from(RATE) / g, u64::from(from) / g);
        let k = RATES.iter().position(|&r| r == from)?;
        Some(Self {
            filter: (from != RATE).then(|| filter(k, up)),
            up,
            down,
            history: Vec::new(),
            base: 0,
            received: 0,
            next: 0,
        })
    }

    /// Input samples so far.
    pub fn received(&self) -> u64 {
        self.received
    }

    /// Feed input; every output sample whose input has arrived goes to `out`.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.received += input.len() as u64;
        let Some(f) = self.filter.clone() else {
            out.extend_from_slice(input);
            return;
        };
        self.history.extend_from_slice(input);
        let half = (f.taps / 2) as u64;
        loop {
            let (i, phase) = self.position(self.next);
            if i + half >= self.received {
                break;
            }
            out.push(self.output(&f, i, phase, self.received));
            self.next += 1;
        }
        // Keep what the next output's first tap reaches.
        let (i, _) = self.position(self.next);
        let keep = (i + 1).saturating_sub(half).max(self.base);
        let drop = ((keep - self.base) as usize).min(self.history.len());
        self.history.drain(..drop);
        self.base += drop as u64;
    }

    /// The output samples still owed for the input so far, as if the input
    /// stopped here. Changes nothing: more input may follow.
    pub fn tail(&self) -> Vec<f32> {
        let Some(f) = &self.filter else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut m = self.next;
        while u128::from(m) * u128::from(self.down)
            < u128::from(self.received) * u128::from(self.up)
        {
            let (i, phase) = self.position(m);
            out.push(self.output(f, i, phase, self.received));
            m += 1;
        }
        out
    }

    /// Input index and phase of output sample `m`.
    fn position(&self, m: u64) -> (u64, u64) {
        let t = u128::from(m) * u128::from(self.down);
        let up = u128::from(self.up);
        ((t / up) as u64, (t % up) as u64)
    }

    /// Output at input index `i` and `phase`, taking input at or past `end` as zero.
    fn output(&self, f: &Filter, i: u64, phase: u64, end: u64) -> f32 {
        let row = f.row(phase);
        let half = (f.taps / 2) as i64;
        let first = i as i64 + 1 - half;
        let mut acc = 0.0f32;
        for (j, &c) in row.iter().enumerate() {
            let k = first + j as i64;
            if k >= 0 && (k as u64) < end {
                acc += c * self.history[(k as u64 - self.base) as usize];
            }
        }
        acc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every output sample: the pushes, then the tail.
    fn run(from: u32, input: &[f32], chunk: usize) -> Vec<f32> {
        let mut r = Resampler::new(from).unwrap();
        let mut out = Vec::new();
        for piece in input.chunks(chunk.max(1)) {
            r.push(piece, &mut out);
        }
        out.extend(r.tail());
        out
    }

    fn tone(rate: u32, hz: f64, seconds: f64) -> Vec<f32> {
        let n = (f64::from(rate) * seconds) as usize;
        (0..n)
            .map(|k| {
                (2.0 * std::f64::consts::PI * hz * k as f64 / f64::from(rate)).sin() as f32 * 0.5
            })
            .collect()
    }

    /// The sine and cosine weights of `hz` in `y`, by least squares.
    fn fit(y: &[f32], hz: f64) -> (f64, f64) {
        let w = 2.0 * std::f64::consts::PI * hz / f64::from(RATE);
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
        ((ys * cc - yc * sc) / det, (yc * ss - ys * sc) / det)
    }

    fn amplitude(y: &[f32], hz: f64) -> f64 {
        let (a, b) = fit(y, hz);
        a.hypot(b)
    }

    /// The peak level of what is left of `y` once its `hz` component is taken out.
    fn residual(y: &[f32], hz: f64) -> f64 {
        let (a, b) = fit(y, hz);
        let w = 2.0 * std::f64::consts::PI * hz / f64::from(RATE);
        let left: Vec<f32> = y
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let (s, c) = (w * k as f64).sin_cos();
                (f64::from(v) - a * s - b * c) as f32
            })
            .collect();
        rms(&left) * 2f64.sqrt()
    }

    fn rms(y: &[f32]) -> f64 {
        (y.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / y.len() as f64).sqrt()
    }

    /// The output well clear of both ends, where every tap saw real input.
    fn settled(from: u32, y: &[f32]) -> &[f32] {
        let edge = Filter::new(from, 1).taps * RATE as usize / from as usize + 64;
        &y[edge..y.len() - edge]
    }

    /// The listed rates that need a filter.
    fn filtered() -> impl Iterator<Item = u32> {
        RATES.into_iter().filter(|&r| r != RATE)
    }

    #[test]
    fn a_rate_off_the_list_has_no_resampler() {
        for from in [0, 1, 7999, 7919, 44_101, 96_000, 384_000] {
            assert!(Resampler::new(from).is_none(), "{from} Hz");
        }
    }

    #[test]
    fn every_stream_at_a_rate_shares_one_filter() {
        for from in filtered() {
            let (a, b) = (Resampler::new(from).unwrap(), Resampler::new(from).unwrap());
            assert!(
                Arc::ptr_eq(a.filter.as_ref().unwrap(), b.filter.as_ref().unwrap()),
                "{from} Hz"
            );
        }
        assert!(Resampler::new(RATE).unwrap().filter.is_none());
    }

    #[test]
    fn the_filters_of_every_listed_rate_take_under_a_megabyte() {
        let bytes: usize = filtered()
            .map(|from| Resampler::new(from).unwrap().filter.unwrap().coef.len() * 4)
            .sum();
        assert!(bytes < 1 << 20, "{bytes} bytes");
    }

    #[test]
    fn no_listed_rate_owes_a_tail_past_the_engines_bound() {
        for from in RATES {
            let mut r = Resampler::new(from).unwrap();
            let mut out = Vec::new();
            let mut longest = 0;
            for x in tone(from, 997.0, 0.25) {
                r.push(&[x], &mut out);
                longest = longest.max(r.tail().len());
            }
            assert!(longest <= MAX_TAIL, "{from} Hz owes {longest} samples");
        }
    }

    #[test]
    fn sixteen_khz_passes_through_untouched() {
        let input = tone(RATE, 440.0, 0.3);
        assert_eq!(run(RATE, &input, 37), input);
    }

    #[test]
    fn output_does_not_depend_on_how_the_input_is_chunked() {
        for from in [8000, 11_025, 44_100, 48_000] {
            let input = tone(from, 997.0, 0.25);
            let whole = run(from, &input, input.len());
            for chunk in [1, 7, 160, 4001] {
                assert_eq!(
                    run(from, &input, chunk),
                    whole,
                    "{from} Hz in chunks of {chunk}"
                );
            }
        }
    }

    #[test]
    fn the_output_has_one_sample_per_sixteenth_of_a_millisecond_of_input() {
        for from in RATES {
            for n in [0usize, 1, 2, 159, 160, 161, 4001] {
                let input = vec![0.25f32; n];
                let want = (n as u64 * u64::from(RATE)).div_ceil(u64::from(from)) as usize;
                assert_eq!(
                    run(from, &input, 13).len(),
                    want,
                    "{n} samples at {from} Hz"
                );
            }
        }
    }

    #[test]
    fn a_tail_changes_nothing_and_later_input_carries_on() {
        let input = tone(8000, 1000.0, 0.2);
        let (a, b) = input.split_at(777);
        let mut r = Resampler::new(8000).unwrap();
        let mut out = Vec::new();
        r.push(a, &mut out);
        let early = r.tail();
        assert_eq!(r.tail(), early);
        r.push(b, &mut out);
        out.extend(r.tail());
        assert_eq!(out, run(8000, &input, input.len()));
    }

    #[test]
    fn constant_input_comes_out_at_the_same_level() {
        for from in filtered() {
            let y = run(from, &vec![0.25f32; from as usize / 4], 1000);
            for &v in settled(from, &y) {
                assert!((v - 0.25).abs() < 1e-5, "{from} Hz: {v}");
            }
        }
    }

    #[test]
    fn tones_below_the_lower_nyquist_keep_their_level() {
        for from in filtered() {
            let nyquist = f64::from(from.min(RATE)) / 2.0;
            for share in [0.05, 0.3, 0.6, 0.85] {
                let hz = share * nyquist;
                let y = run(from, &tone(from, hz, 0.5), 4001);
                let db = 20.0 * (amplitude(settled(from, &y), hz) / 0.5).log10();
                assert!(
                    db.abs() < 0.01,
                    "{from} Hz, tone at {hz:.0} Hz: {db:+.4} dB"
                );
            }
        }
    }

    #[test]
    fn tones_past_the_output_nyquist_do_not_alias() {
        for from in [22_050, 24_000, 32_000, 44_100, 48_000] {
            for share in [1.03, 1.2, 1.9] {
                let hz = share * f64::from(RATE) / 2.0;
                if hz >= f64::from(from) / 2.0 {
                    continue;
                }
                let y = run(from, &tone(from, hz, 0.5), 4001);
                let db = 20.0 * (rms(settled(from, &y)) * 2f64.sqrt() / 0.5).log10();
                assert!(db < -85.0, "{from} Hz, tone at {hz:.0} Hz: {db:.1} dB");
            }
        }
    }

    #[test]
    fn upsampling_adds_no_image_or_anything_else_to_a_tone() {
        for from in [8000, 11_025, 12_000] {
            let nyquist = f64::from(from) / 2.0;
            for hz in [0.3 * nyquist, 0.85 * nyquist] {
                let y = run(from, &tone(from, hz, 0.5), 4001);
                let db = 20.0 * (residual(settled(from, &y), hz) / 0.5).log10();
                assert!(
                    db < -85.0,
                    "{from} Hz, tone at {hz:.0} Hz: {db:.1} dB besides it"
                );
            }
        }
    }

    #[test]
    fn an_impulse_comes_out_where_it_went_in() {
        for from in [8000, 24_000, 44_100, 48_000] {
            let mut input = vec![0.0f32; from as usize / 10];
            let at = input.len() / 2;
            input[at] = 1.0;
            let y = run(from, &input, 333);
            let peak = (0..y.len())
                .max_by(|&a, &b| y[a].abs().total_cmp(&y[b].abs()))
                .unwrap();
            let want = at as f64 * f64::from(RATE) / f64::from(from);
            assert!(
                (peak as f64 - want).abs() <= 0.5,
                "{from} Hz: peak at {peak}, input at {want}"
            );
        }
    }
}
