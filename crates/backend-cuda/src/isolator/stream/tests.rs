use super::*;
use crate::isolator::BANDS;

/// The matrices applied in float64 to their own fp32 entries.
fn apply(m: &[f32], rows: usize, x: &[f64]) -> Vec<f64> {
    let k = x.len();
    (0..rows)
        .map(|r| {
            m[r * k..][..k]
                .iter()
                .zip(x)
                .map(|(a, b)| f64::from(*a) * b)
                .sum()
        })
        .collect()
}

fn frame(seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..N_FFT)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % 2001) as f64 / 1000.0 - 1.0
        })
        .collect()
}

#[test]
fn the_window_is_torchs_periodic_hann() {
    let w = hann();
    assert_eq!(w[0], 0.0);
    assert!((w[N_FFT / 2] - 1.0).abs() < 1e-15);
    // Periodic: symmetric about N / 2, w[n] = w[N - n].
    for n in 1..N_FFT {
        assert!((w[n] - w[N_FFT - n]).abs() < 1e-15, "{n}");
    }
}

#[test]
fn the_analysis_of_an_impulse_is_its_windowed_phase_ramp() {
    // A unit impulse at n0: bin k is w[n0] e^{-2 pi i k n0 / N}, by the transform's definition.
    let (m, w) = (dft_matrix(), hann());
    for n0 in [1, 300, 1024, 2047] {
        let mut x = vec![0.0; N_FFT];
        x[n0] = 1.0;
        let s = apply(&m, COMPONENTS, &x);
        for k in [0, 1, 7, 512, BINS - 1] {
            let a = std::f64::consts::TAU * (k * n0) as f64 / N_FFT as f64;
            let (re, im) = (w[n0] * a.cos(), -w[n0] * a.sin());
            assert!(
                (s[2 * k] - re).abs() < 1e-7 && (s[2 * k + 1] - im).abs() < 1e-7,
                "n0 {n0} k {k}"
            );
        }
    }
}

#[test]
fn analysis_then_synthesis_gives_the_frame_times_the_window_squared() {
    // irfft(rfft(x w)) w = x w^2, the round trip, for any real frame.
    let (a, s, w) = (dft_matrix(), idft_matrix(), hann());
    for seed in [1, 2, 3] {
        let x = frame(seed);
        let back = apply(&s, N_FFT, &apply(&a, COMPONENTS, &x));
        let worst = back
            .iter()
            .enumerate()
            .map(|(n, v)| (v - x[n] * w[n] * w[n]).abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-5, "seed {seed}: {worst:e}");
    }
}

#[test]
fn synthesis_ignores_the_first_and_last_bins_imaginary_parts() {
    let s = idft_matrix();
    for n in 0..N_FFT {
        assert_eq!(s[n * COMPONENTS + 1], 0.0, "{n}");
        assert_eq!(s[n * COMPONENTS + COMPONENTS - 1], 0.0, "{n}");
    }
}

#[test]
fn the_bands_components_cover_every_bin_once_and_fit_the_padding() {
    let c = band_components();
    assert_eq!(c.len(), BANDS);
    let mut next = 0;
    for &(first, count) in &c {
        assert_eq!(first, next);
        assert!(count <= ENC_IN && 2 * count <= DEC_OUT, "{count}");
        next = first + count;
    }
    assert_eq!(next, COMPONENTS);
    // The padding is the widest band's, as _PackedBands pads: 2 and 4 times its 85 bins.
    let widest = c.iter().map(|&(_, n)| n / 2).max().unwrap();
    assert_eq!((2 * widest, 4 * widest), (ENC_IN, DEC_OUT));
}

#[test]
fn frames_and_samples_follow_the_packages_push() {
    // Stream.push: computable = (total - 1024) // 480 + 1, released = emitted * 480 - 1024, floored at 0.
    let py_floor = |a: i64, b: i64| a.div_euclid(b);
    for total in 0..5000u64 {
        let want = (py_floor(total as i64 - 1024, 480) + 1).max(0) as u64;
        assert_eq!(computable(total), want, "{total}");
    }
    for emitted in 0..20u64 {
        assert_eq!(
            released(emitted),
            (emitted as i64 * 480 - 1024).max(0) as u64,
            "{emitted}"
        );
    }
    // 960 samples a push give the frames two at a time.
    for pushes in 2..50u64 {
        assert_eq!(computable(960 * pushes), 2 * pushes - 2);
    }
}

#[test]
fn the_windows_run_a_second_lane_over_each_crossfade_and_swap_at_each_boundary() {
    let mut main_born = 0u64;
    let mut second_born: Option<u64> = None;
    for f in 0..3000u64 {
        let a = at(f, true);
        let w = f % WINDOW;
        // The second lane starts at the crossfade's first frame (Stream._windowed).
        if w == WINDOW - CROSSFADE {
            assert!(second_born.is_none(), "{f}");
            second_born = Some(f);
        }
        assert_eq!(a.main_age as u64, f - main_born, "{f}");
        match (a.second, second_born) {
            (Some((age, weight)), Some(born)) => {
                assert_eq!(age as u64, f - born, "{f}");
                let want =
                    ((w - (WINDOW - CROSSFADE) + 1) as f32 / CROSSFADE as f32).clamp(0.0, 1.0);
                assert_eq!(weight, want, "{f}");
            }
            (None, None) => {}
            other => panic!("frame {f}: {other:?}"),
        }
        assert!(
            a.main_age < MAIN_SLOTS && a.second.is_none_or(|(age, _)| age < FADE_SLOTS),
            "{f}"
        );
        assert_eq!(a.swap_after, w == WINDOW - 1, "{f}");
        if a.swap_after {
            assert_eq!(a.second.map(|(_, wt)| wt), Some(1.0), "{f}");
            main_born = second_born.take().unwrap();
        }
    }
}

#[test]
fn a_plain_stream_has_one_lane_aged_by_its_frame() {
    for f in [0, 1, 599, 600, 799] {
        assert_eq!(
            at(f, false),
            At {
                main_age: f as usize,
                second: None,
                swap_after: false
            }
        );
    }
}

#[test]
fn steps_take_two_frames_and_never_cross_a_crossfade_start_or_a_boundary() {
    for windows in [false, true] {
        for (done, upto) in [(0, 3000), (1, 2999), (399, 401), (599, 1201)] {
            let s = steps(done, upto, windows, FRAMES);
            let mut f = done;
            for &(first, count) in &s {
                assert_eq!(first, f);
                assert!((1..=FRAMES).contains(&count));
                if windows {
                    let last = first + count as u64 - 1;
                    for cut in [WINDOW - CROSSFADE, 0] {
                        // No step holds a cut frame unless it starts there.
                        let crosses = (first + 1..=last).any(|g| g % WINDOW == cut);
                        assert!(
                            !crosses,
                            "{windows} {done}..{upto}: {first}+{count} crosses {cut}"
                        );
                    }
                }
                f += count as u64;
            }
            assert_eq!(f, upto);
        }
    }
    // From an even start, every step is two frames.
    assert!(steps(0, 3000, true, FRAMES).iter().all(|&(_, c)| c == 2));
}

/// A stream joining at tick `join` in `phase`, pushed a tick's samples every tick for `ticks` ticks at `frames` a
/// step: each stepping tick with its blocks, and the tick each frame became computable.
/// Each stepping tick with its blocks.
type Planned = Vec<(u64, Vec<(u64, usize)>)>;

fn planned(join: u64, phase: u64, frames: usize, ticks: u64) -> (Planned, Vec<u64>) {
    let (mut done, mut total) = (0u64, 0u64);
    let (mut out, mut ready) = (Vec::new(), Vec::new());
    for t in join..join + ticks {
        total += (FRAMES * HOP) as u64;
        let upto = computable(total);
        while (ready.len() as u64) < upto {
            ready.push(t);
        }
        let blocks = step_blocks(t, phase, done, upto, frames, true);
        for &(first, count) in &blocks {
            assert_eq!(first, done, "tick {t}: a block out of order");
            done += count as u64;
        }
        if !blocks.is_empty() {
            out.push((t, blocks));
        }
    }
    (out, ready)
}

fn is_cut(f: u64) -> bool {
    f.is_multiple_of(WINDOW) || f % WINDOW == WINDOW - CROSSFADE
}

#[test]
fn at_two_frames_every_tick_takes_its_new_frames_in_one_block() {
    for join in [0, 1, 7] {
        let (steps, ready) = planned(join, join % 2, FRAMES, 1000);
        assert_eq!(steps.len(), 999, "every tick but the first steps");
        for (t, blocks) in &steps {
            assert_eq!(blocks.len(), 1, "tick {t}");
            assert_eq!(blocks[0].1, FRAMES, "tick {t}");
            let f = blocks[0].0;
            assert_eq!(ready[f as usize], *t, "frame {f} waits");
        }
    }
}

/// A phase-matched stream (its phase its join tick's parity) steps every second tick in aligned blocks of 4,
/// never meets a cut, and no frame waits more than one tick.
#[test]
fn a_matched_stream_steps_in_aligned_blocks_of_four_every_second_tick() {
    for join in [0, 1, 6, 9] {
        let (steps, ready) = planned(join, join % 2, 4, 3000);
        for (t, blocks) in &steps {
            assert_eq!(t % 2, join % 2, "a step off its phase at tick {t}");
            assert_eq!(blocks.len(), 1, "tick {t}: {blocks:?}");
            let (first, count) = blocks[0];
            assert_eq!((first % 4, count), (0, 4), "tick {t}: {blocks:?}");
            for f in first..first + 4 {
                assert!(
                    t - ready[f as usize] <= 1,
                    "frame {f} waits {} ticks",
                    t - ready[f as usize]
                );
            }
        }
        assert!(steps.len() >= 1499, "{} steps", steps.len());
    }
}

/// A stream on the other parity takes [0, 2), then blocks of 4 shifted by 2, and at each crossfade start and
/// boundary two blocks of 2 in one tick, the package's _advance at block_frames = 4; no frame waits more than one
/// tick.
#[test]
fn a_shifted_stream_takes_two_blocks_of_two_at_each_cut_and_waits_no_longer() {
    for join in [0, 1, 6, 9] {
        let (steps, ready) = planned(join, (join + 1) % 2, 4, 3000);
        assert_eq!(steps[0].1, [(0, 2)], "its first block");
        let mut twos = 0;
        for (t, blocks) in &steps[1..] {
            assert_eq!(t % 2, (join + 1) % 2, "a step off its phase at tick {t}");
            let first = blocks[0].0;
            if is_cut(first + 2) {
                assert_eq!(blocks, &[(first, 2), (first + 2, 2)], "tick {t}");
                twos += 2;
            } else {
                assert_eq!(blocks, &[(first, 4)], "tick {t}");
                assert_eq!(first % 4, 2, "tick {t}");
            }
            for &(f, c) in blocks {
                for g in f..f + c as u64 {
                    assert!(
                        t - ready[g as usize] <= 1,
                        "frame {g} waits {} ticks",
                        t - ready[g as usize]
                    );
                }
            }
        }
        // Frames 0 to the last block's end: a cut at 400 and 600 in each window of 600.
        let end = steps
            .last()
            .map(|(_, b)| b.last().map(|&(f, c)| f + c as u64).unwrap())
            .unwrap();
        let cuts = (1..end - 2).filter(|&f| is_cut(f)).count();
        assert_eq!(twos, 2 * cuts, "two blocks of 2 at each of {cuts} cuts");
    }
}

/// How far a phase leads the other.
fn lead(c: [usize; 2], phase: u64) -> i64 {
    c[phase as usize] as i64 - c[1 - phase as usize] as i64
}

#[test]
fn a_stream_takes_its_join_ticks_parity_until_that_phase_leads_by_the_margin() {
    assert_eq!(PHASE_MARGIN, 8, "one row bucket");
    let mut p = Phases::default();
    // On even tick 4: 8 matched (phase 0), the 9th shifted, the 10th matched again.
    for i in 0..8 {
        assert_eq!(p.join(4), 0, "join {i}");
    }
    assert_eq!(p.join(4), 1);
    assert_eq!(p.join(4), 0);
    assert_eq!(p.counts(), [9, 1]);
    // On an odd tick phase 1 trails: matched.
    assert_eq!(p.join(5), 1);
    // A leave frees its phase's place.
    p.leave(0);
    assert_eq!(p.counts(), [8, 2]);
}

#[test]
fn a_burst_on_one_tick_is_matched_to_the_margin_then_split() {
    let mut p = Phases::default();
    let shifted = (0..72).filter(|_| p.join(0) == 1).count();
    assert_eq!((p.counts(), shifted), ([40, 32], 32));
}

#[test]
fn joins_an_odd_number_of_ticks_apart_are_all_matched() {
    for spacing in [1u64, 3, 5] {
        let mut p = Phases::default();
        for i in 0..100 {
            let t = 7 + i * spacing;
            assert_eq!(p.join(t), t % 2, "every {spacing} ticks, join {i}");
        }
    }
}

#[test]
fn through_joins_alone_the_phases_never_differ_by_more_than_the_margin() {
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..8 {
        let mut p = Phases::default();
        for _ in 0..500 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            p.join(rng >> 40);
            assert!(
                lead(p.counts(), 0).unsigned_abs() <= PHASE_MARGIN as u64,
                "{:?}",
                p.counts()
            );
        }
    }
}

#[test]
fn a_stream_is_shifted_only_when_its_parity_leads_by_the_margin_and_no_join_widens_the_gap() {
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        rng >> 33
    };
    let (mut shifted, mut matched) = (0, 0);
    for _ in 0..8 {
        let mut p = Phases::default();
        let mut live: Vec<u64> = Vec::new();
        for _ in 0..4000 {
            // Leaves weighted to one phase now and then, so the gap passes the margin through leaves alone.
            if !live.is_empty() && next().is_multiple_of(3) {
                let heavy = next() % 2;
                let i = live.iter().position(|&ph| ph == heavy).unwrap_or(0);
                p.leave(live.remove(i));
                continue;
            }
            let t = next();
            let before = p.counts();
            let ph = p.join(t);
            let own = t % 2;
            if ph == own {
                assert!(
                    lead(before, own) < PHASE_MARGIN as i64,
                    "matched over the margin: {before:?} at {t}"
                );
                matched += 1;
            } else {
                assert!(
                    lead(before, own) >= PHASE_MARGIN as i64,
                    "shifted under the margin: {before:?} at {t}"
                );
                shifted += 1;
            }
            let gap = |c: [usize; 2]| lead(c, 0).unsigned_abs();
            assert!(
                gap(p.counts()) <= gap(before).max(PHASE_MARGIN as u64),
                "{before:?} to {:?}",
                p.counts()
            );
            live.push(ph);
        }
    }
    assert!(
        shifted > 0 && matched > shifted,
        "{matched} matched, {shifted} shifted"
    );
}
