use super::*;

/// From the measurement of the attention history in FP8: the history is FP8 unless a run asks
/// for bf16.
#[test]
fn the_history_is_fp8_unless_bf16_is_asked_for() {
    assert_eq!(Options::default().history, Precision::Fp8);
    assert_eq!(Precision::default(), Precision::Fp8);
    for p in [Precision::Fp8, Precision::Bf16] {
        assert_eq!(p.name().parse::<Precision>(), Ok(p), "{}", p.name());
    }
    assert!("fp16".parse::<Precision>().is_err());
}

/// The most 48 kHz samples one tick releases for a stream, through the planner, its synthesis (at most a step's
/// frames past the look-ahead) and stream::released, matched and shifted, against the batch's release size.
#[test]
fn a_ticks_release_fits_the_batchs_release_size_at_either_frames() {
    use super::super::stream::{computable, released, step_blocks};
    for frames in [FRAMES, MOST_FRAMES] {
        let mut most = 0;
        for phase in [0, 1] {
            let (mut done, mut total, mut emitted, mut out) = (0u64, 0u64, 0u64, 0u64);
            for t in 0..3000 {
                total += TICK as u64;
                for (_, c) in step_blocks(t, phase, done, computable(total), frames, true) {
                    done += c as u64;
                }
                let ready = done
                    .saturating_sub(LOOKAHEAD as u64 + emitted)
                    .min(frames as u64);
                emitted += ready;
                let upto = released(emitted);
                most = most.max(upto - out);
                out = upto;
            }
        }
        assert!(
            most as usize <= release_per(frames),
            "{frames} frames: {most} samples in a tick"
        );
        assert_eq!(
            most as usize,
            frames * HOP,
            "{frames} frames: the most a tick releases"
        );
    }
}

/// From the measurement at 4 frames every second tick: a step takes 4 frames every second tick
/// unless a run asks for 2.
#[test]
fn a_step_takes_4_frames_unless_2_are_asked_for() {
    assert_eq!(Options::default().frames, Frames::Four);
    assert_eq!("2".parse::<Frames>().unwrap(), Frames::Two);
    assert_eq!("4".parse::<Frames>().unwrap(), Frames::Four);
    assert!("3".parse::<Frames>().is_err());
}
