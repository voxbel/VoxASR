use super::*;
use crate::features::SAMPLES;
use crate::smart_turn::window;

#[test]
fn a_millisecond_is_16_samples() {
    assert_eq!(samples(0), 0);
    assert_eq!(samples(1), 16);
    assert_eq!(samples(2_500), 40_000);
}

#[test]
fn an_item_hears_from_its_turns_start_to_its_decision_point() {
    assert_eq!(heard(250, 1_000, 32_000), 4_000..16_000);
    assert_eq!(heard(0, 2_000, 32_000), 0..32_000);
}

#[test]
fn an_item_hears_no_further_than_the_rows_audio() {
    assert_eq!(heard(1_000, 2_100, 32_000), 16_000..32_000);
    assert_eq!(heard(3_000, 4_000, 32_000), 32_000..32_000);
}

#[test]
fn a_turn_under_8_s_is_heard_with_zeros_in_front() {
    let row: Vec<f32> = (0..160_000)
        .map(|i| (i % 1000) as f32 / 1000.0 + 0.5)
        .collect();
    let w = window(&row[heard(1_000, 3_000, row.len())]);
    assert_eq!(w.len(), SAMPLES);
    let pad = SAMPLES - 32_000;
    assert!(w[..pad].iter().all(|&x| x == 0.0));
    assert_eq!(&w[pad..], &row[16_000..48_000]);
}

#[test]
fn a_turn_over_8_s_is_heard_as_its_last_8_s() {
    let row: Vec<f32> = (0..320_000)
        .map(|i| (i % 1000) as f32 / 1000.0 + 0.5)
        .collect();
    let w = window(&row[heard(500, 19_000, row.len())]);
    assert_eq!(&w[..], &row[304_000 - SAMPLES..304_000]);
}

#[test]
fn the_frames_before_a_decision_are_the_whole_ones_ending_by_it() {
    assert_eq!(FRAME, 512);
    assert_eq!(
        TAIL_FRAMES, 156,
        "tools/eot/auc.py reads 5 s of frames as 156"
    );
    // 1,000 ms is 16,000 samples: 31 whole frames (15,872), the 32nd ends at 16,384
    assert_eq!(frames_before(1_000, 200), 0..31);
    // 1,024 ms is 16,384 samples, exactly 32 frames
    assert_eq!(frames_before(1_024, 200), 0..32);
    assert_eq!(frames_before(1_024, 10), 22..32);
    assert_eq!(frames_before(20, 10), 0..0);
}
