use super::*;

/// The last five attributes a Config holds past the four BARRED matches on.
const TAILS: [[u32; 5]; 3] = [[0, 0, 0, 0, 0], [0, 0, 104, 0, 0], [1, 2, 143, 3, 4]];

fn config(four: [u32; 4], tail: [u32; 5]) -> Config {
    let mut c = [0; 9];
    c[..4].copy_from_slice(&four);
    c[4..].copy_from_slice(&tail);
    c
}

#[test]
fn each_barred_algorithm_is_barred_whatever_its_other_attributes() {
    for four in BARRED {
        for tail in TAILS {
            assert!(barred(&config(four, tail)), "{four:?} with {tail:?}");
        }
    }
}

#[test]
fn an_algorithm_one_attribute_away_from_a_barred_one_is_not() {
    for four in BARRED {
        for at in 0..4 {
            let mut other = four;
            other[at] += 1;
            // [67, 12, 36, 1]'s next tile is [67, 13, 36, 1], barred in its own right.
            if BARRED.contains(&other) {
                continue;
            }
            for tail in TAILS {
                assert!(!barred(&config(other, tail)), "{other:?} with {tail:?}");
            }
        }
    }
    // Main's 160 ms neighbours of the two, which the position test's draws all pass.
    assert!(!barred(&config([67, 314, 37, 1], [0, 0, 143, 0, 0])));
    assert!(!barred(&config([67, 13, 36, 8], [0, 0, 0, 0, 0])));
}

#[test]
fn the_80_ms_searchs_two_are_barred_and_their_neighbours_are_not() {
    // ff linear2's passed-over picks at 80 ms, with the records the card read.
    assert!(barred(&[67, 394, 36, 16, 2, 0, 29, 0, 0]));
    assert!(barred(&[67, 13, 36, 5, 2, 0, 29, 0, 0]));
    // pre_encode.out's pick at 1 stream (160 ms), and ff linear2's at 2 to 32.
    assert!(!barred(&[67, 394, 35, 16, 0, 0, 0, 0, 0]));
    assert!(!barred(&[67, 13, 36, 8, 2, 0, 0, 0, 0]));
}

#[test]
fn the_heuristics_fp16_picks_that_moved_a_rows_bytes_are_barred() {
    // The position test's failures on the heuristic's own picks with no fp16
    // table, with the records the card read: q, out and pw2; ff linear1;
    // joint.enc and joint.pred; joint.pred; joint.pred and the LSTM's two.
    assert!(barred(&[67, 12, 36, 1, 0, 0, 133, 0, 0]));
    assert!(barred(&[67, 12, 36, 1, 0, 0, 120, 0, 0]));
    assert!(barred(&[67, 13, 34, 8, 2, 0, 132, 0, 0]));
    assert!(barred(&[67, 13, 34, 10, 2, 0, 143, 0, 0]));
    assert!(barred(&[67, 12, 35, 1, 0, 0, 94, 0, 0]));
}

#[test]
fn the_heuristics_fp16_picks_at_80_560_and_1120_ms_that_moved_a_rows_bytes_are_barred() {
    // The position test's failures on the heuristic's own picks in fp16 with
    // no table at those lookaheads, on the RTX PRO 6000, with the records the
    // card read: joint.pred at all three; ff linear2, joint.enc and q, out and
    // pw2 at 80 ms.
    assert!(barred(&[67, 13, 35, 10, 2, 0, 29, 0, 0]));
    assert!(barred(&[67, 13, 35, 8, 2, 0, 143, 0, 0]));
    assert!(barred(&[67, 13, 34, 16, 2, 0, 143, 0, 0]));
    assert!(barred(&[67, 13, 36, 4, 2, 0, 105, 0, 0]));
}

#[test]
fn the_80_ms_fp16_searchs_own_pick_at_8_streams_that_moved_a_rows_bytes_is_barred() {
    // pre_encode.out's own pick at 8 streams in fp16 at 80 ms on the RTX PRO
    // 6000, with the record the card read: 59 of its 65 accepting draws give
    // a stream's rows other bytes at other positions.
    assert!(barred(&[67, 313, 36, 8, 2, 0, 29, 0, 0]));
}

#[test]
fn a_split_k_algorithm_adds_its_partials_in_the_compute_type_or_is_refused_for_fp16_out() {
    // Split-K 1 has no partials, whatever its reduction attribute.
    assert!(!reduces_outside_compute(&[67, 10, 36, 1, 0, 0, 105, 0, 0]));
    assert!(!reduces_outside_compute(&[67, 10, 36, 1, 4, 0, 105, 0, 0]));
    // Split-K above 1: in place (1) and output type (4) add in fp16, compute type (2) in fp32. The first is the
    // L4's own pick for q, out, pw2 at 1,008 rows at 560 ms, which put sums an fp16 step off.
    assert!(reduces_outside_compute(&[5, 20, 7, 2, 1, 0, 0, 0, 0]));
    assert!(reduces_outside_compute(&[21, 20, 10, 7, 4, 0, 0, 0, 0]));
    assert!(!reduces_outside_compute(&[67, 10, 36, 16, 2, 0, 29, 0, 0]));
}
