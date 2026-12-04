use super::*;

/// scipy.signal.firwin(241, 7600, fs=48000, window=("kaiser", 12.0)), scipy 1.18.1: (index, tap).
const SCIPY: [(usize, f64); 8] = [
    (0, -1.6461064743262507e-21),
    (1, -2.004205651826216e-07),
    (2, -3.3741580352412136e-07),
    (30, 7.525687809288601e-05),
    (60, 6.72725319029454e-18),
    (100, 0.011737827342408429),
    (119, 0.26685071610380556),
    (120, 0.3166667321515065),
];

#[test]
fn the_taps_are_scipys_kaiser_windowed_sinc() {
    let h = taps();
    assert_eq!(h.len(), N_TAPS);
    for (i, want) in SCIPY {
        assert!(
            (h[i] - want).abs() <= 1e-15,
            "tap {i}: {} against scipy's {want}",
            h[i]
        );
    }
}

#[test]
fn the_taps_are_symmetric_with_unit_gain_at_dc() {
    let h = taps();
    for i in 0..N_TAPS {
        assert_eq!(h[i], h[N_TAPS - 1 - i], "tap {i}");
    }
    assert!((h.iter().sum::<f64>() - 1.0).abs() < 1e-14);
}
