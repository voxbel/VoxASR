use super::*;

/// Codes and their values from the OCP 8-bit floating point spec's E4M3 (bias 7, no infinities).
#[test]
fn codes_have_the_specs_values() {
    let want: [(u8, f32); 12] = [
        (0x00, 0.0),
        (0x01, 1.0 / 512.0),
        (0x07, 7.0 / 512.0),
        (0x08, 1.0 / 64.0),
        (0x30, 0.5),
        (0x38, 1.0),
        (0x3f, 1.875),
        (0x40, 2.0),
        (0x7e, 448.0),
        (0xb8, -1.0),
        (0xfe, -448.0),
        (0x80, -0.0),
    ];
    for (c, v) in want {
        assert_eq!(value(c).to_bits(), v.to_bits(), "code {c:#04x}");
    }
    assert!(value(0x7f).is_nan() && value(0xff).is_nan());
    assert_eq!((0..=255u8).filter(|&c| value(c).is_nan()).count(), 2);
    for c in 0..0x7e {
        assert!(
            value(c) < value(c + 1),
            "codes {c:#04x} and the next out of order"
        );
    }
}

#[test]
fn every_finite_code_rounds_to_itself() {
    for c in (0..=255u8).filter(|&c| !value(c).is_nan()) {
        assert_eq!(code(value(c)), c, "code {c:#04x}");
    }
}

#[test]
fn a_midpoint_goes_to_the_even_code_and_either_side_to_the_nearer() {
    for c in 0..0x7eu8 {
        let (lo, hi) = (value(c), value(c + 1));
        let mid = (lo + hi) / 2.0;
        let even = if c % 2 == 0 { c } else { c + 1 };
        assert_eq!(code(mid), even, "midpoint of {c:#04x} and the next");
        assert_eq!(
            code(-mid),
            0x80 | even,
            "midpoint of {c:#04x} and the next, negative"
        );
        assert_eq!(
            code(mid.next_down()),
            c,
            "just under the midpoint of {c:#04x}"
        );
        assert_eq!(
            code(mid.next_up()),
            c + 1,
            "just over the midpoint of {c:#04x}"
        );
    }
}

/// torch 2.10's float32 to float8_e4m3fn on the same inputs.
#[test]
fn codes_equal_torchs_on_its_edge_values() {
    let golden: [(f32, u8); 34] = [
        (0.0, 0x00),
        (-0.0, 0x80),
        (0.0009765625, 0x00),
        (0.0029296875, 0x02),
        (0.001953125, 0x01),
        (0.00048828125, 0x00),
        (0.0048828125, 0x02),
        (0.0146484375, 0x08),
        (0.015625, 0x08),
        (1.0, 0x38),
        (1.0625, 0x38),
        (1.1875, 0x3a),
        (-1.0625, 0xb8),
        (1.0625 + 1.0 / 1_048_576.0, 0x39),
        (1.0625 - 1.0 / 1_048_576.0, 0x38),
        (15.0, 0x57),
        (17.0, 0x58),
        (240.0, 0x77),
        (256.0, 0x78),
        (272.0, 0x78),
        (416.0, 0x7d),
        (432.0, 0x7e),
        (440.0, 0x7e),
        (448.0, 0x7e),
        (448.0001, 0x7e),
        (463.9, 0x7e),
        (464.0, 0x7e),
        (-464.0, 0xfe),
        (0.3, 0x2a),
        (-2.7, 0xc3),
        (3.2, 0x45),
        (0.0001, 0x00),
        (0.001, 0x01),
        (100.0, 0x6c),
    ];
    for (x, c) in golden {
        assert_eq!(code(x), c, "{x}");
    }
}

#[test]
fn past_the_largest_finite_saturates() {
    assert_eq!(code(480.0), 0x7e);
    assert_eq!(code(1e30), 0x7e);
    assert_eq!(code(-1e30), 0xfe);
}

/// tools/isolator/variants.py's fp8 on the GPU (torch 2.15 on the RTX PRO 6000) on the same bf16 heads: the
/// scale, the codes and the stored values.
#[test]
fn a_heads_store_equals_step_ones_variant() {
    // A head, its scale, its codes and its stored values.
    type Case = ([f32; 8], f32, [u8; 8], [f32; 8]);
    let cases: [Case; 3] = [
        (
            [1.0, -3.5, 0.25, 7.0, 0.0, -0.0078125, 6.5, 1.0 / 4096.0],
            0.015625,
            [0x68, 0xf6, 0x58, 0x7e, 0x00, 0xb0, 0x7d, 0x08],
            [1.0, -3.5, 0.25, 7.0, 0.0, -0.0078125, 6.5, 1.0 / 4096.0],
        ),
        (
            [
                0.123046875,
                -0.4140625,
                0.98046875,
                -1.7578125,
                3.3125,
                1.0 / 8192.0,
                -2.25,
                0.7109375,
            ],
            f32::from_bits(0x3bf2_4925),
            [0x58, 0xe6, 0x70, 0xf7, 0x7e, 0x08, 0xfa, 0x6c],
            [
                121.0 / 1024.0,
                -0.4140625,
                0.9453125,
                -1.7734375,
                3.3125,
                121.0 / 1_048_576.0,
                -2.359375,
                0.7109375,
            ],
        ),
        ([0.0; 8], 1.0, [0x00; 8], [0.0; 8]),
    ];
    for (head, scale, codes, stored) in cases {
        let (c, s) = store(&head);
        assert_eq!(s.to_bits(), scale.to_bits(), "{head:?}: scale");
        assert_eq!(c, codes, "{head:?}: codes");
        let back: Vec<f32> = c.iter().map(|&b| load(b, s)).collect();
        assert_eq!(back, stored, "{head:?}: stored");
    }
}

/// Heads whose scale differs from the exact quotient amax / 448, so each code or stored value with it, and one whose
/// element over its scale differs from the element times the scale's reciprocal (0x84): variants.py's fp8 on the GPU
/// on each. The third is the package's own stored key, captured at frame 0 of eot-bench's -11.
#[test]
fn a_heads_scale_is_its_largest_times_the_float_reciprocal_of_448() {
    for (head, scale, codes, stored) in [
        ([12.5, 1.0], 0x3ce4_924a, [0x7e, 0x61], 1.0078125),
        ([31.0, 2.90625], 0x3d8d_b6dc, [0x7e, 0x62], 2.765625),
        ([13.5625, -1.3359375], 0x3cf8_0001, [0x7e, 0xe3], -1.3359375),
        (
            [27.25, -436.0 / 1_048_576.0],
            0x3d79_2493,
            [0x7e, 0x83],
            -374.0 / 1_048_576.0,
        ),
    ] {
        let (c, s) = store(&head);
        assert_eq!(s.to_bits(), scale, "{head:?}: scale");
        assert_eq!(c, codes, "{head:?}: codes");
        assert_eq!(load(c[1], s), stored, "{head:?}: stored");
    }
}
