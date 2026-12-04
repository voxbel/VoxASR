//! FP8 E4M3 as the OCP 8-bit floating point spec defines it (4 exponent bits with bias 7, 3 mantissa bits,
//! subnormals, no infinities, S.1111.111 the only NaN, 448 the largest finite), and the isolator's FP8 history store
//! (tools/isolator/variants.py's fp8) as it ran, on the GPU: a head's key or value at one frame divided by one
//! fp32 scale, its largest magnitude over 448, then rounded to E4M3; read back as the code's value times the scale,
//! in bf16. torch on the GPU divides a tensor by a number as times the number's float reciprocal, so the scale is
//! the largest magnitude times fp32(1 / 448); each element over its scale is a true division. The readings the FP8
//! history's kernels are checked against.

use super::weights::{bf16, bf16_to_f32};

/// The largest finite E4M3 value.
pub const E4M3_MAX: f32 = 448.0;

/// An E4M3 code's value.
pub fn value(c: u8) -> f32 {
    let (e, m) = ((c >> 3) & 0xf, c & 7);
    if e == 0xf && m == 7 {
        return f32::NAN;
    }
    let magnitude = if e == 0 {
        f32::from(m) / 512.0
    } else {
        (1.0 + f32::from(m) / 8.0) * 2f32.powi(i32::from(e) - 7)
    };
    if c & 0x80 != 0 { -magnitude } else { magnitude }
}

/// `x`'s nearest E4M3 code, a tie to the even one, past 448 the largest finite (CUDA's `__NV_SATFINITE`; torch
/// gives NaN from 480 up, which a store never reaches since no element exceeds its head's largest), NaN to NaN.
pub fn code(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7f;
    }
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = f64::from(x.abs());
    let mut best = 0u8;
    for c in 1..=0x7eu8 {
        let (d, db) = (
            (f64::from(value(c)) - a).abs(),
            (f64::from(value(best)) - a).abs(),
        );
        if d < db || (d == db && c % 2 == 0) {
            best = c;
        }
    }
    sign | best
}

/// A head's codes and its scale: the largest magnitude times fp32(1 / 448), 1 for a head of zeros, each element
/// divided by it in fp32 and rounded to E4M3.
pub fn store(head: &[f32]) -> (Vec<u8>, f32) {
    let amax = head.iter().fold(0f32, |m, &x| m.max(x.abs()));
    let scale = if amax > 0.0 {
        amax * (1.0 / E4M3_MAX)
    } else {
        1.0
    };
    (head.iter().map(|&x| code(x / scale)).collect(), scale)
}

/// A stored element read back: its code's value times the scale in fp32, rounded to bf16 as the FP8 history keeps
/// a bf16 key or value.
pub fn load(c: u8, scale: f32) -> f32 {
    bf16_to_f32(bf16(value(c) * scale))
}

#[cfg(test)]
mod tests;
