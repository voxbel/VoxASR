//! G.711 by table. The arithmetic is ITU-T G.711's, as Sun's reference
//! `g711.c` (`ulaw2linear`, `alaw2linear`, `linear2ulaw`) computes it; values
//! are 16-bit linear PCM.

/// Mu-law code to linear PCM.
pub static MULAW: [i16; 256] = {
    let mut t = [0i16; 256];
    let mut code = 0;
    while code < 256 {
        t[code] = mulaw(code as u8);
        code += 1;
    }
    t
};

/// A-law code to linear PCM.
pub static ALAW: [i16; 256] = {
    let mut t = [0i16; 256];
    let mut code = 0;
    while code < 256 {
        t[code] = alaw(code as u8);
        code += 1;
    }
    t
};

/// Linear PCM to its mu-law code, the sample rounded to G.711's 14 bits as
/// sox rounds it.
pub fn encode_mulaw(sample: i16) -> u8 {
    const BIAS: i32 = 0x84 >> 2;
    const SEGMENT_ENDS: [i32; 8] = [0x3f, 0x7f, 0xff, 0x1ff, 0x3ff, 0x7ff, 0xfff, 0x1fff];
    let v = ((i32::from(sample) + 2) >> 2).min(8191);
    let mask = if v < 0 { 0x7f } else { 0xff };
    // Past 8158 the value is past the last segment, as G.711's clip at 8159 leaves it.
    let v = v.abs() + BIAS;
    let code = match SEGMENT_ENDS.iter().position(|&end| v <= end) {
        Some(seg) => ((seg as i32) << 4) | ((v >> (seg + 1)) & 0x0f),
        None => 0x7f,
    };
    (code ^ mask) as u8
}

const fn mulaw(code: u8) -> i16 {
    const BIAS: i32 = 0x84;
    let u = !code;
    let t = ((((u & 0x0f) as i32) << 3) + BIAS) << ((u & 0x70) >> 4);
    if u & 0x80 != 0 {
        (BIAS - t) as i16
    } else {
        (t - BIAS) as i16
    }
}

const fn alaw(code: u8) -> i16 {
    let a = code ^ 0x55;
    let mut t = ((a & 0x0f) as i32) << 4;
    let segment = (a & 0x70) >> 4;
    t += if segment == 0 { 8 } else { 0x108 };
    if segment > 1 {
        t <<= segment - 1;
    }
    if a & 0x80 != 0 { t as i16 } else { -t as i16 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<i16> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/").to_owned() + name;
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    }

    #[test]
    fn every_code_decodes_as_ffmpeg_and_sox_decode_it() {
        assert_eq!(MULAW.to_vec(), fixture("g711_mulaw.s16"));
        assert_eq!(ALAW.to_vec(), fixture("g711_alaw.s16"));
    }

    #[test]
    fn the_ends_of_each_law_are_where_g711_puts_them() {
        assert_eq!((MULAW[0x00], MULAW[0x80]), (-32124, 32124));
        assert_eq!((MULAW[0x7f], MULAW[0xff]), (0, 0), "mu-law has two zeros");
        assert_eq!((ALAW[0x2a], ALAW[0xaa]), (-32256, 32256));
        assert_eq!((ALAW[0x55], ALAW[0xd5]), (-8, 8), "A-law has no zero");
    }

    #[test]
    fn every_sample_encodes_as_sox_and_g711s_table_encode_it() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/g711_mulaw_encoded.ul"
        );
        let want = std::fs::read(path).unwrap();
        assert_eq!(want.len(), 65536);
        for (k, &code) in want.iter().enumerate() {
            let x = k as i32 - 32768;
            assert_eq!(encode_mulaw(x as i16), code, "{x}");
        }
    }

    #[test]
    fn a_code_decoded_encodes_back_but_mulaws_second_zero() {
        for code in 0..=255u8 {
            let want = if code == 0x7f { 0xff } else { code };
            assert_eq!(encode_mulaw(MULAW[code as usize]), want, "{code:#04x}");
        }
    }

    #[test]
    fn each_law_is_odd_symmetric_about_its_sign_bit() {
        for code in 0..128 {
            assert_eq!(MULAW[code], -MULAW[code | 0x80], "mu-law {code:#04x}");
            assert_eq!(ALAW[code], -ALAW[code | 0x80], "A-law {code:#04x}");
        }
    }
}
