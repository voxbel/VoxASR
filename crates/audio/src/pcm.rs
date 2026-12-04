//! Raw audio bytes to samples at the source rate, scaled to [-1, 1).

use crate::g711;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    /// 16-bit signed little-endian PCM.
    Linear16,
    /// G.711 mu-law, one byte a sample.
    Mulaw,
    /// G.711 A-law, one byte a sample.
    Alaw,
}

pub struct Decoder {
    encoding: Encoding,
    /// The first byte of a linear16 sample whose second has not arrived.
    carry: Option<u8>,
}

impl Decoder {
    pub fn new(encoding: Encoding) -> Self {
        Self {
            encoding,
            carry: None,
        }
    }

    /// Every whole sample in `bytes`, after any byte left from the last call.
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<f32>) {
        let scale = |v: i16| f32::from(v) / 32768.0;
        match self.encoding {
            Encoding::Mulaw => out.extend(bytes.iter().map(|&b| scale(g711::MULAW[b as usize]))),
            Encoding::Alaw => out.extend(bytes.iter().map(|&b| scale(g711::ALAW[b as usize]))),
            Encoding::Linear16 => {
                let mut rest = bytes;
                if let Some(lo) = self.carry.take() {
                    match rest.split_first() {
                        Some((&hi, tail)) => {
                            out.push(scale(i16::from_le_bytes([lo, hi])));
                            rest = tail;
                        }
                        None => {
                            self.carry = Some(lo);
                            return;
                        }
                    }
                }
                let pairs = rest.chunks_exact(2);
                self.carry = pairs.remainder().first().copied();
                out.extend(pairs.map(|p| scale(i16::from_le_bytes([p[0], p[1]]))));
            }
        }
    }

    /// Half a linear16 sample is waiting for its second byte.
    pub fn mid_sample(&self) -> bool {
        self.carry.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(encoding: Encoding, bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::new();
        Decoder::new(encoding).push(bytes, &mut out);
        out
    }

    #[test]
    fn linear16_is_signed_little_endian() {
        let got = decode(
            Encoding::Linear16,
            &[0x00, 0x80, 0xff, 0x7f, 0x01, 0x00, 0xff, 0xff],
        );
        assert_eq!(
            got,
            [-1.0, 32767.0 / 32768.0, 1.0 / 32768.0, -1.0 / 32768.0]
        );
    }

    #[test]
    fn linear16_split_anywhere_decodes_as_a_whole() {
        let bytes: Vec<u8> = (0..41u32).map(|i| (i * 37 + 11) as u8).collect();
        let whole = decode(Encoding::Linear16, &bytes);
        assert_eq!(whole.len(), 20);
        for a in 0..=bytes.len() {
            for b in a..=bytes.len() {
                let mut d = Decoder::new(Encoding::Linear16);
                let mut out = Vec::new();
                for piece in [&bytes[..a], &bytes[a..b], &bytes[b..]] {
                    d.push(piece, &mut out);
                }
                assert_eq!(out, whole, "split at {a} and {b}");
                assert!(d.mid_sample(), "41 bytes leave one over");
            }
        }
    }

    #[test]
    fn g711_bytes_decode_by_their_tables() {
        let bytes: Vec<u8> = (0..=255).collect();
        let want = |t: &[i16; 256]| {
            t.iter()
                .map(|&v| f32::from(v) / 32768.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(decode(Encoding::Mulaw, &bytes), want(&g711::MULAW));
        assert_eq!(decode(Encoding::Alaw, &bytes), want(&g711::ALAW));
        let mut d = Decoder::new(Encoding::Mulaw);
        d.push(&[1, 2, 3], &mut Vec::new());
        assert!(!d.mid_sample(), "a G.711 byte is a whole sample");
    }
}
