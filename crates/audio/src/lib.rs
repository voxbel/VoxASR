//! Audio as clients send it, to the 16 kHz float samples the engine takes.
//! It runs in each session's task, never on the engine thread.

pub mod down;
pub mod file;
pub mod flac;
pub mod g711;
pub mod pcm;
pub mod resample;

pub use pcm::Encoding;
pub use resample::{MAX_TAIL, RATE, RATES};

use pcm::Decoder;
use resample::Resampler;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AudioError {
    #[error(
        "sample rate {0} Hz is not one of 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 or 48000 Hz"
    )]
    Rate(u32),
}

/// One stream's audio: bytes in its encoding and rate, samples out at 16 kHz.
pub struct Input {
    decoder: Decoder,
    resampler: Resampler,
    decoded: Vec<f32>,
}

impl Input {
    pub fn new(encoding: Encoding, rate: u32) -> Result<Self, AudioError> {
        Ok(Self {
            decoder: Decoder::new(encoding),
            resampler: Resampler::new(rate).ok_or(AudioError::Rate(rate))?,
            decoded: Vec::new(),
        })
    }

    /// Bytes in; every 16 kHz sample they complete goes to `out`.
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<f32>) {
        self.decoded.clear();
        self.decoder.push(bytes, &mut self.decoded);
        self.resampler.push(&self.decoded, out);
    }

    /// The 16 kHz samples still owed for the audio so far, as if it stopped
    /// here; more audio may follow.
    pub fn tail(&self) -> Vec<f32> {
        self.resampler.tail()
    }

    /// Half a linear16 sample is waiting for its second byte.
    pub fn mid_sample(&self) -> bool {
        self.decoder.mid_sample()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rate_off_the_list_is_refused() {
        for rate in [0, 1, 4000, 7999, 96_000, 384_000, u32::MAX] {
            assert_eq!(
                Input::new(Encoding::Linear16, rate).err(),
                Some(AudioError::Rate(rate))
            );
        }
        for rate in RATES {
            assert!(Input::new(Encoding::Mulaw, rate).is_ok(), "{rate}");
        }
    }

    #[test]
    fn twenty_milliseconds_of_telephony_become_twenty_milliseconds_at_16_khz() {
        for encoding in [Encoding::Mulaw, Encoding::Alaw] {
            let mut input = Input::new(encoding, 8000).unwrap();
            let mut out = Vec::new();
            input.push(&[0x55; 160], &mut out);
            out.extend(input.tail());
            assert_eq!(out.len(), 320, "{encoding:?}");
        }
    }

    #[test]
    fn linear16_at_16_khz_arrives_as_sent() {
        let mut input = Input::new(Encoding::Linear16, 16_000).unwrap();
        let mut out = Vec::new();
        input.push(&[0x00, 0x40, 0x00, 0xc0, 0x01], &mut out);
        assert_eq!(out, [0.5, -0.5]);
        assert!(input.mid_sample() && input.tail().is_empty());
    }
}
