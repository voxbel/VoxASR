//! What says how likely a stream's turn is over:
//! given the streams due for scoring, a probability for each.

/// The most of a turn a scorer hears: its last 8 s at 16 kHz, as Smart
/// Turn's authors run it.
pub const TURN_SAMPLES: usize = 8 * 16_000;

/// A stream that asked for a score: how long it has paused, and its open
/// turn's audio at 16 kHz, from where the ask said the turn starts and at
/// most its last `TURN_SAMPLES`. Empty on a stream opened without
/// `turn_audio`.
#[derive(Debug, Clone, PartialEq)]
pub struct Ask {
    pub stream: u64,
    pub pause_ms: u32,
    pub audio: Vec<f32>,
}

/// The client's last `TURN_SAMPLES` of a stream, as 16-bit samples, and how
/// many it has sent: its audio and its finishes' tails, a finish's padding
/// left out.
#[derive(Debug, Default)]
pub(crate) struct Heard {
    ring: std::collections::VecDeque<i16>,
    total: u64,
}

impl Heard {
    /// Samples as the stream keeps them.
    pub(crate) fn push(&mut self, samples: &[i16]) {
        let tail = &samples[samples.len().saturating_sub(TURN_SAMPLES)..];
        let over = (self.ring.len() + tail.len()).saturating_sub(TURN_SAMPLES);
        self.ring.drain(..over);
        self.ring.extend(tail);
        self.total += samples.len() as u64;
    }

    /// How many samples the client has sent.
    pub(crate) fn total(&self) -> u64 {
        self.total
    }

    /// From the client's sample `from` to the last, at most its last
    /// `TURN_SAMPLES`.
    pub(crate) fn since(&self, from: u64) -> Vec<f32> {
        let held_from = self.total - self.ring.len() as u64;
        let skip = from.saturating_sub(held_from).min(self.ring.len() as u64) as usize;
        self.ring
            .iter()
            .skip(skip)
            .map(|&s| f32::from(s) / 32_768.0)
            .collect()
    }
}

/// A sample as a stream keeps it for the scorer and the detector: 16-bit.
pub(crate) fn kept(x: f32) -> i16 {
    (x * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
}

pub trait Scorer: Send {
    /// A probability in [0, 1] for each ask, in order.
    fn score(&mut self, asked: &[Ask]) -> Vec<f32>;

    /// Runs the model once at each batch size, before the server is ready: a model's first runs on a card
    /// take seconds, which the first streams would otherwise wait out.
    fn warm(&mut self, _sizes: &[usize]) -> Result<(), String> {
        Ok(())
    }
}

/// No turn is over: a turn ends at its timeout alone.
pub struct Silence;

impl Scorer for Silence {
    fn score(&mut self, asked: &[Ask]) -> Vec<f32> {
        vec![0.0; asked.len()]
    }
}

/// Half the pause in seconds, at most 1: 0.3 at 600 ms, 0.7 at 1,400 ms.
#[cfg(any(test, feature = "fake"))]
pub struct ByPause;

#[cfg(any(test, feature = "fake"))]
impl Scorer for ByPause {
    fn score(&mut self, asked: &[Ask]) -> Vec<f32> {
        asked
            .iter()
            .map(|a| (a.pause_ms as f32 / 2_000.0).min(1.0))
            .collect()
    }
}
