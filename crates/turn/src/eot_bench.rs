//! An eot-bench item's audio as the server hears it, for `examples/eot_items.rs`: the row's samples
//! from the turn's start to the decision point, and Silero's whole frames before that point.

use std::ops::Range;

use voxasr_engine::voice::{FRAME, Frame, Vad};

use crate::Error;
use crate::cuda::{Silero, SmartTurn};

/// The Silero frames an item keeps: its last 5 s.
pub const TAIL_FRAMES: usize = 5_000 * PER_MS / FRAME;

/// An item as heard: Smart Turn's probability, and Silero's for each of the last [`TAIL_FRAMES`]
/// whole frames before its decision point, oldest first.
#[derive(Debug, Clone, PartialEq)]
pub struct Heard {
    pub smart_turn: f32,
    pub silero: Vec<f32>,
}

/// A row's items, each `(start_ms, at_ms)`, as `stream` on `turn` and `vad`: Silero over the whole row
/// from its start, its state carried from frame to frame as the server's detector carries a stream's,
/// and Smart Turn over each item's [`heard`] samples. `vad` must have warmed with a slot free.
pub fn hear(
    turn: &mut SmartTurn,
    vad: &mut Silero,
    stream: u64,
    row: &[f32],
    items: &[(u64, u64)],
) -> Result<Vec<Heard>, Error> {
    let frames: Vec<Frame> = row
        .chunks_exact(FRAME)
        .map(|c| Frame {
            stream,
            audio: c.to_vec(),
        })
        .collect();
    let speech = vad.probabilities(&frames);
    vad.forget(&[stream]);
    let speech = speech?;
    let turns: Vec<&[f32]> = items
        .iter()
        .map(|&(start, at)| &row[heard(start, at, row.len())])
        .collect();
    let scores = turn.probabilities(&turns)?;
    Ok(items
        .iter()
        .zip(scores)
        .map(|(&(_, at), smart_turn)| {
            let f = frames_before(at, TAIL_FRAMES);
            Heard {
                smart_turn,
                silero: speech[f.start.min(speech.len())..f.end.min(speech.len())].to_vec(),
            }
        })
        .collect())
}

/// Samples a millisecond, at 16 kHz.
const PER_MS: usize = 16;

/// The samples of `ms` milliseconds.
pub fn samples(ms: u64) -> usize {
    ms as usize * PER_MS
}

/// The samples of a row of `len` a decision at `at_ms` hears, its turn starting at `start_ms`: Smart
/// Turn's `window` of them is the last 8 s, zeros in front when it is shorter.
pub fn heard(start_ms: u64, at_ms: u64, len: usize) -> Range<usize> {
    samples(start_ms).min(len)..samples(at_ms).min(len)
}

/// The row's Silero frames that end at or before `at_ms`, at most the last `most` of them: frame `k`
/// is samples `k * FRAME..(k + 1) * FRAME` from the row's start.
pub fn frames_before(at_ms: u64, most: usize) -> Range<usize> {
    let end = samples(at_ms) / FRAME;
    end.saturating_sub(most)..end
}

#[cfg(test)]
mod tests;
