//! Smart Turn v3.2 (pipecat-ai/smart-turn-v3, BSD-2-Clause, on Whisper Tiny's MIT encoder) as the
//! engine's scorer: each ask's turn audio, zeros in front to 8 s or its last 8 s, through Whisper's
//! features, a tick's asks in runs of at most [`BATCH`].

use std::borrow::Cow;

use crate::features::{SAMPLES, Whisper, blocks};

#[cfg(feature = "ort")]
mod onnx;
#[cfg(feature = "ort")]
pub use onnx::SmartTurn;

/// The most turns one run takes. A tick's asks past it run in further batches, so the input and
/// the provider's activations stay at the sizes the warm-up ran.
pub const BATCH: usize = 256;

/// `run` over `items` in order, at most [`BATCH`] at a time: each item's result in its place.
pub(crate) fn batched<T, E>(
    items: &[T],
    mut run: impl FnMut(&[T]) -> Result<Vec<f32>, E>,
) -> Result<Vec<f32>, E> {
    let mut out = Vec::with_capacity(items.len());
    for batch in items.chunks(BATCH) {
        out.extend(run(batch)?);
    }
    Ok(out)
}

/// A turn as Smart Turn hears it: its last 8 s, zeros in front when it is shorter.
pub fn window(audio: &[f32]) -> Vec<f32> {
    windowed(audio).into_owned()
}

/// [`window`], borrowed from `audio` when it needs no zeros.
fn windowed(audio: &[f32]) -> Cow<'_, [f32]> {
    let tail = &audio[audio.len().saturating_sub(SAMPLES)..];
    if tail.len() == SAMPLES {
        return Cow::Borrowed(tail);
    }
    let mut w = vec![0.0f32; SAMPLES - tail.len()];
    w.extend_from_slice(tail);
    Cow::Owned(w)
}

/// Smart Turn's input for `turns`: each one's [`window`]'s Whisper features, `[n][N_MELS][FRAMES]`, as
/// [`Whisper::log_mels`] gives them.
pub fn features(whisper: &Whisper, turns: &[&[f32]]) -> Vec<f32> {
    let n = turns.len();
    whisper.log_mels_of(n, blocks(n, rayon::current_num_threads()), |i| {
        windowed(turns[i])
    })
}

/// The runs warming at `sizes` takes: each size in batches of at most
/// [`BATCH`], as scoring runs it.
pub(crate) fn warm_batches(sizes: &[usize]) -> Vec<usize> {
    sizes
        .iter()
        .flat_map(|&n| (0..n).step_by(BATCH).map(move |at| (n - at).min(BATCH)))
        .collect()
}

#[cfg(test)]
mod tests;
