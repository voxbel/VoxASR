//! Smart Turn v3.2 (pipecat-ai/smart-turn-v3, BSD-2-Clause, on Whisper Tiny's MIT encoder) as the
//! engine's scorer: each ask's turn audio, zeros in front to 8 s or its last 8 s, through Whisper's
//! features, a tick's asks in runs of at most [`BATCH`].

use std::collections::BTreeSet;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use voxasr_engine::scorer::{Ask, Scorer};

use crate::features::{FRAMES, N_MELS, SAMPLES, Whisper};
use crate::{Device, Error, ort};

/// The most turns one ONNX Runtime run takes. A tick's asks past it run in further batches, so the input and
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

pub struct SmartTurn {
    session: Session,
    whisper: Whisper,
    ran: BTreeSet<usize>,
}

impl SmartTurn {
    /// The model at `path` (`smart-turn-v3.2-gpu.onnx`); ONNX Runtime must be initialised.
    pub fn open(path: &Path, device: Device) -> Result<Self, Error> {
        let session = crate::session(path, device)?;
        Ok(Self {
            session,
            whisper: Whisper::new(),
            ran: BTreeSet::new(),
        })
    }

    /// The batch sizes the session has run, ascending: ONNX Runtime's first run at a size costs more.
    pub fn batch_sizes(&self) -> Vec<usize> {
        self.ran.iter().copied().collect()
    }

    /// The probability for each turn's audio, in order, in runs of at most [`BATCH`].
    pub fn probabilities(&mut self, turns: &[&[f32]]) -> Result<Vec<f32>, Error> {
        batched(turns, |batch| self.run(batch))
    }

    /// One run over `turns`.
    fn run(&mut self, turns: &[&[f32]]) -> Result<Vec<f32>, Error> {
        if turns.is_empty() {
            return Ok(Vec::new());
        }
        let per = N_MELS * FRAMES;
        let mut input = vec![0.0f32; turns.len() * per];
        input
            .par_chunks_mut(per)
            .zip(turns.par_iter())
            .for_each(|(dst, audio)| dst.copy_from_slice(&self.whisper.log_mel(&window(audio))));
        self.features_run(input)
    }

    /// One run over a batch's Whisper features, `[n][N_MELS][FRAMES]`, each window's probability.
    pub fn features_run(&mut self, input: Vec<f32>) -> Result<Vec<f32>, Error> {
        let n = input.len() / (N_MELS * FRAMES);
        if input.len() != n * N_MELS * FRAMES {
            return Err(Error::Model(
                "smart turn features".into(),
                format!(
                    "{} values, not whole windows of {N_MELS} x {FRAMES}",
                    input.len()
                ),
            ));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let tensor = Tensor::from_array(([n, N_MELS, FRAMES], input)).map_err(ort)?;
        let outputs = self
            .session
            .run(ort::inputs!["input_features" => tensor])
            .map_err(ort)?;
        self.ran.insert(n);
        let (_, p) = outputs["logits"].try_extract_tensor::<f32>().map_err(ort)?;
        Ok(p.iter().map(|v| v.clamp(0.0, 1.0)).collect())
    }
}

/// A turn as Smart Turn hears it: its last 8 s, zeros in front when it is shorter.
pub fn window(audio: &[f32]) -> Vec<f32> {
    let tail = &audio[audio.len().saturating_sub(SAMPLES)..];
    let mut w = vec![0.0f32; SAMPLES - tail.len()];
    w.extend_from_slice(tail);
    w
}

/// The runs warming at `sizes` takes: each size in batches of at most
/// [`BATCH`], as scoring runs it.
pub(crate) fn warm_batches(sizes: &[usize]) -> Vec<usize> {
    sizes
        .iter()
        .flat_map(|&n| (0..n).step_by(BATCH).map(move |at| (n - at).min(BATCH)))
        .collect()
}

impl Scorer for SmartTurn {
    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        for b in warm_batches(sizes) {
            let input = vec![0.0f32; b * N_MELS * FRAMES];
            let tensor =
                Tensor::from_array(([b, N_MELS, FRAMES], input)).map_err(|e| e.to_string())?;
            self.session
                .run(ort::inputs!["input_features" => tensor])
                .map_err(|e| format!("smart-turn at {b}: {e}"))?;
            self.ran.insert(b);
        }
        Ok(())
    }

    fn score(&mut self, asked: &[Ask]) -> Vec<f32> {
        let turns: Vec<&[f32]> = asked.iter().map(|a| a.audio.as_slice()).collect();
        self.probabilities(&turns).unwrap_or_else(|e| {
            // No turn ends on a failed run: each still ends at its timeout.
            tracing::error!(error = %e, asks = asked.len(), "smart-turn scoring failed");
            vec![0.0; asked.len()]
        })
    }
}

#[cfg(test)]
mod tests;
