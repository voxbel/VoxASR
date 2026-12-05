//! Smart Turn on ONNX Runtime.

use std::collections::BTreeSet;
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use voxasr_engine::scorer::{Ask, Scorer};

use super::{batched, warm_batches, window};
use crate::features::{FRAMES, N_MELS, Whisper};
use crate::{Device, Error, ort};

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
