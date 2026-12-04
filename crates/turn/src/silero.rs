//! Silero VAD v6.2.3 (snakers4/silero-vad, MIT) as the engine's voice detector, run as Silero's
//! `OnnxWrapper` runs it: each 512-sample frame with its stream's last 64 samples in front and its
//! recurrent state carried, at 16 kHz. A call's frames go in one run a round, the r-th frame of each
//! stream in round r.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use ort::session::Session;
use ort::value::Tensor;
use voxasr_engine::voice::{FRAME, Frame, Vad};

use crate::{Device, Error, ort};

/// Samples of the stream's last frame in front of each.
pub const CONTEXT: usize = 64;
/// Each of the recurrent state's two rows, a stream.
const STATE: usize = 128;
const RATE: i64 = 16_000;

/// What a stream carries from one frame to the next.
struct Carry {
    state: [f32; 2 * STATE],
    context: [f32; CONTEXT],
}

impl Default for Carry {
    fn default() -> Self {
        Self {
            state: [0.0; 2 * STATE],
            context: [0.0; CONTEXT],
        }
    }
}

pub struct Silero {
    session: Session,
    streams: HashMap<u64, Carry>,
    ran: BTreeSet<usize>,
}

impl Silero {
    /// The model at `path` (`silero_vad.onnx`); ONNX Runtime must be initialised.
    pub fn open(path: &Path, device: Device) -> Result<Self, Error> {
        Ok(Self {
            session: crate::session(path, device)?,
            streams: HashMap::new(),
            ran: BTreeSet::new(),
        })
    }

    /// The batch sizes the session has run, ascending: ONNX Runtime's first run at a size costs more.
    pub fn batch_sizes(&self) -> Vec<usize> {
        self.ran.iter().copied().collect()
    }

    /// Each frame's probability of speech, a stream's frames in its order.
    pub fn probabilities(&mut self, frames: &[Frame]) -> Result<Vec<f32>, Error> {
        if let Some(f) = frames.iter().find(|f| f.audio.len() != FRAME) {
            return Err(Error::Ort(format!(
                "a frame of {} samples, not {FRAME}",
                f.audio.len()
            )));
        }
        let mut seen: HashMap<u64, usize> = HashMap::new();
        let round: Vec<usize> = frames
            .iter()
            .map(|f| {
                let r = seen.entry(f.stream).or_default();
                *r += 1;
                *r - 1
            })
            .collect();
        let rounds = seen.values().copied().max().unwrap_or(0);
        let mut out = vec![0.0; frames.len()];
        for r in 0..rounds {
            let members: Vec<usize> = (0..frames.len()).filter(|&i| round[i] == r).collect();
            let probs = self.run(members.iter().map(|&i| &frames[i]))?;
            for (&i, p) in members.iter().zip(probs) {
                out[i] = p;
            }
        }
        Ok(out)
    }

    /// One frame of each stream, at most one a stream.
    fn run<'a>(
        &mut self,
        frames: impl ExactSizeIterator<Item = &'a Frame>,
    ) -> Result<Vec<f32>, Error> {
        let b = frames.len();
        let width = CONTEXT + FRAME;
        let mut input = vec![0.0f32; b * width];
        let mut state = vec![0.0f32; 2 * b * STATE];
        let mut streams = Vec::with_capacity(b);
        for (j, f) in frames.enumerate() {
            let c = self.streams.entry(f.stream).or_default();
            let row = &mut input[j * width..(j + 1) * width];
            row[..CONTEXT].copy_from_slice(&c.context);
            row[CONTEXT..].copy_from_slice(&f.audio);
            for l in 0..2 {
                state[(l * b + j) * STATE..][..STATE]
                    .copy_from_slice(&c.state[l * STATE..][..STATE]);
            }
            streams.push(f.stream);
        }
        let x = Tensor::from_array(([b, width], input.clone())).map_err(ort)?;
        let h = Tensor::from_array(([2, b, STATE], state)).map_err(ort)?;
        let sr = Tensor::from_array(((), vec![RATE])).map_err(ort)?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => x, "state" => h, "sr" => sr])
            .map_err(ort)?;
        self.ran.insert(b);
        let (_, p) = outputs["output"].try_extract_tensor::<f32>().map_err(ort)?;
        let (_, next) = outputs["stateN"].try_extract_tensor::<f32>().map_err(ort)?;
        if p.len() != b || next.len() != 2 * b * STATE {
            return Err(Error::Ort(format!(
                "{} probabilities and {} state values for {b} frames",
                p.len(),
                next.len()
            )));
        }
        for (j, stream) in streams.into_iter().enumerate() {
            let c = self.streams.get_mut(&stream).expect("entered above");
            c.context
                .copy_from_slice(&input[(j + 1) * width - CONTEXT..(j + 1) * width]);
            for l in 0..2 {
                c.state[l * STATE..][..STATE]
                    .copy_from_slice(&next[(l * b + j) * STATE..][..STATE]);
            }
        }
        Ok(p.to_vec())
    }
}

impl Vad for Silero {
    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        for &b in sizes {
            let x = Tensor::from_array(([b, CONTEXT + FRAME], vec![0.0f32; b * (CONTEXT + FRAME)]))
                .map_err(|e| e.to_string())?;
            let h = Tensor::from_array(([2, b, STATE], vec![0.0f32; 2 * b * STATE]))
                .map_err(|e| e.to_string())?;
            let sr = Tensor::from_array(((), vec![RATE])).map_err(|e| e.to_string())?;
            self.session
                .run(ort::inputs!["input" => x, "state" => h, "sr" => sr])
                .map_err(|e| format!("the voice detector at {b}: {e}"))?;
            self.ran.insert(b);
        }
        Ok(())
    }

    fn speech(&mut self, frames: &[Frame]) -> Vec<f32> {
        self.probabilities(frames).unwrap_or_else(|e| {
            // Heard as silence: a pause is then the token gap alone.
            tracing::error!(error = %e, frames = frames.len(), "the voice detector failed");
            vec![0.0; frames.len()]
        })
    }

    fn forget(&mut self, ended: &[u64]) {
        for s in ended {
            self.streams.remove(s);
        }
    }
}
