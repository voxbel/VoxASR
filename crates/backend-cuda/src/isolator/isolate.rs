//! The isolator behind the engine's `Isolate`: one batch of 16 kHz streams from CUDA graphs, on a CUDA stream
//! of its own, a batch tick an engine tick.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaContext;
use voxasr_engine::isolate::{Chunk, Isolate};

use super::fir;
use super::model::{Batch, Model, Options, TICK16};
use super::run::Dev;
use super::stream::LOOKAHEAD;
use super::weights::{Checkpoint, Expected, Weights};
use super::{HOP, N_FFT};
use crate::Res;

/// The most 16 kHz samples a sample waits to be released at real time: the analysis frame and the read-ahead's
/// frames at 48 kHz, both FIRs, a tick for the step's phase (4 frames every second tick) and a tick in flight.
pub const DELAY16: usize =
    (N_FFT + LOOKAHEAD * HOP).div_ceil(fir::FACTOR) + 2 * fir::DELAY_OUT / fir::FACTOR + 2 * TICK16;

/// The options a server runs: the package's windows, the FP8 history and 4 frames every second tick.
pub fn options() -> Options {
    Options {
        windows: true,
        ..Options::default()
    }
}

pub struct Isolator {
    ctx: Arc<CudaContext>,
    model: Model,
    batch: Batch,
    /// Each stream's row, and its samples not yet pushed: at most a tick's go to a batch tick, the rest wait in
    /// order for the next.
    streams: BTreeMap<u64, (usize, VecDeque<f32>)>,
}

impl Isolator {
    /// The realtime checkpoint at `checkpoint`, refused unless its SHA-256 and tensors are the release's, on
    /// `ctx` for at most `capacity` streams.
    pub fn open(
        checkpoint: &Path,
        ctx: &Arc<CudaContext>,
        options: Options,
        capacity: usize,
    ) -> Res<Self> {
        let c = Checkpoint::open_as(checkpoint, &Expected::realtime())
            .map_err(|e| format!("{}: {e}", checkpoint.display()))?;
        let module = crate::module(ctx, "isolator.cu", "", crate::ISOLATOR_CU, None)?;
        let model = Model::new(
            Dev::new(ctx.new_stream()?, &module)?,
            &Weights::of(&c),
            options,
            capacity,
        )?;
        let mut batch = Batch::new(&model, capacity)?;
        batch.graphed();
        batch.sixteen(&model)?;
        Ok(Self {
            ctx: ctx.clone(),
            model,
            batch,
            streams: BTreeMap::new(),
        })
    }

    /// Streams held.
    pub fn held(&self) -> usize {
        self.streams.len()
    }

    /// `Batch::captured`.
    pub fn captured(&self) -> Vec<(usize, usize, usize)> {
        self.batch.captured()
    }

    /// One batch tick over every stream held: at most a tick's samples of each.
    fn step(&mut self) -> Res<Vec<Chunk>> {
        let (ids, pushed) = take(&mut self.streams);
        if pushed.is_empty() {
            return Ok(Vec::new());
        }
        let pushes: Vec<(usize, &[f32])> = pushed.iter().map(|(r, s)| (*r, &s[..])).collect();
        let out = self.batch.tick(&self.model, &pushes)?;
        Ok(ids
            .into_iter()
            .zip(out)
            .map(|(stream, samples)| Chunk { stream, samples })
            .collect())
    }
}

/// Each stream's push this tick, in the streams' order: at most a tick's samples of what waits, and an empty push
/// for one with none waiting. A stream not pushed is not stepped, so one whose client's message came late would
/// miss its step tick and hold more frames on its next than a step takes.
fn take(streams: &mut BTreeMap<u64, (usize, VecDeque<f32>)>) -> (Vec<u64>, Vec<(usize, Vec<f32>)>) {
    streams
        .iter_mut()
        .map(|(&id, (row, waiting))| {
            let n = waiting.len().min(TICK16);
            (id, (*row, waiting.drain(..n).collect()))
        })
        .unzip()
}

impl Isolate for Isolator {
    fn delay(&self) -> usize {
        DELAY16
    }

    fn open(&mut self, stream: u64) -> bool {
        if self.batch.capacity <= self.streams.len() {
            return false;
        }
        let joined = self
            .ctx
            .bind_to_thread()
            .map_err(Into::into)
            .and_then(|()| self.batch.join(&self.model));
        match joined {
            Ok(row) => {
                self.streams.insert(stream, (row, VecDeque::new()));
                true
            }
            Err(e) => {
                tracing::error!(stream, "the isolator could not take the stream: {e}");
                false
            }
        }
    }

    fn isolate(&mut self, new: &[Chunk], ended: &[u64]) -> Result<Vec<Chunk>, String> {
        self.ctx.bind_to_thread().map_err(|e| e.to_string())?;
        for id in ended {
            if let Some((row, _)) = self.streams.remove(id) {
                self.batch.leave(row).map_err(|e| e.to_string())?;
            }
        }
        for c in new {
            if let Some((_, waiting)) = self.streams.get_mut(&c.stream) {
                waiting.extend(&c.samples);
            }
        }
        self.step().map_err(|e| e.to_string())
    }

    /// Every step size a stream can need at each of `sizes` members (up to the capacity), crossfades' second
    /// lanes included, captured as a graph before a stream needs it. No stream joins.
    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        let mut warm = || -> Res<()> {
            self.ctx.bind_to_thread()?;
            let windows = self.model.options.windows;
            for &n in sizes {
                for key in self.batch.keys(windows, n) {
                    self.batch.capture(&self.model, key)?;
                }
            }
            Ok(())
        };
        warm().map_err(|e| e.to_string())
    }
}

// SAFETY: the isolator moves to the engine's isolator thread and is never shared (it is not Sync). Its cuBLASLt
// handle and descriptors are host objects any one thread may use, and its graphs and buffers belong to its
// context, which every call binds to the calling thread before any work.
#[allow(unsafe_code)]
unsafe impl Send for Isolator {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_stream_held_is_pushed_at_most_a_ticks_samples_and_none_waiting_an_empty_push() {
        let mut streams = BTreeMap::new();
        streams.insert(3, (0, VecDeque::from(vec![1.0; TICK16 + 5])));
        streams.insert(7, (1, VecDeque::new()));
        streams.insert(9, (2, VecDeque::from(vec![2.0; 10])));
        let (ids, pushed) = take(&mut streams);
        assert_eq!(ids, [3, 7, 9]);
        let got: Vec<(usize, usize)> = pushed.iter().map(|(r, s)| (*r, s.len())).collect();
        assert_eq!(got, [(0, TICK16), (1, 0), (2, 10)]);
        assert_eq!(streams[&3].1.len(), 5);
        assert!(streams[&9].1.is_empty());
    }
}
