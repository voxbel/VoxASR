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

    /// One batch tick: at most a tick's samples of each stream with any waiting.
    fn step(&mut self) -> Res<Vec<Chunk>> {
        let mut ids = Vec::new();
        let mut pushed: Vec<(usize, Vec<f32>)> = Vec::new();
        for (&id, (row, waiting)) in &mut self.streams {
            if waiting.is_empty() {
                continue;
            }
            let n = waiting.len().min(TICK16);
            ids.push(id);
            pushed.push((*row, waiting.drain(..n).collect()));
        }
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

    /// Each members' bucket up to the capacity stepped once on rows it joins and leaves, so its graph is
    /// captured before a stream needs it.
    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        let mut warm = || -> Res<()> {
            self.ctx.bind_to_thread()?;
            for &n in sizes {
                let n = n.min(self.batch.capacity - self.streams.len());
                let mut rows = Vec::new();
                for _ in 0..n {
                    // Every warming row on the phase its tick does not give, one phase for all, so each step
                    // runs at this bucket.
                    self.batch.shift_next_join();
                    rows.push(self.batch.join(&self.model)?);
                }
                let zeros = vec![0.0; TICK16];
                // Enough ticks for every row's first step: an analysis frame, the read-ahead and a step's phase.
                let ticks = DELAY16.div_ceil(TICK16) + 2;
                for _ in 0..ticks {
                    let pushes: Vec<(usize, &[f32])> =
                        rows.iter().map(|&r| (r, &zeros[..])).collect();
                    self.batch.tick(&self.model, &pushes)?;
                }
                for r in rows {
                    self.batch.leave(r)?;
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
