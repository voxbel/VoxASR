//! What isolates a stream's caller from the sound around them: given each isolated stream's new 16 kHz
//! samples, it releases their isolated copies, later, in order.

/// A stream's 16 kHz samples, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub stream: u64,
    pub samples: Vec<f32>,
}

pub trait Isolate: Send {
    /// The most samples a stream's sample waits to be released at real time, its step's phase and the
    /// tick in flight included.
    fn delay(&self) -> usize;

    /// Frees the rows of `streams`, ended since the last call, and runs no step. A stream it does not hold,
    /// refused or ended, is ignored. The engine calls it before a job's opens, so a stream opened on the tick
    /// after another ended can take its row.
    fn end(&mut self, streams: &[u64]);

    /// Takes a row for `stream`, opened since the last call: false when it has none for it, and the
    /// stream's samples then never come.
    fn open(&mut self, stream: u64) -> bool;

    /// One step: each stream's new samples in its order. It answers each stream's released samples, in
    /// order: released sample `i` of a stream is the isolated copy of the client's sample `i`, so a
    /// stream's released count never passes what it was given. An error is the step's failure, after which
    /// no step comes.
    fn isolate(&mut self, new: &[Chunk]) -> Result<Vec<Chunk>, String>;

    /// Runs the model once at each batch size, touching no stream, before the server is ready, as
    /// `Vad::warm` does.
    fn warm(&mut self, _sizes: &[usize]) -> Result<(), String> {
        Ok(())
    }
}

/// Releases each stream's samples times a gain, 1 unless `scaled`, in order, `delay` samples behind, for
/// tests: at most `paced` samples a stream a step if set, as the real one releases a tick's. It holds at
/// most `rows` streams; `failing_at` fails that step (counting from 1), and `ending_at` ends its thread at
/// that step.
#[cfg(any(test, feature = "fake"))]
#[derive(Debug, Clone, Default)]
pub struct Delay {
    delay: usize,
    scale: f32,
    rows: usize,
    pace: Option<usize>,
    fail_at: Option<usize>,
    end_at: Option<usize>,
    steps: usize,
    held: std::collections::BTreeMap<u64, std::collections::VecDeque<f32>>,
}

#[cfg(any(test, feature = "fake"))]
impl Delay {
    pub fn new(delay: usize, rows: usize) -> Self {
        Self {
            delay,
            scale: 1.0,
            rows,
            ..Self::default()
        }
    }

    pub fn paced(self, per_step: usize) -> Self {
        Self {
            pace: Some(per_step),
            ..self
        }
    }

    pub fn scaled(self, scale: f32) -> Self {
        Self { scale, ..self }
    }

    pub fn failing_at(self, step: usize) -> Self {
        Self {
            fail_at: Some(step),
            ..self
        }
    }

    pub fn ending_at(self, step: usize) -> Self {
        Self {
            end_at: Some(step),
            ..self
        }
    }
}

#[cfg(any(test, feature = "fake"))]
impl Isolate for Delay {
    /// Its own delay, a tick's samples waiting for the step and a tick's in flight.
    fn delay(&self) -> usize {
        self.delay + 2 * 320
    }

    fn end(&mut self, streams: &[u64]) {
        for id in streams {
            self.held.remove(id);
        }
    }

    fn open(&mut self, stream: u64) -> bool {
        if self.held.len() >= self.rows {
            return false;
        }
        self.held.insert(stream, std::collections::VecDeque::new());
        true
    }

    fn isolate(&mut self, new: &[Chunk]) -> Result<Vec<Chunk>, String> {
        self.steps += 1;
        if self.end_at == Some(self.steps) {
            panic!("the fake isolator's thread ends at step {}", self.steps);
        }
        if self.fail_at == Some(self.steps) {
            return Err(format!("the fake isolator fails at step {}", self.steps));
        }
        for c in new {
            if let Some(waiting) = self.held.get_mut(&c.stream) {
                waiting.extend(c.samples.iter().map(|&x| x * self.scale));
            }
        }
        let mut out = Vec::new();
        for (&stream, waiting) in &mut self.held {
            let n = waiting
                .len()
                .saturating_sub(self.delay)
                .min(self.pace.unwrap_or(usize::MAX));
            if n > 0 {
                out.push(Chunk {
                    stream,
                    samples: waiting.drain(..n).collect(),
                });
            }
        }
        Ok(out)
    }
}
