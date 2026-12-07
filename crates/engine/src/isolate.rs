//! What isolates a stream's caller from the sound around them: given each isolated stream's new 16 kHz
//! samples, it releases their isolated copies, later, in order.

/// A stream's 16 kHz samples, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub stream: u64,
    pub samples: Vec<f32>,
}

pub trait Isolate: Send {
    /// Takes a row for `stream`, opened since the last call: false when it has none for it, and the
    /// stream's samples then never come.
    fn open(&mut self, stream: u64) -> bool;

    /// One step: each stream's new samples in its order, and the streams ended since the last step, whose
    /// rows it frees. It answers each stream's released samples, in order: released sample `i` of a stream
    /// is the isolated copy of the client's sample `i`, so a stream's released count never passes what it
    /// was given. A stream it does not hold, refused or ended, may be named in `ended` and is ignored
    /// there. An error is the step's failure, after which no step comes.
    fn isolate(&mut self, new: &[Chunk], ended: &[u64]) -> Result<Vec<Chunk>, String>;

    /// Runs the model once at each batch size, touching no stream, before the server is ready, as
    /// `Vad::warm` does.
    fn warm(&mut self, _sizes: &[usize]) -> Result<(), String> {
        Ok(())
    }
}

/// Releases each stream's samples times a gain, 1 unless `scaled`, in order, `delay` samples behind, for
/// tests. It holds at most `rows` streams; `failing_at` fails that step (counting from 1), and `ending_at`
/// ends its thread at that step.
#[cfg(any(test, feature = "fake"))]
#[derive(Debug, Clone, Default)]
pub struct Delay {
    delay: usize,
    scale: f32,
    rows: usize,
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
    fn open(&mut self, stream: u64) -> bool {
        if self.held.len() >= self.rows {
            return false;
        }
        self.held.insert(stream, std::collections::VecDeque::new());
        true
    }

    fn isolate(&mut self, new: &[Chunk], ended: &[u64]) -> Result<Vec<Chunk>, String> {
        self.steps += 1;
        if self.end_at == Some(self.steps) {
            panic!("the fake isolator's thread ends at step {}", self.steps);
        }
        if self.fail_at == Some(self.steps) {
            return Err(format!("the fake isolator fails at step {}", self.steps));
        }
        for id in ended {
            self.held.remove(id);
        }
        let mut out = Vec::new();
        for c in new {
            let Some(waiting) = self.held.get_mut(&c.stream) else {
                continue;
            };
            waiting.extend(c.samples.iter().map(|&x| x * self.scale));
            let n = waiting.len().saturating_sub(self.delay);
            out.push(Chunk {
                stream: c.stream,
                samples: waiting.drain(..n).collect(),
            });
        }
        Ok(out)
    }
}
