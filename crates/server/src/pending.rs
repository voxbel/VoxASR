//! What a session holds for its engine stream that the stream has not taken.

use std::collections::VecDeque;
use std::time::Instant;

use voxasr_engine::engine::Input;

/// The audio a session holds before it stops reading its socket, in 16 kHz
/// samples: the engine's own bound on a stream's backlog, 30 s
/// (`voxasr_engine::engine::Config::max_backlog`).
pub(crate) const MOST: usize = 30 * 16_000;

#[derive(Default)]
pub(crate) struct Pending {
    inputs: VecDeque<(Instant, Input)>,
    /// The samples held, each input counted as one at least.
    held: usize,
}

impl Pending {
    pub(crate) fn push(&mut self, at: Instant, input: Input) {
        self.held += weight(&input);
        self.inputs.push_back((at, input));
    }

    pub(crate) fn pop(&mut self) -> Option<(Instant, Input)> {
        let next = self.inputs.pop_front()?;
        self.held -= weight(&next.1);
        Some(next)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.inputs.is_empty()
    }

    /// Room to read more from the socket.
    pub(crate) fn has_room(&self) -> bool {
        self.held < MOST
    }

    pub(crate) fn clear(&mut self) {
        self.inputs.clear();
        self.held = 0;
    }
}

fn weight(input: &Input) -> usize {
    match input {
        Input::Audio(audio) => audio.len(),
        Input::Finish { tail } | Input::Close { tail } => tail.len(),
        Input::Endpointing(_) | Input::Prompt(_) | Input::Score { .. } => 0,
    }
    .max(1)
}
