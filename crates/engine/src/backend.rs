//! The seam between the engine and whatever runs the model.

use std::collections::BTreeMap;

use crate::framing::Framing;
use crate::layout::Run;

/// One loaded lookahead.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupSpec {
    pub lookahead_ms: u32,
    pub framing: Framing,
    /// The most rows one of this group's steps runs, where the backend limits
    /// it: a step takes the smaller of this and `Config::max_step_rows`.
    pub max_step_rows: Option<usize>,
}

/// What a backend was built for.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendSpec {
    /// State rows in each of the two sets.
    pub rows: usize,
    /// The most rows one run may span.
    pub max_span: usize,
    /// Whether a step takes its members as row indices, wherever their rows
    /// are, and keeps one set of state that it writes in place. The engine
    /// then moves no row: a slot keeps the row of its first
    /// step until its stream ends, and a step is one run with `read` 0, no
    /// copies and no starting states but new streams'. Unset, a run steps a
    /// contiguous range of rows from one set into the other, and the engine
    /// packs each step into one.
    pub by_index: bool,
    pub n_mels: usize,
    /// The blank token id.
    pub blank: i32,
    /// The most tokens greedy decoding emits per encoder frame.
    pub symbols: usize,
    /// The release's language prompts, 0 for a release without them.
    pub prompts: usize,
    pub groups: Vec<GroupSpec>,
}

pub type BackendError = Box<dyn std::error::Error + Send + Sync>;

pub trait Backend: Send {
    fn spec(&self) -> &BackendSpec;

    /// One step of `group`. For each run in order: its copies and starting
    /// states into set `read`, then the encoder and greedy decoding over rows
    /// `start..start + len`, reading set `read` and writing the other.
    /// `features` is `[members, n_mels, window]` and `tokens`
    /// `[members, frames, symbols]`, both by member position; `tokens` comes
    /// filled with blank. `prompts` holds each member's prompt id by
    /// position, below `BackendSpec::prompts`, and is empty where that is 0.
    fn step(
        &mut self,
        group: usize,
        runs: &[Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), BackendError>;
}

/// One step's readings on its first member, for calibration,
/// each by its name in the encoder: `pre_out`, `pos` and
/// `layers.<N>.<role>`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Readings {
    /// A role's largest magnitude in the step.
    pub maxima: BTreeMap<String, f32>,
    /// A role whose tensor holds the cached frames' values as well, which
    /// the step does not keep: its largest magnitude on each new encoder
    /// frame, for the caller to carry over the frames the cache holds.
    pub frames: BTreeMap<String, Vec<f32>>,
    /// What a role reaches on a cache slot no frame has filled yet, as the
    /// graph's slot holds it: to count while the cache holds one.
    pub unfilled: BTreeMap<String, f32>,
}

/// A backend that reads each FP8 role's largest magnitude at every step:
/// FP8 calibration's instrument.
pub trait Instrumented: Backend {
    /// The last step's readings on its first member.
    fn readings(&self) -> Readings;
}
