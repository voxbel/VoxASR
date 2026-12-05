//! A backend that returns scripted tokens, for running the real engine on
//! CPU. Each row keeps a stand-in for a stream's state: the
//! windows it has stepped and a hash of every feature it has seen. A member
//! that reads a row nothing wrote, or wrote garbage to, panics; tokens
//! depend on the state, so a stream that read another's state gives other
//! tokens than it gets alone.

use std::sync::Arc;
use std::time::Duration;

use crate::backend::{Backend, BackendError, BackendSpec, Instrumented, Readings};
use crate::clock::ManualClock;
use crate::layout::Run;

/// A window whose new frames all average below this, in log-mel, is silence.
/// Digital silence is `ln(log_guard)`, about -16.6.
const SILENCE: f32 = -12.0;

#[derive(Debug, Clone, PartialEq)]
pub enum Script {
    /// On windows with sound, tokens drawn from the stream's state; none on silence.
    Hashed,
    /// One token on every encoder frame, sound or not: the frame's index from
    /// the stream's start, modulo 1,000.
    Frames,
    /// On windows with sound, one token per encoder frame, the next of these in turn.
    Cycle(Vec<i32>),
    /// A token on each encoder frame that holds one, counted from the
    /// stream's start, sound or not; blank past its end.
    Placed(Vec<Option<i32>>),
    /// As `Cycle`, and `trail` on the first frame of the `after`th window
    /// without sound after one with: the model emits an utterance's last
    /// piece a few frames after its audio.
    Trailing {
        tokens: Vec<i32>,
        trail: i32,
        after: u64,
    },
    /// One token on every encoder frame, sound or not: the member's prompt.
    Prompted,
    /// As `Prompted`, the token at the member's prompt in these.
    PromptedAs(Vec<i32>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct State {
    windows: u64,
    hash: u64,
    emitted: u64,
    /// Windows without sound since the last with; none before any.
    quiet: Option<u64>,
}

const START: State = State {
    windows: 0,
    hash: 0xcbf2_9ce4_8422_2325,
    emitted: 0,
    quiet: None,
};

/// What one call to `step` saw.
#[derive(Debug, Clone, PartialEq)]
pub struct StepLog {
    pub group: usize,
    pub members: usize,
    pub rows: usize,
    pub runs: usize,
    /// Rows the step copied before it ran: a packing's moves.
    pub copies: usize,
    /// Rows the step gave a new stream's starting state.
    pub inits: usize,
    /// Each member's prompt, by member position.
    pub prompts: Vec<u32>,
}

pub struct Fake {
    spec: BackendSpec,
    sets: [Vec<Option<State>>; 2],
    script: Script,
    /// The clock to move on each step, by a fixed cost and a cost per row.
    cost: Option<(Arc<ManualClock>, Duration, Duration)>,
    /// Steps from now until one fails.
    fail_in: Option<usize>,
    /// Run at the start of every step.
    on_step: Option<Box<dyn FnMut() + Send>>,
    pub log: Vec<StepLog>,
    readings: Readings,
}

impl Fake {
    pub fn new(spec: BackendSpec, script: Script) -> Self {
        let rows = spec.rows;
        Self {
            spec,
            sets: [vec![None; rows], vec![None; rows]],
            script,
            cost: None,
            fail_in: None,
            on_step: None,
            log: Vec::new(),
            readings: Readings::default(),
        }
    }

    /// Every step moves `clock` on by `per_step` plus `per_row` for each row run.
    pub fn with_cost(
        mut self,
        clock: Arc<ManualClock>,
        per_step: Duration,
        per_row: Duration,
    ) -> Self {
        self.cost = Some((clock, per_step, per_row));
        self
    }

    /// The `n`th step from now, counting from 0, fails.
    pub fn fail_in(&mut self, n: usize) {
        self.fail_in = Some(n);
    }

    /// `f` runs at the start of every step, while the engine waits on it.
    pub fn on_step(&mut self, f: impl FnMut() + Send + 'static) {
        self.on_step = Some(Box::new(f));
    }

    fn tokens(
        &self,
        state: &mut State,
        window: &[f32],
        shift: usize,
        frames: usize,
        out: &mut [i32],
    ) {
        let n_mels = self.spec.n_mels;
        let width = window.len() / n_mels;
        let mut sound = false;
        for t in width - shift..width {
            let mean = (0..n_mels).map(|m| window[m * width + t]).sum::<f32>() / n_mels as f32;
            sound |= mean > SILENCE;
        }
        for x in window {
            state.hash = (state.hash ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
        let symbols = self.spec.symbols;
        for r in 0..frames {
            let frame = state.windows * frames as u64 + r as u64;
            let slot = &mut out[r * symbols..(r + 1) * symbols];
            match &self.script {
                Script::Frames => slot[0] = (frame % 1000) as i32,
                Script::Placed(placed) => {
                    if let Some(&Some(token)) = placed.get(frame as usize) {
                        slot[0] = token;
                    }
                }
                Script::Hashed if sound => {
                    let h = state.hash.rotate_left(9 * r as u32);
                    if !h.is_multiple_of(3) {
                        slot[0] = (h % 1000) as i32;
                        if symbols > 1 && (h >> 20).is_multiple_of(5) {
                            slot[1] = ((h >> 32) % 1000) as i32;
                        }
                    }
                }
                Script::Cycle(tokens) | Script::Trailing { tokens, .. }
                    if sound && !tokens.is_empty() =>
                {
                    slot[0] = tokens[(state.emitted % tokens.len() as u64) as usize];
                    state.emitted += 1;
                }
                Script::Trailing { trail, after, .. }
                    if !sound && r == 0 && state.quiet.map(|q| q + 1) == Some(*after) =>
                {
                    slot[0] = *trail;
                }
                _ => {}
            }
        }
        state.quiet = if sound {
            Some(0)
        } else {
            state.quiet.map(|q| q + 1)
        };
        state.windows += 1;
    }
}

/// A feature as the stand-in readings take it: log-mel above digital
/// silence, about -16.6, so louder frames read larger.
pub fn stand_in_value(x: f32) -> f32 {
    (x + 20.0).max(0.0)
}

/// What the stand-in's `layers.0.k` reads on a cache slot no frame has
/// filled: above any feature's stand-in value.
pub const UNFILLED: f32 = 100.0;

/// Readings that follow a window's features, standing in for a model's, by
/// `stand_in_value`: a layer's attention input is, on each new encoder
/// frame, the largest in the frame's own feature frames, and the cache
/// spanning `kv_in` the same frame by frame; `layers.0.k` the window's
/// largest, `UNFILLED` on an unfilled slot; `pre_out` the window's largest.
fn stand_in(window: &[f32], n_mels: usize, framing: crate::framing::Framing) -> Readings {
    let width = window.len() / n_mels;
    let sub = framing.subsampling();
    let new = sub * framing.frames();
    let frames: Vec<f32> = (0..framing.frames())
        .map(|j| {
            let cols = width - new + j * sub..width - new + (j + 1) * sub;
            (0..n_mels)
                .flat_map(|m| {
                    cols.clone()
                        .map(move |c| stand_in_value(window[m * width + c]))
                })
                .fold(0.0, f32::max)
        })
        .collect();
    let peak = window.iter().fold(0f32, |p, &x| p.max(stand_in_value(x)));
    let new_peak = frames.iter().copied().fold(0.0, f32::max);
    Readings {
        maxima: [
            ("pre_out".to_owned(), peak),
            ("layers.0.att_in".to_owned(), new_peak),
            ("layers.0.k".to_owned(), new_peak),
        ]
        .into(),
        frames: [("layers.0.kv_in".to_owned(), frames)].into(),
        unfilled: [("layers.0.k".to_owned(), UNFILLED)].into(),
    }
}

impl Instrumented for Fake {
    fn readings(&self) -> Readings {
        self.readings.clone()
    }
}

impl Backend for Fake {
    fn spec(&self) -> &BackendSpec {
        &self.spec
    }

    fn step(
        &mut self,
        group: usize,
        runs: &[Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), BackendError> {
        if let Some(f) = self.on_step.as_mut() {
            f();
        }
        if let Some(n) = self.fail_in.as_mut() {
            if *n == 0 {
                self.fail_in = None;
                return Err("the fake failed as asked".into());
            }
            *n -= 1;
        }
        let framing = self.spec.groups[group].framing;
        let (window, frames, symbols, n_mels) = (
            framing.window(),
            framing.frames(),
            self.spec.symbols,
            self.spec.n_mels,
        );
        let shift = framing.subsampling() * frames;
        let members: usize = runs.iter().map(|r| r.members.len()).sum();
        if let Some(cap) = self.spec.groups[group].max_step_rows {
            let rows: usize = runs.iter().map(|r| r.len).sum();
            assert!(
                rows <= cap,
                "group {group}: a step of {rows} rows, past its {cap}"
            );
        }
        assert_eq!(
            features.len(),
            members * n_mels * window,
            "features for {members} members"
        );
        assert_eq!(
            tokens.len(),
            members * frames * symbols,
            "tokens for {members} members"
        );
        assert_eq!(
            prompts.len(),
            if self.spec.prompts == 0 { 0 } else { members },
            "prompts for {members} members"
        );
        assert!(
            prompts.iter().all(|&p| (p as usize) < self.spec.prompts),
            "prompts {prompts:?} past {}",
            self.spec.prompts
        );
        if members > 0 {
            self.readings = stand_in(&features[..n_mels * window], n_mels, framing);
        }
        let mut seen = vec![false; members];
        let mut rows = 0;
        if self.spec.by_index {
            // One set, written in place: the copies and starting states
            // first, then each member where its row is.
            assert!(runs.len() <= 1, "a step of {} runs by index", runs.len());
            for run in runs {
                assert!(
                    run.read == 0 && run.len == run.members.len() && run.len <= self.spec.max_span,
                    "run {run:?}"
                );
                for &(src, set, dst) in &run.copies {
                    assert_eq!(set, 0, "a copy from set {set} by index");
                    self.sets[0][dst] = self.sets[0][src];
                }
                for &row in &run.inits {
                    self.sets[0][row] = Some(START);
                }
                let mut stepped = vec![false; self.spec.rows];
                for &(pos, row) in &run.members {
                    rows += 1;
                    assert!(!seen[pos], "member {pos} twice in one step");
                    assert!(!stepped[row], "row {row} twice in one step");
                    (seen[pos], stepped[row]) = (true, true);
                    let mut state = self.sets[0][row].unwrap_or_else(|| {
                        panic!("group {group}: member {pos} reads garbage at row {row}")
                    });
                    let w = &features[pos * n_mels * window..(pos + 1) * n_mels * window];
                    let out = &mut tokens[pos * frames * symbols..(pos + 1) * frames * symbols];
                    self.tokens(&mut state, w, shift, frames, out);
                    self.sets[0][row] = Some(state);
                }
            }
        }
        for run in runs.iter().filter(|_| !self.spec.by_index) {
            assert!(
                run.len <= self.spec.max_span && run.start + run.len <= self.spec.rows,
                "run {run:?}"
            );
            let (read, write) = (run.read, 1 - run.read);
            for &(src, set, dst) in &run.copies {
                self.sets[read][dst] = self.sets[set][src];
            }
            for &row in &run.inits {
                self.sets[read][row] = Some(START);
            }
            for row in run.start..run.start + run.len {
                rows += 1;
                match run.members.iter().find(|&&(_, r)| r == row) {
                    Some(&(pos, _)) => {
                        assert!(!seen[pos], "member {pos} twice in one step");
                        seen[pos] = true;
                        let mut state = self.sets[read][row].unwrap_or_else(|| {
                            panic!(
                                "group {group}: member {pos} reads garbage at row {row}, set {read}"
                            )
                        });
                        let w = &features[pos * n_mels * window..(pos + 1) * n_mels * window];
                        let out = &mut tokens[pos * frames * symbols..(pos + 1) * frames * symbols];
                        self.tokens(&mut state, w, shift, frames, out);
                        self.sets[write][row] = Some(state);
                    }
                    None => self.sets[write][row] = None,
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "a member in no run");
        let prompted = |p: u32| match &self.script {
            Script::Prompted => Some(p as i32),
            Script::PromptedAs(t) => Some(t[p as usize]),
            _ => None,
        };
        for (out, &p) in tokens.chunks_mut(frames * symbols).zip(prompts) {
            if let Some(token) = prompted(p) {
                for frame in out.chunks_mut(symbols) {
                    frame[0] = token;
                }
            }
        }
        if let Some((clock, per_step, per_row)) = &self.cost {
            clock.advance(*per_step + *per_row * rows as u32);
        }
        self.log.push(StepLog {
            group,
            members,
            rows,
            runs: runs.len(),
            copies: runs.iter().map(|r| r.copies.len()).sum(),
            inits: runs.iter().map(|r| r.inits.len()).sum(),
            prompts: prompts.to_vec(),
        });
        Ok(())
    }
}
