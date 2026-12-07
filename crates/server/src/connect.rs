//! A connect's three shared steps: the key, the warmth and admission. Each
//! protocol calls them in its own order and turns a refusal into its own error;
//! a refusal is counted by its reason here and nowhere else.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use voxasr_engine::admission::Refusal;
use voxasr_engine::engine::{self, StreamConfig};

use crate::{Live, Lookahead, Serving, State};

/// Why a connect was refused.
#[derive(Debug)]
pub(crate) enum Refused {
    Unauthorized,
    WarmingUp,
    /// The asked lookahead is not loaded; `loaded` are.
    NotLoaded {
        asked_ms: u32,
        loaded: Vec<u32>,
    },
    Admission(Refusal),
}

impl Refused {
    pub(crate) fn reason(&self) -> &'static str {
        match self {
            Self::Unauthorized => "unauthorized",
            Self::WarmingUp => "warming_up",
            Self::NotLoaded { .. } => "bad_request",
            Self::Admission(Refusal::Draining) => "draining",
            Self::Admission(Refusal::Full) => "full",
            Self::Admission(Refusal::GroupFull { .. }) => "group_full",
            Self::Admission(Refusal::Tick { .. }) => "tick",
            Self::Admission(Refusal::IsolatorFull) => "isolator_full",
            Self::Admission(Refusal::NoLookahead { .. } | Refusal::Stopped) => "unavailable",
        }
    }

    fn counted(self, s: &State) -> Self {
        s.metrics.refused(self.reason());
        self
    }
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unauthorized => f.write_str("Invalid credentials."),
            Self::WarmingUp => f.write_str("the server is warming up"),
            Self::NotLoaded { asked_ms, loaded } => {
                let loaded: Vec<String> = loaded.iter().map(u32::to_string).collect();
                write!(
                    f,
                    "the {asked_ms} ms lookahead is not loaded here; this server runs {} ms",
                    loaded.join(", ")
                )
            }
            Self::Admission(e) => e.fmt(f),
        }
    }
}

/// The key: `given` is one of the configured keys, or none is configured.
pub(crate) fn key(s: &State, given: Option<&str>) -> Result<(), Refused> {
    let accepted = |k: &str| {
        s.keys
            .contains(&<[u8; 32]>::from(Sha256::digest(k.as_bytes())))
    };
    if s.keys.is_empty() || given.is_some_and(accepted) {
        return Ok(());
    }
    Err(Refused::Unauthorized.counted(s))
}

/// The warmth: the server is serving.
pub(crate) fn warmth(s: &State) -> Result<&Serving, Refused> {
    s.serving.get().ok_or_else(|| Refused::WarmingUp.counted(s))
}

/// Admission's first part: the asked lookahead is loaded, or the default
/// is taken.
pub(crate) fn lookahead<'a>(
    s: &State,
    serving: &'a Serving,
    asked_ms: Option<u32>,
) -> Result<&'a Lookahead, Refused> {
    let ms = asked_ms.unwrap_or(serving.default_ms);
    serving.lookaheads.get(&ms).ok_or_else(|| {
        Refused::NotLoaded {
            asked_ms: ms,
            loaded: serving.lookaheads.keys().copied().collect(),
        }
        .counted(s)
    })
}

/// What a protocol asks of admission beyond its lookahead.
#[derive(Clone, Copy, Default)]
pub(crate) struct Ask {
    /// The endpointing asked for, or the protocol's own default; raised to
    /// the lookahead's floor (`floors::floor`). `None` runs none.
    pub(crate) endpointing_ms: Option<u32>,
    /// A file's lower priority.
    pub(crate) background: bool,
    /// Flux's turn audio.
    pub(crate) turn_audio: bool,
    /// The lookahead's word hold for an endpoint's final (`floors::Holds`): a
    /// live transcript's; Flux and files hold none.
    pub(crate) word_hold: bool,
    /// The stream's language prompt; None takes the server's.
    pub(crate) prompt: Option<u32>,
    /// Flux's `isolate=true`: the isolator cleans the stream's audio.
    pub(crate) isolate: bool,
}

/// Admission's second part: the engine admits the stream, which comes back
/// with its handles, and the session is counted under `protocol`.
pub(crate) fn admit(
    s: &Arc<State>,
    serving: &Serving,
    lookahead: &Lookahead,
    ask: Ask,
    protocol: &'static str,
) -> Result<(engine::Session, Live), Refused> {
    let stream = open(serving, lookahead, ask).map_err(|e| Refused::Admission(e).counted(s))?;
    Ok((stream, Live::new(s.clone(), protocol)))
}

/// Admission for a Realtime session already counted, leaving its own group: the
/// engine frees the stream left behind at its next tick, so a refusal for want
/// of room is tried again for a few ticks, and counted only on the last try.
pub(crate) async fn reopen(
    s: &State,
    serving: &Serving,
    lookahead: &Lookahead,
    endpointing_ms: Option<u32>,
    prompt: Option<u32>,
) -> Result<engine::Session, Refused> {
    let ask = Ask {
        endpointing_ms,
        word_hold: true,
        prompt,
        ..Ask::default()
    };
    retried(|| open(serving, lookahead, ask))
        .await
        .map_err(|e| Refused::Admission(e).counted(s))
}

/// `open` until it gives a stream or a refusal no stream's end lifts, at
/// most `REOPEN_TRIES` more times, `REOPEN_WAIT` apart.
pub(crate) async fn retried<T>(mut open: impl FnMut() -> Result<T, Refusal>) -> Result<T, Refusal> {
    for _ in 0..REOPEN_TRIES {
        match open() {
            Err(e) if for_room(&e) => tokio::time::sleep(REOPEN_WAIT).await,
            other => return other,
        }
    }
    open()
}

/// A refusal that a stream ending may lift.
fn for_room(e: &Refusal) -> bool {
    matches!(
        e,
        Refusal::Full | Refusal::GroupFull { .. } | Refusal::Tick { .. } | Refusal::IsolatorFull
    )
}

pub(crate) const REOPEN_TRIES: usize = 25;
const REOPEN_WAIT: Duration = Duration::from_millis(10);

fn open(serving: &Serving, lookahead: &Lookahead, ask: Ask) -> Result<engine::Session, Refusal> {
    serving.handle.open(StreamConfig {
        lookahead_ms: lookahead.ms,
        endpointing_ms: ask.endpointing_ms.map(|ms| ms.max(lookahead.floor_ms)),
        background: ask.background,
        turn_audio: ask.turn_audio,
        isolate: ask.isolate,
        word_hold_windows: if ask.word_hold {
            lookahead.word_hold_windows
        } else {
            0
        },
        prompt: ask.prompt,
    })
}
