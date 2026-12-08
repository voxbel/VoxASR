//! `--isolator-streams`: the Voice Isolator's weights, fetched from Inworld's repository at a pinned commit or
//! read from `--isolator-weights`, each checked against the pin.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use crate::Error;
use crate::hub::{Hub, Pinned};

/// `denoiser_realtime.safetensors` in `inworld/voice-isolator`, at the commit the cuda isolator is built for.
pub fn pin() -> Pinned {
    Pinned {
        owner: "inworld".into(),
        name: "voice-isolator".into(),
        commit: "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970".into(),
        file: "denoiser_realtime.safetensors".into(),
        bytes: 232_780_800,
        sha256: "76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f".into(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsolatorOptions {
    /// The most isolated streams open at once; 0 runs no isolator, and nothing is fetched.
    pub streams: usize,
    /// The weights from this file, not fetched; checked against `pin` the same way.
    pub weights: Option<PathBuf>,
    pub pin: Pinned,
}

impl Default for IsolatorOptions {
    fn default() -> Self {
        Self {
            streams: 0,
            weights: None,
            pin: pin(),
        }
    }
}

/// The weights' file: `--isolator-weights` checked against the pin, or the pinned file in `cache`, fetched from
/// `hub` unless a copy there checks.
pub fn weights(
    options: &IsolatorOptions,
    cache: &Path,
    hub: impl FnOnce() -> Result<Hub, Error>,
    stop: &AtomicBool,
) -> Result<PathBuf, Error> {
    let t0 = std::time::Instant::now();
    let said = |e: Error| match e {
        Error::Release(why) => Error::Isolator(format!("the weights: {why}")),
        e => e,
    };
    let path = match &options.weights {
        Some(path) => {
            options.pin.check(path, stop).map_err(|e| match e {
                Error::Release(why) => Error::Isolator(format!("--isolator-weights {why}")),
                e => e,
            })?;
            path.clone()
        }
        None => hub()
            .and_then(|hub| hub.fetch_pinned(&options.pin, cache, stop))
            .map_err(said)?,
    };
    tracing::info!(
        path = %path.display(),
        seconds = t0.elapsed().as_secs_f64(),
        "the isolator's weights checked"
    );
    Ok(path)
}
