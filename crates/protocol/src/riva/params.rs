//! A Riva request's `RecognitionConfig` as what the server runs.
//! proto3 cannot tell an unset field from zero, so each unset field's meaning
//! is fixed here.

use voxasr_audio::{Encoding, RATES};
use voxasr_engine::prompts::Prompts;
use voxasr_riva::AudioEncoding;
use voxasr_riva::asr::{RecognitionConfig, StreamingRecognitionConfig};

/// The one language a release without language prompts speaks.
pub const LANGUAGE: &str = "en-US";

pub use crate::UNSET_STOP_MS;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Params {
    /// The audio's encoding and rate. `None` only for `Recognize` with the
    /// rate unset, where a WAV's header must give both.
    pub audio: Option<(Encoding, u32)>,
    /// A `voxasr-<ms>` model's lookahead; `None` leaves it to the server.
    pub lookahead_ms: Option<u32>,
    pub interim_results: bool,
    pub word_times: bool,
    pub punctuation: bool,
    /// `endpointing_config.stop_history`; `None` when unset, which is
    /// `UNSET_STOP_MS`.
    pub stop_ms: Option<u32>,
    /// `language_code`'s prompt; None is the server's.
    pub prompt: Option<u32>,
    /// Auto's id: a final whose last window stepped at it carries the
    /// detected language. None without prompts.
    pub auto: Option<u32>,
}

/// What a request's `language_code` is looked up against: the release's
/// language prompts, none for a release without them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Languages<'a> {
    pub prompts: Option<&'a Prompts>,
}

/// A field the server does not take, named as the proto names it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{field}: {message}")]
pub struct Invalid {
    pub field: &'static str,
    pub message: String,
}

fn invalid(field: &'static str, message: impl Into<String>) -> Invalid {
    Invalid {
        field,
        message: message.into(),
    }
}

impl Params {
    /// `StreamingRecognize`'s first message: the rate is required, since raw
    /// audio cannot give its own. A `voxasr-<ms>` model names one of
    /// `lookaheads`, the server's, or gets the default.
    pub fn streaming(
        config: &StreamingRecognitionConfig,
        lookaheads: &[u32],
        languages: Languages,
    ) -> Result<Self, Invalid> {
        let c = config.config.clone().unwrap_or_default();
        let p = Self::read(&c, config.interim_results, lookaheads, languages)?;
        if p.audio.is_none() {
            return Err(invalid(
                "sample_rate_hertz",
                "is required: raw audio cannot give its own rate",
            ));
        }
        Ok(p)
    }

    /// `Recognize`'s config: with the rate unset, `audio` is `None` and the
    /// file's WAV header must give it.
    pub fn recognize(
        config: &RecognitionConfig,
        lookaheads: &[u32],
        languages: Languages,
    ) -> Result<Self, Invalid> {
        Self::read(config, false, lookaheads, languages)
    }

    fn read(
        c: &RecognitionConfig,
        interim_results: bool,
        lookaheads: &[u32],
        languages: Languages,
    ) -> Result<Self, Invalid> {
        let encoding = match AudioEncoding::try_from(c.encoding) {
            Ok(AudioEncoding::EncodingUnspecified | AudioEncoding::LinearPcm) => Encoding::Linear16,
            Ok(AudioEncoding::Mulaw) => Encoding::Mulaw,
            Ok(AudioEncoding::Alaw) => Encoding::Alaw,
            Ok(other) => {
                return Err(invalid(
                    "encoding",
                    format!(
                        "{} is not supported: LINEAR_PCM, MULAW or ALAW",
                        other.as_str_name()
                    ),
                ));
            }
            Err(_) => {
                return Err(invalid(
                    "encoding",
                    format!(
                        "{} is not an AudioEncoding: LINEAR_PCM, MULAW or ALAW",
                        c.encoding
                    ),
                ));
            }
        };
        let audio = match u32::try_from(c.sample_rate_hertz) {
            Ok(0) => None,
            Ok(rate) if RATES.contains(&rate) => Some((encoding, rate)),
            _ => {
                return Err(invalid(
                    "sample_rate_hertz",
                    voxasr_audio::AudioError::Rate(c.sample_rate_hertz.max(0) as u32).to_string(),
                ));
            }
        };
        if !matches!(c.audio_channel_count, 0 | 1) {
            return Err(invalid(
                "audio_channel_count",
                format!(
                    "{} channels: only mono audio is taken",
                    c.audio_channel_count
                ),
            ));
        }
        let code = &c.language_code;
        let (prompt, auto) = match languages.prompts {
            None if code.is_empty() || code.eq_ignore_ascii_case(LANGUAGE) => (None, None),
            None => {
                return Err(invalid(
                    "language_code",
                    format!("{code:?} is not supported: {LANGUAGE}"),
                ));
            }
            Some(prompts) => {
                let prompt = if code.is_empty() {
                    None
                } else {
                    crate::prompt(Some(prompts), "language_code", code).map_err(|_| {
                        invalid(
                            "language_code",
                            format!("{code:?} is not a language this model serves"),
                        )
                    })?
                };
                (prompt, prompts.id("auto"))
            }
        };
        let lookahead_ms = crate::named_lookahead(&c.model, lookaheads);
        let stop_ms = c
            .endpointing_config
            .as_ref()
            .and_then(|e| e.stop_history)
            .and_then(|ms| u32::try_from(ms).ok())
            .filter(|&ms| ms > 0);
        Ok(Self {
            audio,
            lookahead_ms,
            interim_results,
            word_times: c.enable_word_time_offsets,
            punctuation: c.enable_automatic_punctuation,
            stop_ms,
            prompt,
            auto,
        })
    }
}

#[cfg(test)]
mod tests;
