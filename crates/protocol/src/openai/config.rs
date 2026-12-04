//! A Realtime transcription session's settings: what `session.update` (GA)
//! and `transcription_session.update` (beta) change, and the effective
//! configuration each dialect's reply shows. Only fields present in an
//! update change; `turn_detection: null` turns detection off; fields VoxASR
//! does not use are accepted and echoed as given.

use std::sync::Arc;

use serde_json::{Map, Value, json};
use voxasr_audio::{Encoding, RATES};
use voxasr_engine::prompts::Prompts;

/// OpenAI's PCM rate, and the beta `pcm16` rate when none is stated.
pub const PCM_RATE: u32 = 24_000;

/// `server_vad`'s silence when the client leaves it out, where
/// OpenAI's is 500 ms (openai-python 3.42.0,
/// realtime_transcription_session_audio_input_turn_detection.py).
pub const SERVER_VAD_SILENCE_MS: u32 = crate::UNSET_STOP_MS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// `session.update`, settings under `session.audio.input`.
    Ga,
    /// `transcription_session.update`, settings at the session's top level.
    Beta,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turns {
    /// The client commits each turn.
    Off,
    /// `server_vad`: an utterance ends after this much silence.
    Server { silence_ms: Option<u32> },
    /// `semantic_vad`: the server's endpointer at its unset stop, 800 ms.
    Semantic,
}

/// An update the session cannot take, as an `error` event's fields.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct Invalid {
    pub param: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub encoding: Encoding,
    pub rate: u32,
    /// As the client last set it; `None` follows the model's default.
    turns: Option<Turns>,
    /// As the client named it; any model is accepted and echoed.
    pub model: Option<String>,
    /// Echoed as given; looked up in `prompts` where there are some.
    language: Option<Value>,
    languages: Option<Value>,
    /// Echoed as given, otherwise unused.
    prompt: Option<Value>,
    noise_reduction: Value,
    include: Option<Value>,
    /// The release's language prompts, which `language` is looked up in.
    prompts: Option<Arc<Prompts>>,
    /// The prompt the language asks for; None takes the server's.
    language_prompt: Option<u32>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            encoding: Encoding::Linear16,
            rate: PCM_RATE,
            turns: None,
            model: None,
            language: None,
            languages: None,
            prompt: None,
            noise_reduction: Value::Null,
            include: None,
            prompts: None,
            language_prompt: None,
        }
    }
}

impl Config {
    /// A session whose client named `model` at connect.
    pub fn for_model(model: Option<String>) -> Self {
        Self {
            model,
            ..Self::default()
        }
    }

    /// The release's language prompts; None for a release without them,
    /// which takes any language and uses none.
    pub fn set_prompts(&mut self, prompts: Option<Arc<Prompts>>) {
        self.prompts = prompts;
    }

    /// The prompt the session's language asks for; None takes the server's.
    pub fn language_prompt(&self) -> Option<u32> {
        self.language_prompt
    }

    /// Turn detection as it stands: as the client set it, otherwise the
    /// model's default. "Models that support VAD default to `server_vad`",
    /// and "`gpt-live-transcribe` and `gpt-realtime-whisper` require turn
    /// detection to be omitted or set to `null`"
    /// (developers.openai.com/api/docs/guides/realtime-vad). LiveKit
    /// matches those names by prefix (livekit-plugins-openai 1.8.10,
    /// stt.py:91-97).
    pub fn turns(&self) -> Turns {
        self.turns.unwrap_or_else(|| {
            let commits = ["gpt-live-transcribe", "gpt-realtime-whisper"];
            match &self.model {
                Some(m) if commits.iter().any(|c| m.starts_with(c)) => Turns::Off,
                _ => Turns::Server { silence_ms: None },
            }
        })
    }

    /// `session` of a GA `session.update`. Nothing changes if any field is invalid.
    pub fn update_ga(&mut self, session: &Value) -> Result<(), Invalid> {
        let mut next = self.clone();
        let input = session.pointer("/audio/input");
        if let Some(format) = input.and_then(|i| i.get("format")) {
            (next.encoding, next.rate) = ga_format(format)?;
        }
        if let Some(t) = input.and_then(|i| i.get("transcription")) {
            next.transcription(t, "session.audio.input.transcription")?;
        }
        if let Some(t) = input.and_then(|i| i.get("turn_detection")) {
            next.turns = Some(turns(t, "session.audio.input.turn_detection")?);
        }
        if let Some(n) = input.and_then(|i| i.get("noise_reduction")) {
            next.noise_reduction = n.clone();
        }
        if let Some(i) = session.get("include") {
            next.include = Some(i.clone());
        }
        *self = next;
        Ok(())
    }

    /// `session` of a beta `transcription_session.update`. Nothing changes
    /// if any field is invalid.
    pub fn update_beta(&mut self, session: &Value) -> Result<(), Invalid> {
        let mut next = self.clone();
        let rate = session.pointer("/input_audio_params/sample_rate_hz");
        if let Some(f) = session.get("input_audio_format") {
            next.encoding = match f.as_str() {
                Some("pcm16") => Encoding::Linear16,
                Some("g711_ulaw") => Encoding::Mulaw,
                Some("g711_alaw") => Encoding::Alaw,
                _ => {
                    return Err(Invalid {
                        param: "session.input_audio_format".into(),
                        message: format!(
                            "input_audio_format {f} is not supported: pcm16, g711_ulaw or g711_alaw"
                        ),
                    });
                }
            };
        }
        next.rate = match (next.encoding, rate) {
            (Encoding::Mulaw | Encoding::Alaw, _) => 8_000,
            (Encoding::Linear16, None) if session.get("input_audio_format").is_some() => PCM_RATE,
            (Encoding::Linear16, None) => next.rate,
            (Encoding::Linear16, Some(r)) => {
                listed_rate(r, "session.input_audio_params.sample_rate_hz")?
            }
        };
        if let Some(t) = session.get("input_audio_transcription") {
            next.transcription(t, "session.input_audio_transcription")?;
        }
        if let Some(t) = session.get("turn_detection") {
            next.turns = Some(turns(t, "session.turn_detection")?);
        }
        if let Some(n) = session.get("input_audio_noise_reduction") {
            next.noise_reduction = n.clone();
        }
        if let Some(i) = session.get("include") {
            next.include = Some(i.clone());
        }
        *self = next;
        Ok(())
    }

    /// The stream's stop_ms at a lookahead whose floor is
    /// `floor`; `None` while the client commits each turn.
    pub fn stop_ms(&self, floor: u32) -> Option<u32> {
        match self.turns() {
            Turns::Off => None,
            Turns::Server { silence_ms } => {
                Some(silence_ms.unwrap_or(SERVER_VAD_SILENCE_MS).max(floor))
            }
            Turns::Semantic => Some(crate::UNSET_STOP_MS.max(floor)),
        }
    }

    fn transcription(&mut self, t: &Value, param: &str) -> Result<(), Invalid> {
        if t.is_null() {
            return Ok(());
        }
        let Some(t) = t.as_object() else {
            return Err(Invalid {
                param: param.into(),
                message: format!("{param} must be an object"),
            });
        };
        if let Some(m) = t.get("model") {
            self.model = m.as_str().map(str::to_owned);
        }
        if let Some(l) = t.get("language") {
            self.language = Some(l.clone());
        }
        if let Some(l) = t.get("languages") {
            self.languages = Some(l.clone());
        }
        if let Some(p) = t.get("prompt") {
            self.prompt = Some(p.clone());
        }
        if (t.contains_key("language") || t.contains_key("languages"))
            && let Some(prompts) = &self.prompts
        {
            self.language_prompt = looked_up(prompts, t, param)?;
        }
        Ok(())
    }

    /// The effective configuration as a GA session object.
    pub fn ga_session(&self) -> Value {
        let format = match self.encoding {
            Encoding::Linear16 => json!({"type": "audio/pcm", "rate": self.rate}),
            Encoding::Mulaw => json!({"type": "audio/pcmu"}),
            Encoding::Alaw => json!({"type": "audio/pcma"}),
        };
        let mut session = json!({
            "type": "transcription",
            "audio": {"input": {
                "format": format,
                "transcription": self.transcription_echo(),
                "turn_detection": self.turns_echo(),
                "noise_reduction": self.noise_reduction,
            }},
        });
        if let Some(i) = &self.include {
            session["include"] = i.clone();
        }
        session
    }

    /// The effective configuration as a beta session object.
    pub fn beta_session(&self) -> Value {
        let format = match self.encoding {
            Encoding::Linear16 => "pcm16",
            Encoding::Mulaw => "g711_ulaw",
            Encoding::Alaw => "g711_alaw",
        };
        let mut session = json!({
            "input_audio_format": format,
            "input_audio_params": {"sample_rate_hz": self.rate, "num_channels": 1},
            "input_audio_transcription": self.transcription_echo(),
            "turn_detection": self.turns_echo(),
            "input_audio_noise_reduction": self.noise_reduction,
            "modalities": ["text"],
        });
        if let Some(i) = &self.include {
            session["include"] = i.clone();
        }
        session
    }

    fn transcription_echo(&self) -> Value {
        let mut t = Map::new();
        if let Some(m) = &self.model {
            t.insert("model".into(), m.clone().into());
        }
        if let Some(l) = &self.language {
            t.insert("language".into(), l.clone());
        }
        if let Some(l) = &self.languages {
            t.insert("languages".into(), l.clone());
        }
        if let Some(p) = &self.prompt {
            t.insert("prompt".into(), p.clone());
        }
        Value::Object(t)
    }

    fn turns_echo(&self) -> Value {
        match self.turns() {
            Turns::Off => Value::Null,
            Turns::Server { silence_ms } => {
                let mut t = json!({"type": "server_vad"});
                if let Some(ms) = silence_ms {
                    t["silence_duration_ms"] = ms.into();
                }
                t
            }
            Turns::Semantic => json!({"type": "semantic_vad"}),
        }
    }
}

/// The prompt `transcription`'s `languages`, else its `language`, asks for
/// in `prompts`: one code is that code's,
/// several are `auto`'s, and none or null is None, the server's.
fn looked_up(
    prompts: &Prompts,
    transcription: &Map<String, Value>,
    param: &str,
) -> Result<Option<u32>, Invalid> {
    let invalid = |field: &str, message: String| Invalid {
        param: format!("{param}.{field}"),
        message,
    };
    let lookup = |field: &str, code: &str| {
        crate::prompt(Some(prompts), field, code)
            .map_err(|m| invalid(field, m))
            .map(|id| id.expect("a release with prompts gives one"))
    };
    match transcription.get("languages").filter(|l| !l.is_null()) {
        Some(Value::Array(codes)) => {
            let mut ids = Vec::new();
            for code in codes {
                let Some(code) = code.as_str() else {
                    return Err(invalid(
                        "languages",
                        "languages must be an array of language codes".into(),
                    ));
                };
                ids.push(lookup("languages", code)?);
            }
            match ids[..] {
                [] => Ok(None),
                [one] => Ok(Some(one)),
                _ => lookup("languages", "auto").map(Some),
            }
        }
        Some(_) => Err(invalid(
            "languages",
            "languages must be an array of language codes".into(),
        )),
        None => match transcription.get("language") {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(code)) => lookup("language", code).map(Some),
            Some(other) => Err(invalid(
                "language",
                format!("language {other} is not a language code"),
            )),
        },
    }
}

fn ga_format(f: &Value) -> Result<(Encoding, u32), Invalid> {
    let param = "session.audio.input.format";
    match f.get("type").and_then(Value::as_str) {
        Some("audio/pcm") => match f.get("rate") {
            None | Some(Value::Null) => Ok((Encoding::Linear16, PCM_RATE)),
            Some(r) if r.as_u64() == Some(u64::from(PCM_RATE)) => {
                Ok((Encoding::Linear16, PCM_RATE))
            }
            Some(r) => Err(Invalid {
                param: format!("{param}.rate"),
                message: format!("audio/pcm rate {r} is not supported: 24000 only"),
            }),
        },
        Some("audio/pcmu") => Ok((Encoding::Mulaw, 8_000)),
        Some("audio/pcma") => Ok((Encoding::Alaw, 8_000)),
        _ => Err(Invalid {
            param: format!("{param}.type"),
            message: format!(
                "format {} is not supported: audio/pcm, audio/pcmu or audio/pcma",
                f.get("type").unwrap_or(&Value::Null)
            ),
        }),
    }
}

fn listed_rate(r: &Value, param: &str) -> Result<u32, Invalid> {
    r.as_u64()
        .and_then(|r| u32::try_from(r).ok())
        .filter(|r| RATES.contains(r))
        .ok_or_else(|| Invalid {
            param: param.into(),
            message: voxasr_audio::AudioError::Rate(r.as_u64().unwrap_or(0) as u32).to_string(),
        })
}

fn turns(t: &Value, param: &str) -> Result<Turns, Invalid> {
    if t.is_null() {
        return Ok(Turns::Off);
    }
    match t.get("type").and_then(Value::as_str) {
        Some("server_vad") | None => Ok(Turns::Server {
            silence_ms: t
                .get("silence_duration_ms")
                .and_then(Value::as_u64)
                .and_then(|ms| u32::try_from(ms).ok()),
        }),
        Some("semantic_vad") => Ok(Turns::Semantic),
        Some(other) => Err(Invalid {
            param: format!("{param}.type"),
            message: format!(
                "turn_detection {other:?} is not supported: server_vad, semantic_vad or null"
            ),
        }),
    }
}

#[cfg(test)]
mod tests;
