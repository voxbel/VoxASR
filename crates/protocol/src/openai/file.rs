//! OpenAI file transcription, `POST /v1/audio/transcriptions`:
//! the request's fields and the response, without I/O. Response shapes
//! follow openai-python 3.42.0's `types/audio`. A file runs with
//! endpointing off; `verbose_json`'s segments are cut after the decode where
//! two words are at least the lookahead's endpointing floor apart.

use std::sync::Arc;

use serde_json::{Value, json};
use voxasr_engine::engine::Token;
use voxasr_engine::text::Text;

use voxasr_engine::prompts::Prompts;

use super::config::Invalid;
use crate::deepgram::Timeline;
use crate::deepgram::words::{ms, words};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Json,
    Text,
    VerboseJson,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub format: Format,
    pub stream: bool,
    /// `timestamp_granularities[]=word`: verbose_json carries words.
    pub words: bool,
    pub language: Option<String>,
    /// `languages[]`, which OpenAI's newer models take instead.
    pub languages: Vec<String>,
    /// As the client named it; any model is accepted.
    pub model: Option<String>,
}

/// A file's language: the prompt it runs at and how its response names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Language {
    /// None is the server's.
    pub prompt: Option<u32>,
    /// Auto's id: a file whose final's last window stepped at it names the
    /// detected language. None without prompts.
    pub auto: Option<u32>,
    /// The language asked, or the server's, as a code; `en` on a release
    /// without prompts where none is asked. Unused under `auto`.
    pub code: String,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            format: Format::Json,
            stream: false,
            words: false,
            language: None,
            languages: Vec::new(),
            model: None,
        }
    }
}

impl Request {
    /// One multipart field other than `file`. Fields VoxASR does not use
    /// (prompt, temperature, include, keywords, chunking_strategy and the
    /// rest) are accepted and ignored.
    pub fn field(&mut self, name: &str, value: &str) -> Result<(), Invalid> {
        let invalid = |param: &str, message: String| Invalid {
            param: param.into(),
            message,
        };
        match name {
            "model" => self.model = Some(value.to_owned()),
            "language" => self.language = Some(value.to_owned()),
            "languages[]" | "languages" => self.languages.push(value.to_owned()),
            "response_format" => {
                self.format = match value {
                    "json" => Format::Json,
                    "text" => Format::Text,
                    "verbose_json" => Format::VerboseJson,
                    other => {
                        return Err(invalid(
                            "response_format",
                            format!(
                                "response_format {other:?} is not supported: json, text or verbose_json"
                            ),
                        ));
                    }
                }
            }
            "stream" => {
                self.stream = match value.to_ascii_lowercase().as_str() {
                    "true" => true,
                    "false" => false,
                    _ => {
                        return Err(invalid(
                            "stream",
                            format!("stream {value:?} is not true or false"),
                        ));
                    }
                }
            }
            "timestamp_granularities[]" | "timestamp_granularities" => match value {
                "word" => self.words = true,
                "segment" => {}
                other => {
                    return Err(invalid(
                        "timestamp_granularities",
                        format!("timestamp granularity {other:?} is not word or segment"),
                    ));
                }
            },
            _ => {}
        }
        Ok(())
    }
}

impl Request {
    /// The file's language through `prompts`,
    /// `server` the server's prompt: `languages`, one code that
    /// code's and several `auto`'s, else `language`. On a release without
    /// prompts any language is taken and none is used.
    pub fn language(
        &self,
        prompts: Option<&Prompts>,
        server: Option<u32>,
    ) -> Result<Language, Invalid> {
        let Some(prompts) = prompts else {
            return Ok(Language {
                prompt: None,
                auto: None,
                code: self.language.clone().unwrap_or_else(|| "en".into()),
            });
        };
        let lookup = |field: &str, code: &str| {
            crate::prompt(Some(prompts), field, code)
                .map(|id| id.expect("a release with prompts gives one"))
                .map_err(|message| Invalid {
                    param: field.into(),
                    message,
                })
        };
        let asked = match (&self.languages[..], &self.language) {
            ([], None) => None,
            ([], Some(code)) => Some((lookup("language", code)?, code.as_str())),
            ([code], _) => Some((lookup("languages", code)?, code.as_str())),
            (codes, _) => {
                for code in codes {
                    lookup("languages", code)?;
                }
                Some((lookup("languages", "auto")?, "auto"))
            }
        };
        let prompt = asked.map(|(id, _)| id);
        let running = prompt.or(server);
        let code = match asked {
            Some((_, code)) => code.to_owned(),
            None => prompts
                .dictionary
                .iter()
                .find(|(_, id)| Some(*id) == running)
                .map_or_else(|| "auto".into(), |(key, _)| key.clone()),
        };
        Ok(Language {
            prompt,
            auto: prompts.id("auto"),
            code: code.split('-').next().unwrap_or(&code).to_owned(),
        })
    }
}

/// What a file's close gave.
#[derive(Debug, Clone, Copy)]
pub struct Heard<'a> {
    pub tokens: &'a [Token],
    pub text: &'a str,
    /// The final's detected language, the tag's locale.
    pub language: Option<&'a str>,
    /// The prompt its last window stepped at.
    pub prompt: Option<u32>,
}

/// What every file in one lookahead group shares.
pub struct Setup {
    pub text: Arc<Text>,
    pub timeline: Timeline,
    /// The lookahead's endpointing floor: words this far apart start a new segment.
    pub floor_ms: u32,
}

impl Setup {
    /// The response to `request` for a file whose close gave `tokens` and
    /// `text`, of `duration_s` seconds: its Content-Type and body.
    pub fn body(
        &self,
        request: &Request,
        heard: &Heard,
        duration_s: f64,
        language: &Language,
    ) -> (&'static str, String) {
        let Heard {
            tokens,
            text,
            language: detected,
            prompt: stepped,
        } = *heard;
        let usage = json!({"type": "duration", "seconds": ms(duration_s)});
        let auto = language.auto.is_some() && stepped == language.auto;
        let named = match (auto, detected) {
            (true, Some(d)) => d.split('-').next().unwrap_or(d),
            (true, None) => "",
            (false, _) => &language.code,
        };
        match request.format {
            Format::Text => ("text/plain; charset=utf-8", text.to_owned()),
            Format::Json => {
                let mut v = json!({"text": text, "usage": usage});
                if auto {
                    v["languages"] = super::detected(detected);
                }
                ("application/json", v.to_string())
            }
            Format::VerboseJson => {
                let mut v = json!({
                    "task": "transcribe",
                    "language": named,
                    "duration": ms(duration_s),
                    "text": text,
                    "segments": self.segments(tokens),
                    "usage": usage,
                });
                if request.words {
                    v["words"] = self.words(tokens);
                }
                ("application/json", v.to_string())
            }
        }
    }

    /// Runs of whole words, cut where one word starts at least the floor
    /// after the last ended.
    fn segments(&self, tokens: &[Token]) -> Value {
        let tl = &self.timeline;
        let floor = f64::from(self.floor_ms) / 1000.0;
        let mut cuts = vec![0];
        let mut last_end: Option<f64> = None;
        for (i, t) in tokens.iter().enumerate() {
            if self.text.starts_word(t.id)
                && let Some(end) = last_end
                && tl.frame_start(t.frame) - end >= floor - 1e-9
            {
                cuts.push(i);
            }
            last_end = Some(tl.frame_end(t.frame));
        }
        cuts.push(tokens.len());
        let segments: Vec<Value> = cuts
            .windows(2)
            .filter(|w| w[0] < w[1])
            .enumerate()
            .map(|(id, w)| {
                let seg = &tokens[w[0]..w[1]];
                let ids: Vec<i32> = seg.iter().map(|t| t.id).collect();
                json!({
                    "id": id,
                    "seek": 0,
                    "start": ms(tl.frame_start(seg[0].frame)),
                    "end": ms(tl.frame_end(seg[seg.len() - 1].frame)),
                    "text": self.text.segment(&ids),
                    "tokens": ids,
                    "temperature": 0.0,
                    "avg_logprob": 0.0,
                    "compression_ratio": 1.0,
                    "no_speech_prob": 0.0,
                })
            })
            .collect();
        Value::Array(segments)
    }

    /// Words from token frames, as the Deepgram words are timed, without
    /// the punctuation around them.
    fn words(&self, tokens: &[Token]) -> Value {
        let ws = words(&self.text, &self.timeline, tokens);
        Value::Array(
            ws.into_iter()
                .map(|w| {
                    let word = w
                        .punctuated_word
                        .trim_matches(|c| self.text.is_punctuation(c));
                    json!({"word": word, "start": w.start, "end": w.end})
                })
                .collect(),
        )
    }
}

/// An SSE block: one `data:` line of JSON and a blank line. The SDK
/// json-decodes every block, so none is sent without data.
fn block(v: &Value) -> String {
    format!("data: {v}\n\n")
}

pub fn delta(delta: &str) -> String {
    block(&json!({"type": "transcript.text.delta", "delta": delta}))
}

pub fn done(text: &str) -> String {
    block(&json!({"type": "transcript.text.done", "text": text}))
}

/// The end of a stream; the SDK also takes the body's end as one.
pub const DONE: &str = "data: [DONE]\n\n";

/// A failure after the stream began: the SDK raises on an `error` key.
pub fn stream_error(message: &str) -> String {
    block(&json!({"error": {"type": "server_error", "message": message}}))
}

#[cfg(test)]
mod tests;
