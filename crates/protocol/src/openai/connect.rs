//! The query string of a `/v1/realtime` connect.

use crate::deepgram::ParamError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Connect {
    /// As the client named it; any model is accepted.
    pub model: Option<String>,
    /// `lookahead_ms` as the client sent it, checked by `lookahead_ms()`.
    pub asked_lookahead_ms: Option<u32>,
}

impl Connect {
    /// `intent=transcription` is required: without it OpenAI opens a
    /// conversation session, which VoxASR does not serve. The lookahead is
    /// checked apart, by `lookahead_ms()`.
    pub fn parse(query: &str) -> Result<Self, ParamError> {
        let (mut intent, mut model, mut asked) = (None, None, None);
        for (key, value) in form_urlencoded::parse(query.as_bytes()) {
            match &*key {
                "intent" => intent = Some(value.into_owned()),
                "model" => model = Some(value.into_owned()),
                "lookahead_ms" => {
                    asked = Some(crate::lookahead_ms_value(&value).map_err(ParamError)?)
                }
                _ => {}
            }
        }
        if intent.as_deref() != Some("transcription") {
            return Err(ParamError(
                "only transcription sessions are served: connect with intent=transcription".into(),
            ));
        }
        Ok(Self {
            model,
            asked_lookahead_ms: asked,
        })
    }

    /// The lookahead the model name or `lookahead_ms` asks for among
    /// `lookaheads`, the server's; `None` leaves it to the
    /// server's default.
    pub fn lookahead_ms(&self, lookaheads: &[u32]) -> Result<Option<u32>, ParamError> {
        crate::lookahead(
            self.model.as_deref().and_then(crate::voxasr_ms),
            self.asked_lookahead_ms,
            lookaheads,
        )
        .map_err(ParamError)
    }
}

#[cfg(test)]
mod tests;
