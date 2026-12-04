//! OpenAI Realtime transcription, `/v1/realtime?intent=transcription`,
//! the subset its clients use, in both dialects: GA `session.update` and
//! beta `transcription_session.update`.
//! Message shapes follow openai-python 3.42.0's `types/realtime` and
//! `types/beta/realtime`.

pub mod config;
pub mod connect;
pub mod file;
pub mod session;

pub use config::{Config, Dialect, Invalid, Turns};
pub use connect::Connect;
pub use session::{Action, Extra, Session, Setup};

/// A final's detected language as OpenAI's `languages` gives it for
/// gpt-transcribe: the tag's language alone, or none.
pub(crate) fn detected(language: Option<&str>) -> serde_json::Value {
    match language {
        Some(l) => serde_json::json!([{"code": l.split('-').next().unwrap_or(l)}]),
        None => serde_json::json!([]),
    }
}
