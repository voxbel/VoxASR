//! The messages on the socket.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::words::Word;

/// The model a server runs, as `Results` and `Metadata` name it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModelInfo {
    pub name: String,
    pub version: String,
    pub arch: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub uuid: String,
    pub info: ModelInfo,
}

/// Mono: channel 0 of 1.
const CHANNEL_INDEX: [u32; 2] = [0, 1];

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Results {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub channel_index: [u32; 2],
    pub duration: f64,
    pub start: f64,
    pub is_final: bool,
    pub speech_final: bool,
    pub from_finalize: bool,
    pub channel: Channel,
    pub metadata: ResultsMetadata,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Channel {
    pub alternatives: Vec<Alternative>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Alternative {
    pub transcript: String,
    pub confidence: f64,
    pub words: Vec<Word>,
    /// The final's detected language under `language=multi`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub languages: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResultsMetadata {
    pub request_id: String,
    pub model_info: ModelInfo,
    pub model_uuid: String,
}

impl Results {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &Model,
        request_id: &str,
        start: f64,
        duration: f64,
        is_final: bool,
        speech_final: bool,
        from_finalize: bool,
        transcript: String,
        mut words: Vec<Word>,
        language: Option<&str>,
    ) -> Self {
        if let Some(l) = language {
            for w in &mut words {
                w.language = Some(l.to_owned());
            }
        }
        Self {
            kind: "Results",
            channel_index: CHANNEL_INDEX,
            duration,
            start,
            is_final,
            speech_final,
            from_finalize,
            channel: Channel {
                alternatives: vec![Alternative {
                    transcript,
                    confidence: 1.0,
                    words,
                    languages: language.map(|l| vec![l.to_owned()]),
                }],
            },
            metadata: ResultsMetadata {
                request_id: request_id.to_owned(),
                model_info: model.info.clone(),
                model_uuid: model.uuid.clone(),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Metadata {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub transaction_key: &'static str,
    pub request_id: String,
    /// Of the audio bytes received.
    pub sha256: String,
    pub created: String,
    /// Seconds of audio received.
    pub duration: f64,
    pub channels: u32,
    pub models: Vec<String>,
    pub model_info: BTreeMap<String, ModelInfo>,
}

impl Metadata {
    pub fn new(
        model: &Model,
        request_id: &str,
        sha256: String,
        created: &str,
        duration: f64,
    ) -> Self {
        Self {
            kind: "Metadata",
            transaction_key: "deprecated",
            request_id: request_id.to_owned(),
            sha256,
            created: created.to_owned(),
            duration,
            channels: 1,
            models: vec![model.uuid.clone()],
            model_info: BTreeMap::from([(model.uuid.clone(), model.info.clone())]),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpeechStarted {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub channel: [u32; 1],
    pub timestamp: f64,
}

impl SpeechStarted {
    pub fn new(timestamp: f64) -> Self {
        Self {
            kind: "SpeechStarted",
            channel: [0],
            timestamp,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UtteranceEnd {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub channel: [u32; 2],
    pub last_word_end: f64,
}

impl UtteranceEnd {
    pub fn new(last_word_end: f64) -> Self {
        Self {
            kind: "UtteranceEnd",
            channel: CHANNEL_INDEX,
            last_word_end,
        }
    }
}

/// Non-fatal: the session carries on.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Error {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub variant: &'static str,
    pub description: String,
    /// The client's message that could not be parsed.
    pub message: String,
}

impl Error {
    pub fn schema(description: String, message: &str) -> Self {
        Self {
            kind: "Error",
            variant: "SchemaError",
            description,
            message: message.to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConfigureFailure {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub request_id: String,
    pub code: &'static str,
    pub description: &'static str,
}

impl ConfigureFailure {
    pub fn keyterms(request_id: &str) -> Self {
        Self {
            kind: "ConfigureFailure",
            request_id: request_id.to_owned(),
            code: "CONFIGURE_KEYTERMS_NOT_SUPPORTED",
            description: "this server does not take keyterms or feature changes mid-stream",
        }
    }
}

/// What a client sends as text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(tag = "type")]
pub enum Client {
    KeepAlive,
    Finalize,
    CloseStream,
    Configure,
}

impl Client {
    /// A text frame; other fields are ignored.
    pub fn parse(frame: &str) -> Result<Self, String> {
        serde_json::from_str(frame).map_err(|e| e.to_string())
    }
}

/// The body of a refused connect.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Refusal {
    pub err_code: &'static str,
    pub err_msg: String,
    pub request_id: String,
}

pub fn json(message: &impl Serialize) -> String {
    serde_json::to_string(message).expect("wire types serialize")
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::Value;

    use super::*;

    /// Per message type, the paths that must be present: what Deepgram's
    /// AsyncAPI (deepgram/deepgram-api-specs@1d3baf98, `ListenV1_*`) marks
    /// required, and what livekit-plugins-deepgram 1.8.10 indexes directly
    /// (`is_final`, `speech_final`, `metadata.request_id`).
    pub(crate) fn required(kind: &str) -> &'static [&'static str] {
        match kind {
            "Results" => &[
                "type",
                "channel_index",
                "duration",
                "start",
                "channel",
                "channel.alternatives",
                "channel.alternatives.0.transcript",
                "channel.alternatives.0.confidence",
                "channel.alternatives.0.words",
                "metadata",
                "metadata.request_id",
                "metadata.model_info.name",
                "metadata.model_info.version",
                "metadata.model_info.arch",
                "metadata.model_uuid",
                "is_final",
                "speech_final",
            ],
            "Metadata" => &[
                "type",
                "transaction_key",
                "request_id",
                "sha256",
                "created",
                "duration",
                "channels",
            ],
            "UtteranceEnd" => &["type", "channel", "last_word_end"],
            "SpeechStarted" => &["type", "channel", "timestamp"],
            "Error" => &["type", "variant", "description"],
            "ConfigureFailure" => &["type", "request_id", "code", "description"],
            other => panic!("no message type {other}"),
        }
    }

    const WORD: &[&str] = &["word", "start", "end", "confidence"];

    fn at<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
        path.split('.')
            .try_fold(v, |v, k| match k.parse::<usize>() {
                Ok(i) => v.get(i),
                Err(_) => v.get(k),
            })
    }

    /// A message as sent: its type's required paths, and every word's.
    pub(crate) fn check(frame: &str) -> Value {
        let v: Value = serde_json::from_str(frame).unwrap();
        let kind = v["type"].as_str().unwrap().to_owned();
        for path in required(&kind) {
            assert!(at(&v, path).is_some(), "{kind} has no {path}: {frame}");
        }
        if kind == "Results" {
            for w in v["channel"]["alternatives"][0]["words"].as_array().unwrap() {
                for k in WORD {
                    assert!(w.get(k).is_some(), "a word has no {k}: {frame}");
                }
            }
        }
        v
    }

    fn model() -> Model {
        Model {
            uuid: "00000000-0000-0000-0000-000000000001".into(),
            info: ModelInfo {
                name: "tiny".into(),
                version: "1".into(),
                arch: "voxasr".into(),
            },
        }
    }

    #[test]
    fn every_server_message_carries_what_the_spec_and_livekit_require() {
        let word = Word {
            word: "hello".into(),
            start: 0.085,
            end: 0.245,
            confidence: 1.0,
            punctuated_word: "Hello,".into(),
            language: None,
        };
        let r = Results::new(
            &model(),
            "req",
            0.0,
            0.5,
            true,
            false,
            true,
            "Hello,".into(),
            vec![word],
            None,
        );
        let v = check(&json(&r));
        assert_eq!(v["channel_index"], serde_json::json!([0, 1]));
        assert_eq!(v["from_finalize"], true);
        assert_eq!(
            v["channel"]["alternatives"][0]["words"][0]["punctuated_word"],
            "Hello,"
        );
        let m = check(&json(&Metadata::new(
            &model(),
            "req",
            "ab".into(),
            "2026-11-01T00:00:00Z",
            1.5,
        )));
        assert_eq!(m["model_info"][&model().uuid]["arch"], "voxasr");
        assert_eq!(m["channels"], 1);
        check(&json(&SpeechStarted::new(0.085)));
        check(&json(&UtteranceEnd::new(1.2)));
        let e = check(&json(&Error::schema("not JSON".into(), "hello")));
        assert_eq!(
            (e["variant"].as_str(), e["message"].as_str()),
            (Some("SchemaError"), Some("hello"))
        );
        let c = check(&json(&ConfigureFailure::keyterms("req")));
        assert_eq!(c["code"], "CONFIGURE_KEYTERMS_NOT_SUPPORTED");
    }

    #[test]
    fn client_frames_by_type_and_anything_else_refused() {
        for (frame, want) in [
            (r#"{"type":"KeepAlive"}"#, Client::KeepAlive),
            (r#"{"type":"Finalize"}"#, Client::Finalize),
            (r#"{"type": "CloseStream"}"#, Client::CloseStream),
            (
                r#"{"type":"Configure","keyterms":["VoxASR"]}"#,
                Client::Configure,
            ),
        ] {
            assert_eq!(Client::parse(frame), Ok(want), "{frame}");
        }
        for frame in [
            "",
            "KeepAlive",
            "{}",
            r#"{"type":"Close"}"#,
            r#"{"type":1}"#,
            "[]",
        ] {
            assert!(Client::parse(frame).is_err(), "{frame}");
        }
    }
}
