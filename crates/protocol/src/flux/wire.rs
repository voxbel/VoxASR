//! Flux's messages. Every server message carries the session's next
//! `sequence_id`, filled in when it is sent.

use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Word {
    pub word: String,
    pub confidence: f64,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TurnInfo {
    pub event: &'static str,
    pub turn_index: u32,
    pub audio_window_start: f64,
    pub audio_window_end: f64,
    pub transcript: String,
    pub words: Vec<Word>,
    pub end_of_turn_confidence: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger: Option<&'static str>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThresholdsOut {
    pub eager_eot_threshold: Option<f64>,
    pub eot_threshold: f64,
    pub eot_timeout_ms: u32,
}

/// What the server sends, without `type`, `request_id` and `sequence_id`.
#[derive(Debug, Clone, PartialEq)]
pub enum Server {
    Connected,
    TurnInfo(TurnInfo),
    ConfigureSuccess {
        thresholds: ThresholdsOut,
        keyterms: Vec<String>,
    },
    ConfigureFailure {
        code: &'static str,
        description: String,
    },
    Warning {
        code: &'static str,
        description: String,
    },
    /// Fatal; Flux's carries no `request_id`.
    Error {
        code: &'static str,
        description: String,
    },
}

impl Server {
    pub fn json(&self, request_id: &str, sequence_id: u32) -> String {
        let mut v = match self {
            Server::Connected => serde_json::json!({}),
            Server::TurnInfo(t) => serde_json::to_value(t).expect("serialises"),
            Server::ConfigureSuccess {
                thresholds,
                keyterms,
            } => serde_json::json!({ "thresholds": thresholds, "keyterms": keyterms }),
            Server::ConfigureFailure { code, description }
            | Server::Warning { code, description }
            | Server::Error { code, description } => {
                serde_json::json!({ "code": code, "description": description })
            }
        };
        let kind = match self {
            Server::Connected => "Connected",
            Server::TurnInfo(_) => "TurnInfo",
            Server::ConfigureSuccess { .. } => "ConfigureSuccess",
            Server::ConfigureFailure { .. } => "ConfigureFailure",
            Server::Warning { .. } => "Warning",
            Server::Error { .. } => "Error",
        };
        let o = v.as_object_mut().expect("an object");
        o.insert("type".into(), kind.into());
        if !matches!(self, Server::Error { .. }) {
            o.insert("request_id".into(), request_id.into());
        }
        o.insert("sequence_id".into(), sequence_id.into());
        v.to_string()
    }
}

/// A `Configure`'s changes; what it leaves out stays.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Configure {
    /// `Some(None)` would clear eager; Flux has no way to ask it, so only
    /// a value is taken.
    pub eager: Option<f64>,
    pub eot: Option<f64>,
    pub timeout_ms: Option<u32>,
    pub keyterms: Option<Vec<String>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Client {
    CloseStream,
    ForceEndTurn,
    KeepAlive,
    /// A `Configure`, or why its values cannot be taken.
    Configure(Result<Configure, String>),
}

impl Client {
    /// Err: not a message Flux knows.
    pub fn parse(frame: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(frame).map_err(|e| e.to_string())?;
        match v["type"].as_str() {
            Some("CloseStream") => Ok(Client::CloseStream),
            Some("ForceEndTurn") => Ok(Client::ForceEndTurn),
            Some("KeepAlive") => Ok(Client::KeepAlive),
            Some("Configure") => Ok(Client::Configure(configure(&v))),
            Some(other) => Err(format!("unknown message type {other:?}")),
            None => Err("no message type".into()),
        }
    }
}

fn configure(v: &Value) -> Result<Configure, String> {
    let mut c = Configure::default();
    if let Some(t) = v.get("thresholds") {
        let number = |key: &str| -> Result<Option<f64>, String> {
            match t.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => x
                    .as_f64()
                    .map(Some)
                    .ok_or_else(|| format!("{key} {x} is not a number")),
            }
        };
        c.eager = number("eager_eot_threshold")?;
        c.eot = number("eot_threshold")?;
        c.timeout_ms = match t.get("eot_timeout_ms") {
            None | Some(Value::Null) => None,
            Some(x) => Some(
                x.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| format!("eot_timeout_ms {x} is not a whole number"))?,
            ),
        };
    }
    if let Some(k) = v.get("keyterms") {
        let terms = k
            .as_array()
            .ok_or_else(|| format!("keyterms {k} is not a list"))?
            .iter()
            .map(|t| t.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| format!("keyterms {k} is not a list of strings"))?;
        if terms.len() > 100 {
            return Err(format!("{} keyterms, more than 100", terms.len()));
        }
        c.keyterms = Some(terms);
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_message_carries_its_type_and_sequence_id_and_only_error_lacks_the_request_id() {
        let error = Server::Error {
            code: "UNPARSABLE_CLIENT_MESSAGE",
            description: "x".into(),
        };
        let v: Value = serde_json::from_str(&error.json("r", 4)).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"type": "Error", "sequence_id": 4,
                "code": "UNPARSABLE_CLIENT_MESSAGE", "description": "x"})
        );
        let v: Value = serde_json::from_str(&Server::Connected.json("r", 0)).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"type": "Connected", "request_id": "r", "sequence_id": 0})
        );
    }

    #[test]
    fn a_trigger_goes_only_where_it_is_given() {
        let mut t = TurnInfo {
            event: "Update",
            turn_index: 0,
            audio_window_start: 0.0,
            audio_window_end: 0.25,
            transcript: String::new(),
            words: vec![],
            end_of_turn_confidence: 0.0,
            trigger: None,
        };
        let v: Value = serde_json::from_str(&Server::TurnInfo(t.clone()).json("r", 1)).unwrap();
        assert!(v.get("trigger").is_none(), "{v}");
        t.event = "EndOfTurn";
        t.trigger = Some("timeout");
        let v: Value = serde_json::from_str(&Server::TurnInfo(t).json("r", 2)).unwrap();
        assert_eq!(v["trigger"], "timeout");
    }

    #[test]
    fn client_messages() {
        assert_eq!(
            Client::parse(r#"{"type":"CloseStream"}"#),
            Ok(Client::CloseStream)
        );
        assert_eq!(
            Client::parse(r#"{"type":"ForceEndTurn"}"#),
            Ok(Client::ForceEndTurn)
        );
        assert_eq!(
            Client::parse(r#"{"type":"KeepAlive"}"#),
            Ok(Client::KeepAlive)
        );
        assert!(Client::parse(r#"{"type":"Finalize"}"#).is_err());
        assert!(Client::parse("not json").is_err());
        assert_eq!(
            Client::parse(
                r#"{"type":"Configure","thresholds":{"eot_threshold":0.8},"keyterms":[]}"#
            ),
            Ok(Client::Configure(Ok(Configure {
                eot: Some(0.8),
                keyterms: Some(vec![]),
                ..Configure::default()
            })))
        );
        assert!(matches!(
            Client::parse(r#"{"type":"Configure","thresholds":{"eot_threshold":"high"}}"#),
            Ok(Client::Configure(Err(_)))
        ));
    }
}
