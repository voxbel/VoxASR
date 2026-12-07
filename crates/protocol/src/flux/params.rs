//! The query string of a `/v2/listen` connect.

use voxasr_audio::{Encoding, RATES};

use crate::deepgram::ParamError;

/// What a client may change with `Configure`; the connect sets them first.
#[derive(Debug, Clone, PartialEq)]
pub struct Thresholds {
    /// 0.3 to 0.9, at most `eot`; none sends no eager events.
    pub eager: Option<f64>,
    /// 0.5 to 1.0.
    pub eot: f64,
    /// 500 to 60,000.
    pub timeout_ms: u32,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            eager: None,
            eot: 0.7,
            timeout_ms: 5_000,
        }
    }
}

impl Thresholds {
    pub fn check(&self) -> Result<(), ParamError> {
        if !(0.5..=1.0).contains(&self.eot) {
            return Err(ParamError(format!(
                "eot_threshold {} is not between 0.5 and 1.0",
                self.eot
            )));
        }
        if let Some(eager) = self.eager {
            if !(0.3..=0.9).contains(&eager) {
                return Err(ParamError(format!(
                    "eager_eot_threshold {eager} is not between 0.3 and 0.9"
                )));
            }
            if eager > self.eot {
                return Err(ParamError(format!(
                    "eager_eot_threshold {eager} is above eot_threshold {}",
                    self.eot
                )));
            }
        }
        if !(500..=60_000).contains(&self.timeout_ms) {
            return Err(ParamError(format!(
                "eot_timeout_ms {} is not between 500 and 60000",
                self.timeout_ms
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    pub encoding: Encoding,
    pub sample_rate: u32,
    pub thresholds: Thresholds,
    /// As the client named it; any model is accepted.
    pub model: Option<String>,
    /// Accepted and kept for `ConfigureSuccess`; nothing biases toward them.
    pub keyterms: Vec<String>,
    /// `isolate=true`: the detector and Smart Turn hear the isolator's copy
    /// of the caller's audio.
    pub isolate: bool,
}

impl Params {
    /// Flux's parameters. `language_hint`, `redact`, `redact_usage`,
    /// `numerals`, `profanity_filter`, `tag`, `mip_opt_out` and anything
    /// unknown are accepted and ignored.
    pub fn parse(query: &str) -> Result<Self, ParamError> {
        let mut encoding = None;
        let mut sample_rate = None;
        let mut thresholds = Thresholds::default();
        let mut model = None;
        let mut keyterms = Vec::new();
        let mut isolate = false;
        for (key, value) in form_urlencoded::parse(query.as_bytes()) {
            match &*key {
                "encoding" => {
                    encoding = Some(match &*value {
                        "linear16" => Encoding::Linear16,
                        "mulaw" => Encoding::Mulaw,
                        "alaw" => Encoding::Alaw,
                        other => {
                            return Err(ParamError(format!(
                                "encoding {other:?} is not supported: linear16, mulaw or alaw"
                            )));
                        }
                    })
                }
                "sample_rate" => {
                    sample_rate = Some(value.parse::<u32>().map_err(|_| {
                        ParamError(format!("sample_rate {value:?} is not a whole number"))
                    })?)
                }
                "eot_threshold" => thresholds.eot = fraction(&key, &value)?,
                "eager_eot_threshold" => thresholds.eager = Some(fraction(&key, &value)?),
                "eot_timeout_ms" => {
                    thresholds.timeout_ms = value.parse().map_err(|_| {
                        ParamError(format!("eot_timeout_ms {value:?} is not a whole number"))
                    })?
                }
                "model" => model = Some(value.into_owned()),
                "keyterm" => keyterms.push(value.into_owned()),
                "isolate" => {
                    isolate = match &*value {
                        "true" => true,
                        "false" => false,
                        other => {
                            return Err(ParamError(format!(
                                "isolate {other:?} is not true or false"
                            )));
                        }
                    }
                }
                _ => {}
            }
        }
        let Some(encoding) = encoding else {
            return Err(ParamError(
                "encoding is required, with sample_rate: linear16, mulaw or alaw".into(),
            ));
        };
        let Some(sample_rate) = sample_rate else {
            return Err(ParamError("sample_rate is required with encoding".into()));
        };
        if !RATES.contains(&sample_rate) {
            return Err(ParamError(
                voxasr_audio::AudioError::Rate(sample_rate).to_string(),
            ));
        }
        thresholds.check()?;
        Ok(Self {
            encoding,
            sample_rate,
            thresholds,
            model,
            keyterms,
            isolate,
        })
    }
}

fn fraction(key: &str, value: &str) -> Result<f64, ParamError> {
    value
        .parse()
        .map_err(|_| ParamError(format!("{key} {value:?} is not a number")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = "encoding=linear16&sample_rate=16000";

    #[test]
    fn flux_defaults() {
        let p = Params::parse(BASE).unwrap();
        assert_eq!(p.thresholds, Thresholds::default());
        assert_eq!((p.thresholds.eot, p.thresholds.timeout_ms), (0.7, 5_000));
        assert_eq!(p.thresholds.eager, None);
    }

    #[test]
    fn the_thresholds_are_checked_at_the_connect() {
        for (q, ok) in [
            ("eot_threshold=0.5", true),
            ("eot_threshold=1.0", true),
            ("eot_threshold=0.49", false),
            ("eager_eot_threshold=0.3&eot_threshold=0.7", true),
            ("eager_eot_threshold=0.7&eot_threshold=0.7", true),
            ("eager_eot_threshold=0.8&eot_threshold=0.7", false),
            ("eager_eot_threshold=0.2", false),
            ("eot_timeout_ms=500", true),
            ("eot_timeout_ms=60000", true),
            ("eot_timeout_ms=499", false),
            ("eot_timeout_ms=60001", false),
            ("eot_threshold=high", false),
        ] {
            assert_eq!(Params::parse(&format!("{BASE}&{q}")).is_ok(), ok, "{q}");
        }
    }

    #[test]
    fn flux_extras_and_unknown_keys_are_ignored_and_keyterms_kept() {
        let p = Params::parse(&format!(
            "{BASE}&mip_opt_out=True&numerals=false&keyterm=refund&keyterm=order&tag=x&whatever=1"
        ))
        .unwrap();
        assert_eq!(p.keyterms, ["refund", "order"]);
    }

    #[test]
    fn isolate_is_true_or_false_and_off_unless_asked() {
        assert!(!Params::parse(BASE).unwrap().isolate);
        assert!(
            Params::parse(&format!("{BASE}&isolate=true"))
                .unwrap()
                .isolate
        );
        assert!(
            !Params::parse(&format!("{BASE}&isolate=false"))
                .unwrap()
                .isolate
        );
        let e = Params::parse(&format!("{BASE}&isolate=yes")).unwrap_err();
        assert!(e.0.contains("isolate"), "{}", e.0);
    }

    #[test]
    fn containers_opus_and_linear32_are_refused() {
        for e in ["opus", "ogg-opus", "linear32"] {
            assert!(
                Params::parse(&format!("encoding={e}&sample_rate=16000")).is_err(),
                "{e}"
            );
        }
        assert!(Params::parse("sample_rate=16000").is_err());
    }
}
