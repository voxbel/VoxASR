//! The query string of a `/v1/listen` connect.

use voxasr_audio::{Encoding, RATES};
use voxasr_engine::prompts::Prompts;

/// `endpointing` unset or `true`.
pub const DEFAULT_ENDPOINTING_MS: u32 = crate::UNSET_STOP_MS;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Params {
    pub encoding: Encoding,
    pub sample_rate: u32,
    pub interim_results: bool,
    /// Silence that ends an utterance; `None` when `endpointing=false` or 0.
    pub endpointing_ms: Option<u32>,
    pub utterance_end_ms: Option<u32>,
    pub vad_events: bool,
    /// As the client named it; any model is accepted.
    pub model: Option<String>,
    /// `lookahead_ms` as the client sent it, checked by `lookahead_ms()`.
    pub asked_lookahead_ms: Option<u32>,
    /// `language` as the client sent it, looked up by `prompt()`.
    pub language: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ParamError(pub String);

impl Params {
    /// The parameters VoxASR honours; `punctuate`, `smart_format`,
    /// `detect_language` and anything unknown are accepted and ignored. The
    /// lookahead and the language are checked apart, by `lookahead_ms()`
    /// and `prompt()`.
    pub fn parse(query: &str) -> Result<Self, ParamError> {
        let mut encoding = None;
        let mut sample_rate = None;
        let mut p = Params {
            encoding: Encoding::Linear16,
            sample_rate: 0,
            interim_results: false,
            endpointing_ms: Some(DEFAULT_ENDPOINTING_MS),
            utterance_end_ms: None,
            vad_events: false,
            model: None,
            asked_lookahead_ms: None,
            language: None,
        };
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
                "sample_rate" => sample_rate = Some(number(&key, &value)?),
                "channels" => {
                    if number(&key, &value)? != 1 {
                        return Err(ParamError(format!(
                            "channels {value} is not supported: one channel only"
                        )));
                    }
                }
                "interim_results" => p.interim_results = boolean(&key, &value)?,
                "vad_events" => p.vad_events = boolean(&key, &value)?,
                "endpointing" => {
                    p.endpointing_ms = match &*value.to_ascii_lowercase() {
                        "false" => None,
                        "true" => Some(DEFAULT_ENDPOINTING_MS),
                        _ => Some(number(&key, &value)?).filter(|&ms| ms > 0),
                    }
                }
                "utterance_end_ms" => {
                    p.utterance_end_ms = Some(number(&key, &value)?).filter(|&ms| ms > 0)
                }
                "model" => p.model = Some(value.into_owned()),
                "language" => p.language = Some(value.into_owned()),
                "lookahead_ms" => {
                    p.asked_lookahead_ms =
                        Some(crate::lookahead_ms_value(&value).map_err(ParamError)?)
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
        p.encoding = encoding;
        p.sample_rate = sample_rate;
        Ok(p)
    }

    /// The lookahead `model=voxasr-<ms>` or `lookahead_ms` asks for among
    /// `lookaheads`, the server's; `None` leaves it to the server's default.
    pub fn lookahead_ms(&self, lookaheads: &[u32]) -> Result<Option<u32>, ParamError> {
        crate::lookahead(
            self.model.as_deref().and_then(crate::voxasr_ms),
            self.asked_lookahead_ms,
            lookaheads,
        )
        .map_err(ParamError)
    }
}

impl Params {
    /// The prompt `language` asks for in `prompts`, `multi` as `auto`;
    /// None leaves it to the server's, as a release without prompts does whatever is asked.
    pub fn prompt(&self, prompts: Option<&Prompts>) -> Result<Option<u32>, ParamError> {
        let Some(language) = &self.language else {
            return Ok(None);
        };
        let asked = if self.multi() { "auto" } else { language };
        crate::prompt(prompts, "language", asked).map_err(|_| {
            ParamError(format!(
                "language {language:?} is not a language this model serves"
            ))
        })
    }

    /// `language=multi`: the detected language goes on each final.
    pub fn multi(&self) -> bool {
        self.language.as_deref() == Some("multi")
    }
}

fn number(key: &str, value: &str) -> Result<u32, ParamError> {
    value
        .parse()
        .map_err(|_| ParamError(format!("{key} {value:?} is not a whole number")))
}

fn boolean(key: &str, value: &str) -> Result<bool, ParamError> {
    match &*value.to_ascii_lowercase() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(ParamError(format!("{key} {value:?} is not true or false"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGLISH: [u32; 4] = [80, 160, 560, 1120];

    fn ok(q: &str) -> Params {
        Params::parse(q).unwrap_or_else(|e| panic!("{q}: {e}"))
    }

    /// The lookahead `q` asks for among the English release's.
    fn at(q: &str) -> Result<Option<u32>, String> {
        ok(q).lookahead_ms(&ENGLISH).map_err(|e| e.0)
    }

    fn refused(q: &str) -> String {
        match Params::parse(q) {
            Ok(p) => panic!("{q} was accepted: {p:?}"),
            Err(e) => e.0,
        }
    }

    #[test]
    fn isolate_is_ignored_as_an_unknown_parameter() {
        let base = "encoding=linear16&sample_rate=16000";
        assert_eq!(ok(&format!("{base}&isolate=true")), ok(base));
        assert_eq!(ok(&format!("{base}&isolate=yes")), ok(base));
    }

    #[test]
    fn the_query_livekit_sends_is_read_and_its_extras_ignored() {
        // livekit-plugins-deepgram 1.8.10's stt.py: booleans lowercased, its
        // own parameters on every connect.
        let p = ok(
            "model=nova-3&punctuate=true&smart_format=false&no_delay=true&interim_results=true\
             &encoding=linear16&vad_events=true&sample_rate=48000&channels=1&endpointing=25\
             &filler_words=true&profanity_filter=false&numerals=false&mip_opt_out=false&language=en-US\
             &keyterm=VoxASR&utterance_end_ms=1000",
        );
        assert_eq!(
            p,
            Params {
                encoding: Encoding::Linear16,
                sample_rate: 48_000,
                interim_results: true,
                endpointing_ms: Some(25),
                utterance_end_ms: Some(1000),
                vad_events: true,
                model: Some("nova-3".into()),
                asked_lookahead_ms: None,
                language: Some("en-US".into()),
            }
        );
    }

    #[test]
    fn telephony_and_the_defaults() {
        let p = ok("encoding=mulaw&sample_rate=8000");
        assert_eq!(p.encoding, Encoding::Mulaw);
        assert_eq!(p.sample_rate, 8000);
        assert!(!p.interim_results && !p.vad_events);
        assert_eq!(p.endpointing_ms, Some(800));
        assert_eq!(p.utterance_end_ms, None);
        assert_eq!(
            ok("encoding=alaw&sample_rate=8000").encoding,
            Encoding::Alaw
        );
        for rate in RATES {
            assert_eq!(
                ok(&format!("encoding=linear16&sample_rate={rate}")).sample_rate,
                rate
            );
        }
    }

    #[test]
    fn endpointing_false_or_zero_turns_it_off() {
        for (v, want) in [
            ("false", None),
            ("False", None),
            ("0", None),
            ("true", Some(800)),
            ("300", Some(300)),
        ] {
            let p = ok(&format!(
                "encoding=linear16&sample_rate=16000&endpointing={v}"
            ));
            assert_eq!(p.endpointing_ms, want, "{v}");
        }
        let p = ok("encoding=linear16&sample_rate=16000&utterance_end_ms=0");
        assert_eq!(p.utterance_end_ms, None);
    }

    #[test]
    fn what_cannot_be_served_is_refused_with_the_reason() {
        assert!(refused("sample_rate=16000").contains("encoding is required"));
        assert!(refused("encoding=linear16").contains("sample_rate is required"));
        assert!(refused("encoding=opus&sample_rate=48000").contains("\"opus\""));
        for rate in ["7999", "96000", "44000"] {
            let why = refused(&format!("encoding=linear16&sample_rate={rate}"));
            assert!(why.contains(rate) && why.contains("48000 Hz"), "{why}");
        }
        assert!(refused("encoding=linear16&sample_rate=16000&channels=2").contains("one channel"));
        assert!(refused("encoding=linear16&sample_rate=16000&channels=0").contains("one channel"));
        for q in [
            "encoding=linear16&sample_rate=16k",
            "encoding=linear16&sample_rate=-1",
            "encoding=linear16&sample_rate=16000&channels=one",
            "encoding=linear16&sample_rate=16000&endpointing=soon",
            "encoding=linear16&sample_rate=16000&utterance_end_ms=1.5",
            "encoding=linear16&sample_rate=16000&interim_results=yes",
            "encoding=linear16&sample_rate=16000&vad_events=1",
        ] {
            refused(q);
        }
    }

    #[test]
    fn a_voxasr_model_or_lookahead_ms_picks_the_lookahead() {
        let q = |extra: &str| format!("encoding=linear16&sample_rate=16000&{extra}");
        for ms in ENGLISH {
            assert_eq!(at(&q(&format!("model=voxasr-{ms}"))).unwrap(), Some(ms));
            assert_eq!(at(&q(&format!("lookahead_ms={ms}"))).unwrap(), Some(ms));
            let both = format!("model=voxasr-{ms}&lookahead_ms={ms}");
            assert_eq!(at(&q(&both)).unwrap(), Some(ms));
        }
        // Any other model name leaves the choice to the server.
        for model in [
            "nova-3",
            "voxasr",
            "voxasr-100",
            "VOXASR-160",
            "voxasr-160ms",
        ] {
            assert_eq!(at(&q(&format!("model={model}"))).unwrap(), None, "{model}");
        }
        assert_eq!(at(&q("")).unwrap(), None);
        for bad in ["lookahead_ms=100", "lookahead_ms=0"] {
            // The query reads; the lookahead is refused once checked.
            assert!(at(&q(bad)).unwrap_err().contains("lookahead_ms"), "{bad}");
        }
        assert_eq!(
            refused(&q("lookahead_ms=fast")),
            "lookahead_ms \"fast\" is not a number of ms"
        );
        let why = at(&q("model=voxasr-160&lookahead_ms=560")).unwrap_err();
        assert!(why.contains("voxasr-160") && why.contains("560"), "{why}");
    }

    /// The server's set, not a fixed four: 320 ms where it holds it, and
    /// 160 ms refused where it does not.
    #[test]
    fn the_lookahead_is_one_of_the_servers_set() {
        let q = |extra: &str| format!("encoding=linear16&sample_rate=16000&{extra}");
        let set = [80, 320, 560];
        let p = |extra: &str| ok(&q(extra)).lookahead_ms(&set);
        assert_eq!(p("lookahead_ms=320"), Ok(Some(320)));
        assert_eq!(p("model=voxasr-320"), Ok(Some(320)));
        assert_eq!(p("model=voxasr-160&lookahead_ms=560"), Ok(Some(560)));
        assert_eq!(
            p("model=voxasr-320&lookahead_ms=560"),
            Err(ParamError(
                "model voxasr-320 and lookahead_ms 560 ask for different lookaheads".into()
            ))
        );
        assert_eq!(
            p("model=voxasr-160"),
            Ok(None),
            "another model gets the default"
        );
        assert_eq!(
            p("lookahead_ms=160"),
            Err(ParamError(
                "lookahead_ms 160 is not one of 80, 320 or 560".into()
            ))
        );
        assert_eq!(
            at(&q("lookahead_ms=320")),
            Err("lookahead_ms 320 is not one of 80, 160, 560 or 1120".into())
        );
    }

    /// `language` through the release's dictionary: a locale, a bare code, `ja` and `zh` as bare
    /// languages held only in locales,
    /// and `multi` as `auto`; none takes the server's.
    #[test]
    fn the_language_is_looked_up_in_the_releases_dictionary() {
        let prompts = crate::prompts_3_5();
        let q = |extra: &str| ok(&format!("encoding=linear16&sample_rate=16000&{extra}"));
        for (language, want) in [
            ("de-DE", 9),
            ("de", 9),
            ("DE-de", 9),
            ("en-US", 0),
            ("ja", 10),
            ("zh", 4),
            ("multi", 101),
        ] {
            let p = q(&format!("language={language}"));
            assert_eq!(p.prompt(Some(&prompts)), Ok(Some(want)), "{language}");
            assert_eq!(p.multi(), language == "multi", "{language}");
        }
        assert_eq!(q("").prompt(Some(&prompts)), Ok(None));
        assert!(!q("").multi());
    }

    #[test]
    fn a_language_the_dictionary_lacks_is_refused_naming_language() {
        let prompts = crate::prompts_3_5();
        let p = ok("encoding=linear16&sample_rate=16000&language=xx-YY");
        assert_eq!(
            p.prompt(Some(&prompts)),
            Err(ParamError(
                "language \"xx-YY\" is not a language this model serves".into()
            ))
        );
    }

    /// On a release without prompts any language is accepted and ignored,
    /// as before.
    #[test]
    fn without_prompts_any_language_is_ignored() {
        for language in ["en-US", "xx-YY", "multi"] {
            let p = ok(&format!(
                "encoding=linear16&sample_rate=16000&language={language}"
            ));
            assert_eq!(p.prompt(None), Ok(None), "{language}");
        }
    }

    #[test]
    fn values_are_percent_decoded() {
        let p = ok("encoding=linear16&sample_rate=16000&model=general%2Dnova+3");
        assert_eq!(p.model.as_deref(), Some("general-nova 3"));
    }
}
