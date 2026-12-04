use serde_json::json;

use super::*;

fn ga(update: Value) -> Result<Config, Invalid> {
    let mut c = Config::default();
    c.update_ga(&update).map(|()| c)
}

fn beta(update: Value) -> Result<Config, Invalid> {
    let mut c = Config::default();
    c.update_beta(&update).map(|()| c)
}

/// LiveKit 1.8.10's session.update for a server-VAD model (lkp/stt.py:146-184).
fn livekit() -> Value {
    json!({"type": "transcription", "audio": {"input": {
        "format": {"rate": 24000, "type": "audio/pcm"},
        "transcription": {"model": "gpt-4o-mini-transcribe", "language": "en"},
        "turn_detection": {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 600,
                           "silence_duration_ms": 350}}}})
}

#[test]
fn a_session_starts_as_24_khz_pcm_with_server_vad() {
    let c = Config::default();
    assert_eq!(
        (c.encoding, c.rate, c.turns()),
        (
            Encoding::Linear16,
            24_000,
            Turns::Server { silence_ms: None }
        )
    );
    assert_eq!(c.stop_ms(320), Some(800));
    assert_eq!(
        c.ga_session()["audio"]["input"]["turn_detection"]["type"],
        "server_vad"
    );
}

#[test]
fn the_models_openai_runs_without_turn_detection_default_to_client_commits() {
    // LiveKit omits turn_detection for these and commits itself (lkp/stt.py:171-173).
    for model in [
        "gpt-realtime-whisper",
        "gpt-live-transcribe",
        "gpt-live-transcribe-2026",
    ] {
        let c = ga(json!({"audio": {"input": {"transcription": {"model": model}}}})).unwrap();
        assert_eq!(c.turns(), Turns::Off, "{model}");
    }
    let c = Config::for_model(Some("gpt-realtime-whisper".into()));
    assert_eq!(
        c.turns(),
        Turns::Off,
        "the query's model sets the default too"
    );
    let c = ga(json!({"audio": {"input": {"transcription": {"model": "voxasr-160"}}}})).unwrap();
    assert_eq!(c.turns(), Turns::Server { silence_ms: None });
}

#[test]
fn turn_detection_set_explicitly_outlasts_a_change_of_model() {
    let mut c = ga(json!({"audio": {"input": {"turn_detection": {"type": "server_vad", "silence_duration_ms": 700}}}})).unwrap();
    c.update_ga(&json!({"audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}}}))
        .unwrap();
    assert_eq!(
        c.turns(),
        Turns::Server {
            silence_ms: Some(700)
        }
    );
    let mut c = ga(json!({"audio": {"input": {"turn_detection": null}}})).unwrap();
    c.update_ga(&json!({"audio": {"input": {"transcription": {"model": "voxasr-160"}}}}))
        .unwrap();
    assert_eq!(c.turns(), Turns::Off);
}

#[test]
fn livekits_update_takes_its_format_model_and_server_vad() {
    let c = ga(livekit()).unwrap();
    assert_eq!((c.encoding, c.rate), (Encoding::Linear16, 24_000));
    assert_eq!(c.model.as_deref(), Some("gpt-4o-mini-transcribe"));
    assert_eq!(
        c.turns(),
        Turns::Server {
            silence_ms: Some(350)
        }
    );
    let s = c.ga_session();
    assert_eq!(s["type"], "transcription");
    assert_eq!(
        s["audio"]["input"]["format"],
        json!({"type": "audio/pcm", "rate": 24000})
    );
    assert_eq!(
        s["audio"]["input"]["transcription"],
        json!({"model": "gpt-4o-mini-transcribe", "language": "en"})
    );
    assert_eq!(s["audio"]["input"]["turn_detection"]["type"], "server_vad");
    assert_eq!(
        s["audio"]["input"]["turn_detection"]["silence_duration_ms"],
        350
    );
}

#[test]
fn pipecats_update_turns_detection_off() {
    // pipecat-ai 1.15.0, pc/services/openai/stt.py:620-667.
    let mut c = ga(livekit()).unwrap();
    c.update_ga(&json!({"type": "transcription", "audio": {"input": {
        "format": {"type": "audio/pcm", "rate": 24000},
        "transcription": {"model": "gpt-realtime-whisper", "language": "en"},
        "turn_detection": null}}}))
        .unwrap();
    assert_eq!(c.turns(), Turns::Off);
    assert_eq!(
        c.ga_session()["audio"]["input"]["turn_detection"],
        Value::Null
    );
}

#[test]
fn only_the_fields_an_update_names_change() {
    let mut c = ga(livekit()).unwrap();
    c.update_ga(&json!({"audio": {"input": {"format": {"type": "audio/pcmu"}}}}))
        .unwrap();
    assert_eq!((c.encoding, c.rate), (Encoding::Mulaw, 8_000));
    assert_eq!(
        c.turns(),
        Turns::Server {
            silence_ms: Some(350)
        }
    );
    assert_eq!(c.model.as_deref(), Some("gpt-4o-mini-transcribe"));
}

#[test]
fn each_ga_format_and_g711_with_a_rate() {
    for (format, want) in [
        (json!({"type": "audio/pcm"}), (Encoding::Linear16, 24_000)),
        (
            json!({"type": "audio/pcm", "rate": 24000}),
            (Encoding::Linear16, 24_000),
        ),
        (json!({"type": "audio/pcmu"}), (Encoding::Mulaw, 8_000)),
        (json!({"type": "audio/pcma"}), (Encoding::Alaw, 8_000)),
        (
            json!({"type": "audio/pcmu", "rate": 8000}),
            (Encoding::Mulaw, 8_000),
        ),
    ] {
        let c = ga(json!({"audio": {"input": {"format": format}}})).unwrap();
        assert_eq!((c.encoding, c.rate), want, "{format}");
        assert_eq!(
            c.ga_session()["audio"]["input"]["format"]["type"],
            format["type"]
        );
    }
}

#[test]
fn another_format_or_pcm_rate_is_refused_and_changes_nothing() {
    for (format, param) in [
        (
            json!({"type": "audio/opus"}),
            "session.audio.input.format.type",
        ),
        (json!({"rate": 24000}), "session.audio.input.format.type"),
        (
            json!({"type": "audio/pcm", "rate": 16000}),
            "session.audio.input.format.rate",
        ),
    ] {
        let mut c = ga(livekit()).unwrap();
        let before = c.clone();
        let e = c
            .update_ga(&json!({"audio": {"input": {"format": format, "turn_detection": null}}}))
            .unwrap_err();
        assert_eq!(e.param, param, "{format}");
        assert_eq!(c, before, "{format}: a refused update changes nothing");
    }
}

#[test]
fn beta_formats_and_a_stated_pcm16_rate() {
    for (session, want) in [
        (
            json!({"input_audio_format": "pcm16"}),
            (Encoding::Linear16, 24_000),
        ),
        (
            json!({"input_audio_format": "pcm16", "input_audio_params": {"sample_rate_hz": 16000}}),
            (Encoding::Linear16, 16_000),
        ),
        (
            json!({"input_audio_params": {"sample_rate_hz": 8000}}),
            (Encoding::Linear16, 8_000),
        ),
        (
            json!({"input_audio_format": "g711_ulaw"}),
            (Encoding::Mulaw, 8_000),
        ),
        (
            json!({"input_audio_format": "g711_alaw"}),
            (Encoding::Alaw, 8_000),
        ),
    ] {
        let c = beta(session.clone()).unwrap();
        assert_eq!((c.encoding, c.rate), want, "{session}");
    }
    let c = beta(
        json!({"input_audio_format": "pcm16", "input_audio_params": {"sample_rate_hz": 16000}}),
    )
    .unwrap();
    assert_eq!(c.beta_session()["input_audio_format"], "pcm16");
    assert_eq!(
        c.beta_session()["input_audio_params"]["sample_rate_hz"],
        16000
    );
}

#[test]
fn a_beta_format_or_rate_outside_the_lists_is_refused() {
    let e = beta(json!({"input_audio_format": "opus"})).unwrap_err();
    assert_eq!(e.param, "session.input_audio_format");
    let e = beta(json!({"input_audio_params": {"sample_rate_hz": 12345}})).unwrap_err();
    assert_eq!(e.param, "session.input_audio_params.sample_rate_hz");
}

#[test]
fn beta_takes_transcription_and_turn_detection_at_the_top() {
    let c = beta(json!({
        "input_audio_transcription": {"model": "parakeet", "language": "en-US"},
        "turn_detection": {"type": "server_vad", "silence_duration_ms": 700}}))
    .unwrap();
    assert_eq!(c.model.as_deref(), Some("parakeet"));
    assert_eq!(
        c.turns(),
        Turns::Server {
            silence_ms: Some(700)
        }
    );
    let s = c.beta_session();
    assert_eq!(
        s["input_audio_transcription"],
        json!({"model": "parakeet", "language": "en-US"})
    );
    assert_eq!(
        s["turn_detection"],
        json!({"type": "server_vad", "silence_duration_ms": 700})
    );
}

#[test]
fn server_vad_maps_its_silence_to_stop_ms_raised_to_the_floor() {
    let silence = |ms: Option<u64>| {
        let mut t = json!({"type": "server_vad"});
        if let Some(ms) = ms {
            t["silence_duration_ms"] = ms.into();
        }
        ga(json!({"audio": {"input": {"turn_detection": t}}})).unwrap()
    };
    assert_eq!(silence(Some(700)).stop_ms(320), Some(700));
    assert_eq!(silence(Some(200)).stop_ms(320), Some(320));
    assert_eq!(silence(None).stop_ms(320), Some(800));
    assert_eq!(silence(None).stop_ms(640), Some(800));
    assert_eq!(silence(None).stop_ms(960), Some(960));
}

#[test]
fn semantic_vad_is_the_default_endpointer_and_null_is_off() {
    let c = ga(json!({"audio": {"input": {"turn_detection": {"type": "semantic_vad", "eagerness": "low"}}}})).unwrap();
    assert_eq!(c.turns(), Turns::Semantic);
    assert_eq!(c.stop_ms(320), Some(800));
    assert_eq!(c.stop_ms(960), Some(960), "a floor above 800 raises it");
    let e =
        ga(json!({"audio": {"input": {"turn_detection": {"type": "push_to_talk"}}}})).unwrap_err();
    assert_eq!(e.param, "session.audio.input.turn_detection.type");
}

#[test]
fn fields_voxasr_does_not_use_are_accepted_and_echoed() {
    // LiveKit's gpt-transcribe models send keywords and languages (lkp/stt.py:153-159).
    let c = ga(json!({"include": ["item.input_audio_transcription.logprobs"], "audio": {"input": {
        "transcription": {"model": "gpt-transcribe", "keywords": [], "languages": ["en"], "prompt": "names"},
        "noise_reduction": {"type": "near_field"}}}}))
    .unwrap();
    let s = c.ga_session();
    assert_eq!(
        s["include"],
        json!(["item.input_audio_transcription.logprobs"])
    );
    assert_eq!(
        s["audio"]["input"]["noise_reduction"],
        json!({"type": "near_field"})
    );
    assert_eq!(s["audio"]["input"]["transcription"]["prompt"], "names");
}

#[test]
fn a_stated_beta_rate_holds_until_the_format_is_named_again() {
    let mut c = beta(
        json!({"input_audio_format": "pcm16", "input_audio_params": {"sample_rate_hz": 16000}}),
    )
    .unwrap();
    c.update_beta(&json!({"turn_detection": null})).unwrap();
    assert_eq!(
        c.rate, 16_000,
        "an update without format or rate keeps the rate"
    );
    c.update_beta(&json!({"input_audio_format": "pcm16"}))
        .unwrap();
    assert_eq!(c.rate, 24_000, "pcm16 named without a rate is 24 kHz");
}

fn prompted() -> Config {
    let mut c = Config::default();
    c.set_prompts(Some(Arc::new(crate::prompts_3_5())));
    c
}

fn ga_language(transcription: Value) -> Value {
    json!({"audio": {"input": {"transcription": transcription}}})
}

/// The transcription's `language` in either dialect, or `languages` with one
/// code, through the release's dictionary; several `languages` are `auto`.
#[test]
fn the_language_in_either_dialect_or_languages_is_looked_up() {
    for (transcription, want) in [
        (json!({"language": "de"}), 9),
        (json!({"language": "de-DE"}), 9),
        (json!({"language": "ja"}), 10),
        (json!({"language": "zh"}), 4),
        (json!({"languages": ["ja"]}), 10),
        (json!({"languages": ["de", "ja"]}), 101),
        (json!({"language": "de", "languages": ["ja"]}), 10),
    ] {
        let mut c = prompted();
        c.update_ga(&ga_language(transcription.clone())).unwrap();
        assert_eq!(c.language_prompt(), Some(want), "GA {transcription}");
        let mut c = prompted();
        c.update_beta(&json!({"input_audio_transcription": transcription}))
            .unwrap();
        assert_eq!(c.language_prompt(), Some(want), "beta {transcription}");
    }
    let mut c = prompted();
    assert_eq!(c.language_prompt(), None, "none asked");
    c.update_ga(&ga_language(json!({"language": "de"})))
        .unwrap();
    c.update_ga(&ga_language(json!({"model": "gpt-4o-transcribe"})))
        .unwrap();
    assert_eq!(
        c.language_prompt(),
        Some(9),
        "an update without it keeps it"
    );
    c.update_ga(&ga_language(json!({"language": null})))
        .unwrap();
    assert_eq!(c.language_prompt(), None, "null is the server's again");
}

/// A code the dictionary lacks is refused naming the field's path, and the
/// update changes nothing.
#[test]
fn a_language_the_dictionary_lacks_is_refused_and_changes_nothing() {
    let mut c = prompted();
    c.update_ga(&ga_language(json!({"language": "de"})))
        .unwrap();
    let before = c.clone();
    for (update, param) in [
        (
            json!({"audio": {"input": {"format": {"type": "audio/pcmu"},
                "transcription": {"language": "xx"}}}}),
            "session.audio.input.transcription.language",
        ),
        (
            ga_language(json!({"languages": ["de", "xx"]})),
            "session.audio.input.transcription.languages",
        ),
        (
            ga_language(json!({"languages": "de"})),
            "session.audio.input.transcription.languages",
        ),
        (
            ga_language(json!({"language": 9})),
            "session.audio.input.transcription.language",
        ),
    ] {
        let e = c.update_ga(&update).unwrap_err();
        assert_eq!(e.param, param, "{update}");
        assert_eq!(c, before, "{update}");
    }
    let e = c
        .update_beta(&json!({"input_audio_transcription": {"language": "xx"}}))
        .unwrap_err();
    assert_eq!(
        (e.param.as_str(), e.message.as_str()),
        (
            "session.input_audio_transcription.language",
            r#"language "xx" is not a language this model serves"#
        )
    );
}

/// On a release without prompts any language is taken, echoed and unused.
#[test]
fn without_prompts_a_language_is_echoed_and_unused() {
    let c = ga(ga_language(
        json!({"language": "xx", "languages": ["yy", "zz"]}),
    ))
    .unwrap();
    assert_eq!(c.language_prompt(), None);
    let t = &c.ga_session()["audio"]["input"]["transcription"];
    assert_eq!(
        (&t["language"], &t["languages"]),
        (&json!("xx"), &json!(["yy", "zz"]))
    );
    let mut c = prompted();
    c.update_ga(&ga_language(json!({"languages": ["de", "ja"]})))
        .unwrap();
    assert_eq!(
        c.ga_session()["audio"]["input"]["transcription"]["languages"],
        json!(["de", "ja"]),
        "echoed as given with prompts too"
    );
}
