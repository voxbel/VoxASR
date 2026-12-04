use voxasr_riva::asr::EndpointingConfig;

use super::*;

const ENGLISH: [u32; 4] = [80, 160, 560, 1120];

fn streaming(c: &StreamingRecognitionConfig) -> Result<Params, Invalid> {
    Params::streaming(c, &ENGLISH, Languages::default())
}

fn config(set: impl FnOnce(&mut RecognitionConfig)) -> StreamingRecognitionConfig {
    let mut c = RecognitionConfig {
        sample_rate_hertz: 16_000,
        ..Default::default()
    };
    set(&mut c);
    StreamingRecognitionConfig {
        config: Some(c),
        interim_results: true,
    }
}

fn refused(c: StreamingRecognitionConfig) -> Invalid {
    Params::streaming(&c, &ENGLISH, Languages::default()).expect_err("refused")
}

#[test]
fn each_unset_field_has_its_meaning() {
    let p = Params::streaming(&config(|_| {}), &ENGLISH, Languages::default()).unwrap();
    assert_eq!(
        p.audio,
        Some((Encoding::Linear16, 16_000)),
        "ENCODING_UNSPECIFIED is LINEAR_PCM"
    );
    assert_eq!(p.lookahead_ms, None, "no model: the server's default");
    assert_eq!(p.stop_ms, None, "no endpointing_config: unset");
    assert!(!p.word_times && !p.punctuation);
    assert!(p.interim_results);
    // An audio_channel_count of 0 is 1, and an empty language_code en-US: both taken.
    let p = streaming(&config(|c| {
        c.audio_channel_count = 0;
        c.language_code = String::new();
    }));
    assert!(p.is_ok(), "{p:?}");
    // stop_history unset (0) or Riva's -1: unset.
    for stop in [0, -1] {
        let p = streaming(&config(|c| {
            c.endpointing_config = Some(EndpointingConfig {
                stop_history: Some(stop),
                ..Default::default()
            });
        }))
        .unwrap();
        assert_eq!(p.stop_ms, None, "stop_history {stop}");
    }
}

#[test]
fn a_zero_rate_is_invalid_on_a_stream_and_left_to_the_header_on_a_file() {
    let why = refused(config(|c| c.sample_rate_hertz = 0));
    assert_eq!(why.field, "sample_rate_hertz", "{why}");
    let no_config = StreamingRecognitionConfig {
        config: None,
        interim_results: false,
    };
    assert_eq!(refused(no_config).field, "sample_rate_hertz");
    let file = Params::recognize(
        &RecognitionConfig::default(),
        &ENGLISH,
        Languages::default(),
    )
    .unwrap();
    assert_eq!(file.audio, None, "a WAV header gives it");
}

#[test]
fn an_encoding_rate_channel_count_or_language_not_taken_is_named() {
    for (set, field) in [
        (
            Box::new(|c: &mut RecognitionConfig| c.encoding = AudioEncoding::Flac.into())
                as Box<dyn Fn(&mut RecognitionConfig)>,
            "encoding",
        ),
        (
            Box::new(|c| c.encoding = AudioEncoding::Oggopus.into()),
            "encoding",
        ),
        (Box::new(|c| c.encoding = 99), "encoding"),
        (Box::new(|c| c.sample_rate_hertz = 44), "sample_rate_hertz"),
        (
            Box::new(|c| c.sample_rate_hertz = -16_000),
            "sample_rate_hertz",
        ),
        (
            Box::new(|c| c.audio_channel_count = 2),
            "audio_channel_count",
        ),
        (
            Box::new(|c| c.language_code = "de-DE".into()),
            "language_code",
        ),
    ] {
        let why = refused(config(|c| set(c)));
        assert_eq!(why.field, field, "{why}");
    }
}

#[test]
fn every_encoding_and_rate_taken_reads_as_the_audio() {
    for (encoding, want) in [
        (AudioEncoding::LinearPcm, Encoding::Linear16),
        (AudioEncoding::Mulaw, Encoding::Mulaw),
        (AudioEncoding::Alaw, Encoding::Alaw),
    ] {
        for rate in RATES {
            let p = streaming(&config(|c| {
                c.encoding = encoding.into();
                c.sample_rate_hertz = rate as i32;
                c.language_code = "EN-us".into();
                c.audio_channel_count = 1;
            }))
            .unwrap();
            assert_eq!(p.audio, Some((want, rate)));
        }
    }
}

#[test]
fn a_voxasr_model_picks_its_lookahead_and_any_other_name_the_default() {
    for ms in ENGLISH {
        let p = Params::streaming(
            &config(|c| c.model = format!("voxasr-{ms}")),
            &ENGLISH,
            Languages::default(),
        )
        .unwrap();
        assert_eq!(p.lookahead_ms, Some(ms));
    }
    for model in [
        "",
        "nemotron",
        "voxasr",
        "voxasr-100",
        "VOXASR-160",
        "voxasr-160ms",
    ] {
        let p = Params::streaming(
            &config(|c| c.model = model.into()),
            &ENGLISH,
            Languages::default(),
        )
        .unwrap();
        assert_eq!(p.lookahead_ms, None, "{model:?}");
    }
}

#[test]
fn the_flags_and_stop_history_are_read() {
    let p = streaming(&config(|c| {
        c.enable_word_time_offsets = true;
        c.enable_automatic_punctuation = true;
        c.endpointing_config = Some(EndpointingConfig {
            stop_history: Some(300),
            start_history: Some(50),
            ..Default::default()
        });
    }))
    .unwrap();
    assert!(p.word_times && p.punctuation);
    assert_eq!(p.stop_ms, Some(300));
    let quiet = StreamingRecognitionConfig {
        interim_results: false,
        ..config(|_| {})
    };
    assert!(
        !Params::streaming(&quiet, &ENGLISH, Languages::default())
            .unwrap()
            .interim_results
    );
}

/// A voxasr model names one of the server's set, or gets the default.
#[test]
fn a_voxasr_model_names_one_of_the_servers_set() {
    let set = [80, 320, 560];
    let at = |model: &str| {
        Params::streaming(
            &config(|c| c.model = model.into()),
            &set,
            Languages::default(),
        )
        .unwrap()
        .lookahead_ms
    };
    assert_eq!(at("voxasr-320"), Some(320));
    assert_eq!(at("voxasr-160"), None);
    assert_eq!(
        streaming(&config(|c| c.model = "voxasr-320".into()))
            .unwrap()
            .lookahead_ms,
        None
    );
}

/// With the release's prompts, `language_code` is looked up in its
/// dictionary, empty the server's, and auto's id is known.
#[test]
fn with_prompts_the_language_code_is_looked_up() {
    let prompts = crate::prompts_3_5();
    let languages = Languages {
        prompts: Some(&prompts),
    };
    let at = |code: &str| {
        Params::streaming(
            &config(|c| c.language_code = code.into()),
            &ENGLISH,
            languages,
        )
    };
    for (code, prompt) in [
        ("de-DE", Some(9)),
        ("de", Some(9)),
        ("ja", Some(10)),
        ("zh", Some(4)),
        ("auto", Some(101)),
        ("", None),
    ] {
        let p = at(code).unwrap();
        assert_eq!((p.prompt, p.auto), (prompt, Some(101)), "{code:?}");
    }
    let why = at("xx-YY").unwrap_err();
    assert_eq!(
        (why.field, why.message.as_str()),
        (
            "language_code",
            r#""xx-YY" is not a language this model serves"#
        )
    );
    let p = Params::recognize(
        &RecognitionConfig {
            language_code: "de-DE".into(),
            ..Default::default()
        },
        &ENGLISH,
        languages,
    )
    .unwrap();
    assert_eq!(p.prompt, Some(9), "Recognize too");
}

#[test]
fn without_prompts_only_en_us_or_empty_is_taken() {
    for code in ["", "en-US", "EN-us"] {
        let p = streaming(&config(|c| c.language_code = code.into())).unwrap();
        assert_eq!((p.prompt, p.auto), (None, None), "{code:?}");
    }
    assert_eq!(
        refused(config(|c| c.language_code = "de-DE".into())).field,
        "language_code"
    );
}
