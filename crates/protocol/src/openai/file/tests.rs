use serde_json::{Value, json};
use voxasr_engine::engine::Token;
use voxasr_engine::framing::Framing;
use voxasr_engine::text::Text;

use super::*;

const HELLO: i32 = 1;
const COMMA: i32 = 2;
const WOR: i32 = 3;
const LD: i32 = 4;
const IT: i32 = 6;

fn setup() -> Setup {
    let pieces = [
        "<unk>",
        "\u{2581}Hello",
        ",",
        "\u{2581}wor",
        "ld",
        ".",
        "\u{2581}It",
    ];
    Setup {
        text: Arc::new(
            Text::new(
                pieces.iter().map(|s| s.to_string()).collect(),
                &[".".into(), ",".into()],
            )
            .unwrap(),
        ),
        // Encoder frame j from 85 + 80 j ms to 165 + 80 j ms.
        timeline: Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160),
        floor_ms: 320,
    }
}

fn request(fields: &[(&str, &str)]) -> Result<Request, Invalid> {
    let mut r = Request::default();
    for (k, v) in fields {
        r.field(k, v)?;
    }
    Ok(r)
}

/// `r`'s language on a release without prompts.
fn plain(r: &Request) -> Language {
    r.language(None, None).unwrap()
}

fn toks(t: &[(i32, usize)]) -> Vec<Token> {
    t.iter().map(|&(id, frame)| Token { id, frame }).collect()
}

/// "Hello, world" on frames 1 to 3, then "It" on frame 9, 400 ms later.
fn tokens() -> Vec<Token> {
    toks(&[(HELLO, 1), (COMMA, 1), (WOR, 3), (LD, 3), (IT, 9)])
}

#[test]
fn the_fields_clients_send_are_taken_and_the_rest_ignored() {
    let r = request(&[
        ("model", "gpt-4o-mini-transcribe"),
        ("language", "en"),
        ("prompt", "names"),
        ("temperature", "0.0"),
        ("include[]", "logprobs"),
        ("keywords[]", "VoxASR"),
        ("chunking_strategy", "auto"),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("stream", "false"),
    ])
    .unwrap();
    assert_eq!(r.format, Format::VerboseJson);
    assert!(r.words && !r.stream);
    assert_eq!(r.language.as_deref(), Some("en"));
    assert_eq!(r.model.as_deref(), Some("gpt-4o-mini-transcribe"));
    assert_eq!(
        request(&[]).unwrap().format,
        Format::Json,
        "LiveKit sends json, Pipecat nothing"
    );
    assert!(request(&[("stream", "true")]).unwrap().stream);
}

#[test]
fn a_format_or_value_it_cannot_give_is_refused_naming_the_field() {
    for (k, v) in [
        ("response_format", "srt"),
        ("response_format", "diarized_json"),
        ("stream", "maybe"),
        ("timestamp_granularities[]", "phoneme"),
    ] {
        let e = request(&[(k, v)]).unwrap_err();
        assert_eq!(e.param, k.trim_end_matches("[]"), "{k}={v}");
    }
}

#[test]
fn json_is_the_text_and_the_audios_length() {
    let (kind, body) = setup().body(
        &request(&[]).unwrap(),
        &Heard {
            tokens: &tokens(),
            text: "Hello, world. It",
            language: None,
            prompt: None,
        },
        2.5,
        &plain(&request(&[]).unwrap()),
    );
    assert_eq!(kind, "application/json");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v,
        json!({"text": "Hello, world. It", "usage": {"type": "duration", "seconds": 2.5}})
    );
}

#[test]
fn text_is_the_text_alone() {
    let (kind, body) = setup().body(
        &request(&[("response_format", "text")]).unwrap(),
        &Heard {
            tokens: &tokens(),
            text: "Hello, world. It",
            language: None,
            prompt: None,
        },
        2.5,
        &plain(&request(&[("response_format", "text")]).unwrap()),
    );
    assert!(kind.starts_with("text/plain"));
    assert_eq!(body, "Hello, world. It");
}

#[test]
fn verbose_json_cuts_segments_where_words_are_a_floor_apart() {
    let r = request(&[("response_format", "verbose_json")]).unwrap();
    let (_, body) = setup().body(
        &r,
        &Heard {
            tokens: &tokens(),
            text: "Hello, world. It",
            language: None,
            prompt: None,
        },
        2.5,
        &plain(&r),
    );
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (
            v["duration"].as_f64(),
            v["language"].as_str(),
            v["text"].as_str()
        ),
        (Some(2.5), Some("en"), Some("Hello, world. It"))
    );
    let segs = v["segments"].as_array().unwrap();
    assert_eq!(segs.len(), 2, "{v}");
    assert_eq!(segs[0]["text"], "Hello, world");
    assert_eq!(
        (segs[0]["start"].as_f64(), segs[0]["end"].as_f64()),
        (Some(0.165), Some(0.405))
    );
    assert_eq!(segs[0]["tokens"], json!([HELLO, COMMA, WOR, LD]));
    assert_eq!(segs[1]["text"], "It");
    assert_eq!(
        (segs[1]["id"].as_u64(), segs[1]["start"].as_f64()),
        (Some(1), Some(0.805))
    );
    for key in [
        "seek",
        "temperature",
        "avg_logprob",
        "compression_ratio",
        "no_speech_prob",
    ] {
        assert!(segs[0].get(key).is_some(), "{key}");
    }
    assert!(v.get("words").is_none(), "words only when asked for");
}

#[test]
fn verbose_json_never_splits_a_word_and_takes_the_requests_language() {
    // "wor" and "ld" are one word however far apart their frames are.
    let t = toks(&[(HELLO, 1), (WOR, 3), (LD, 12)]);
    let r = request(&[("response_format", "verbose_json"), ("language", "de")]).unwrap();
    let v: Value = serde_json::from_str(
        &setup()
            .body(
                &r,
                &Heard {
                    tokens: &t,
                    text: "Hello world",
                    language: None,
                    prompt: None,
                },
                1.0,
                &plain(&r),
            )
            .1,
    )
    .unwrap();
    assert_eq!(v["segments"].as_array().unwrap().len(), 1, "{v}");
    assert_eq!(v["language"], "de");
}

#[test]
fn words_come_from_token_frames_when_asked_for() {
    let r = request(&[
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
    ])
    .unwrap();
    let v: Value = serde_json::from_str(
        &setup()
            .body(
                &r,
                &Heard {
                    tokens: &tokens(),
                    text: "Hello, world. It",
                    language: None,
                    prompt: None,
                },
                2.5,
                &plain(&r),
            )
            .1,
    )
    .unwrap();
    let words = v["words"].as_array().unwrap();
    let got: Vec<(&str, f64, f64)> = words
        .iter()
        .map(|w| {
            (
                w["word"].as_str().unwrap(),
                w["start"].as_f64().unwrap(),
                w["end"].as_f64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("Hello", 0.165, 0.245),
            ("world", 0.325, 0.405),
            ("It", 0.805, 0.885)
        ]
    );
}

#[test]
fn a_mark_after_a_word_changes_nothing_of_its_times() {
    let r = request(&[
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
    ])
    .unwrap();
    let t = toks(&[(HELLO, 1), (COMMA, 3), (WOR, 5), (LD, 6), (5, 9)]);
    let v: Value = serde_json::from_str(
        &setup()
            .body(
                &r,
                &Heard {
                    tokens: &t,
                    text: "Hello, world.",
                    language: None,
                    prompt: None,
                },
                1.0,
                &plain(&r),
            )
            .1,
    )
    .unwrap();
    let got: Vec<(&str, f64, f64)> = v["words"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| {
            (
                w["word"].as_str().unwrap(),
                w["start"].as_f64().unwrap(),
                w["end"].as_f64().unwrap(),
            )
        })
        .collect();
    assert_eq!(got, [("Hello", 0.165, 0.245), ("world", 0.485, 0.645)]);
}

#[test]
fn sse_blocks_are_data_lines_of_json_then_done() {
    assert_eq!(
        delta(" Hello"),
        "data: {\"delta\":\" Hello\",\"type\":\"transcript.text.delta\"}\n\n"
    );
    let d: Value =
        serde_json::from_str(done("Hello").strip_prefix("data: ").unwrap().trim()).unwrap();
    assert_eq!(d, json!({"type": "transcript.text.done", "text": "Hello"}));
    assert_eq!(DONE, "data: [DONE]\n\n");
    let e: Value = serde_json::from_str(
        stream_error("the engine stopped")
            .strip_prefix("data: ")
            .unwrap()
            .trim(),
    )
    .unwrap();
    assert_eq!(e["error"]["message"], "the engine stopped");
}

#[test]
fn a_gap_of_exactly_the_floor_starts_a_segment() {
    // "Hello" ends at 245 ms, "It" starts at 565 ms: 320 ms, the floor.
    let t = toks(&[(HELLO, 1), (IT, 6)]);
    let r = request(&[("response_format", "verbose_json")]).unwrap();
    let v: Value = serde_json::from_str(
        &setup()
            .body(
                &r,
                &Heard {
                    tokens: &t,
                    text: "Hello It",
                    language: None,
                    prompt: None,
                },
                1.0,
                &plain(&r),
            )
            .1,
    )
    .unwrap();
    assert_eq!(v["segments"].as_array().unwrap().len(), 2, "{v}");
}

#[test]
fn a_file_without_words_has_no_segments() {
    let r = request(&[("response_format", "verbose_json")]).unwrap();
    let v: Value = serde_json::from_str(
        &setup()
            .body(
                &r,
                &Heard {
                    tokens: &[],
                    text: "",
                    language: None,
                    prompt: None,
                },
                1.0,
                &plain(&r),
            )
            .1,
    )
    .unwrap();
    assert_eq!(v["segments"], json!([]));
    assert_eq!(v["text"], "");
}

/// `language`, or `languages` as Realtime reads them, through part of 3.5's
/// dictionary, the server's at `server` where none is asked.
fn spoken(fields: &[(&str, &str)], server: u32) -> Result<Language, Invalid> {
    request(fields)?.language(Some(&crate::prompts_3_5()), Some(server))
}

#[test]
fn a_files_language_is_looked_up_and_one_the_dictionary_lacks_refused() {
    for (fields, server, prompt, code) in [
        (&[("language", "de")][..], 101, Some(9), "de"),
        (&[("language", "de-DE")], 101, Some(9), "de"),
        (&[("language", "ja")], 101, Some(10), "ja"),
        (&[("language", "zh")], 101, Some(4), "zh"),
        (&[("languages[]", "ja")], 101, Some(10), "ja"),
        (
            &[("languages[]", "de"), ("languages[]", "ja")],
            9,
            Some(101),
            "auto",
        ),
        (
            &[("languages", "de"), ("languages", "ja")],
            9,
            Some(101),
            "auto",
        ),
        (&[], 9, None, "de"),
    ] {
        let l = spoken(fields, server).unwrap();
        assert_eq!(
            (l.prompt, l.auto, l.code.as_str()),
            (prompt, Some(101), code),
            "{fields:?} on {server}"
        );
    }
    for (fields, param) in [
        (&[("language", "xx")][..], "language"),
        (&[("languages[]", "de"), ("languages[]", "xx")], "languages"),
    ] {
        let e = spoken(fields, 101).unwrap_err();
        assert_eq!(e.param, param, "{fields:?}");
        assert!(
            e.message
                .contains("\"xx\" is not a language this model serves"),
            "{}",
            e.message
        );
    }
    let l = request(&[("language", "xx")])
        .unwrap()
        .language(None, None)
        .unwrap();
    assert_eq!(
        (l.prompt, l.auto, l.code.as_str()),
        (None, None, "xx"),
        "no prompts: taken and unused"
    );
}

/// The json and verbose_json bodies of a file whose final has `detected`
/// and whose last window stepped at `stepped`.
fn bodies(l: &Language, detected: Option<&str>, stepped: Option<u32>) -> (Value, Value) {
    let json_r = request(&[]).unwrap();
    let verbose = request(&[("response_format", "verbose_json")]).unwrap();
    let read = |r: &Request| -> Value {
        serde_json::from_str(
            &setup()
                .body(
                    r,
                    &Heard {
                        tokens: &tokens(),
                        text: "Hello",
                        language: detected,
                        prompt: stepped,
                    },
                    1.0,
                    l,
                )
                .1,
        )
        .unwrap()
    };
    (read(&json_r), read(&verbose))
}

/// A file whose final's last window stepped at auto's id: the json response
/// carries the detected language as OpenAI documents it for gpt-transcribe,
/// and verbose_json's `language` is it as a code, or "" with none detected;
/// else verbose_json's is the one asked, or the server's, as a code.
#[test]
fn under_auto_the_response_carries_the_detected_language() {
    let auto = spoken(&[], 101).unwrap();
    let (j, v) = bodies(&auto, Some("de-DE"), Some(101));
    assert_eq!(
        (&j["languages"], &v["language"]),
        (&json!([{"code": "de"}]), &json!("de"))
    );
    let (j, v) = bodies(&auto, None, Some(101));
    assert_eq!(
        (&j["languages"], &v["language"]),
        (&json!([]), &json!("")),
        "nothing detected"
    );
    let (j, v) = bodies(
        &spoken(&[("language", "de-DE")], 101).unwrap(),
        Some("ja-JP"),
        Some(9),
    );
    assert_eq!(
        (j.get("languages"), &v["language"]),
        (None, &json!("de")),
        "asked"
    );
    let (j, v) = bodies(&spoken(&[], 9).unwrap(), Some("ja-JP"), Some(9));
    assert_eq!(
        (j.get("languages"), &v["language"]),
        (None, &json!("de")),
        "the server's"
    );
    let (j, v) = bodies(&plain(&request(&[]).unwrap()), Some("de-DE"), None);
    assert_eq!(
        (j.get("languages"), &v["language"]),
        (None, &json!("en")),
        "no prompts"
    );
}

/// verbose_json's words in 3.5's scripts: each Chinese character a word, and
/// Spanish's `¿cierto?` one word, its marks taken out as every word's are.
#[test]
fn verbose_json_words_are_a_character_each_in_chinese_and_spanishs_mark_starts_one() {
    let words = |pieces: &[&str]| -> Vec<String> {
        let setup = Setup {
            text: Arc::new(crate::text_3_5(pieces)),
            ..setup()
        };
        let r = request(&[
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
        ])
        .unwrap();
        let t: Vec<Token> = (0..pieces.len())
            .map(|i| Token {
                id: i as i32,
                frame: i,
            })
            .collect();
        let heard = Heard {
            tokens: &t,
            text: "",
            language: None,
            prompt: None,
        };
        let v: Value = serde_json::from_str(&setup.body(&r, &heard, 9.0, &plain(&r)).1).unwrap();
        v["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["word"].as_str().unwrap().to_owned())
            .collect()
    };
    assert_eq!(words(&crate::ZH_3_5), crate::ZH_3_5[1..]);
    let es = words(&crate::ES_1770_3_5);
    assert_eq!(es[es.len() - 2..], ["movimiento", "cierto"]);
    assert_eq!(es.len(), crate::ES_1770.split_whitespace().count());
}
