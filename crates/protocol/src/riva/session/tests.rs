use voxasr_engine::framing::Framing;
use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
use voxasr_riva::asr::{RecognitionConfig, StreamingRecognitionConfig, StreamingRecognizeRequest};

use super::*;
use crate::riva::params::Languages;

const HELLO: i32 = 1;
const COMMA: i32 = 2;
const WOR: i32 = 3;
const LD: i32 = 4;
const DOT: i32 = 5;

fn setup() -> Arc<Setup> {
    let pieces = ["<unk>", "\u{2581}Hello", ",", "\u{2581}wor", "ld", "."];
    Arc::new(Setup {
        text: Arc::new(
            Text::new(
                pieces.iter().map(|s| s.to_string()).collect(),
                &[".".into(), ",".into()],
            )
            .unwrap(),
        ),
        // Encoder frame j from 85 + 80 j ms to 165 + 80 j ms.
        timeline: Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160),
    })
}

fn params(set: impl FnOnce(&mut RecognitionConfig), interim_results: bool) -> Params {
    let mut c = RecognitionConfig {
        sample_rate_hertz: 16_000,
        ..Default::default()
    };
    set(&mut c);
    Params::streaming(
        &StreamingRecognitionConfig {
            config: Some(c),
            interim_results,
        },
        &[80, 160, 560, 1120],
        Languages::default(),
    )
    .unwrap()
}

fn session(set: impl FnOnce(&mut RecognitionConfig)) -> Session {
    Session::new(setup(), &params(set, true), None)
}

fn toks(t: &[(i32, usize)]) -> Vec<Token> {
    t.iter().map(|&(id, frame)| Token { id, frame }).collect()
}

fn partial(utterance: u64, t: &[(i32, usize)]) -> Event {
    Event::Partial {
        utterance,
        tokens: toks(t),
        delta: String::new(),
    }
}

fn fin(utterance: u64, t: &[(i32, usize)], cause: Cause) -> Event {
    Event::Final {
        utterance,
        tokens: toks(t),
        text: String::new(),
        cause,
        language: None,
        prompt: None,
    }
}

/// The one result of the one response `actions` sends.
fn one(actions: &[Action]) -> (StreamingRecognitionResult, Option<RequestId>) {
    let sent: Vec<_> = actions
        .iter()
        .filter_map(|a| match a {
            Action::Send(r) => Some(r.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(sent.len(), 1, "{actions:?}");
    assert_eq!(sent[0].results.len(), 1, "one result a response: {sent:?}");
    (sent[0].results[0].clone(), sent[0].id.clone())
}

fn text(r: &StreamingRecognitionResult) -> &str {
    &r.alternatives[0].transcript
}

#[test]
fn interims_carry_the_utterance_so_far_stable_and_without_words() {
    let mut s = session(|c| c.enable_word_time_offsets = true);
    let (r, _) = one(&s.event(partial(0, &[(HELLO, 1)])));
    assert_eq!(text(&r), "Hello");
    assert!(!r.is_final);
    assert_eq!(r.stability, 1.0, "greedy RNNT never revises a token");
    assert!(
        r.alternatives[0].words.is_empty(),
        "word times on finals only"
    );
    let (r, _) = one(&s.event(partial(0, &[(WOR, 3), (LD, 4)])));
    assert_eq!(
        text(&r),
        "Hello world",
        "the utterance so far, not the step's tokens"
    );
}

#[test]
fn a_final_carries_its_words_with_times_only_when_asked() {
    let utterance = [(HELLO, 1), (WOR, 3), (LD, 4)];
    let mut timed = session(|c| c.enable_word_time_offsets = true);
    let (r, _) = one(&timed.event(fin(0, &utterance, Cause::Endpoint)));
    assert!(r.is_final);
    assert_eq!(r.stability, 0.0, "a final's stability is unset");
    assert_eq!(text(&r), "Hello world");
    let words: Vec<_> = r.alternatives[0]
        .words
        .iter()
        .map(|w| (w.word.as_str(), w.start_time, w.end_time))
        .collect();
    // "Hello" is frame 1, 165 to 245 ms; "world" frames 3 and 4, 325 to 485 ms.
    assert_eq!(words, [("Hello", 165, 245), ("world", 325, 485)]);
    let mut untimed = session(|_| {});
    let (r, _) = one(&untimed.event(fin(0, &utterance, Cause::Endpoint)));
    assert!(r.alternatives[0].words.is_empty(), "{r:?}");
}

#[test]
fn without_interim_results_only_finals_go_out() {
    let mut s = Session::new(setup(), &params(|_| {}, false), None);
    assert!(s.event(partial(0, &[(HELLO, 1)])).is_empty());
    let (r, _) = one(&s.event(fin(0, &[(HELLO, 1)], Cause::Endpoint)));
    assert!(r.is_final);
}

#[test]
fn punctuation_is_taken_out_unless_asked_for_and_case_kept() {
    let utterance = [(HELLO, 1), (COMMA, 1), (WOR, 3), (LD, 4), (DOT, 4)];
    let mut plain = session(|c| c.enable_word_time_offsets = true);
    let (r, _) = one(&plain.event(fin(0, &utterance, Cause::Endpoint)));
    assert_eq!(text(&r), "Hello world");
    let words: Vec<_> = r.alternatives[0]
        .words
        .iter()
        .map(|w| w.word.as_str())
        .collect();
    assert_eq!(words, ["Hello", "world"]);
    let mut punctuated = session(|c| {
        c.enable_word_time_offsets = true;
        c.enable_automatic_punctuation = true;
    });
    let (r, _) = one(&punctuated.event(fin(0, &utterance, Cause::Endpoint)));
    assert_eq!(text(&r), "Hello, world.");
    let words: Vec<_> = r.alternatives[0]
        .words
        .iter()
        .map(|w| w.word.as_str())
        .collect();
    assert_eq!(words, ["Hello,", "world."]);
}

#[test]
fn a_mark_after_a_word_changes_its_text_and_not_its_times_punctuated_or_not() {
    let utterance = [(HELLO, 1), (COMMA, 3), (WOR, 5), (LD, 6), (DOT, 9)];
    for (punctuation, text) in [(false, ["Hello", "world"]), (true, ["Hello,", "world."])] {
        let mut s = session(|c| {
            c.enable_word_time_offsets = true;
            c.enable_automatic_punctuation = punctuation;
        });
        let (r, _) = one(&s.event(fin(0, &utterance, Cause::Endpoint)));
        let words: Vec<_> = r.alternatives[0]
            .words
            .iter()
            .map(|w| (w.word.as_str(), w.start_time, w.end_time))
            .collect();
        assert_eq!(
            words,
            [(text[0], 165, 245), (text[1], 485, 645)],
            "punctuation {punctuation}"
        );
    }
}

#[test]
fn force_eou_is_a_finish_answered_by_a_final_even_when_empty() {
    let mut s = session(|_| {});
    let a = s.force_eou();
    assert!(
        matches!(a.as_slice(), [Action::Engine(Input::Finish { .. })]),
        "{a:?}"
    );
    assert!(!s.closing(), "the stream goes on");
    let (r, _) = one(&s.event(fin(0, &[], Cause::Finish)));
    assert!(r.is_final);
    assert_eq!(text(&r), "");
    // Audio after it still goes to the engine.
    let a = s.audio(&[0u8; 640]);
    assert!(
        matches!(a.as_slice(), [Action::Engine(Input::Audio(_))]),
        "{a:?}"
    );
}

#[test]
fn the_half_close_ends_with_the_last_final_then_ok() {
    let mut s = session(|_| {});
    let a = s.close();
    assert!(
        matches!(a.as_slice(), [Action::Engine(Input::Close { .. })]),
        "{a:?}"
    );
    assert!(s.closing());
    assert!(
        s.audio(&[0u8; 640]).is_empty(),
        "audio after the close is ignored"
    );
    assert!(s.force_eou().is_empty());
    let (r, _) = one(&s.event(fin(0, &[(HELLO, 1)], Cause::Close)));
    assert!(r.is_final);
    assert_eq!(s.event(Event::Closed), [Action::Close(Ending::Ok)]);
    assert!(
        s.event(partial(1, &[(HELLO, 9)])).is_empty(),
        "nothing after the end"
    );
}

#[test]
fn an_empty_final_at_an_endpoint_or_the_close_is_not_sent() {
    let mut s = session(|_| {});
    assert!(s.event(fin(0, &[], Cause::Endpoint)).is_empty());
    s.close();
    assert!(s.event(fin(1, &[], Cause::Close)).is_empty());
}

#[test]
fn every_response_carries_the_streams_id() {
    let id = RequestId {
        value: "call-7".into(),
    };
    let mut s = Session::new(setup(), &params(|_| {}, true), Some(id.clone()));
    let (_, got) = one(&s.event(partial(0, &[(HELLO, 1)])));
    assert_eq!(got.as_ref(), Some(&id));
    let (_, got) = one(&s.event(fin(0, &[(HELLO, 1)], Cause::Endpoint)));
    assert_eq!(got, Some(id));
}

#[test]
fn audio_processed_is_the_clients_audio_stepped() {
    let mut s = session(|_| {});
    // Frame 9 ends at 165 + 80 * 9 = 885 ms.
    assert!(s.event(Event::Stepped { frames: 10 }).is_empty());
    let (r, _) = one(&s.event(partial(0, &[(HELLO, 1)])));
    assert!((r.audio_processed - 0.885).abs() < 1e-6, "{r:?}");
    // A finish's half second of padding after 0.5 s, which the engine tells
    // before stepping past it: frame 15's end, 1.365 s, is 0.865 s of the
    // client's audio.
    let mut s = session(|_| {});
    s.event(Event::Padded {
        at: 8_000,
        samples: 8_000,
    });
    s.event(Event::Stepped { frames: 16 });
    let (r, _) = one(&s.event(partial(0, &[(WOR, 3)])));
    assert!((r.audio_processed - 0.865).abs() < 1e-6, "{r:?}");
}

#[test]
fn a_failed_stream_fails_once() {
    let mut s = session(|_| {});
    let a = s.event(Event::Failed("gone".into()));
    assert!(
        matches!(a.as_slice(), [Action::Close(Ending::Internal(why))] if why.contains("gone")),
        "{a:?}"
    );
    assert!(s.lost("again").is_empty());
}

#[test]
fn a_file_is_one_result_with_its_words_when_asked() {
    let c = RecognitionConfig {
        enable_word_time_offsets: true,
        ..Default::default()
    };
    let p = Params::recognize(&c, &[80, 160, 560, 1120], Languages::default()).unwrap();
    let r = recognized(
        &setup(),
        &p,
        &toks(&[(HELLO, 1), (WOR, 3), (LD, 4)]),
        2.5,
        None,
        Some("de-DE"),
        Some(101),
    );
    assert_eq!(
        r.results[0].alternatives[0].language_code,
        Vec::<String>::new(),
        "not under auto"
    );
    assert_eq!(r.results.len(), 1);
    let alt = &r.results[0].alternatives[0];
    assert_eq!(alt.transcript, "Hello world");
    assert_eq!(alt.words.len(), 2);
    assert_eq!(r.results[0].audio_processed, 2.5);
}

fn request(audio: Option<Vec<u8>>, force_eou: bool) -> StreamingRecognizeRequest {
    StreamingRecognizeRequest {
        streaming_request: audio.map(StreamingRequest::AudioContent),
        runtime_config: if force_eou {
            [("force_eou".to_owned(), "TRUE".to_owned())].into()
        } else {
            Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn a_request_gives_its_audio_then_a_finish_when_it_forces_an_end_of_utterance() {
    let mut s = session(|_| {});
    let got = s.request(&request(Some(vec![0; 640]), true));
    assert!(matches!(got[0], Action::Engine(Input::Audio(_))), "{got:?}");
    assert!(
        matches!(got[1], Action::Engine(Input::Finish { .. })),
        "{got:?}"
    );
    assert_eq!(got.len(), 2);
    assert!(
        s.request(&request(None, false)).is_empty(),
        "no audio, no finish"
    );
}

#[test]
fn a_second_config_ends_the_stream_with_invalid_argument() {
    let mut s = session(|_| {});
    let second = StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::StreamingConfig(Default::default())),
        ..Default::default()
    };
    assert_eq!(
        s.request(&second),
        [Action::Close(Ending::InvalidArgument(NOT_FIRST.into()))]
    );
}

fn fin_in(t: &[(i32, usize)], language: Option<&str>, prompt: Option<u32>) -> Event {
    Event::Final {
        utterance: 0,
        tokens: toks(t),
        text: String::new(),
        cause: Cause::Endpoint,
        language: language.map(str::to_owned),
        prompt,
    }
}

/// A stream on part of 3.5's dictionary at `code`.
fn prompted(code: &str) -> Session {
    let prompts = crate::prompts_3_5();
    let p = Params::streaming(
        &StreamingRecognitionConfig {
            config: Some(RecognitionConfig {
                sample_rate_hertz: 16_000,
                language_code: code.into(),
                enable_word_time_offsets: true,
                ..Default::default()
            }),
            interim_results: true,
        },
        &[80, 160, 560, 1120],
        Languages {
            prompts: Some(&prompts),
        },
    )
    .unwrap();
    Session::new(setup(), &p, None)
}

/// The alternative's language_code and each word's.
fn codes(r: &StreamingRecognitionResult) -> (Vec<&str>, Vec<&str>) {
    let a = &r.alternatives[0];
    (
        a.language_code.iter().map(String::as_str).collect(),
        a.words.iter().map(|w| w.language_code.as_str()).collect(),
    )
}

/// A final whose last window stepped at auto's id carries the tag's locale
/// as written on its alternative and each word, whatever the stream asked;
/// one at another prompt, and an interim, carry none.
#[test]
fn under_auto_a_final_carries_the_detected_locale_on_it_and_its_words() {
    let utterance = [(HELLO, 1), (WOR, 3), (LD, 4)];
    for code in ["", "auto"] {
        let mut s = prompted(code);
        let (r, _) = one(&s.event(partial(0, &utterance)));
        assert_eq!(codes(&r), (vec![], vec![]), "{code:?}: an interim");
        let (r, _) = one(&s.event(fin_in(&utterance, Some("de-DE"), Some(101))));
        assert_eq!(
            codes(&r),
            (vec!["de-DE"], vec!["de-DE", "de-DE"]),
            "{code:?}"
        );
    }
    let mut s = prompted("de-DE");
    let (r, _) = one(&s.event(fin_in(&utterance, Some("de-DE"), Some(9))));
    assert_eq!(codes(&r), (vec![], vec!["", ""]), "at de-DE");
    let mut s = session(|c| c.enable_word_time_offsets = true);
    let (r, _) = one(&s.event(fin_in(&utterance, Some("de-DE"), None)));
    assert_eq!(codes(&r), (vec![], vec!["", ""]), "no prompts");
}

#[test]
fn recognize_under_auto_carries_the_detected_locale() {
    let prompts = crate::prompts_3_5();
    let p = Params::recognize(
        &RecognitionConfig {
            enable_word_time_offsets: true,
            ..Default::default()
        },
        &[80, 160, 560, 1120],
        Languages {
            prompts: Some(&prompts),
        },
    )
    .unwrap();
    let r = recognized(
        &setup(),
        &p,
        &toks(&[(HELLO, 1)]),
        1.0,
        None,
        Some("ja-JP"),
        Some(101),
    );
    let a = &r.results[0].alternatives[0];
    assert_eq!(
        (&a.language_code[..], a.words[0].language_code.as_str()),
        (&["ja-JP".to_owned()][..], "ja-JP")
    );
    let r = recognized(
        &setup(),
        &p,
        &toks(&[(HELLO, 1)]),
        1.0,
        None,
        Some("ja-JP"),
        Some(10),
    );
    assert!(
        r.results[0].alternatives[0].language_code.is_empty(),
        "at ja"
    );
}

/// A file's words in 3.5's scripts: each Chinese character a word, and
/// Spanish's `¿` starting its word, kept or taken out with punctuation.
#[test]
fn a_files_words_are_a_character_each_in_chinese_and_keep_spanishs_opening_mark() {
    let words = |pieces: &[&str], punctuation: bool| -> Vec<String> {
        let setup = Setup {
            text: Arc::new(crate::text_3_5(pieces)),
            timeline: setup().timeline,
        };
        let c = RecognitionConfig {
            enable_word_time_offsets: true,
            enable_automatic_punctuation: punctuation,
            ..Default::default()
        };
        let p = Params::recognize(&c, &[80, 160, 560, 1120], Languages::default()).unwrap();
        let tokens: Vec<Token> = (0..pieces.len())
            .map(|i| Token {
                id: i as i32,
                frame: i,
            })
            .collect();
        let r = recognized(&setup, &p, &tokens, 9.0, None, None, None);
        r.results[0].alternatives[0]
            .words
            .iter()
            .map(|w| w.word.clone())
            .collect()
    };
    assert_eq!(words(&crate::ZH_3_5, true), crate::ZH_3_5[1..]);
    let es = words(&crate::ES_1770_3_5, true);
    assert_eq!(es.join(" "), crate::ES_1770);
    assert_eq!(es.last().map(String::as_str), Some("\u{bf}cierto?"));
    let plain = words(&crate::ES_1770_3_5, false);
    assert_eq!(plain.last().map(String::as_str), Some("cierto"));
    assert_eq!(plain.len(), es.len());
}
