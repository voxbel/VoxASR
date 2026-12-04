use base64::Engine as _;
use serde_json::{Value, json};
use voxasr_audio::Encoding;
use voxasr_engine::engine::{Cause, Event, Input, Token};
use voxasr_engine::framing::Framing;
use voxasr_engine::text::Text;

use super::*;

const HELLO: i32 = 1;
const WOR: i32 = 3;
const LD: i32 = 4;
const IT: i32 = 6;

fn setup(lookahead_ms: u32, floor_ms: u32) -> Arc<Setup> {
    let pieces = [
        "<unk>",
        "\u{2581}Hello",
        ",",
        "\u{2581}wor",
        "ld",
        ".",
        "\u{2581}It",
    ];
    Arc::new(Setup {
        lookahead_ms,
        lookaheads: vec![80, 160, 560, 1120],
        floor_ms,
        text: Arc::new(
            Text::new(
                pieces.iter().map(|s| s.to_string()).collect(),
                &[".".into(), ",".into()],
            )
            .unwrap(),
        ),
        // Encoder frame j from 85 + 80 j ms to 165 + 80 j ms.
        timeline: Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160),
        prompts: None,
    })
}

/// A session on part of 3.5's dictionary.
fn prompted() -> Session {
    let mut setup = Arc::into_inner(setup(160, 320)).unwrap();
    setup.prompts = Some(Arc::new(crate::prompts_3_5()));
    let mut s = Session::new(Arc::new(setup), Config::default(), "s1".into());
    s.start();
    s
}

fn language(transcription: Value) -> String {
    json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "transcription": transcription}}}})
    .to_string()
}

fn prompts_given(actions: &[Action]) -> Vec<Option<u32>> {
    engine(actions)
        .into_iter()
        .filter_map(|i| match i {
            Input::Prompt(p) => Some(p),
            _ => None,
        })
        .collect()
}

/// A session admitted at 160 ms with the query's `model`, its first frames sent.
fn session(model: Option<&str>) -> (Session, Vec<Value>) {
    let mut s = Session::new(
        setup(160, 320),
        Config::for_model(model.map(str::to_owned)),
        "s1".into(),
    );
    let first = sent(s.start());
    (s, first)
}

fn sent(actions: Vec<Action>) -> Vec<Value> {
    actions
        .into_iter()
        .filter_map(|a| match a {
            Action::Send(t) => Some(serde_json::from_str(&t).unwrap()),
            _ => None,
        })
        .collect()
}

fn engine(actions: &[Action]) -> Vec<Input> {
    actions
        .iter()
        .filter_map(|a| match a {
            Action::Engine(i) => Some(i.clone()),
            _ => None,
        })
        .collect()
}

fn kinds(events: &[Value]) -> Vec<&str> {
    events.iter().map(|e| e["type"].as_str().unwrap()).collect()
}

fn update(turns: Value) -> String {
    json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": turns}}}})
    .to_string()
}

/// `ms` of 24 kHz PCM16 as an append frame.
fn append(ms: usize) -> String {
    let pcm = vec![0u8; 48 * ms];
    json!({"type": "input_audio_buffer.append",
           "audio": base64::engine::general_purpose::STANDARD.encode(pcm)})
    .to_string()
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

fn final_(utterance: u64, t: &[(i32, usize)], cause: Cause) -> Event {
    Event::Final {
        utterance,
        tokens: toks(t),
        text: String::new(),
        cause,
        language: None,
        prompt: None,
    }
}

#[test]
fn session_created_comes_first_and_every_server_event_has_an_id() {
    let (_, first) = session(None);
    assert_eq!(kinds(&first), ["session.created"]);
    assert_eq!(first[0]["session"]["type"], "transcription");
    assert!(
        first[0]["event_id"]
            .as_str()
            .is_some_and(|id| !id.is_empty())
    );
}

#[test]
fn each_dialect_is_answered_in_its_own_words() {
    let (mut s, _) = session(None);
    let ga = sent(s.text(&update(Value::Null)));
    assert_eq!(kinds(&ga), ["session.updated"]);
    assert_eq!(
        ga[0]["session"]["audio"]["input"]["turn_detection"],
        Value::Null
    );
    let beta = sent(
        s.text(
            &json!({"type": "transcription_session.update",
        "session": {"input_audio_format": "pcm16"}})
            .to_string(),
        ),
    );
    assert_eq!(kinds(&beta), ["transcription_session.updated"]);
    assert_eq!(beta[0]["session"]["input_audio_format"], "pcm16");
    assert_ne!(ga[0]["event_id"], beta[0]["event_id"]);
}

#[test]
fn an_update_it_cannot_take_is_an_error_and_the_session_goes_on() {
    let (mut s, _) = session(None);
    let bad = json!({"type": "session.update", "event_id": "c1",
        "session": {"audio": {"input": {"format": {"type": "audio/opus"}}}}});
    let out = s.text(&bad.to_string());
    let e = sent(out.clone());
    assert_eq!(kinds(&e), ["error"]);
    assert_eq!(e[0]["error"]["param"], "session.audio.input.format.type");
    assert_eq!(e[0]["error"]["event_id"], "c1");
    assert!(!out.iter().any(|a| matches!(a, Action::Close(_))));
    assert_eq!(
        kinds(&sent(s.text(&update(Value::Null)))),
        ["session.updated"]
    );
}

#[test]
fn audio_waits_for_the_first_update_then_goes_in_resampled() {
    let (mut s, _) = session(None);
    assert!(
        engine(&s.text(&append(100))).is_empty(),
        "held before the first update"
    );
    let out = s.text(&update(Value::Null));
    let audio: usize = engine(&out)
        .iter()
        .map(|i| match i {
            Input::Audio(a) => a.len(),
            _ => 0,
        })
        .sum();
    assert!(
        (1500..=1600).contains(&audio),
        "100 ms at 16 kHz, less the resampler's delay: {audio}"
    );
    assert!(
        !engine(&s.text(&append(20))).is_empty(),
        "later audio goes straight in"
    );
}

#[test]
fn a_second_of_audio_without_an_update_goes_in_as_it_is() {
    let (mut s, _) = session(None);
    for _ in 0..49 {
        assert!(engine(&s.text(&append(20))).is_empty());
    }
    assert!(
        !engine(&s.text(&append(20))).is_empty(),
        "1 s held, then released"
    );
}

/// An update's voxasr model names one of the server's lookaheads, 320 ms
/// where the set holds it; one outside the set is no lookahead at all.
#[test]
fn an_update_names_a_lookahead_of_the_servers_set() {
    let update = |model: &str| {
        let Ok(mut setup) = Arc::try_unwrap(setup(80, 400)) else {
            unreachable!("the one reference")
        };
        setup.lookaheads = vec![80, 320, 560];
        let mut s = Session::new(Arc::new(setup), Config::for_model(None), "s1".into());
        s.start();
        s.text(
            &json!({"type": "session.update", "session": {"type": "transcription",
            "audio": {"input": {"transcription": {"model": model}}}}})
            .to_string(),
        )
    };
    let reopens = |out: &[Action]| {
        out.iter()
            .filter_map(|a| match a {
                Action::Extra(Extra::Reopen { lookahead_ms }) => Some(*lookahead_ms),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(reopens(&update("voxasr-320")), [320]);
    assert_eq!(reopens(&update("voxasr-160")), [] as [u32; 0]);
}

#[test]
fn a_first_update_naming_another_lookahead_reopens_the_stream_before_any_audio() {
    let (mut s, _) = session(None);
    s.text(&append(100));
    let out = s.text(
        &json!({"type": "session.update", "session": {"type": "transcription",
        "audio": {"input": {"transcription": {"model": "voxasr-560"}}}}})
        .to_string(),
    );
    assert!(out.contains(&Action::Extra(Extra::Reopen { lookahead_ms: 560 })));
    assert!(engine(&out).is_empty(), "nothing goes in before the reopen");
    let after = s.reopened(setup(560, 400));
    assert!(
        matches!(engine(&after).first(), Some(Input::Audio(_))),
        "the held audio follows"
    );
}

#[test]
fn a_refused_reopen_is_an_error_and_a_close() {
    let (mut s, _) = session(None);
    s.text(
        &json!({"type": "session.update", "session": {"type": "transcription",
        "audio": {"input": {"transcription": {"model": "voxasr-1120"}}}}})
        .to_string(),
    );
    let out = s.reopen_refused("the 1120 ms lookahead is not loaded here".into());
    assert_eq!(kinds(&sent(out.clone())), ["error"]);
    assert!(matches!(out.last(), Some(Action::Close(_))));
}

#[test]
fn another_lookahead_once_audio_is_in_is_ignored_without_an_error() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    s.text(&append(20));
    let out = s.text(
        &json!({"type": "session.update", "session": {"type": "transcription",
        "audio": {"input": {"transcription": {"model": "voxasr-560"}}}}})
        .to_string(),
    );
    assert_eq!(kinds(&sent(out.clone())), ["session.updated"]);
    assert!(out.contains(&Action::Extra(Extra::IgnoredLookahead { asked_ms: 560 })));
    assert!(
        !out.iter()
            .any(|a| matches!(a, Action::Extra(Extra::Reopen { .. })))
    );
}

#[test]
fn turn_detection_goes_to_the_stream_raised_to_the_floor() {
    let (mut s, _) = session(None);
    let out = s.text(&update(
        json!({"type": "server_vad", "silence_duration_ms": 200}),
    ));
    assert!(engine(&out).contains(&Input::Endpointing(Some(320))));
    let out = s.text(&update(Value::Null));
    assert!(engine(&out).contains(&Input::Endpointing(None)));
    let out = s.text(&update(Value::Null));
    assert!(
        !engine(&out)
            .iter()
            .any(|i| matches!(i, Input::Endpointing(_))),
        "unchanged, not sent"
    );
}

#[test]
fn one_item_id_from_the_first_delta_to_completed_and_the_next_item_follows_it() {
    let (mut s, _) = session(None);
    s.text(&update(json!({"type": "server_vad"})));
    let a = sent(s.event(partial(0, &[(HELLO, 1)])));
    assert_eq!(
        kinds(&a),
        [
            "input_audio_buffer.speech_started",
            "conversation.item.input_audio_transcription.delta"
        ]
    );
    let item = a[0]["item_id"].clone();
    assert_eq!(a[1]["item_id"], item);
    assert_eq!(a[0]["audio_start_ms"], 165);
    let b = sent(s.event(partial(0, &[(WOR, 3), (LD, 3)])));
    assert_eq!(
        kinds(&b),
        ["conversation.item.input_audio_transcription.delta"]
    );
    assert_eq!(b[0]["item_id"], item);
    let c = sent(s.event(final_(0, &[(HELLO, 1), (WOR, 3), (LD, 3)], Cause::Endpoint)));
    assert_eq!(
        kinds(&c),
        [
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed"
        ]
    );
    assert!(c.iter().all(|e| e["item_id"] == item));
    assert_eq!(c[2]["transcript"], "Hello world");
    assert_eq!(c[2]["content_index"], 0);
    assert_eq!(c[2]["usage"]["type"], "duration");
    assert!(c[2]["usage"]["seconds"].as_f64().is_some_and(|s| s > 0.0));
    let d = sent(s.event(partial(1, &[(IT, 9)])));
    let next = d
        .iter()
        .find(|e| e["type"] == "conversation.item.input_audio_transcription.delta")
        .unwrap();
    assert_ne!(next["item_id"], item);
    let e = sent(s.event(final_(1, &[(IT, 9)], Cause::Endpoint)));
    let committed = e
        .iter()
        .find(|e| e["type"] == "input_audio_buffer.committed")
        .unwrap();
    assert_eq!(committed["previous_item_id"], item);
}

#[test]
fn without_turn_detection_there_are_no_speech_events() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    let a = sent(s.event(partial(0, &[(HELLO, 1)])));
    assert_eq!(
        kinds(&a),
        ["conversation.item.input_audio_transcription.delta"]
    );
}

#[test]
fn a_commit_is_a_finish_answered_committed_then_completed() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    s.text(&append(200));
    let out = s.text(&json!({"type": "input_audio_buffer.commit"}).to_string());
    assert!(matches!(engine(&out).as_slice(), [Input::Finish { .. }]));
    assert!(sent(out).is_empty(), "committed waits for the finish");
    let a = sent(s.event(final_(0, &[(HELLO, 1)], Cause::Finish)));
    assert_eq!(
        kinds(&a),
        [
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed"
        ]
    );
    assert_eq!(a[1]["transcript"], "Hello");
    assert_eq!(a[0]["item_id"], a[1]["item_id"]);
}

#[test]
fn a_commit_with_no_audio_since_the_last_is_refused_and_the_session_goes_on() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    let out = s.text(&json!({"type": "input_audio_buffer.commit", "event_id": "c9"}).to_string());
    let e = sent(out.clone());
    assert_eq!(e[0]["error"]["code"], "input_audio_buffer_commit_empty");
    assert!(engine(&out).is_empty());
    s.text(&append(20));
    s.text(&json!({"type": "input_audio_buffer.commit"}).to_string());
    let again = s.text(&json!({"type": "input_audio_buffer.commit"}).to_string());
    assert_eq!(
        sent(again)[0]["error"]["code"],
        "input_audio_buffer_commit_empty"
    );
}

#[test]
fn a_clear_drops_the_open_item_and_later_tokens_start_another() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    s.text(&append(1000));
    let first = sent(s.event(partial(0, &[(HELLO, 1)])));
    let cleared = sent(s.text(&json!({"type": "input_audio_buffer.clear"}).to_string()));
    assert_eq!(kinds(&cleared), ["input_audio_buffer.cleared"]);
    // 1 s of audio is frames up to 12: tokens below the cut are dropped.
    assert!(sent(s.event(partial(0, &[(WOR, 5)]))).is_empty());
    let later = sent(s.event(partial(0, &[(IT, 14)])));
    assert_ne!(later[0]["item_id"], first[0]["item_id"]);
    s.text(&append(20));
    s.text(&json!({"type": "input_audio_buffer.commit"}).to_string());
    let done = sent(s.event(final_(0, &[(HELLO, 1), (WOR, 5), (IT, 14)], Cause::Finish)));
    let completed = done
        .iter()
        .find(|e| e["type"].as_str().unwrap().ends_with(".completed"))
        .unwrap();
    assert_eq!(completed["transcript"], "It");
    assert_eq!(completed["item_id"], later[0]["item_id"]);
}

#[test]
fn a_close_completes_the_open_item_then_closes_normally() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    s.text(&append(200));
    s.event(partial(0, &[(HELLO, 1)]));
    let out = s.close();
    assert!(matches!(engine(&out).as_slice(), [Input::Close { .. }]));
    let done = sent(s.event(final_(0, &[(HELLO, 1)], Cause::Close)));
    assert_eq!(
        kinds(&done),
        ["conversation.item.input_audio_transcription.completed"]
    );
    assert_eq!(
        s.event(Event::Closed),
        vec![Action::Close(WsClose {
            code: NORMAL,
            reason: ""
        })]
    );
}

#[test]
fn an_idle_session_finishes_as_a_close_does() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    assert!(matches!(
        engine(&s.idle()).as_slice(),
        [Input::Close { .. }]
    ));
}

#[test]
fn an_unknown_or_unparseable_event_is_an_error_and_the_session_goes_on() {
    let (mut s, _) = session(None);
    for frame in [
        "not json",
        r#"{"type": "response.create"}"#,
        r#"{"type": "input_audio_buffer.append", "audio": "!!"}"#,
    ] {
        let out = s.text(frame);
        assert_eq!(kinds(&sent(out.clone())), ["error"], "{frame}");
        assert!(
            !out.iter().any(|a| matches!(a, Action::Close(_))),
            "{frame}"
        );
    }
}

#[test]
fn an_engine_failure_closes_with_1011() {
    let (mut s, _) = session(None);
    assert_eq!(
        s.event(Event::Failed("gone".into())),
        vec![Action::Close(WsClose {
            code: INTERNAL,
            reason: ""
        })]
    );
}

fn audio_len(actions: &[Action]) -> usize {
    engine(actions)
        .iter()
        .map(|i| match i {
            Input::Audio(a) => a.len(),
            _ => 0,
        })
        .sum()
}

fn commit() -> String {
    json!({"type": "input_audio_buffer.commit"}).to_string()
}

/// What a 24 kHz PCM16 decoder owes after `ms` of audio.
fn owed_after(ms: usize) -> usize {
    let mut d = voxasr_audio::Input::new(Encoding::Linear16, 24_000).unwrap();
    d.push(&vec![0u8; 48 * ms], &mut Vec::new());
    d.tail().len()
}

#[test]
fn speech_stopped_and_usage_carry_the_items_audio_times() {
    let (mut s, _) = session(None);
    s.text(&update(json!({"type": "server_vad"})));
    s.event(partial(0, &[(HELLO, 1)]));
    let a = sent(s.event(final_(0, &[(HELLO, 1), (WOR, 3), (LD, 3)], Cause::Endpoint)));
    // The last token's frame ends at 405 ms; the stop then waited 800 ms.
    assert_eq!(a[0]["audio_end_ms"], 1_205);
    assert_eq!(a[2]["usage"]["seconds"], 0.405);
    s.event(partial(1, &[(IT, 9)]));
    let b = sent(s.event(final_(1, &[(IT, 9)], Cause::Endpoint)));
    let done = b
        .iter()
        .find(|e| e["type"].as_str().unwrap().ends_with("completed"))
        .unwrap();
    assert_eq!(
        done["usage"]["seconds"], 0.48,
        "from the last item's end at 405 ms to 885 ms"
    );
}

#[test]
fn a_commit_covers_the_audio_the_resampler_still_owes() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    let given = audio_len(&s.text(&append(1000)));
    let owed = match engine(&s.text(&commit())).as_slice() {
        [Input::Finish { tail }] => tail.len(),
        other => panic!("{other:?}"),
    };
    assert_eq!(owed, owed_after(1000));
    assert!(owed > 0, "a 24 kHz decoder owes samples");
    let done = sent(s.event(final_(0, &[], Cause::Finish)));
    assert_eq!(
        kinds(&done),
        [
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed"
        ]
    );
    assert_eq!(
        done[1]["transcript"], "",
        "a commit of silence completes empty"
    );
    assert_eq!(
        done[1]["usage"]["seconds"],
        ms((given + owed) as f64 / 16_000.0)
    );
}

#[test]
fn a_close_covers_the_audio_the_resampler_still_owes() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    let given = audio_len(&s.text(&append(1000)));
    let owed = match engine(&s.close()).as_slice() {
        [Input::Close { tail }] => tail.len(),
        other => panic!("{other:?}"),
    };
    let done = sent(s.event(final_(0, &[(HELLO, 1)], Cause::Close)));
    assert_eq!(
        done[0]["usage"]["seconds"],
        ms((given + owed) as f64 / 16_000.0)
    );
}

#[test]
fn a_clear_cuts_at_the_first_frame_after_the_audio_received() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    // 1046 ms ends just past frame 13's start at 1045 ms: what the
    // resampler owes decides the frame.
    let given = audio_len(&s.text(&append(1046)));
    s.text(&json!({"type": "input_audio_buffer.clear"}).to_string());
    let t = (given + owed_after(1046)) as f64 / 16_000.0;
    let cut = ((t - 0.085) / 0.08).ceil() as usize;
    assert!(
        sent(s.event(partial(0, &[(WOR, cut - 1)]))).is_empty(),
        "frame {} is before the clear",
        cut - 1
    );
    assert_eq!(
        sent(s.event(partial(0, &[(IT, cut)]))).len(),
        1,
        "frame {cut} is after it"
    );
}

#[test]
fn a_format_change_flushes_what_the_old_one_owes_then_decodes_the_new() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    s.text(&append(1000));
    let pcmu = json!({"type": "session.update", "session": {"type": "transcription",
        "audio": {"input": {"format": {"type": "audio/pcmu"}}}}});
    s.text(&pcmu.to_string());
    let mulaw = json!({"type": "input_audio_buffer.append",
        "audio": base64::engine::general_purpose::STANDARD.encode(vec![0xffu8; 4000])});
    let out = engine(&s.text(&mulaw.to_string()));
    let lens: Vec<usize> = out
        .iter()
        .map(|i| match i {
            Input::Audio(a) => a.len(),
            _ => 0,
        })
        .collect();
    assert_eq!(
        lens.first(),
        Some(&owed_after(1000)),
        "the 24 kHz decoder's tail first: {lens:?}"
    );
    assert!(
        lens.get(1).is_some_and(|&n| n > 7000),
        "then 500 ms of 8 kHz at 16 kHz: {lens:?}"
    );
    let again = engine(&s.text(&mulaw.to_string()));
    assert_eq!(again.len(), 1, "the same format keeps its decoder");
}

#[test]
fn audio_too_short_for_a_sample_sends_nothing_empty() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    for _ in 0..4 {
        let one = json!({"type": "input_audio_buffer.append",
            "audio": base64::engine::general_purpose::STANDARD.encode([0u8, 0u8])});
        assert!(
            engine(&s.text(&one.to_string()))
                .iter()
                .all(|i| !matches!(i, Input::Audio(a) if a.is_empty())),
            "no empty audio goes to the stream"
        );
    }
}

#[test]
fn a_commit_with_turn_detection_on_completes_without_speech_stopped() {
    let (mut s, _) = session(None);
    s.text(&update(json!({"type": "server_vad"})));
    s.text(&append(200));
    s.event(partial(0, &[(HELLO, 1)]));
    s.text(&commit());
    let done = sent(s.event(final_(0, &[(HELLO, 1)], Cause::Finish)));
    assert_eq!(
        kinds(&done),
        [
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed"
        ]
    );
}

/// A commit's padding is in the engine's frames, not the
/// client's audio. A piece the model emits on it (the comma) counts no audio
/// past what was sent, and the next item starts where the client's speech
/// did.
#[test]
fn times_leave_a_commits_padding_out() {
    let (mut s, _) = session(None);
    s.text(&update(json!({"type": "server_vad"})));
    s.text(&append(1000));
    s.event(partial(0, &[(HELLO, 5)]));
    s.text(&commit());
    // 0.5 s of zeros after the client's first second (and the decoder's owed tail).
    let at = 16_000 + owed_after(1000);
    assert!(s.event(Event::Padded { at, samples: 8_000 }).is_empty());
    let done = sent(s.event(final_(0, &[(HELLO, 5), (2, 13)], Cause::Finish)));
    let completed = done
        .iter()
        .find(|e| e["type"] == "conversation.item.input_audio_transcription.completed")
        .unwrap();
    assert_eq!(completed["transcript"], "Hello,");
    let seconds = completed["usage"]["seconds"].as_f64().unwrap();
    assert!(
        (seconds - at as f64 / 16_000.0).abs() < 0.001,
        "{completed}"
    );
    // Frame 25 is 2.085 s of the stream, 0.5 s of it padding.
    s.text(&append(1000));
    let started = sent(s.event(partial(1, &[(IT, 25)])));
    assert_eq!(started[0]["type"], "input_audio_buffer.speech_started");
    assert_eq!(started[0]["audio_start_ms"], 1585);
}

/// A clear after a commit drops the tokens on audio before it, the commit's
/// padding counted in the engine's frames: frames below 2.5 s of the stream
/// (2 s of the client's audio, 0.5 s padding) are dropped.
#[test]
fn a_clear_after_a_commit_counts_its_padding_in_the_engines_frames() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    s.text(&append(1000));
    s.text(&commit());
    let at = 16_000 + owed_after(1000);
    s.event(Event::Padded { at, samples: 8_000 });
    s.event(final_(0, &[(HELLO, 5)], Cause::Finish));
    s.text(&append(1000));
    s.text(&json!({"type": "input_audio_buffer.clear"}).to_string());
    // Frame 28 is 2.325 s of the stream, before the clear; frame 32 after it.
    assert!(sent(s.event(partial(1, &[(IT, 28)]))).is_empty());
    let kept = sent(s.event(partial(1, &[(IT, 32)])));
    assert_eq!(
        kinds(&kept),
        ["conversation.item.input_audio_transcription.delta"]
    );
}

/// A commit's tail is in the stream for good, the stream going on: with or without
/// a commit, the stream gets the same audio.
#[test]
fn a_commit_gives_its_tail_once() {
    let given = |actions: &[Action]| -> usize {
        actions
            .iter()
            .map(|a| match a {
                Action::Engine(
                    Input::Audio(x) | Input::Finish { tail: x } | Input::Close { tail: x },
                ) => x.len(),
                _ => 0,
            })
            .sum()
    };
    let run = |commit_between: bool| {
        let (mut s, _) = session(None);
        s.text(&update(Value::Null));
        let mut actions = s.text(&append(200));
        if commit_between {
            actions.extend(s.text(&commit()));
        }
        actions.extend(s.text(&append(200)));
        actions.extend(s.close());
        given(&actions)
    };
    assert!(owed_after(200) > 0, "24 kHz owes samples at a commit");
    assert_eq!(run(true), run(false));
}

#[test]
fn an_endpoint_leaves_nothing_to_commit() {
    let (mut s, _) = session(None);
    s.text(&update(json!({"type": "server_vad"})));
    s.text(&append(200));
    s.event(partial(0, &[(HELLO, 1)]));
    s.event(final_(0, &[(HELLO, 1)], Cause::Endpoint));
    assert_eq!(
        sent(s.text(&commit()))[0]["error"]["code"],
        "input_audio_buffer_commit_empty"
    );
}

#[test]
fn the_session_tells_the_server_its_lookahead_its_stop_and_when_it_is_closing() {
    let (mut s, _) = session(None);
    assert_eq!((s.lookahead_ms(), s.stop_ms()), (160, Some(800)));
    s.text(
        &json!({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "transcription": {"model": "voxasr-560"},
        "turn_detection": {"type": "server_vad", "silence_duration_ms": 700}}}}})
        .to_string(),
    );
    assert_eq!(
        s.stop_ms_at(800),
        Some(800),
        "a reopen opens with the new group's floor"
    );
    s.reopened(setup(560, 400));
    assert_eq!((s.lookahead_ms(), s.stop_ms()), (560, Some(700)));
    assert!(!s.closing());
    s.close();
    assert!(s.closing());
    assert!(
        s.text(&append(20)).is_empty(),
        "nothing is taken once closing"
    );
}

/// What an 8 kHz mu-law decoder owes after `bytes`.
fn mulaw_owed_after(bytes: usize) -> usize {
    let mut d = voxasr_audio::Input::new(Encoding::Mulaw, 8_000).unwrap();
    d.push(&vec![0xffu8; bytes], &mut Vec::new());
    d.tail().len()
}

#[test]
fn audio_across_a_format_change_is_all_counted() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    let first = audio_len(&s.text(&append(1000)));
    s.text(
        &json!({"type": "session.update", "session": {"type": "transcription",
        "audio": {"input": {"format": {"type": "audio/pcmu"}}}}})
        .to_string(),
    );
    let mulaw = json!({"type": "input_audio_buffer.append",
        "audio": base64::engine::general_purpose::STANDARD.encode(vec![0xffu8; 4000])});
    let second = audio_len(&s.text(&mulaw.to_string()));
    s.text(&commit());
    let done = sent(s.event(final_(0, &[], Cause::Finish)));
    let total = first + second + mulaw_owed_after(4000);
    assert_eq!(
        done[1]["usage"]["seconds"],
        ms(total as f64 / 16_000.0),
        "the flushed tail is in `second`"
    );
}

#[test]
fn held_audio_once_released_fixes_the_lookahead() {
    let (mut s, _) = session(None);
    s.text(&append(100));
    s.text(&update(Value::Null));
    let out = s.text(
        &json!({"type": "session.update", "session": {"type": "transcription",
        "audio": {"input": {"transcription": {"model": "voxasr-560"}}}}})
        .to_string(),
    );
    assert!(out.contains(&Action::Extra(Extra::IgnoredLookahead { asked_ms: 560 })));
}

#[test]
fn silent_commits_each_get_their_own_item() {
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    let mut ids = Vec::new();
    for _ in 0..2 {
        s.text(&append(100));
        s.text(&commit());
        let done = sent(s.event(final_(0, &[], Cause::Finish)));
        ids.push(done[0]["item_id"].clone());
    }
    assert_ne!(ids[0], ids[1]);
}

/// The first update's language reaches the stream before the audio held
/// for it; a later one goes in when it is given, from the next window the
/// engine steps; the same language again
/// changes nothing, and null is the server's again.
#[test]
fn an_updates_language_goes_to_the_stream_before_its_audio_and_later_as_given() {
    let mut s = prompted();
    s.text(&append(100));
    let out = s.text(&language(json!({"language": "de"})));
    let inputs = engine(&out);
    assert!(
        matches!(
            inputs.as_slice(),
            [Input::Prompt(Some(9)), Input::Audio(_), ..]
        ),
        "the prompt, then the held audio: {inputs:?}"
    );
    assert_eq!(s.prompt(), Some(9));
    s.text(&append(100));
    assert_eq!(
        prompts_given(&s.text(&language(json!({"language": "ja"})))),
        [Some(10)]
    );
    assert_eq!(
        prompts_given(&s.text(&language(json!({"language": "ja-JP"})))),
        []
    );
    assert_eq!(
        prompts_given(&s.text(&language(json!({"language": null})))),
        [None]
    );
    assert_eq!(s.prompt(), None);
}

#[test]
fn a_language_the_dictionary_lacks_is_an_error_and_nothing_changes() {
    let mut s = prompted();
    s.text(&language(json!({"language": "de"})));
    let out = s.text(&language(json!({"language": "xx"})));
    assert!(prompts_given(&out).is_empty());
    let e = sent(out);
    assert_eq!(kinds(&e), ["error"]);
    assert_eq!(e[0]["error"]["type"], "invalid_request_error");
    assert_eq!(e[0]["error"]["code"], "invalid_value");
    assert_eq!(
        e[0]["error"]["param"],
        "session.audio.input.transcription.language"
    );
    assert_eq!(s.prompt(), Some(9));
}

fn completed_languages(
    s: &mut Session,
    language: Option<&str>,
    prompt: Option<u32>,
) -> Option<Value> {
    s.text(&append(200));
    let out = s.event(Event::Final {
        utterance: 0,
        tokens: toks(&[(HELLO, 1)]),
        text: String::new(),
        cause: Cause::Endpoint,
        language: language.map(str::to_owned),
        prompt,
    });
    let e = sent(out);
    let c = e
        .iter()
        .find(|e| e["type"] == "conversation.item.input_audio_transcription.completed")
        .expect("completed");
    c.get("languages").cloned()
}

/// A final whose last window stepped at auto's id carries the detected
/// language as OpenAI documents it for gpt-transcribe, or `[]` where it has
/// none, whatever the session's language now is; one at another prompt, or
/// on a release without prompts, carries no `languages`.
#[test]
fn under_auto_completed_carries_the_detected_language() {
    let mut s = prompted();
    assert_eq!(
        completed_languages(&mut s, Some("de-DE"), Some(101)),
        Some(json!([{"code": "de"}]))
    );
    assert_eq!(
        completed_languages(&mut s, None, Some(101)),
        Some(json!([]))
    );
    assert_eq!(
        completed_languages(&mut s, Some("de-DE"), Some(9)),
        None,
        "at de"
    );
    s.text(&language(json!({"language": "de"})));
    assert_eq!(
        completed_languages(&mut s, Some("ja-JP"), Some(101)),
        Some(json!([{"code": "ja"}])),
        "the session at de now, its last window at auto"
    );
    let (mut s, _) = session(None);
    s.text(&update(Value::Null));
    assert_eq!(
        completed_languages(&mut s, Some("de-DE"), None),
        None,
        "no prompts"
    );
}
