//! The spill check's parts: a word's end from the server's own `words[]`,
//! the cut points a turn could end at, and whether a `Finalize` answer kept
//! the word and its punctuation or let them come back after it.

use voxasr_loadgen::spill::{Word, cuts, outcome, words};

fn word(w: &str, start: f64, end: f64) -> Word {
    Word {
        word: w.trim_end_matches([',', '.', '?', '!']).to_lowercase(),
        punctuated: w.to_owned(),
        start,
        end,
    }
}

#[test]
fn words_run_across_every_final_in_order() {
    let finals: Vec<serde_json::Value> = vec![
        serde_json::json!({"channel": {"alternatives": [{"transcript": "Those pretty", "words": [
            {"word": "those", "punctuated_word": "Those", "start": 1.115, "end": 1.195},
            {"word": "pretty", "punctuated_word": "pretty", "start": 1.435, "end": 1.515}]}]}}),
        serde_json::json!({"channel": {"alternatives": [{"transcript": "", "words": []}]}}),
        serde_json::json!({"channel": {"alternatives": [{"transcript": "wrongs,", "words": [
            {"word": "wrongs", "punctuated_word": "wrongs,", "start": 2.0, "end": 2.075}]}]}}),
    ];
    let got = words(&finals);
    let flat: Vec<(&str, &str, f64)> = got
        .iter()
        .map(|w| (w.word.as_str(), w.punctuated.as_str(), w.end))
        .collect();
    assert_eq!(
        flat,
        vec![
            ("those", "Those", 1.195),
            ("pretty", "pretty", 1.515),
            ("wrongs", "wrongs,", 2.075)
        ]
    );
}

/// A turn ends where the speaker pauses: a word whose next word starts at
/// least the pause later, and the clip's last word.
#[test]
fn a_cut_is_a_word_before_a_pause_and_the_last_word() {
    let w = [
        word("a", 0.0, 0.5),
        word("b", 0.6, 1.0),
        word("c", 1.5, 2.0),
        word("d", 2.1, 2.4),
    ];
    assert_eq!(cuts(&w, 0.3), vec![1, 3]);
    assert_eq!(cuts(&w, 0.6), vec![3]);
    assert_eq!(cuts(&w, 0.05), vec![0, 1, 2, 3]);
    assert!(cuts(&[], 0.3).is_empty());
    // A pause of exactly the minimum counts.
    let exact = [word("a", 0.0, 0.5), word("b", 0.75, 1.0)];
    assert_eq!(cuts(&exact, 0.25), vec![0, 1]);
}

#[test]
fn an_answer_ending_with_the_word_and_its_punctuation_kept_both() {
    let o = outcome(
        &word("art.", 4.0, 4.3),
        "for still temptation follows where thou art.",
        "",
    );
    assert!(
        o.word_kept && o.punct_kept && !o.spilled && !o.lost(),
        "{o:?}"
    );
    assert_eq!(o.punct, Some('.'));
}

/// No audio follows the cut, so anything after the answer is what the
/// model gave for audio before it: a loss, whatever the word's attribution.
#[test]
fn anything_after_the_answer_is_lost_from_it_and_nothing_after_is_none() {
    let spilled = outcome(
        &word("opaque", 10.0, 10.6),
        "loses itself in the opa",
        "que",
    );
    assert!(spilled.spilled && spilled.lost(), "{spilled:?}");
    // The pause found came after the next word too: the answer holds both,
    // nothing came back, and that is no loss.
    let both = outcome(
        &word("good", 11.0, 11.5),
        "taken her into his good graces",
        "",
    );
    assert!(!both.word_kept && !both.spilled && !both.lost(), "{both:?}");
}

/// A split turn: "Hello, how are" committed, "you" opened the next turn.
#[test]
fn a_word_missing_from_the_answer_and_opening_what_follows_spilled() {
    let o = outcome(&word("you", 1.0, 1.2), "Hello, how are", "you uh but");
    assert!(!o.word_kept && o.word_spilled && o.lost(), "{o:?}");
    let other = outcome(&word("you", 1.0, 1.2), "Hello, how are", "uh");
    assert!(!other.word_spilled && other.lost(), "{other:?}");
}

#[test]
fn punctuation_missing_from_the_answer_is_lost_and_spilled_if_it_opens_what_follows() {
    let spilled = outcome(
        &word("commits,", 3.0, 3.6),
        "Those pretty wrongs that liberty commits",
        ", when I am",
    );
    assert!(
        spilled.word_kept && !spilled.punct_kept && spilled.punct_spilled && spilled.lost(),
        "{spilled:?}"
    );
    let gone = outcome(
        &word("commits,", 3.0, 3.6),
        "Those pretty wrongs that liberty commits",
        "",
    );
    assert!(
        gone.word_kept && !gone.punct_kept && !gone.punct_spilled && !gone.lost(),
        "{gone:?}"
    );
}

/// The word and its punctuation both came back after the cut, as one
/// token: the whole word spilled, its punctuation with it.
#[test]
fn a_spilled_word_carries_its_punctuation_with_it() {
    let o = outcome(
        &word("heart,", 2.0, 2.4),
        "absent from thy",
        "heart, thy beauty",
    );
    assert!(!o.word_kept && o.word_spilled && o.punct_spilled, "{o:?}");
}

#[test]
fn a_word_with_no_punctuation_needs_none() {
    let o = outcome(&word("thy", 2.0, 2.2), "absent from thy", "");
    assert!(o.word_kept && o.punct_kept && !o.lost(), "{o:?}");
    assert_eq!(o.punct, None);
    // An earlier word's punctuation at the answer's end is not this word's.
    let earlier = outcome(&word("when,", 2.0, 2.2), "liberty commits.", "when, I am");
    assert!(!earlier.word_kept && !earlier.punct_kept, "{earlier:?}");
}

/// A double playing that split: the `Finalize` answer is "Hello, how
/// are" and "you" comes in the close's final.
async fn spilling_double() -> std::net::SocketAddr {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    tokio::spawn(async move {
        let (sock, _) = tcp.accept().await.unwrap();
        let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();
        let result = |text: &str, start: f64, duration: f64, from_finalize: bool| {
            Message::Text(
                serde_json::json!({"type": "Results", "is_final": true, "from_finalize": from_finalize,
                    "start": start, "duration": duration,
                    "channel": {"alternatives": [{"transcript": text, "words": []}]}})
                .to_string()
                .into(),
            )
        };
        while let Some(Ok(m)) = ws.next().await {
            let Message::Text(t) = m else { continue };
            if t.contains("Finalize") {
                ws.send(result("Hello, how are", 0.0, 1.0, true))
                    .await
                    .unwrap();
            } else if t.contains("CloseStream") {
                ws.send(result("you uh", 1.0, 0.5, false)).await.unwrap();
                ws.close(Some(tokio_tungstenite::tungstenite::protocol::CloseFrame {
                    code:
                        tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Normal,
                    reason: "".into(),
                }))
                .await
                .unwrap();
                break;
            }
        }
    });
    addr
}

#[tokio::test]
async fn what_comes_after_the_answer_is_kept_apart_from_it() {
    let addr = spilling_double().await;
    let f = voxasr_loadgen::spill::finalize_at(
        addr,
        "encoding=linear16&sample_rate=16000",
        &[0u8; 640],
        0,
        640,
        std::time::Duration::ZERO,
        std::time::Duration::from_secs(5),
    )
    .await
    .unwrap();
    assert_eq!(
        (f.answer.as_str(), f.after.as_str(), f.cut_s),
        ("Hello, how are", "you uh", 1.0)
    );
    let o = outcome(&word("you", 0.8, 1.0), &f.answer, &f.after);
    assert!(!o.word_kept && o.word_spilled, "{o:?}");
}

fn tone(seconds: f64, amplitude: f64) -> Vec<i16> {
    (0..(seconds * 16_000.0) as usize)
        .map(|i| {
            (amplitude * 32767.0 * (i as f64 * 440.0 * std::f64::consts::TAU / 16_000.0).sin())
                as i16
        })
        .collect()
}

/// A second of tone, a second of near silence, a second of tone.
fn tone_gap_tone() -> Vec<i16> {
    let hiss: Vec<i16> = (0..16_000)
        .map(|i| if i % 2 == 0 { 3 } else { -3 })
        .collect();
    [tone(1.0, 0.5), hiss, tone(1.0, 0.5)].concat()
}

#[test]
fn a_frame_s_level_is_its_rms_in_dbfs() {
    let l = voxasr_loadgen::spill::levels(&tone(0.1, 0.5));
    assert_eq!(l.len(), 5);
    // A sine's RMS is its amplitude over root 2: 0.5 is about -9 dBFS.
    assert!(l.iter().all(|&db| (db + 9.03).abs() < 0.1), "{l:?}");
    assert_eq!(voxasr_loadgen::spill::levels(&[0; 320]), vec![-120.0]);
}

/// Where speech pauses in the audio, not where the model emitted: the start
/// of the last quiet run of at least the pause after speech before a bound,
/// or the clip's end; and where speech next starts.
#[test]
fn a_pause_starts_where_the_audio_goes_quiet_for_long_enough() {
    use voxasr_loadgen::spill::{levels, pause_before, speech_start};
    let l = levels(&tone_gap_tone());
    // Bounded by the next word's start: the gap.
    assert_eq!(pause_before(&l, 0.0, 2.0, 20.0, 0.2), Some(1.0));
    assert_eq!(speech_start(&l, 1.0, 20.0), Some(2.0));
    // Unbounded: the latest pause, speech to the clip's end pausing there.
    assert_eq!(pause_before(&l, 0.0, 3.1, 20.0, 0.2), Some(3.0));
    // A gap shorter than the pause is no pause.
    assert_eq!(pause_before(&l, 0.0, 2.0, 20.0, 1.5), None);
    // No speech since `from`, or the pause at or past `before`: none.
    assert_eq!(pause_before(&l, 1.2, 1.9, 20.0, 0.2), None);
    assert_eq!(pause_before(&l, 0.0, 1.0, 20.0, 0.2), None);
    assert_eq!(speech_start(&l, 3.0, 20.0), None);
}

fn hiss(seconds: f64) -> Vec<i16> {
    (0..(seconds * 16_000.0) as usize)
        .map(|i| if i % 2 == 0 { 3 } else { -3 })
        .collect()
}

/// The edges of a pause: a quiet run of exactly the pause counts, the last
/// pause wins over an earlier one, and a short quiet run that reaches the
/// clip's end is a pause there. (Each clip is a tenth quiet or more, which
/// the floor is judged from.)
#[test]
fn a_pause_is_the_last_quiet_run_long_enough_or_reaching_the_end() {
    use voxasr_loadgen::spill::{levels, pause_before};
    let exact = levels(&[hiss(0.5), tone(1.0, 0.5), hiss(0.2), tone(1.0, 0.5)].concat());
    assert_eq!(pause_before(&exact, 0.6, 2.0, 20.0, 0.2), Some(1.5));
    assert_eq!(pause_before(&exact, 0.6, 2.0, 20.0, 0.22), None);
    let two = levels(&[tone(1.0, 0.5), hiss(1.0), tone(1.0, 0.5), hiss(0.5)].concat());
    assert_eq!(pause_before(&two, 0.0, 4.0, 20.0, 0.2), Some(3.0));
    let short_end = levels(&[hiss(1.0), tone(1.0, 0.5), hiss(0.1)].concat());
    assert_eq!(pause_before(&short_end, 0.0, 3.0, 20.0, 0.2), Some(2.0));
}

/// The cuts a clip gets: a word whose speech ends with no speech in the
/// `after` and 40 ms that follow, else a skip with the reason's times. Cut
/// at the emitted end, a word whose next onset falls inside that is skipped:
/// the cut would carry the next word's start, and its pieces would come
/// back after the answer as a spill that is not one.
#[test]
fn a_cut_holds_no_speech_after_its_words_end() {
    use voxasr_loadgen::spill::{Cut, WordEnd, cut_points, levels};
    // Tone 0.5 to 1.5 s, quiet 1.5 to 1.6 s, tone 1.6 to 2.6 s, quiet to 3.6 s.
    let l = levels(
        &[
            hiss(0.5),
            tone(1.0, 0.5),
            hiss(0.1),
            tone(1.0, 0.5),
            hiss(1.0),
        ]
        .concat(),
    );
    let w = [word("a", 0.6, 1.5), word("b", 2.0, 2.6)];
    let emitted = cut_points(&w, &l, 3.6, 0.16, 0.3, WordEnd::Emitted, 20.0);
    assert_eq!(
        emitted,
        vec![
            Cut::Skipped {
                word: 0,
                end_s: Some(1.5),
                next_speech_s: Some(1.6)
            },
            Cut::At {
                word: 1,
                end_s: 2.6
            },
        ]
    );
    // In the audio, the word's pause must be the `after` and 40 ms long:
    // the 100 ms gap is none, and the next word's onset holds no cut.
    let audio = cut_points(&w, &l, 3.6, 0.16, 0.3, WordEnd::Audio, 20.0);
    assert_eq!(
        audio,
        vec![
            Cut::Skipped {
                word: 0,
                end_s: None,
                next_speech_s: None
            },
            Cut::At {
                word: 1,
                end_s: 2.6
            },
        ]
    );
}
