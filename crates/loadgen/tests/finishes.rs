//! The finish-words check's parts: where a caller finalizes, the alignment
//! of a transcript to its reference, the edits near a finish, and where a
//! finish falls in the reference.

use voxasr_loadgen::finishes::{
    ClipReport, Op, Pause, Settings, Summary, align, check_clip, edits_near, held_back, pauses,
    reference_at, tokens, words_before,
};
use voxasr_loadgen::spill::Word;
use voxasr_loadgen::wer::{errors, normalise};

/// 20 ms frames in dBFS: speech at -20, quiet at -90; the floor is the
/// quietest tenth, so clips here keep at least a tenth quiet.
fn frames(runs: &[(bool, usize)]) -> Vec<f64> {
    runs.iter()
        .flat_map(|&(speech, n)| std::iter::repeat_n(if speech { -20.0 } else { -90.0 }, n))
        .collect()
}

#[test]
fn a_pause_is_a_quiet_run_after_speech_at_least_the_minimum() {
    // 160 ms is 8 frames: a run of 8 is a pause, a run of 7 is not.
    let l = frames(&[
        (false, 20),
        (true, 10),
        (false, 8),
        (true, 10),
        (false, 7),
        (true, 10),
    ]);
    assert_eq!(
        pauses(&l, 20.0, 0.16),
        vec![Pause {
            start_s: 0.6,
            end_s: Some(0.76)
        }]
    );
}

#[test]
fn quiet_before_any_speech_is_no_pause() {
    let l = frames(&[(false, 30), (true, 10), (false, 3), (true, 10)]);
    assert_eq!(pauses(&l, 20.0, 0.16), vec![]);
}

#[test]
fn a_quiet_run_to_the_clips_end_is_a_pause_with_no_end() {
    let l = frames(&[(false, 5), (true, 10), (false, 12), (true, 10), (false, 9)]);
    assert_eq!(
        pauses(&l, 20.0, 0.16),
        vec![
            Pause {
                start_s: 0.3,
                end_s: Some(0.54)
            },
            Pause {
                start_s: 0.74,
                end_s: None
            }
        ]
    );
    // One frame short of the minimum at the end: none there.
    let l = frames(&[(false, 5), (true, 10), (false, 12), (true, 10), (false, 7)]);
    assert_eq!(pauses(&l, 20.0, 0.16).len(), 1);
}

#[test]
fn a_pause_is_judged_against_the_clips_floor_plus_the_margin() {
    // Quiet at -50 over a floor of -90: 40 dB over it, so speech at a 20 dB
    // margin and quiet at a 50 dB one.
    let mut l = frames(&[(false, 10), (true, 10)]);
    l.extend(std::iter::repeat_n(-50.0, 10));
    l.extend(frames(&[(true, 10)]));
    assert_eq!(pauses(&l, 20.0, 0.16), vec![]);
    assert_eq!(pauses(&l, 50.0, 0.16).len(), 1);
}

fn w(text: &str) -> Vec<String> {
    normalise(text)
}

/// The hypothesis the ops make of `reference`, taking inserted and
/// substituted words from `hypothesis` in order.
fn replay(ops: &[Op], reference: &[String], hypothesis: &[String]) -> Vec<String> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    for op in ops {
        match op {
            Op::Same => {
                out.push(reference[i].clone());
                assert_eq!(reference[i], hypothesis[j], "a Same pairs equal words");
                (i, j) = (i + 1, j + 1);
            }
            Op::Sub => {
                assert_ne!(reference[i], hypothesis[j], "a Sub pairs unequal words");
                out.push(hypothesis[j].clone());
                (i, j) = (i + 1, j + 1);
            }
            Op::Del => i += 1,
            Op::Ins => {
                out.push(hypothesis[j].clone());
                j += 1;
            }
        }
    }
    assert_eq!((i, j), (reference.len(), hypothesis.len()));
    out
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// `wer::errors` is a second implementation of the counts.
#[test]
fn an_alignment_has_the_fewest_edits_and_makes_the_hypothesis() {
    let mut rng = Rng(0x5eed_f00d);
    let vocabulary = ["a", "b", "c", "d"];
    for case in 0..2_000 {
        let mut words = |n: u64| -> Vec<String> {
            (0..rng.below(n))
                .map(|_| vocabulary[rng.below(4) as usize].to_owned())
                .collect()
        };
        let (r, h) = (words(9), words(9));
        let ops = align(&r, &h);
        let want = errors(&r, &h);
        let count = |o: Op| ops.iter().filter(|&&x| x == o).count();
        assert_eq!(
            (count(Op::Sub), count(Op::Del), count(Op::Ins)),
            (want.substitutions, want.deletions, want.insertions),
            "case {case}: {r:?} to {h:?}: {ops:?}"
        );
        assert_eq!(replay(&ops, &r, &h), h, "case {case}");
    }
}

#[test]
fn a_boundary_falls_after_the_reference_words_aligned_before_it() {
    let r = w("the cat sat on the mat");
    // "the cat" | "sad on a the mat": a substitution, then an insertion.
    let h = w("the cat sad on a the mat");
    let ops = align(&r, &h);
    assert_eq!(reference_at(&ops, 2), 2);
    assert_eq!(reference_at(&ops, 3), 3);
    // After the inserted "a", still before the second "the".
    assert_eq!(reference_at(&ops, 5), 4);
    assert_eq!(reference_at(&ops, 7), 6);
    // A deletion right after a boundary falls after it.
    let ops = align(&r, &w("the cat on the mat"));
    assert_eq!(ops[2], Op::Del);
    assert_eq!(reference_at(&ops, 2), 2);
    assert_eq!(reference_at(&ops, 3), 4);
    assert_eq!(reference_at(&ops, 0), 0);
}

#[test]
fn edits_near_a_boundary_count_only_within_the_window() {
    let r = w("one two three four five six seven eight");
    // A substitution at word 1, a deletion at word 4, an insertion before
    // word 7.
    let h = w("one too three four six seven extra eight");
    let ops = align(&r, &h);
    // Window of 2 around the boundary before word 4: words 2 to 5.
    assert_eq!(edits_near(&ops, 4, 2), 1, "{ops:?}");
    // Around word 2: words 0 to 3, the substitution.
    assert_eq!(edits_near(&ops, 2, 2), 1);
    // Around word 6: words 4 to 7, the deletion and the insertion.
    assert_eq!(edits_near(&ops, 6, 2), 2);
    assert_eq!(edits_near(&ops, 4, 8), 3);
    assert_eq!(edits_near(&ops, 4, 0), 0);
    // An insertion at either edge of the window counts.
    let ops = align(&w("a b c d"), &w("x a b c d y"));
    assert_eq!(edits_near(&ops, 2, 2), 2, "{ops:?}");
    assert_eq!(edits_near(&ops, 2, 1), 0);
}

fn word(text: &str, start: f64) -> Word {
    Word {
        word: text.to_lowercase(),
        punctuated: text.to_owned(),
        start,
        end: start + 0.1,
    }
}

#[test]
fn the_words_before_a_pause_are_those_starting_before_its_middle() {
    let words = [
        word("Hello,", 0.2),
        word("how", 0.9),
        word("are", 1.4),
        word("you", 2.1),
    ];
    let pause = |start_s: f64, end_s: Option<f64>| Pause { start_s, end_s };
    assert_eq!(words_before(&words, &pause(1.6, Some(2.2))), 3);
    // The next word stamped on the frame before its sound starts.
    assert_eq!(words_before(&words, &pause(1.5, Some(2.15))), 3);
    // The word before the pause stamped well into it.
    assert_eq!(words_before(&words, &pause(1.2, Some(2.5))), 3);
    assert_eq!(words_before(&words, &pause(1.0, Some(1.6))), 2);
    assert_eq!(words_before(&words, &pause(0.0, Some(0.2))), 0);
    assert_eq!(words_before(&words, &pause(2.5, None)), 4);
}

#[test]
fn an_answer_ending_short_of_or_past_the_words_before_its_pause_held_them() {
    let whole = w("one two three four five");
    assert_eq!(held_back(&whole, 3, &w("one two three"), 3), Some(0));
    assert_eq!(held_back(&whole, 3, &w("one two"), 3), Some(1));
    assert_eq!(held_back(&whole, 3, &w("one"), 3), Some(2));
    assert_eq!(held_back(&whole, 3, &w("one two three four"), 3), Some(-1));
    assert_eq!(
        held_back(&whole, 3, &w("one two three four five"), 3),
        Some(-2)
    );
    // A word split or added earlier moves nothing: only the last word counts.
    assert_eq!(held_back(&whole, 3, &w("on e two three"), 3), Some(0));
    assert_eq!(held_back(&whole, 3, &w("x"), 3), None);
    assert_eq!(held_back(&whole, 3, &w("one"), 1), None);
    assert_eq!(held_back(&whole, 3, &w("one"), 2), Some(2));
    // No answer holds back every word before the pause.
    assert_eq!(held_back(&whole, 3, &[], 3), Some(3));
    assert_eq!(held_back(&whole, 0, &[], 3), Some(0));
    // On a tie, held back first.
    let twice = w("a b a");
    assert_eq!(held_back(&twice, 2, &w("a"), 3), Some(1));
}

#[test]
fn tokens_are_the_normalised_words_in_order() {
    let words = [
        word("Well-known", 0.0),
        word("cat's.", 0.5),
        word("Ok", 0.9),
    ];
    assert_eq!(tokens(&words), w("well known cat's ok"));
}

/// A double playing a server: a session without `Finalize` gets `WHOLE` at
/// its close, with its words' emitted times; one with gets `answers[k]` for
/// its k-th `Finalize`, none past them, and `rest` at its close.
async fn double(answers: &'static [&'static str], rest: &'static str) -> std::net::SocketAddr {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let result = |text: &str, start: f64, from_finalize: bool| {
        let words: Vec<serde_json::Value> = text
            .split_whitespace()
            .enumerate()
            .map(|(k, p)| {
                let at = WHOLE
                    .iter()
                    .find(|(w, _)| *w == p)
                    .map_or(start + 0.5 * k as f64, |&(_, t)| t);
                serde_json::json!({"word": p.trim_end_matches([',', '.']).to_lowercase(),
                    "punctuated_word": p, "start": at, "end": at + 0.3})
            })
            .collect();
        Message::Text(
            serde_json::json!({"type": "Results", "is_final": true, "from_finalize": from_finalize,
                "start": start, "duration": 0.5,
                "channel": {"alternatives": [{"transcript": text, "words": words}]}})
            .to_string()
            .into(),
        )
    };
    tokio::spawn(async move {
        loop {
            let (sock, _) = tcp.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(sock).await.unwrap();
            let (mut k, mut at) = (0, 0.0);
            while let Some(Ok(m)) = ws.next().await {
                let Message::Text(t) = m else { continue };
                if t.contains("Finalize") {
                    k += 1;
                    // Finalizes past the answers go unanswered.
                    if let Some(text) = answers.get(k - 1) {
                        ws.send(result(text, at, true)).await.unwrap();
                        at += 0.5 * text.split_whitespace().count() as f64;
                    }
                } else if t.contains("CloseStream") {
                    let whole: Vec<&str> = WHOLE.iter().map(|(w, _)| *w).collect();
                    let text = if k == 0 {
                        whole.join(" ")
                    } else {
                        rest.to_owned()
                    };
                    ws.send(result(&text, at, false)).await.unwrap();
                    ws.close(Some(tokio_tungstenite::tungstenite::protocol::CloseFrame {
                        code: tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Normal,
                        reason: "".into(),
                    }))
                    .await
                    .unwrap();
                    break;
                }
            }
        }
    });
    addr
}

/// The whole stream's words and their emitted starts: two in each phrase of
/// `three_phrases`.
const WHOLE: [(&str, f64); 6] = [
    ("one", 0.2),
    ("two", 0.6),
    ("three", 1.7),
    ("four", 2.1),
    ("five", 3.2),
    ("six", 3.6),
];

/// Speech, a 0.5 s pause, speech, a 0.5 s pause, speech, as linear16.
fn three_phrases() -> Vec<u8> {
    let tone = |n: usize| -> Vec<i16> {
        (0..n)
            .map(|i| {
                (16_000.0 * (i as f64 * 440.0 * std::f64::consts::TAU / 16_000.0).sin()) as i16
            })
            .collect()
    };
    [
        tone(16_000),
        vec![0; 8_000],
        tone(16_000),
        vec![0; 8_000],
        tone(16_000),
    ]
    .concat()
    .iter()
    .flat_map(|s| s.to_le_bytes())
    .collect()
}

async fn check(answers: &'static [&'static str], rest: &'static str) -> ClipReport {
    let addr = double(answers, rest).await;
    check_clip(
        addr,
        "encoding=linear16&sample_rate=16000",
        "c1",
        "one two three four five six",
        &three_phrases(),
        &Settings::default(),
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn a_finalize_goes_after_into_each_pause_and_each_is_answered() {
    let r = check(&["one two", "three four"], "five six").await;
    let at: Vec<f64> = r.cuts.iter().map(|c| c.finalize_s).collect();
    assert_eq!(at, vec![1.16, 2.66], "{r:#?}");
    assert_eq!((r.finalizes, r.answered), (2, 2));
    assert_eq!(
        r.cuts.iter().map(|c| c.reference_at).collect::<Vec<_>>(),
        vec![2, 4]
    );
    assert!(
        r.cuts
            .iter()
            .all(|c| c.edits_finalized == 0 && c.held_back == Some(0)),
        "{r:#?}"
    );
    assert_eq!((r.finalized.edits(), r.whole.edits()), (0, 0));
    assert_eq!(r.whole_finals, ["one two three four five six"]);
    assert_eq!(
        r.finalized_finals,
        [
            ("one two".to_owned(), true),
            ("three four".to_owned(), true),
            ("five six".to_owned(), false)
        ]
    );
}

#[tokio::test]
async fn a_word_held_past_its_finish_is_counted_as_held_back() {
    // The whole stream puts "two" before the first pause ends; the first
    // answer lacks it and the next final opens with it.
    let r = check(&["one", "two three four"], "five six").await;
    assert_eq!(r.cuts[0].held_back, Some(1), "{r:#?}");
    assert_eq!(r.cuts[0].reference_at, 2);
    assert_eq!(r.cuts[1].held_back, Some(0), "{r:#?}");
    // Nothing lost or added: the words are all there.
    assert_eq!(r.finalized.edits(), 0);
}

#[tokio::test]
async fn a_word_given_twice_around_a_finish_is_an_edit_near_it() {
    let r = check(&["one two", "two three four"], "five six").await;
    assert_eq!(r.cuts[0].edits_finalized, 1, "{r:#?}");
    assert_eq!(r.cuts[0].held_back, Some(0), "{r:#?}");
    assert_eq!(r.cuts[0].edits_whole, 0);
    assert_eq!(r.cuts[1].edits_finalized, 0, "{r:#?}");
    assert_eq!((r.finalized.insertions, r.whole.edits()), (1, 0));
}

#[tokio::test]
async fn a_word_lost_at_a_finish_is_an_edit_near_it() {
    let r = check(&["one two", "four"], "five six").await;
    assert_eq!(r.cuts[1].edits_finalized, 1, "{r:#?}");
    assert_eq!(r.cuts[1].edits_whole, 0, "{r:#?}");
    assert_eq!(r.finalized.deletions, 1);
}

#[tokio::test]
async fn a_finalize_with_no_answer_is_counted() {
    let r = check(&["one two"], "three four five six").await;
    assert_eq!((r.finalizes, r.answered), (2, 1), "{r:#?}");
    assert_eq!(r.cuts[1].held_back, None, "{r:#?}");
    assert_eq!(r.finalized.edits(), 0);
}

#[tokio::test]
async fn the_summary_counts_each_finish_worse_better_and_held() {
    let held = check(&["one", "two three four"], "five six").await;
    let twice = check(&["one two", "two three four"], "five six").await;
    let unanswered = check(&["one two"], "three four five six").await;
    let mut s = Summary::default();
    s.add(&held);
    assert!(s.complete());
    s.add(&twice);
    assert_eq!(
        (s.clips, s.cuts, s.answered, s.failed),
        (2, 4, 4, 0),
        "{s:#?}"
    );
    assert_eq!((s.cuts_worse, s.cuts_better), (1, 0), "{s:#?}");
    assert_eq!((s.cuts_held_back, s.cuts_held_forward), (1, 0), "{s:#?}");
    assert_eq!((s.edits_near_finalized, s.edits_near_whole), (1, 0));
    assert_eq!((s.finalized.insertions, s.whole.words), (1, 12));
    // A finish better finalized than whole, one holding more words and
    // one holding as many.
    let mut better = twice.clone();
    let c = &mut better.cuts[0];
    std::mem::swap(&mut c.edits_whole, &mut c.edits_finalized);
    c.held_back = Some(-2);
    better.cuts[1].held_back = Some(0);
    s.add(&better);
    assert_eq!((s.cuts_worse, s.cuts_better), (1, 1), "{s:#?}");
    assert_eq!((s.cuts_held_back, s.cuts_held_forward), (1, 1), "{s:#?}");
    s.add(&unanswered);
    assert!(!s.complete());
    let mut failed = Summary::default();
    failed.fail();
    assert_eq!(
        (failed.clips, failed.failed, failed.complete()),
        (1, 1, false)
    );
}

#[tokio::test]
async fn only_pauses_of_the_minimum_get_a_finalize_after_into_them() {
    let addr = double(&["one two", "three four"], "five six").await;
    let run = |min_pause_s: f64| {
        let audio = three_phrases();
        async move {
            check_clip(
                addr,
                "encoding=linear16&sample_rate=16000",
                "c1",
                "one two three four five six",
                &audio,
                &Settings {
                    min_pause_s,
                    ..Settings::default()
                },
            )
            .await
            .unwrap()
        }
    };
    // The clip's two pauses are 0.5 s: a minimum of 0.5 takes both, still
    // 160 ms into each; 0.52 takes none.
    let r = run(0.5).await;
    let at: Vec<f64> = r.cuts.iter().map(|c| c.finalize_s).collect();
    assert_eq!(at, vec![1.16, 2.66], "{r:#?}");
    let r = run(0.52).await;
    assert_eq!((r.finalizes, r.cuts.len()), (0, 0), "{r:#?}");
    assert_eq!(
        r.finalized_finals,
        [("one two three four five six".to_owned(), false)]
    );
}
