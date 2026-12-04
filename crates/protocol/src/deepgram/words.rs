//! An utterance's tokens as Deepgram words, timed by their encoder frames.

use serde::Serialize;
use voxasr_engine::engine::Token;
use voxasr_engine::framing::Framing;
use voxasr_engine::text::Text;

const RATE: f64 = 16_000.0;

/// Where a stream's encoder frames sit in its audio, in seconds.
#[derive(Debug, Clone, Copy)]
pub struct Timeline {
    framing: Framing,
    hop: usize,
}

impl Timeline {
    /// `hop`: samples between feature frames.
    pub fn new(framing: Framing, hop: usize) -> Self {
        Self { framing, hop }
    }

    /// Feature frame `i` stands for the hop centred on it, as the engine's
    /// cut has it (`Framing::cut`); encoder frame `j` for its feature frames.
    fn feature_edge(&self, i: isize) -> f64 {
        let hop = self.hop as isize;
        (hop * i - hop / 2).max(0) as f64 / RATE
    }

    pub fn frame_start(&self, j: usize) -> f64 {
        self.feature_edge(self.framing.frame_start(j))
    }

    pub fn frame_end(&self, j: usize) -> f64 {
        self.feature_edge(self.framing.frame_start(j) + self.framing.subsampling() as isize)
    }

    /// The end of the window that holds encoder frame `j`: its last frame's
    /// end, where its `Stepped` puts the audio stepped.
    pub fn window_end(&self, j: usize) -> f64 {
        let frames = self.framing.frames();
        self.frame_end((j / frames + 1) * frames - 1)
    }

    /// The time `samples` 16 kHz samples in.
    pub fn at(samples: u64) -> f64 {
        samples as f64 / RATE
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Word {
    /// Lower case, without leading or trailing punctuation.
    pub word: String,
    pub start: f64,
    pub end: f64,
    pub confidence: f64,
    /// As decoded.
    pub punctuated_word: String,
    /// The final's detected language under `language=multi`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
}

/// Times in messages, to the millisecond.
pub fn ms(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// One word per piece that starts a word, with the pieces after it. A word
/// that starts with punctuation other than an opening mark joins the word
/// before it, as the transcript's clean-up drops the space before such
/// punctuation. The first word
/// may continue one a finish split. A word ends with its last piece holding
/// a letter or digit: a mark after that is the word's text, not its time.
/// Words emitted on one encoder frame share it: each ends where the next
/// starts.
pub fn words(text: &Text, timeline: &Timeline, tokens: &[Token]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let mut j = i + 1;
        while j < tokens.len() && !text.starts_word(tokens[j].id) {
            j += 1;
        }
        let group = &tokens[i..j];
        let ids: Vec<i32> = group.iter().map(|t| t.id).collect();
        let s = text.segment(&ids);
        let start = ms(timeline.frame_start(group[0].frame));
        let spoken = group
            .iter()
            .rev()
            .find(|t| has_letter_or_digit(text, t.id))
            .map(|t| ms(timeline.frame_end(t.frame)));
        i = j;
        if s.is_empty() {
            continue;
        }
        if s.starts_with(|c| text.is_punctuation(c) && !text.opens(c))
            && let Some(prev) = out.last_mut()
        {
            prev.punctuated_word = text.clean(&format!("{}{s}", prev.punctuated_word));
            prev.word = bare(text, &prev.punctuated_word);
            if let Some(end) = spoken {
                prev.end = end;
            }
            continue;
        }
        let end = spoken.unwrap_or_else(|| ms(timeline.frame_end(group[group.len() - 1].frame)));
        out.push(Word {
            word: bare(text, &s),
            start,
            end,
            confidence: 1.0,
            punctuated_word: s,
            language: None,
        });
    }
    for k in 1..out.len() {
        let next = out[k].start;
        let w = &mut out[k - 1];
        w.end = w.end.min(next).max(w.start);
    }
    out
}

fn has_letter_or_digit(text: &Text, token: i32) -> bool {
    text.segment(&[token]).chars().any(char::is_alphanumeric)
}

fn bare(text: &Text, punctuated: &str) -> String {
    let b = punctuated.trim_matches(|c| text.is_punctuation(c));
    if b.is_empty() { punctuated } else { b }.to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    const U: char = '\u{2581}';

    fn text() -> Text {
        let pieces = [
            "<unk>",
            "\u{2581}Hello",
            ",",
            "\u{2581}wor",
            "ld",
            ".",
            "\u{2581}",
            "?",
            "\u{2581}It",
            "'s",
            "\u{2581}U",
            ".",
            "S",
            "\u{2581}5",
            "0",
            "!",
        ];
        Text::new(
            pieces.iter().map(|s| s.to_string()).collect(),
            &[".".into(), ",".into(), "?".into(), "!".into()],
        )
        .unwrap()
    }

    fn timeline() -> Timeline {
        // The prototype's 160 ms export: encoder frame 0 stands for feature
        // frames 9 to 16, 85 ms to 165 ms.
        Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160)
    }

    fn toks(ids_frames: &[(i32, usize)]) -> Vec<Token> {
        ids_frames
            .iter()
            .map(|&(id, frame)| Token { id, frame })
            .collect()
    }

    #[test]
    fn encoder_frames_are_80_ms_apart_from_the_pre_encode_lag() {
        let t = timeline();
        assert_eq!(ms(t.frame_start(0)), 0.085);
        assert_eq!(ms(t.frame_end(0)), 0.165);
        assert_eq!(ms(t.frame_start(10)), 0.885);
        assert_eq!(ms(t.frame_end(10)), 0.965);
        // NeMo's short first chunk: frame 0 is padding but for feature frame 0.
        let short = Timeline::new(Framing::new(9, 25, 16, 2).unwrap(), 160);
        assert_eq!(short.frame_start(0), 0.0);
        assert_eq!(ms(short.frame_end(0)), 0.005);
        assert_eq!(ms(short.frame_end(1)), 0.085);
    }

    #[test]
    fn a_word_spans_its_pieces_and_takes_its_punctuation() {
        let w = words(
            &text(),
            &timeline(),
            &toks(&[(1, 0), (2, 1), (3, 3), (4, 4), (5, 4), (6, 6), (7, 6)]),
        );
        let got: Vec<_> = w
            .iter()
            .map(|w| (w.word.as_str(), w.punctuated_word.as_str(), w.start, w.end))
            .collect();
        // "▁" then "?" is punctuation alone: it joins "world.", and the run
        // of two marks keeps its last, as the transcript's clean-up does.
        // The marks are text: each word ends with its last letter.
        assert_eq!(
            got,
            [
                ("hello", "Hello,", 0.085, 0.165),
                ("world", "world?", 0.325, 0.485),
            ]
        );
        assert!(w.iter().all(|w| w.confidence == 1.0));
    }

    #[test]
    fn a_mark_after_a_word_changes_its_text_and_not_its_end() {
        // ",", "." and a "\u{2581}" "?" group each on a later frame than the
        // word's last letter or digit.
        let w = words(
            &text(),
            &timeline(),
            &toks(&[
                (1, 1),
                (2, 3),
                (3, 5),
                (4, 6),
                (5, 9),
                (13, 10),
                (6, 12),
                (7, 14),
            ]),
        );
        let got: Vec<_> = w
            .iter()
            .map(|w| (w.word.as_str(), w.punctuated_word.as_str(), w.start, w.end))
            .collect();
        assert_eq!(
            got,
            [
                ("hello", "Hello,", 0.165, 0.245),
                ("world", "world.", 0.485, 0.645),
                ("5", "5?", 0.885, 0.965),
            ]
        );
        // Digits after a mark are the word's, and so is their time; a group
        // with neither letter nor digit keeps its own span.
        let span = |t: &[(i32, usize)]| -> Vec<(String, f64, f64)> {
            words(&text(), &timeline(), &toks(t))
                .into_iter()
                .map(|w| (w.punctuated_word, w.start, w.end))
                .collect()
        };
        assert_eq!(
            span(&[(13, 0), (6, 2), (5, 2), (14, 3)]),
            [("5.0".to_owned(), 0.085, 0.405)]
        );
        assert_eq!(
            span(&[(13, 0), (6, 2), (5, 2), (14, 3), (7, 5)]),
            [("5.0?".to_owned(), 0.085, 0.405)],
            "a mark after the joined group's digit"
        );
        assert_eq!(span(&[(6, 0), (7, 2)]), [("?".to_owned(), 0.085, 0.325)]);
    }

    #[test]
    fn inner_punctuation_and_apostrophes_stay_in_the_word() {
        let w = words(
            &text(),
            &timeline(),
            &toks(&[
                (8, 0),
                (9, 0),
                (10, 1),
                (11, 1),
                (12, 2),
                (13, 3),
                (14, 3),
                (15, 3),
            ]),
        );
        let got: Vec<_> = w
            .iter()
            .map(|w| (w.word.as_str(), w.punctuated_word.as_str()))
            .collect();
        assert_eq!(got, [("it's", "It's"), ("u.s", "U.S"), ("50", "50!")]);
    }

    #[test]
    fn a_first_piece_that_continues_a_word_is_a_word() {
        let w = words(&text(), &timeline(), &toks(&[(4, 7), (5, 7), (1, 9)]));
        let got: Vec<_> = w.iter().map(|w| w.punctuated_word.as_str()).collect();
        assert_eq!(got, ["ld.", "Hello"]);
        assert!(words(&text(), &timeline(), &[]).is_empty());
    }

    /// One token per piece, a frame each.
    fn each(pieces: &[&str]) -> Vec<Token> {
        (0..pieces.len())
            .map(|i| Token {
                id: i as i32,
                frame: i,
            })
            .collect()
    }

    /// 3.5's tokenizer's own encoding of "中文的语音识别": each character a
    /// word at its piece's time, the transcript without spaces.
    #[test]
    fn a_chinese_final_lists_each_character_at_its_pieces_time() {
        let pieces = crate::ZH_3_5;
        let (text, tokens) = (crate::text_3_5(&pieces), each(&pieces));
        let w = words(&text, &timeline(), &tokens);
        let got: Vec<(&str, f64)> = w
            .iter()
            .map(|w| (w.punctuated_word.as_str(), w.start))
            .collect();
        let tl = timeline();
        let want: Vec<(&str, f64)> = pieces[1..]
            .iter()
            .enumerate()
            .map(|(i, p)| (*p, ms(tl.frame_start(i + 1))))
            .collect();
        assert_eq!(got, want);
        assert_eq!(
            text.segment(&(0..8).collect::<Vec<i32>>()),
            "中文的语音识别"
        );
    }

    /// FLEURS es_419 test id 1770, as 3.5's tokenizer encodes it: its `¿`
    /// keeps the space before it, in the transcript and in `words[]`.
    #[test]
    fn a_spanish_final_keeps_its_opening_mark_and_its_space() {
        let pieces = crate::ES_1770_3_5;
        let (text, tokens) = (crate::text_3_5(&pieces), each(&pieces));
        let transcript = crate::ES_1770;
        let ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
        assert_eq!(text.segment(&ids), transcript);
        let w = words(&text, &timeline(), &tokens);
        let spelt: Vec<&str> = w.iter().map(|w| w.punctuated_word.as_str()).collect();
        assert_eq!(spelt.join(" "), transcript);
        let last = w.last().unwrap();
        assert_eq!(
            (
                last.punctuated_word.as_str(),
                last.word.as_str(),
                last.start
            ),
            ("\u{bf}cierto?", "cierto", ms(timeline().frame_start(33))),
            "the mark starts its word, at its piece's time"
        );
    }

    #[test]
    fn words_on_one_frame_end_where_the_next_starts() {
        let w = words(
            &text(),
            &timeline(),
            &toks(&[(1, 2), (8, 2), (3, 2), (4, 3)]),
        );
        let got: Vec<_> = w.iter().map(|w| (w.start, w.end)).collect();
        assert_eq!(got, [(0.245, 0.245), (0.245, 0.245), (0.245, 0.405)]);
    }

    #[test]
    fn the_punctuated_words_spell_the_transcript() {
        let text = text();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        for case in 0..2000 {
            let len = next(12) as usize;
            let mut tokens = Vec::new();
            let mut frame = 0;
            while tokens.len() < len {
                // No <unk>, and a bare "▁" only before a piece that continues it.
                let id = 1 + next(15) as i32;
                if id == 6 {
                    tokens.push(Token { id, frame });
                    tokens.push(Token {
                        id: [2, 5, 7, 15][next(4) as usize],
                        frame,
                    });
                } else {
                    tokens.push(Token { id, frame });
                }
                frame += next(2) as usize;
            }
            let ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
            let transcript = text.segment(&ids);
            let w = words(&text, &timeline(), &tokens);
            let spelt: Vec<&str> = w.iter().map(|w| w.punctuated_word.as_str()).collect();
            assert_eq!(spelt.join(" "), transcript, "case {case}: {ids:?}");
            assert!(
                w.windows(2).all(|p| p[0].end <= p[1].start) && w.iter().all(|w| w.start <= w.end),
                "case {case}: {w:?}"
            );
            assert!(!format!("{w:?}").contains(U), "case {case}");
        }
    }
}
