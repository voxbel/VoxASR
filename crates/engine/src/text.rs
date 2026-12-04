//! Token ids to text, as NeMo 3.0.0's cache-aware pipeline makes it with
//! segment output, no ITN and no translation:
//!
//! - A step's new tokens (`Text::step`) are `ids_to_text_without_stripping`
//!   (inference/utils/pipeline_utils.py).
//! - An utterance (`Text::segment`) is the tokenizer's decode, stripped
//!   (`BPEDecoder.group_tokens_into_segment`), then cleaned of whitespace
//!   before punctuation and of repeated punctuation
//!   (`StreamingTextProcessor.process_states_with_segment_boundaries`).
//! - Its final text (`Text::final_text`) takes a leading space unless the
//!   step that ends it is the stream's first or it continues a word
//!   (`TranscribeStepOutput.from_state`, which tests `request.is_first`,
//!   and `StreamingState.push_back_segment`).

/// Why a tokenizer's punctuation was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PunctuationError {
    #[error("punctuation {0:?} is not one character")]
    NotOneCharacter(String),
    #[error("the apostrophe is not punctuation here")]
    Apostrophe,
}

const UNDERSCORE: char = '\u{2581}';
/// Marks that open what follows them, so keep the space before them and
/// start their word, as Spanish writes them.
const OPENING: [char; 2] = ['\u{bf}', '\u{a1}'];

/// A character of a script written without spaces between its words, each
/// of which is then a word: Han, Hiragana or Katakana, the prolonged sound
/// mark included, a combining mark not, as a CJK transcript's words are
/// counted.
fn no_spaces(c: char) -> bool {
    use unicode_general_category::{GeneralCategory as G, get_general_category};
    use unicode_script::{Script, UnicodeScript};
    let mark = matches!(
        get_general_category(c),
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark
    );
    !mark
        && (matches!(
            c.script(),
            Script::Han | Script::Hiragana | Script::Katakana
        ) || matches!(c, '\u{30fc}' | '\u{ff70}'))
}
/// What SentencePiece decodes an unknown piece to.
const UNK: &str = " \u{2047} ";

pub struct Text {
    pieces: Vec<String>,
    starts_word: Vec<bool>,
    punctuation: Vec<char>,
    /// Each piece's locale where it is a language tag (`Text::with_tags`).
    tags: Vec<Option<String>>,
}

impl Text {
    /// `punctuation`: the tokenizer's punctuation less the apostrophe, as
    /// NeMo's `supported_punctuation` gives it; one character each.
    pub fn new(pieces: Vec<String>, punctuation: &[String]) -> Result<Self, PunctuationError> {
        let mut chars = Vec::with_capacity(punctuation.len());
        for p in punctuation {
            let mut it = p.chars();
            match (it.next(), it.next()) {
                (Some(c), None) => chars.push(c),
                _ => return Err(PunctuationError::NotOneCharacter(p.clone())),
            }
        }
        if chars.contains(&'\'') {
            return Err(PunctuationError::Apostrophe);
        }
        let starts_word = pieces
            .iter()
            .map(|p| {
                p.starts_with(UNDERSCORE)
                    || p.chars()
                        .next()
                        .is_some_and(|c| no_spaces(c) || OPENING.contains(&c))
            })
            .collect();
        let tags = vec![None; pieces.len()];
        Ok(Self {
            pieces,
            starts_word,
            punctuation: chars,
            tags,
        })
    }

    /// The pieces of `tags`, by id, as language tags with their locales: a
    /// tag is in no interim or final and labels no frame, and in the word
    /// hold's rules joins as punctuation does. It follows the terminal
    /// punctuation, so a final keeps its tag.
    pub fn with_tags(mut self, tags: &[(usize, String)]) -> Self {
        for (id, locale) in tags {
            if let Some(slot) = self.tags.get_mut(*id) {
                *slot = Some(locale.clone());
            }
        }
        self
    }

    /// The locale of `token` where it is a language tag.
    pub(crate) fn tag(&self, token: i32) -> Option<&str> {
        self.tags.get(token as usize)?.as_deref()
    }

    /// The last language tag's locale among `tokens`.
    pub fn language(&self, tokens: &[i32]) -> Option<&str> {
        tokens.iter().rev().find_map(|&t| self.tag(t))
    }

    /// A piece that starts a word: one beginning with `▁`, with a character of a
    /// script written without spaces (`no_spaces`), or with an opening mark
    /// (`OPENING`).
    pub fn starts_word(&self, token: i32) -> bool {
        self.starts_word[token as usize]
    }

    /// A piece that neither starts a word nor holds a letter or digit:
    /// punctuation alone or an apostrophe alone, either of which joins a held
    /// final.
    pub fn joins(&self, token: i32) -> bool {
        !self.starts_word(token) && !self.has_letter(token)
    }

    /// A piece holding a letter or digit, which a group, a word start and
    /// the pieces up to the next, needs to open an utterance.
    pub fn has_letter(&self, token: i32) -> bool {
        self.segment(&[token]).chars().any(char::is_alphanumeric)
    }

    /// One of the tokenizer's punctuation marks, the apostrophe never.
    pub fn is_punctuation(&self, c: char) -> bool {
        self.punctuation.contains(&c)
    }

    /// A mark that opens what follows it (`¿`, `¡`): it starts its word.
    pub fn opens(&self, c: char) -> bool {
        OPENING.contains(&c)
    }

    /// A step's tokens as they stand, leading space included.
    pub fn step(&self, tokens: &[i32]) -> String {
        tokens
            .iter()
            .filter(|&&t| self.tag(t).is_none())
            .map(|&t| {
                let p = &self.pieces[t as usize];
                if p.starts_with(UNDERSCORE) {
                    p.replace(UNDERSCORE, " ")
                } else {
                    p.clone()
                }
            })
            .collect()
    }

    /// An utterance's tokens as one segment.
    pub fn segment(&self, tokens: &[i32]) -> String {
        let decoded: String = tokens
            .iter()
            .filter(|&&t| self.tag(t).is_none())
            .map(|&t| {
                let p = &self.pieces[t as usize];
                if p == "<unk>" {
                    UNK.to_owned()
                } else {
                    p.replace(UNDERSCORE, " ")
                }
            })
            .collect();
        self.clean(decoded.trim())
    }

    /// `\s+(p)` to `p`, then any run of two or more punctuation marks to its
    /// last; an opening mark is in neither rule.
    pub fn clean(&self, text: &str) -> String {
        if self.punctuation.is_empty() {
            return text.to_owned();
        }
        let is_p = |c: char| self.punctuation.contains(&c) && !OPENING.contains(&c);
        let chars: Vec<char> = text.chars().collect();
        let mut kept = Vec::with_capacity(chars.len());
        let mut i = 0;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                let mut j = i;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() && is_p(chars[j]) {
                    i = j;
                    continue;
                }
                kept.extend_from_slice(&chars[i..j]);
                i = j;
            } else {
                kept.push(chars[i]);
                i += 1;
            }
        }
        let mut out = String::with_capacity(kept.len());
        let mut i = 0;
        while i < kept.len() {
            let mut j = i;
            while j < kept.len() && is_p(kept[j]) {
                j += 1;
            }
            if j - i >= 2 {
                out.push(kept[j - 1]);
                i = j;
            } else {
                out.push(kept[i]);
                i += 1;
            }
        }
        out
    }

    /// An utterance's final text, or nothing. `first_step`: the step that
    /// ends it is the stream's first, NeMo's `request.is_first`.
    pub fn final_text(&self, tokens: &[i32], first_step: bool) -> String {
        if tokens.is_empty() {
            return String::new();
        }
        let text = self.segment(tokens).trim().to_owned();
        if text.is_empty() {
            return text;
        }
        let first = tokens.iter().find(|&&t| self.tag(t).is_none());
        let continues_word = first.is_some_and(|&t| !self.starts_word(t));
        if first_step || continues_word {
            text
        } else {
            format!(" {text}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            "\u{2581}a",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        Text::new(pieces, &[".".into(), ",".into(), "?".into(), "!".into()]).unwrap()
    }

    #[test]
    fn punctuation_clean_up_matches_pythons_re_on_nemos_patterns() {
        let raw = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/punctuation_cases.json"
        ))
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let puncts: Vec<String> = v["punctuation"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap().to_owned())
            .collect();
        let t = Text::new(vec![], &puncts).unwrap();
        let cases = v["cases"].as_array().unwrap();
        assert!(cases.len() > 1000);
        let mut changed = 0;
        for c in cases {
            let (input, want) = (c["text"].as_str().unwrap(), c["clean"].as_str().unwrap());
            assert_eq!(t.clean(input), want, "input {input:?}");
            changed += usize::from(input != want);
        }
        assert!(
            changed > cases.len() / 4,
            "the cases barely exercise the rules"
        );
    }

    #[test]
    fn a_step_keeps_its_leading_space_and_glues_pieces() {
        let t = text();
        assert_eq!(t.step(&[1, 2, 3, 4, 5]), " Hello, world.");
        assert_eq!(t.step(&[4, 5]), "ld.");
        assert_eq!(t.step(&[]), "");
    }

    #[test]
    fn an_utterance_is_decoded_stripped_and_cleaned() {
        let t = text();
        assert_eq!(t.segment(&[1, 6, 2, 3, 4, 6, 5, 7]), "Hello, world?");
        // SentencePiece decodes [<unk>, ▁a] to " ⁇  a", which NeMo strips.
        assert_eq!(t.segment(&[0, 8]), "\u{2047}  a");
    }

    #[test]
    fn a_final_takes_a_leading_space_except_at_the_start_or_mid_word() {
        let t = text();
        assert_eq!(t.final_text(&[3, 4, 5], false), " world.");
        assert_eq!(t.final_text(&[3, 4, 5], true), "world.");
        assert_eq!(t.final_text(&[4, 5], false), "ld.");
        assert_eq!(t.final_text(&[], false), "");
        assert_eq!(
            t.final_text(&[6], false),
            "",
            "nothing left after stripping"
        );
    }

    #[test]
    fn a_piece_has_a_letter_or_digit_and_one_without_that_starts_no_word_joins() {
        let pieces = [
            ".",
            ",.",
            "'",
            "'m",
            "m",
            "\u{2581}.",
            "\u{2581}a",
            "-",
            "m.",
            "\u{2581}",
            "7",
        ]
        .map(String::from)
        .to_vec();
        let t = Text::new(pieces, &[".".into(), ",".into()]).unwrap();
        let shown = "\".\" \",.\" \"'\" \"'m\" \"m\" \"\u{2581}.\" \"\u{2581}a\" \"-\" \"m.\" \"\u{2581}\" \"7\"";
        let letters: Vec<bool> = (0..11).map(|i| t.has_letter(i)).collect();
        assert_eq!(
            letters,
            [
                false, false, false, true, true, false, true, false, true, false, true
            ],
            "{shown}"
        );
        let joins: Vec<bool> = (0..11).map(|i| t.joins(i)).collect();
        assert_eq!(
            joins,
            [
                true, true, true, false, false, false, false, true, false, false, false
            ],
            "{shown}"
        );
    }

    /// The text pieces and two tags after them, as 3.5's tokenizer holds
    /// its locales among its pieces.
    fn tagged() -> Text {
        let mut pieces: Vec<String> = [
            "<unk>",
            "\u{2581}Hello",
            ",",
            "\u{2581}wor",
            "ld",
            ".",
            "\u{2581}",
            "?",
            "\u{2581}a",
            "<de-DE>",
            "<en-US>",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        pieces.push("<blk>".into());
        Text::new(pieces, &[".".into(), ",".into(), "?".into()])
            .unwrap()
            .with_tags(&[(9, "de-DE".into()), (10, "en-US".into())])
    }

    /// A tag is in no text, joins as punctuation does in the word hold's rules,
    /// and an utterance's language is its last tag's locale.
    #[test]
    fn a_tag_is_in_no_text_joins_as_punctuation_and_names_the_language() {
        let t = tagged();
        assert_eq!(t.step(&[1, 2, 9]), " Hello,");
        assert_eq!(t.segment(&[1, 3, 4, 5, 9]), "Hello world.");
        assert_eq!(t.segment(&[10, 1, 5]), "Hello.");
        assert_eq!(t.final_text(&[9, 1], false), " Hello");
        assert_eq!(t.final_text(&[9], false), "");
        assert!(t.joins(9) && !t.has_letter(9) && !t.starts_word(9));
        assert_eq!(
            (t.tag(9), t.tag(10), t.tag(5)),
            (Some("de-DE"), Some("en-US"), None)
        );
        assert_eq!(t.language(&[1, 9, 3, 10, 5]), Some("en-US"));
        assert_eq!(t.language(&[1, 5]), None);
        assert_eq!(text().language(&[1, 5]), None, "no tags without with_tags");
    }

    /// Pieces of scripts written without spaces and of Spanish's opening
    /// marks, as 3.5's tokenizer holds them.
    fn unspaced() -> Text {
        let pieces = [
            "<unk>",
            "\u{2581}H",
            "o",
            "la",
            ".",
            "\u{2581}",
            "\u{bf}",
            "Q",
            "u",
            "\u{e9}",
            "\u{2581}t",
            "al",
            "?",
            "\u{3053}",
            "\u{3093}",
            "\u{306b}",
            "\u{2581}\u{7528}",
            "i",
            "Phone",
            "\u{2581}a",
            "\u{4e2d}",
            "\u{6587}",
            "\u{2581}\u{e01}",
            "\u{e48}",
            "\u{30fc}",
            "\u{3099}",
            "\u{30ab}",
            "\u{a1}",
            "\u{16ff0}",
        ]
        .map(String::from)
        .to_vec();
        let marks = [".", "?", "\u{bf}", "\u{a1}", ",", "\u{3002}"].map(String::from);
        Text::new(pieces, &marks).unwrap()
    }

    /// A Han, Hiragana or Katakana character starts a word, the prolonged
    /// sound mark included and a combining mark not; a Latin piece after it
    /// without `▁` continues its word, and Thai keeps the `▁` rule.
    #[test]
    fn a_character_of_a_script_without_spaces_is_a_word() {
        let t = unspaced();
        let starts = |ids: &[i32]| ids.iter().map(|&i| t.starts_word(i)).collect::<Vec<_>>();
        assert_eq!(starts(&[13, 14, 15]), [true; 3], "three kana pieces");
        assert_eq!(
            starts(&[19, 20, 21]),
            [true; 3],
            "\u{2581}a, then two Han pieces"
        );
        assert_eq!(
            starts(&[16, 17, 18]),
            [true, false, false],
            "\u{7528}iPhone"
        );
        assert_eq!(
            starts(&[22, 23]),
            [true, false],
            "a Thai syllable, its tone mark alone"
        );
        assert_eq!(
            starts(&[26, 24, 25]),
            [true, true, false],
            "\u{30ab}, \u{30fc}, combining \u{3099}"
        );
        assert!(
            !t.starts_word(28),
            "\u{16ff0}, a spacing mark of the Han script, continues its word"
        );
        assert_eq!(t.segment(&[19, 20, 21]), "a\u{4e2d}\u{6587}");
        assert_eq!(t.segment(&[13, 14, 15]), "\u{3053}\u{3093}\u{306b}");
        assert_eq!(t.final_text(&[20, 21], false), " \u{4e2d}\u{6587}");
        assert_eq!(
            t.final_text(&[17, 18], false),
            "iPhone",
            "continues the word before"
        );
    }

    /// An opening mark keeps the space before it, starts its word and is in
    /// no run of marks; a closing mark before it keeps both.
    #[test]
    fn an_opening_mark_keeps_its_space_and_starts_its_word() {
        let t = unspaced();
        let hola = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        assert_eq!(t.segment(&hola), "Hola. \u{bf}Qu\u{e9} tal?");
        assert_eq!(
            t.segment(&[1, 2, 3, 4, 6, 7]),
            "Hola.\u{bf}Q",
            "a closing mark, then an opening one"
        );
        assert_eq!(
            t.segment(&[1, 4, 4]),
            "H.",
            "a run of closing marks to its last"
        );
        assert_eq!(
            t.segment(&[1, 5, 4]),
            "H.",
            "the space before a closing mark"
        );
        for (id, mark) in [(6, "\u{bf}"), (27, "\u{a1}")] {
            assert!(
                t.starts_word(id) && !t.joins(id) && !t.has_letter(id),
                "{mark}"
            );
        }
        assert!(t.joins(4) && !t.starts_word(4), "a closing mark joins");
    }

    #[test]
    fn punctuation_must_be_single_characters_without_the_apostrophe() {
        assert!(Text::new(vec![], &["..".into()]).is_err());
        assert!(Text::new(vec![], &["'".into()]).is_err());
    }
}
