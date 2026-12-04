//! The client protocols: wire types and per-session state
//! machines from client frames and engine events to what the server sends.
//! No I/O: the server feeds each session and carries out its actions.

pub mod action;
pub mod deepgram;
pub mod flux;
pub mod openai;
pub mod padding;
pub mod riva;

pub use action::{Action, Never, WsClose};
use voxasr_engine::prompts::Prompts;

/// A stream's stop when its client asks for none, in every protocol that
/// endpoints, in place of Deepgram's and OpenAI's documented defaults:
/// shorter stops end utterances inside words.
pub const UNSET_STOP_MS: u32 = 800;

/// The ms of a `voxasr-<ms>` model, whatever the server serves.
pub(crate) fn voxasr_ms(model: &str) -> Option<u32> {
    let ms = model.strip_prefix("voxasr-")?;
    ms.parse().ok().filter(|n: &u32| n.to_string() == ms)
}

/// The lookahead named `voxasr-<ms>` by `model`, where `lookaheads`, the
/// server's, holds it.
pub(crate) fn named_lookahead(model: &str, lookaheads: &[u32]) -> Option<u32> {
    voxasr_ms(model).filter(|ms| lookaheads.contains(ms))
}

/// `lookahead_ms`'s value as a number of ms, before the server's lookaheads
/// are known.
pub(crate) fn lookahead_ms_value(value: &str) -> Result<u32, String> {
    value
        .parse()
        .map_err(|_| format!("lookahead_ms {value:?} is not a number of ms"))
}

/// The lookahead a connect's `voxasr-<ms>` model, `named`, and its
/// `lookahead_ms`, `asked`, ask for among `lookaheads`, the server's, known
/// only once its release is read, so checked after the warmth: a model outside them is ignored,
/// the default's; `lookahead_ms` outside them is refused naming them; an
/// in-set model and `lookahead_ms` naming different ones are refused.
pub(crate) fn lookahead(
    named: Option<u32>,
    asked: Option<u32>,
    lookaheads: &[u32],
) -> Result<Option<u32>, String> {
    let named = named.filter(|ms| lookaheads.contains(ms));
    if let Some(ms) = asked.filter(|ms| !lookaheads.contains(ms)) {
        return Err(format!(
            "lookahead_ms {ms} is not one of {}",
            listed(lookaheads)
        ));
    }
    match (named, asked) {
        (Some(a), Some(b)) if a != b => Err(format!(
            "model voxasr-{a} and lookahead_ms {b} ask for different lookaheads"
        )),
        (a, b) => Ok(a.or(b)),
    }
}

/// `language`'s prompt in `prompts`, as
/// `field` asked for it: None on a release without prompts, which takes
/// any language and ignores it.
pub(crate) fn prompt(
    prompts: Option<&Prompts>,
    field: &str,
    language: &str,
) -> Result<Option<u32>, String> {
    let Some(prompts) = prompts else {
        return Ok(None);
    };
    prompts
        .id(language)
        .map(Some)
        .ok_or_else(|| format!("{field} {language:?} is not a language this model serves"))
}

/// Part of 3.5's prompt_dictionary, its ids as the release gives them.
#[cfg(test)]
pub(crate) fn prompts_3_5() -> Prompts {
    let dictionary = [
        ("auto", 101),
        ("de", 9),
        ("de-DE", 9),
        ("en", 0),
        ("en-US", 0),
        ("es-US", 3),
        ("ja-JA", 10),
        ("ja-JP", 10),
        ("zh-CN", 4),
        ("zh-TW", 5),
    ];
    Prompts {
        count: 128,
        intermediate: 2048,
        default: 101,
        dictionary: dictionary
            .iter()
            .map(|&(k, id)| (k.to_owned(), id))
            .collect(),
    }
}

/// 3.5's tokenizer's encoding of "中文的语音识别".
#[cfg(test)]
pub(crate) const ZH_3_5: [&str; 8] = ["\u{2581}", "中", "文", "的", "语", "音", "识", "别"];

/// 3.5's tokenizer's encoding of FLEURS es_419 test id 1770, which holds `¿`.
#[cfg(test)]
pub(crate) const ES_1770_3_5: [&str; 38] = [
    "\u{2581}E",
    "sto",
    "\u{2581}pa",
    "re",
    "ce",
    "\u{2581}ten",
    "er",
    "\u{2581}s",
    "en",
    "ti",
    "do",
    ",",
    "\u{2581}y",
    "a",
    "\u{2581}que",
    "\u{2581}en",
    "\u{2581}la",
    "\u{2581}T",
    "ier",
    "ra",
    "\u{2581}no",
    "\u{2581}se",
    "\u{2581}per",
    "ci",
    "be",
    "\u{2581}su",
    "\u{2581}mo",
    "vi",
    "mi",
    "en",
    "to",
    ",",
    "\u{2581}",
    "\u{bf}",
    "ci",
    "er",
    "to",
    "?",
];

/// FLEURS es_419 test id 1770's transcription.
#[cfg(test)]
pub(crate) const ES_1770: &str =
    "Esto parece tener sentido, ya que en la Tierra no se percibe su movimiento, \u{bf}cierto?";

/// `pieces` as a text of their own, each piece's id its place, with 3.5's
/// marks that they hold.
#[cfg(test)]
pub(crate) fn text_3_5(pieces: &[&str]) -> voxasr_engine::text::Text {
    let marks = [",", "?", "\u{bf}", ".", "\u{3002}"].map(String::from);
    voxasr_engine::text::Text::new(pieces.iter().map(|s| s.to_string()).collect(), &marks).unwrap()
}

/// `set` as prose: "80, 160, 560 or 1120".
fn listed(set: &[u32]) -> String {
    match set {
        [] => "none".into(),
        [one] => one.to_string(),
        [rest @ .., last] => {
            let rest: Vec<String> = rest.iter().map(u32::to_string).collect();
            format!("{} or {last}", rest.join(", "))
        }
    }
}

#[cfg(test)]
mod tests;
