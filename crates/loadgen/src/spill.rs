//! Whether a `Finalize` asked just after a word's end keeps that word and
//! its punctuation in its answer (the answer keeps the tokens on
//! frames below the audio received at the ask). A caller that finalizes
//! 160 ms after speech ends loses what the model
//! emits a few frames after the audio; it comes back after the cut.

use std::net::SocketAddr;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use crate::wer::normalise;

const PUNCTUATION: &[char] = &['.', ',', '?', '!', ';', ':'];

/// One word of a final's `words[]`, with its stream times in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub word: String,
    pub punctuated: String,
    pub start: f64,
    pub end: f64,
}

/// Every word of every final, in order.
pub fn words(finals: &[serde_json::Value]) -> Vec<Word> {
    finals
        .iter()
        .flat_map(|r| {
            r["channel"]["alternatives"][0]["words"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .map(|w| Word {
            word: w["word"].as_str().unwrap_or_default().to_owned(),
            punctuated: w["punctuated_word"]
                .as_str()
                .or(w["word"].as_str())
                .unwrap_or_default()
                .to_owned(),
            start: w["start"].as_f64().unwrap_or_default(),
            end: w["end"].as_f64().unwrap_or_default(),
        })
        .collect()
}

/// The words a turn could end at: each whose next word starts at least
/// `min_pause` seconds after its end, and the last.
pub fn cuts(words: &[Word], min_pause: f64) -> Vec<usize> {
    (0..words.len())
        .filter(|&k| {
            words
                .get(k + 1)
                .is_none_or(|next| next.start - words[k].end >= min_pause)
        })
        .collect()
}

/// 20 ms at 16 kHz.
const FRAME: usize = 320;

/// Each 20 ms frame's RMS level in dBFS; a silent frame is -120.
pub fn levels(samples: &[i16]) -> Vec<f64> {
    samples
        .chunks(FRAME)
        .map(|f| {
            let power = f
                .iter()
                .map(|&x| (f64::from(x) / 32768.0).powi(2))
                .sum::<f64>()
                / f.len() as f64;
            if power > 0.0 {
                (10.0 * power.log10()).max(-120.0)
            } else {
                -120.0
            }
        })
        .collect()
}

/// The clip's quietest tenth of frames: the floor speech is judged against.
pub(crate) fn floor(levels: &[f64]) -> f64 {
    let mut sorted = levels.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 10).copied().unwrap_or(-120.0)
}

/// Where speech last pauses between `from_s` and `before_s`, as a caller's
/// silence detection with a minimum silence sees it: the start of the last
/// run of 20 ms frames below the clip's floor plus `above_db`, after speech,
/// that lasts `quiet_s` or reaches the clip's end. Speech to the clip's end
/// pauses there.
pub fn pause_before(
    levels: &[f64],
    from_s: f64,
    before_s: f64,
    above_db: f64,
    quiet_s: f64,
) -> Option<f64> {
    let threshold = floor(levels) + above_db;
    // 0.2 s is 10.000000000000002 frames in floating point.
    let need = (quiet_s * 50.0 - 1e-9).ceil() as usize;
    let (from, before) = (
        (from_s * 50.0).round() as usize,
        (before_s * 50.0).round() as usize,
    );
    let (mut last, mut spoke, mut f) = (None, false, from);
    while f < levels.len() && f < before {
        if levels[f] >= threshold {
            spoke = true;
            f += 1;
            continue;
        }
        let run = levels[f..].iter().take_while(|&&db| db < threshold).count();
        if spoke && (run >= need || f + run == levels.len()) {
            last = Some(f);
        }
        f += run;
    }
    if spoke && f == levels.len() && f < before && levels.last().is_some_and(|&db| db >= threshold)
    {
        last = Some(f);
    }
    last.map(|f| f as f64 / 50.0)
}

/// Where speech next starts from `from_s`: the start of the first 20 ms
/// frame at least `above_db` over the clip's floor.
pub fn speech_start(levels: &[f64], from_s: f64, above_db: f64) -> Option<f64> {
    let threshold = floor(levels) + above_db;
    ((from_s * 50.0).round() as usize..levels.len())
        .find(|&f| levels[f] >= threshold)
        .map(|f| f as f64 / 50.0)
}

/// Where a cut's word ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordEnd {
    /// Where its pause starts in the audio (`pause_before`), as a caller's
    /// silence detection sees it.
    Audio,
    /// Where the server's `words[]` put its end, which can trail the audio
    /// or come before it.
    Emitted,
}

/// A word the check finalizes after, or one it skips.
#[derive(Debug, Clone, PartialEq)]
pub enum Cut {
    /// Finalize `after` past `end_s`.
    At { word: usize, end_s: f64 },
    /// No pause after the word, or speech within `after` and 40 ms of it.
    Skipped {
        word: usize,
        end_s: Option<f64>,
        next_speech_s: Option<f64>,
    },
}

/// The cuts of a clip `clip_s` long: each word before a pause of
/// `min_pause` in emitted times, and the last word, with where its speech
/// ends; a cut must hold no speech in the `after` and 40 ms past that end,
/// or the next word's start would come back after the answer as a spill.
pub fn cut_points(
    words: &[Word],
    levels: &[f64],
    clip_s: f64,
    after: f64,
    min_pause: f64,
    end: WordEnd,
    above_db: f64,
) -> Vec<Cut> {
    let hold = after + 0.04;
    cuts(words, min_pause)
        .into_iter()
        .map(|k| {
            // Between the previous word's emitted start, before this word's
            // sound, and the next word's, after its onset.
            let from = k.checked_sub(1).map_or(0.0, |p| words[p].start);
            let next = words.get(k + 1).map_or(clip_s + 1.0, |n| n.start);
            let end_s = match end {
                WordEnd::Emitted => Some(words[k].end),
                WordEnd::Audio => pause_before(levels, from, next, above_db, hold),
            };
            let next_speech_s = end_s.and_then(|e| speech_start(levels, e, above_db));
            match end_s {
                Some(e) if next_speech_s.is_none_or(|n| n >= e + hold) => {
                    Cut::At { word: k, end_s: e }
                }
                _ => Cut::Skipped {
                    word: k,
                    end_s,
                    next_speech_s,
                },
            }
        })
        .collect()
}

/// What one `Finalize` answer kept of its last word.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Outcome {
    /// Something came after the answer. No audio follows the cut, so it is
    /// what the model gave for audio before it: the loss the check counts.
    pub spilled: bool,
    /// The answer's last word is the cut's word: what the cut was meant to
    /// test, though a pause found after the next word too leaves both in
    /// the answer and this false with nothing lost.
    pub word_kept: bool,
    /// The punctuation the whole clip's transcript puts after the word.
    pub punct: Option<char>,
    pub punct_kept: bool,
    /// Missing from the answer, and the first word after the cut.
    pub word_spilled: bool,
    /// Missing from the answer, and the first thing after the cut.
    pub punct_spilled: bool,
}

impl Outcome {
    pub fn lost(&self) -> bool {
        self.spilled
    }
}

/// `answer` is the transcript up to and including the `from_finalize`
/// final; `after` what came after the cut.
pub fn outcome(target: &Word, answer: &str, after: &str) -> Outcome {
    let wanted = normalise(&target.punctuated);
    let wanted = wanted.last();
    let word_kept = normalise(answer).last() == wanted;
    let punct = target
        .punctuated
        .trim_end()
        .chars()
        .last()
        .filter(|c| PUNCTUATION.contains(c));
    let ends_punctuated = answer.trim_end().ends_with(PUNCTUATION);
    let punct_kept = punct.is_none() || (word_kept && ends_punctuated);
    let word_spilled = !word_kept && normalise(after).first() == wanted;
    let first = after.split_whitespace().next().unwrap_or_default();
    let punct_spilled = punct.is_some()
        && !punct_kept
        && if word_spilled {
            first.ends_with(PUNCTUATION)
        } else {
            first.starts_with(PUNCTUATION)
        };
    Outcome {
        spilled: !after.trim().is_empty(),
        word_kept,
        punct,
        punct_kept,
        word_spilled,
        punct_spilled,
    }
}

/// What one session gave: the transcript up to and including the
/// `from_finalize` final, and the one after it, to the server's close.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Finalized {
    pub answer: String,
    pub after: String,
    /// Where the server cut, in stream seconds: the `from_finalize`
    /// final's start plus its duration.
    pub cut_s: f64,
}

/// One session: `audio` (linear16) in `chunk`-byte messages one every
/// `interval`, then `trail_ms` of zeros the same way, then `Finalize`; once
/// its `from_finalize` final arrives, `CloseStream`. `query` names the
/// encoding, rate, model and endpointing.
pub async fn finalize_at(
    addr: SocketAddr,
    query: &str,
    audio: &[u8],
    trail_ms: u32,
    chunk: usize,
    interval: Duration,
    timeout: Duration,
) -> Result<Finalized, String> {
    let request = format!("ws://{addr}/v1/listen?{query}")
        .into_client_request()
        .map_err(|e| e.to_string())?;
    let tcp = tokio::net::TcpStream::connect(addr)
        .await
        .map_err(|e| e.to_string())?;
    let (ws, _) = tokio_tungstenite::client_async(request, tcp)
        .await
        .map_err(|e| e.to_string())?;
    let (mut tx, mut rx) = ws.split();
    let (answered, mut on_answer) = tokio::sync::oneshot::channel::<()>();
    let zeros = vec![0u8; trail_ms as usize * 32];
    let sender = async {
        let start = tokio::time::Instant::now();
        for (k, c) in audio
            .chunks(chunk.max(1))
            .chain(zeros.chunks(chunk.max(1)))
            .enumerate()
        {
            if !interval.is_zero() {
                tokio::time::sleep_until(start + interval * k as u32).await;
            }
            tx.send(Message::Binary(c.to_vec().into()))
                .await
                .map_err(|e| e.to_string())?;
        }
        tx.send(Message::Text(r#"{"type":"Finalize"}"#.into()))
            .await
            .map_err(|e| e.to_string())?;
        // The answer, or the server's close, ends the wait.
        let _ = (&mut on_answer).await;
        tx.send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
            .await
            .map_err(|e| e.to_string())
    };
    let receiver = async {
        let mut answered = Some(answered);
        let (mut answer, mut after, mut cut_s) = (Vec::new(), Vec::new(), 0.0);
        while let Some(m) = rx.next().await {
            match m.map_err(|e| e.to_string())? {
                Message::Text(text) => {
                    let v: serde_json::Value =
                        serde_json::from_str(&text).map_err(|e| e.to_string())?;
                    match v["type"].as_str() {
                        Some("Results") if v["is_final"] == true => {
                            let t = v["channel"]["alternatives"][0]["transcript"]
                                .as_str()
                                .unwrap_or_default()
                                .to_owned();
                            if answered.is_some() {
                                answer.push(t);
                                if v["from_finalize"] == true {
                                    cut_s = v["start"].as_f64().unwrap_or_default()
                                        + v["duration"].as_f64().unwrap_or_default();
                                    let _ = answered.take().map(|a| a.send(()));
                                }
                            } else {
                                after.push(t);
                            }
                        }
                        Some("Error") => return Err(text.to_string()),
                        _ => {}
                    }
                }
                Message::Close(Some(c)) if u16::from(c.code) == 1000 => {
                    if answered.is_some() {
                        return Err("closed before the Finalize answer".to_owned());
                    }
                    let join = |v: Vec<String>| {
                        v.into_iter()
                            .filter(|s| !s.trim().is_empty())
                            .collect::<Vec<_>>()
                            .join(" ")
                    };
                    return Ok(Finalized {
                        answer: join(answer),
                        after: join(after),
                        cut_s,
                    });
                }
                Message::Close(c) => return Err(format!("closed: {c:?}")),
                _ => {}
            }
        }
        Err("the connection ended without a close".to_owned())
    };
    let (sent, got) = tokio::time::timeout(timeout, async { tokio::join!(sender, receiver) })
        .await
        .map_err(|_| format!("no answer and close within {timeout:?}"))?;
    let finalized = got?;
    sent?;
    Ok(finalized)
}
