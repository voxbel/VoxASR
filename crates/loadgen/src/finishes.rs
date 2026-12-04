//! Whether finalizing at every pause, as a client that finalizes at every
//! pause does, costs words around the finishes. Each clip is streamed whole twice on one server:
//! once with no `Finalize`, and once with one sent `after` into every quiet
//! run of `after` or more. Both transcripts are aligned to the reference and
//! the edits near each finish compared; the stream with no `Finalize` also
//! says where in the reference each finish falls, the same place for every
//! server it gives the same words.

use std::net::SocketAddr;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use crate::spill::{Word, floor, levels, words};
use crate::wer::{Errors, errors, normalise};

/// A quiet run after speech: where it starts, and where speech starts again
/// (None for a run that reaches the clip's end), in seconds.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Pause {
    pub start_s: f64,
    pub end_s: Option<f64>,
}

/// Each run of 20 ms frames under the clip's floor plus `above_db`, after
/// speech, that lasts at least `quiet_s`, as a caller's silence detection
/// with that minimum sees it.
pub fn pauses(levels: &[f64], above_db: f64, quiet_s: f64) -> Vec<Pause> {
    let threshold = floor(levels) + above_db;
    // 0.16 s is 8.000000000000002 frames in floating point.
    let need = (quiet_s * 50.0 - 1e-9).ceil() as usize;
    let (mut found, mut spoke, mut f) = (Vec::new(), false, 0);
    while f < levels.len() {
        if levels[f] >= threshold {
            spoke = true;
            f += 1;
            continue;
        }
        let run = levels[f..].iter().take_while(|&&db| db < threshold).count();
        if spoke && run >= need {
            let end = f + run;
            found.push(Pause {
                start_s: f as f64 / 50.0,
                end_s: (end < levels.len()).then(|| end as f64 / 50.0),
            });
        }
        f += run;
    }
    found
}

/// One final of a session, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Final {
    pub transcript: String,
    pub from_finalize: bool,
    pub words: Vec<Word>,
    /// Its `start` plus its `duration`: where the server cut, for an answer.
    pub end_s: f64,
}

/// One /v1/listen session: `audio` (linear16) in `chunk`-byte messages one
/// every `interval`, a `Finalize` once exactly each of `finalize_at` bytes
/// have gone (ascending), then `CloseStream`; every final to the server's
/// close.
pub async fn stream_finalizing(
    addr: SocketAddr,
    query: &str,
    audio: &[u8],
    finalize_at: &[usize],
    chunk: usize,
    interval: Duration,
    timeout: Duration,
) -> Result<Vec<Final>, String> {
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
    let sender = async {
        let start = tokio::time::Instant::now();
        let mut marks = finalize_at.iter().copied().peekable();
        let (mut sent, mut k) = (0, 0u32);
        loop {
            while marks.next_if(|&m| m <= sent).is_some() {
                tx.send(Message::Text(r#"{"type":"Finalize"}"#.into()))
                    .await
                    .map_err(|e| e.to_string())?;
            }
            if sent == audio.len() {
                break;
            }
            let mut end = (sent + chunk.max(1)).min(audio.len());
            if let Some(&m) = marks.peek() {
                end = end.min(m);
            }
            if !interval.is_zero() {
                tokio::time::sleep_until(start + interval * k).await;
            }
            tx.send(Message::Binary(audio[sent..end].to_vec().into()))
                .await
                .map_err(|e| e.to_string())?;
            (sent, k) = (end, k + 1);
        }
        tx.send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
            .await
            .map_err(|e| e.to_string())
    };
    let receiver = async {
        let mut finals = Vec::new();
        while let Some(m) = rx.next().await {
            match m.map_err(|e| e.to_string())? {
                Message::Text(text) => {
                    let v: serde_json::Value =
                        serde_json::from_str(&text).map_err(|e| e.to_string())?;
                    match v["type"].as_str() {
                        Some("Results") if v["is_final"] == true => finals.push(Final {
                            transcript: v["channel"]["alternatives"][0]["transcript"]
                                .as_str()
                                .unwrap_or_default()
                                .to_owned(),
                            from_finalize: v["from_finalize"] == true,
                            words: words(std::slice::from_ref(&v)),
                            end_s: v["start"].as_f64().unwrap_or_default()
                                + v["duration"].as_f64().unwrap_or_default(),
                        }),
                        Some("Error") => return Err(text.to_string()),
                        _ => {}
                    }
                }
                Message::Close(Some(c)) if u16::from(c.code) == 1000 => return Ok(finals),
                Message::Close(c) => return Err(format!("closed: {c:?}")),
                _ => {}
            }
        }
        Err("the connection ended without a close".to_owned())
    };
    let (sent, got) = tokio::time::timeout(timeout, async { tokio::join!(sender, receiver) })
        .await
        .map_err(|_| format!("no close within {timeout:?}"))?;
    let finals = got?;
    sent?;
    Ok(finals)
}

/// One step of the alignment turning a reference into a hypothesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Same,
    Sub,
    /// A reference word the hypothesis lacks.
    Del,
    /// A hypothesis word the reference lacks.
    Ins,
}

/// The fewest edits turning `reference` into `hypothesis`, in order: one op
/// per reference word (`Same`, `Sub` or `Del`), with `Ins` between them.
/// Each step is the first of diagonal, deletion and insertion with the
/// fewest edits, as `wer::errors` takes them, so the counts are its.
pub fn align(reference: &[String], hypothesis: &[String]) -> Vec<Op> {
    let (n, m) = (reference.len(), hypothesis.len());
    let mut cost = vec![vec![0usize; m + 1]; n + 1];
    for (j, c) in cost[0].iter_mut().enumerate() {
        *c = j;
    }
    for i in 1..=n {
        cost[i][0] = i;
        for j in 1..=m {
            let diagonal = cost[i - 1][j - 1] + usize::from(reference[i - 1] != hypothesis[j - 1]);
            cost[i][j] = diagonal.min(cost[i - 1][j] + 1).min(cost[i][j - 1] + 1);
        }
    }
    let (mut i, mut j, mut ops) = (n, m, Vec::new());
    while i > 0 || j > 0 {
        if i > 0 && j > 0 {
            let same = reference[i - 1] == hypothesis[j - 1];
            if cost[i][j] == cost[i - 1][j - 1] + usize::from(!same) {
                ops.push(if same { Op::Same } else { Op::Sub });
                (i, j) = (i - 1, j - 1);
                continue;
            }
        }
        if i > 0 && cost[i][j] == cost[i - 1][j] + 1 {
            ops.push(Op::Del);
            i -= 1;
        } else {
            ops.push(Op::Ins);
            j -= 1;
        }
    }
    ops.reverse();
    ops
}

/// The reference words aligned before the first `words` hypothesis words:
/// where a boundary after them falls in the reference. Deletions right after
/// the boundary fall after it.
pub fn reference_at(ops: &[Op], words: usize) -> usize {
    let (mut i, mut j) = (0, 0);
    for op in ops {
        if j == words {
            break;
        }
        match op {
            Op::Same | Op::Sub => (i, j) = (i + 1, j + 1),
            Op::Del => i += 1,
            Op::Ins => j += 1,
        }
    }
    i
}

/// Edits within `around` reference words of the boundary before reference
/// word `at`: substitutions and deletions of words `at - around` to
/// `at + around - 1`, and insertions among and around them.
pub fn edits_near(ops: &[Op], at: usize, around: usize) -> usize {
    let (lo, hi) = (at.saturating_sub(around), at + around);
    let (mut i, mut edits) = (0, 0);
    for op in ops {
        match op {
            Op::Same => i += 1,
            Op::Sub | Op::Del => {
                edits += usize::from(i >= lo && i < hi);
                i += 1;
            }
            // An insertion sits before reference word `i`.
            Op::Ins => edits += usize::from(i >= lo && i <= hi),
        }
    }
    edits
}

/// The words a whole-clip transcript gives before `pause`: those whose start
/// is before its middle. A word's start is the encoder frame its first
/// piece came out on, which can lag its audio or begin up to a frame before
/// it, so neither of the pause's edges divides the words.
pub fn words_before(words: &[Word], pause: &Pause) -> usize {
    match pause.end_s {
        Some(end) => {
            let middle = (pause.start_s + end) / 2.0;
            words.iter().take_while(|w| w.start < middle).count()
        }
        None => words.len(),
    }
}

/// Where `answer`'s last word falls against `whole`'s first `before` words:
/// 0 if it is the last of them, `m` if it is `m` words before that (words
/// held past the finish), `-m` if `m` words after; the nearest within
/// `reach`, held back first on a tie, or None. Local to the finish, so a
/// word split or added earlier moves nothing here.
pub fn held_back(whole: &[String], before: usize, answer: &[String], reach: usize) -> Option<i64> {
    let Some(last) = answer.last() else {
        return Some(before as i64);
    };
    (0..=reach as i64).flat_map(|m| [m, -m]).find(|&m| {
        (before as i64 - 1 - m)
            .try_into()
            .ok()
            .and_then(|k: usize| whole.get(k))
            == Some(last)
    })
}

/// The words as the score normalises them, in order.
pub fn tokens(words: &[Word]) -> Vec<String> {
    words.iter().flat_map(|w| normalise(&w.word)).collect()
}

/// How the check streams and judges a clip.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The silence a caller waits before it finalizes.
    pub after_s: f64,
    /// The shortest quiet run it finalizes in, at least `after_s`.
    pub min_pause_s: f64,
    /// Frames this far over the clip's quietest tenth are speech.
    pub above_db: f64,
    /// Reference words either side of a finish that count as near it.
    pub around: usize,
    pub chunk: usize,
    pub interval: Duration,
    /// Each session's time to its close past twice the clip's length and
    /// its sending time.
    pub timeout: Duration,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            after_s: 0.16,
            min_pause_s: 0.16,
            above_db: 20.0,
            around: 2,
            chunk: 640,
            interval: Duration::ZERO,
            timeout: Duration::from_secs(30),
        }
    }
}

/// One finish of a clip.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CutReport {
    pub pause: Pause,
    pub finalize_s: f64,
    /// The reference words before the finish, by the stream with no
    /// `Finalize`: its words before the pause (`words_before`).
    pub reference_at: usize,
    pub edits_whole: usize,
    pub edits_finalized: usize,
    /// Words held past the finish (`held_back`, reach 3), against the stream
    /// with no `Finalize`'s words before the pause; negative for words taken
    /// from after it. None without an answer or with no match.
    pub held_back: Option<i64>,
    /// The answer's last words and the words after it.
    pub answer_tail: Option<String>,
    pub next_head: Option<String>,
}

/// One clip: both streams' counts against the reference, and each finish.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClipReport {
    pub id: String,
    pub whole: Errors,
    pub finalized: Errors,
    pub finalizes: usize,
    pub answered: usize,
    pub cuts: Vec<CutReport>,
    /// Each stream's finals: transcripts, and whether each answered a
    /// `Finalize`.
    pub whole_finals: Vec<String>,
    pub finalized_finals: Vec<(String, bool)>,
}

fn joined(finals: &[Final]) -> String {
    finals
        .iter()
        .map(|f| f.transcript.trim())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn last_words(text: &str, n: usize) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    words[words.len().saturating_sub(n)..].join(" ")
}

/// Streams `audio` (16 kHz linear16) twice through `/v1/listen?{query}`, as
/// the module says, and aligns both to `reference`.
pub async fn check_clip(
    addr: SocketAddr,
    query: &str,
    id: &str,
    reference: &str,
    audio: &[u8],
    s: &Settings,
) -> Result<ClipReport, String> {
    let samples: Vec<i16> = audio
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();
    let found = pauses(&levels(&samples), s.above_db, s.min_pause_s);
    let at: Vec<usize> = found
        .iter()
        .map(|p| (((p.start_s + s.after_s) * 16_000.0).round() as usize * 2).min(audio.len()))
        .collect();
    let clip = Duration::from_secs_f64(samples.len() as f64 / 16_000.0);
    let sending = s.interval * audio.len().div_ceil(s.chunk.max(1)) as u32;
    let timeout = s.timeout + clip * 2 + sending;
    let stream = |marks: Vec<usize>| async move {
        stream_finalizing(addr, query, audio, &marks, s.chunk, s.interval, timeout)
            .await
            .map_err(|e| format!("{id}: {e}"))
    };
    let whole = stream(Vec::new()).await?;
    let finalized = stream(at.clone()).await?;
    let reference = normalise(reference);
    let whole_words: Vec<Word> = whole.iter().flat_map(|f| f.words.clone()).collect();
    let whole_tokens = tokens(&whole_words);
    let finalized_tokens: Vec<String> = finalized.iter().flat_map(|f| tokens(&f.words)).collect();
    let (ops_whole, ops_finalized) = (
        align(&reference, &whole_tokens),
        align(&reference, &finalized_tokens),
    );
    let answers: Vec<usize> = finalized
        .iter()
        .enumerate()
        .filter(|(_, f)| f.from_finalize)
        .map(|(k, _)| k)
        .collect();
    let cuts = found
        .iter()
        .zip(&at)
        .enumerate()
        .map(|(k, (&pause, &byte))| {
            let before = tokens(&whole_words[..words_before(&whole_words, &pause)]).len();
            let r = reference_at(&ops_whole, before);
            let answer = answers.get(k).map(|&a| {
                let through: Vec<String> = finalized[..=a]
                    .iter()
                    .flat_map(|f| tokens(&f.words))
                    .collect();
                (
                    held_back(&whole_tokens, before, &through, 3),
                    last_words(&joined(&finalized[..=a]), 3),
                    joined(&finalized[a + 1..])
                        .split_whitespace()
                        .take(3)
                        .collect::<Vec<_>>()
                        .join(" "),
                )
            });
            CutReport {
                pause,
                finalize_s: byte as f64 / 32_000.0,
                reference_at: r,
                edits_whole: edits_near(&ops_whole, r, s.around),
                edits_finalized: edits_near(&ops_finalized, r, s.around),
                held_back: answer.as_ref().and_then(|a| a.0),
                answer_tail: answer.as_ref().map(|a| a.1.clone()),
                next_head: answer.map(|a| a.2),
            }
        })
        .collect();
    Ok(ClipReport {
        id: id.to_owned(),
        whole: errors(&reference, &whole_tokens),
        finalized: errors(&reference, &finalized_tokens),
        finalizes: at.len(),
        answered: answers.len(),
        cuts,
        whole_finals: whole.iter().map(|f| f.transcript.clone()).collect(),
        finalized_finals: finalized
            .iter()
            .map(|f| (f.transcript.clone(), f.from_finalize))
            .collect(),
    })
}

/// The clips' reports summed.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct Summary {
    pub clips: usize,
    pub failed: usize,
    pub cuts: usize,
    pub answered: usize,
    pub whole: Errors,
    pub finalized: Errors,
    pub edits_near_whole: usize,
    pub edits_near_finalized: usize,
    /// Finishes with more edits near them finalized than whole, and fewer.
    pub cuts_worse: usize,
    pub cuts_better: usize,
    /// Finishes whose answer holds fewer words than the whole stream gives
    /// before the pause, and more.
    pub cuts_held_back: usize,
    pub cuts_held_forward: usize,
}

impl Summary {
    pub fn add(&mut self, r: &ClipReport) {
        self.clips += 1;
        self.cuts += r.finalizes;
        self.answered += r.answered;
        self.whole += r.whole;
        self.finalized += r.finalized;
        for c in &r.cuts {
            self.edits_near_whole += c.edits_whole;
            self.edits_near_finalized += c.edits_finalized;
            self.cuts_worse += usize::from(c.edits_finalized > c.edits_whole);
            self.cuts_better += usize::from(c.edits_finalized < c.edits_whole);
            self.cuts_held_back += usize::from(c.held_back.is_some_and(|h| h > 0));
            self.cuts_held_forward += usize::from(c.held_back.is_some_and(|h| h < 0));
        }
    }

    pub fn fail(&mut self) {
        self.clips += 1;
        self.failed += 1;
    }

    /// Every clip streamed and every `Finalize` answered.
    pub fn complete(&self) -> bool {
        self.failed == 0 && self.answered == self.cuts
    }
}
