//! Word error rate through the server's Deepgram protocol:
//! the normalisation every system compared is scored with, the
//! word alignment, the words endpointing splits across two finals, the
//! samples the server decodes a stream's bytes to, and one utterance
//! streamed through `/v1/listen`.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::time::Duration;

use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use voxasr_audio::{AudioError, Encoding, Input};

/// The text normalisation every system compared is scored with, the
/// references included: NFC; lowercase; curly apostrophes made straight;
/// every character but a letter, a digit, a combining mark (Unicode category
/// M) or an apostrophe inside a word made a space; apostrophes at a word's
/// edges dropped. Numbers stay as written.
pub fn normalise(text: &str) -> Vec<String> {
    use unicode_normalization::UnicodeNormalization;
    use unicode_normalization::char::is_combining_mark;
    let lower = text
        .nfc()
        .collect::<String>()
        .to_lowercase()
        .replace(['\u{2018}', '\u{2019}'], "'");
    let kept: String = lower
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || is_combining_mark(c) || c == '\'' {
                c
            } else {
                ' '
            }
        })
        .collect();
    kept.split_whitespace()
        .map(|w| w.trim_matches('\''))
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The normalised text's characters, spaces dropped, each a token, for CER.
pub fn characters(words: &[String]) -> Vec<String> {
    words
        .iter()
        .flat_map(|w| w.chars())
        .map(String::from)
        .collect()
}

/// One alignment's counts against a reference of `words` words.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Errors {
    pub words: usize,
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
}

impl Errors {
    pub fn edits(&self) -> usize {
        self.substitutions + self.deletions + self.insertions
    }

    /// Edits per hundred reference words.
    pub fn wer(&self) -> f64 {
        100.0 * self.edits() as f64 / self.words.max(1) as f64
    }
}

impl std::ops::AddAssign for Errors {
    fn add_assign(&mut self, o: Self) {
        self.words += o.words;
        self.substitutions += o.substitutions;
        self.deletions += o.deletions;
        self.insertions += o.insertions;
    }
}

/// The fewest substitutions, deletions and insertions that turn
/// `reference` into `hypothesis`.
pub fn errors(reference: &[String], hypothesis: &[String]) -> Errors {
    let m = hypothesis.len();
    // Row i: the counts that turn reference[..i] into each hypothesis[..j].
    let mut row: Vec<Errors> = (0..=m)
        .map(|j| Errors {
            insertions: j,
            ..Errors::default()
        })
        .collect();
    for (i, r) in reference.iter().enumerate() {
        let mut next = Vec::with_capacity(m + 1);
        next.push(Errors {
            deletions: i + 1,
            ..Errors::default()
        });
        for (j, h) in hypothesis.iter().enumerate() {
            let mut diagonal = row[j];
            if r != h {
                diagonal.substitutions += 1;
            }
            let mut up = row[j + 1];
            up.deletions += 1;
            let mut left = next[j];
            left.insertions += 1;
            // The first of equals, so a substitution wins a tie.
            let best = [diagonal, up, left]
                .into_iter()
                .min_by_key(Errors::edits)
                .expect("three candidates");
            next.push(best);
        }
        row = next;
    }
    Errors {
        words: reference.len(),
        ..row[m]
    }
}

/// One utterance's finals with endpointing on, against its transcript with
/// endpointing off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Splits {
    /// Places one non-empty final ends and the next begins.
    pub boundaries: usize,
    /// Boundaries inside a word of the whole: the next final opens with a
    /// piece that continues the last word, punctuation alone aside.
    pub split: usize,
}

impl std::ops::AddAssign for Splits {
    fn add_assign(&mut self, o: Self) {
        self.boundaries += o.boundaries;
        self.split += o.split;
    }
}

/// `None` when the finals hold other words than the whole, not only the
/// same words cut in other places.
pub fn splits(finals: &[String], whole: &str) -> Option<Splits> {
    let key = |w: &str| -> String {
        w.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    // The letters and digits of a text's words run together, and where in
    // them each word starts.
    let read = |words: &mut dyn Iterator<Item = &str>,
                letters: &mut String,
                starts: &mut BTreeSet<usize>| {
        for w in words {
            let k = key(w);
            // Punctuation alone starts no word.
            if !k.is_empty() {
                starts.insert(letters.len());
            }
            letters.push_str(&k);
        }
    };
    let (mut want, mut want_starts) = (String::new(), BTreeSet::new());
    read(&mut whole.split_whitespace(), &mut want, &mut want_starts);
    let (mut got, mut got_starts) = (String::new(), BTreeSet::new());
    let mut s = Splits::default();
    let mut cuts = BTreeSet::new();
    for (n, f) in finals.iter().filter(|f| !f.trim().is_empty()).enumerate() {
        let opens = f.split_whitespace().next().map(key).unwrap_or_default();
        if n > 0 {
            s.boundaries += 1;
            if !opens.is_empty() && !want_starts.contains(&got.len()) {
                s.split += 1;
                cuts.insert(got.len());
            }
        }
        read(&mut f.split_whitespace(), &mut got, &mut got_starts);
    }
    let same_words = got_starts
        .difference(&cuts)
        .copied()
        .collect::<BTreeSet<_>>()
        == want_starts;
    (got == want && same_words).then_some(s)
}

/// The 16 kHz samples the server's Deepgram session hands the engine for
/// `bytes`: `voxasr_audio::Input` over them, then its tail at the close.
pub fn decode(encoding: Encoding, rate: u32, bytes: &[u8]) -> Result<Vec<f32>, AudioError> {
    let mut input = Input::new(encoding, rate)?;
    let mut out = Vec::new();
    input.push(bytes, &mut out);
    out.extend(input.tail());
    Ok(out)
}

/// `voxasr-wer stream`'s `/v1/listen` query: today's, and Deepgram's
/// `language` where `language` gives one (`multi` for the release's `auto`).
pub fn stream_query(
    encoding: &str,
    rate: u32,
    lookahead_ms: u32,
    endpointing: Endpointing,
    language: Option<&str>,
) -> String {
    format!(
        "encoding={encoding}&sample_rate={rate}&model=voxasr-{lookahead_ms}&interim_results=false{}{}",
        endpointing.listen_param(),
        language.map_or(String::new(), |l| format!("&language={l}"))
    )
}

/// `voxasr-wer stream --endpointing`: the stop a run asks each protocol for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpointing {
    /// `false`: endpointing off on `/v1/listen` and Realtime. Riva is sent no
    /// `endpointing_config`, so it runs at the server's own stop, as `unset`.
    Off,
    /// `unset`: no stop asked, so the server's own.
    Unset,
    /// A stop time in ms.
    Ms(u32),
}

impl std::str::FromStr for Endpointing {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "false" => Ok(Self::Off),
            "unset" => Ok(Self::Unset),
            ms => ms
                .parse()
                .map(Self::Ms)
                .map_err(|_| format!("--endpointing: false, unset or a number of ms, not {s:?}")),
        }
    }
}

impl Endpointing {
    /// `/v1/listen`'s `endpointing` parameter with its leading `&`; empty
    /// when unset.
    pub fn listen_param(self) -> String {
        match self {
            Self::Off => "&endpointing=false".into(),
            Self::Unset => String::new(),
            Self::Ms(ms) => format!("&endpointing={ms}"),
        }
    }

    /// Realtime's `turn_detection`: `null` when off.
    pub fn turn_detection(self) -> serde_json::Value {
        match self {
            Self::Off => serde_json::Value::Null,
            Self::Unset => serde_json::json!({"type": "server_vad"}),
            Self::Ms(ms) => serde_json::json!({"type": "server_vad", "silence_duration_ms": ms}),
        }
    }

    /// Riva's `endpointing_config.stop_history`; `None` sends no
    /// `endpointing_config`.
    pub fn riva_stop_ms(self) -> Option<u32> {
        match self {
            Self::Off | Self::Unset => None,
            Self::Ms(ms) => Some(ms),
        }
    }
}

/// One utterance streamed through `/v1/realtime?intent=transcription` in
/// messages of `chunk` bytes, one every `interval` (zero: as fast as the
/// server takes them): every item's completed transcript, in order. The
/// session is stated in the dialect that can name the audio: beta `pcm16`
/// with its rate for linear16, GA `audio/pcmu` or `audio/pcma` for G.711.
/// `endpointing` gives its `turn_detection`. The server's idle timeout ends
/// the session, as a close does.
#[allow(clippy::too_many_arguments)]
pub async fn transcribe_realtime(
    addr: SocketAddr,
    lookahead_ms: u32,
    encoding: Encoding,
    rate: u32,
    endpointing: Endpointing,
    bytes: &[u8],
    chunk: usize,
    interval: Duration,
) -> Result<Vec<String>, String> {
    let model = format!("voxasr-{lookahead_ms}");
    let request = format!("ws://{addr}/v1/realtime?intent=transcription&model={model}")
        .into_client_request()
        .map_err(|e| e.to_string())?;
    let tcp = tokio::net::TcpStream::connect(addr)
        .await
        .map_err(|e| e.to_string())?;
    let (ws, _) = tokio_tungstenite::client_async(request, tcp)
        .await
        .map_err(|e| e.to_string())?;
    let (mut tx, mut rx) = ws.split();
    let turns = endpointing.turn_detection();
    let update = match encoding {
        Encoding::Linear16 => {
            serde_json::json!({"type": "transcription_session.update", "session": {
            "input_audio_format": "pcm16", "input_audio_params": {"sample_rate_hz": rate},
            "input_audio_transcription": {"model": model}, "turn_detection": turns}})
        }
        Encoding::Mulaw | Encoding::Alaw => {
            let format = if encoding == Encoding::Mulaw {
                "audio/pcmu"
            } else {
                "audio/pcma"
            };
            serde_json::json!({"type": "session.update", "session": {"type": "transcription",
                "audio": {"input": {"format": {"type": format}, "transcription": {"model": model},
                "turn_detection": turns}}}})
        }
    };
    let sender = async {
        tx.send(Message::Text(update.to_string().into()))
            .await
            .map_err(|e| e.to_string())?;
        let start = tokio::time::Instant::now();
        for (k, c) in bytes.chunks(chunk.max(1)).enumerate() {
            if !interval.is_zero() {
                tokio::time::sleep_until(start + interval * k as u32).await;
            }
            let audio = base64::engine::general_purpose::STANDARD.encode(c);
            let append = serde_json::json!({"type": "input_audio_buffer.append", "audio": audio});
            tx.send(Message::Text(append.to_string().into()))
                .await
                .map_err(|e| e.to_string())?;
        }
        Ok::<_, String>(())
    };
    let receiver = async {
        let mut finals = Vec::new();
        while let Some(m) = rx.next().await {
            match m.map_err(|e| e.to_string())? {
                Message::Text(text) => {
                    let v: serde_json::Value =
                        serde_json::from_str(&text).map_err(|e| e.to_string())?;
                    match v["type"].as_str() {
                        Some("conversation.item.input_audio_transcription.completed") => {
                            finals.push(v["transcript"].as_str().unwrap_or_default().to_owned())
                        }
                        Some("error") => return Err(text.to_string()),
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
    let (sent, got) = tokio::join!(sender, receiver);
    let finals = got?;
    sent?;
    Ok(finals)
}

/// One utterance streamed through `/v1/listen` in messages of `chunk` bytes,
/// one every `interval` (zero: as fast as the server takes them), then
/// `CloseStream`: every final's transcript, in order. `query` names the
/// encoding, rate, model and endpointing.
pub async fn transcribe(
    addr: SocketAddr,
    query: &str,
    bytes: &[u8],
    chunk: usize,
    interval: Duration,
) -> Result<Vec<String>, String> {
    Ok(listen(addr, query, bytes, chunk, interval)
        .await?
        .iter()
        .map(|r| {
            r["channel"]["alternatives"][0]["transcript"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
        .collect())
}

/// As `transcribe`, every final `Results` message whole: its words and their
/// times, and the model and package that answered.
pub async fn listen(
    addr: SocketAddr,
    query: &str,
    bytes: &[u8],
    chunk: usize,
    interval: Duration,
) -> Result<Vec<serde_json::Value>, String> {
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
    let start = tokio::time::Instant::now();
    let sender = async {
        for (k, c) in bytes.chunks(chunk.max(1)).enumerate() {
            if !interval.is_zero() {
                tokio::time::sleep_until(start + interval * k as u32).await;
            }
            tx.send(Message::Binary(c.to_vec().into()))
                .await
                .map_err(|e| e.to_string())?;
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
                        Some("Results") if v["is_final"] == true => {
                            let mut v = v;
                            v["arrived_s"] = start.elapsed().as_secs_f64().into();
                            finals.push(v)
                        }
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
    let (sent, got) = tokio::join!(sender, receiver);
    let finals = got?;
    sent?;
    Ok(finals)
}

/// How a held stream ended (`hold`).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Held {
    /// Seconds from the upgrade to each non-empty final, and its transcript.
    pub finals: Vec<(f64, String)>,
    /// Every `Error` message, whole, and a socket error if the connection broke.
    pub errors: Vec<String>,
    /// Whether this side had sent `CloseStream` when the close came.
    pub closed_by_client: bool,
    /// The close frame's code and reason; None if the connection ended
    /// without one.
    pub close: Option<(u16, String)>,
    pub seconds: f64,
}

impl Held {
    /// Its own close, a normal one, at least one final and no error.
    pub fn ok(&self) -> bool {
        self.closed_by_client
            && self.close.as_ref().map(|c| c.0) == Some(1000)
            && !self.finals.is_empty()
            && self.errors.is_empty()
    }
}

/// One stream through `/v1/listen` held open: `bytes` in messages of `chunk`
/// bytes, one every `interval`, from the start again each time they run out,
/// until `stop` answers true or `max` has passed; then `CloseStream`, and
/// every message to the close, for at most `close_wait`: a half-open
/// connection would otherwise hold it for ever.
#[allow(clippy::too_many_arguments)]
pub async fn hold(
    addr: SocketAddr,
    query: &str,
    bytes: &[u8],
    chunk: usize,
    interval: Duration,
    stop: impl Fn() -> bool,
    max: Duration,
    close_wait: Duration,
) -> Result<Held, String> {
    use std::sync::atomic::{AtomicBool, Ordering};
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
    let start = tokio::time::Instant::now();
    let (asked, closed) = (AtomicBool::new(false), AtomicBool::new(false));
    let sent_close = tokio::sync::Notify::new();
    let sender = async {
        for (k, c) in bytes.chunks(chunk.max(1)).cycle().enumerate() {
            if closed.load(Ordering::SeqCst) {
                return;
            }
            if stop() || start.elapsed() >= max {
                break;
            }
            tokio::time::sleep_until(start + interval * k as u32).await;
            if tx.send(Message::Binary(c.to_vec().into())).await.is_err() {
                return;
            }
        }
        asked.store(true, Ordering::SeqCst);
        sent_close.notify_one();
        let _ = tx
            .send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
            .await;
    };
    let receiver = async {
        let mut held = Held {
            finals: Vec::new(),
            errors: Vec::new(),
            closed_by_client: false,
            close: None,
            seconds: 0.0,
        };
        let mut deadline: Option<tokio::time::Instant> = None;
        loop {
            let far = start + Duration::from_secs(86_400 * 365);
            let m = tokio::select! {
                m = rx.next() => match m {
                    Some(m) => m,
                    None => break,
                },
                () = sent_close.notified(), if deadline.is_none() => {
                    deadline = Some(tokio::time::Instant::now() + close_wait);
                    continue;
                }
                () = tokio::time::sleep_until(deadline.unwrap_or(far)), if deadline.is_some() => {
                    held.closed_by_client = true;
                    held.errors.push(format!("no close within {close_wait:?} of CloseStream"));
                    break;
                }
            };
            match m {
                Ok(Message::Text(text)) => {
                    let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
                    let transcript = v["channel"]["alternatives"][0]["transcript"]
                        .as_str()
                        .unwrap_or_default();
                    match v["type"].as_str() {
                        Some("Results") if v["is_final"] == true && !transcript.is_empty() => held
                            .finals
                            .push((start.elapsed().as_secs_f64(), transcript.to_owned())),
                        Some("Error") => held.errors.push(text.to_string()),
                        _ => {}
                    }
                }
                Ok(Message::Close(c)) => {
                    held.closed_by_client = asked.load(Ordering::SeqCst);
                    held.close = c.map(|c| (u16::from(c.code), c.reason.to_string()));
                    break;
                }
                Ok(_) => {}
                Err(e) => {
                    held.closed_by_client = asked.load(Ordering::SeqCst);
                    held.errors.push(e.to_string());
                    break;
                }
            }
        }
        closed.store(true, Ordering::SeqCst);
        held.seconds = start.elapsed().as_secs_f64();
        held
    };
    let ((), held) = tokio::join!(sender, receiver);
    Ok(held)
}

/// One short connect through `/v1/listen` (`probe_connect`).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Probe {
    /// 101 for an upgrade, else the status it was refused with; None if no
    /// answer came.
    pub status: Option<u16>,
    /// The close frame's code.
    pub close: Option<u16>,
    pub error: Option<String>,
    pub ms: f64,
}

impl Probe {
    /// An upgrade and a normal close, nothing else.
    pub fn ok(&self) -> bool {
        self.status == Some(101) && self.close == Some(1000) && self.error.is_none()
    }
}

/// Open `/v1/listen`, send `CloseStream` at once and wait for the close, each
/// step within `timeout`: what a new client gets from the server right now.
pub async fn probe_connect(addr: SocketAddr, query: &str, timeout: Duration) -> Probe {
    let start = tokio::time::Instant::now();
    let mut probe = Probe {
        status: None,
        close: None,
        error: None,
        ms: 0.0,
    };
    let connect = async {
        let request = format!("ws://{addr}/v1/listen?{query}")
            .into_client_request()
            .map_err(|e| e.to_string())?;
        let tcp = tokio::net::TcpStream::connect(addr)
            .await
            .map_err(|e| e.to_string())?;
        Ok::<_, String>(tokio_tungstenite::client_async(request, tcp).await)
    };
    let ws = match tokio::time::timeout(timeout, connect).await {
        Err(_) => Err(format!("no upgrade within {timeout:?}")),
        Ok(Err(e)) => Err(e),
        Ok(Ok(Err(tokio_tungstenite::tungstenite::Error::Http(response)))) => {
            probe.status = Some(response.status().as_u16());
            Err(String::new())
        }
        Ok(Ok(Err(e))) => Err(e.to_string()),
        Ok(Ok(Ok((ws, _)))) => Ok(ws),
    };
    match ws {
        Err(e) => {
            if !e.is_empty() {
                probe.error = Some(e);
            }
        }
        Ok(mut ws) => {
            probe.status = Some(101);
            let closed = async {
                ws.send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
                    .await
                    .map_err(|e| e.to_string())?;
                while let Some(m) = ws.next().await {
                    match m.map_err(|e| e.to_string())? {
                        Message::Close(c) => return Ok(c.map(|c| u16::from(c.code))),
                        _ => continue,
                    }
                }
                Err("the connection ended without a close".to_owned())
            };
            match tokio::time::timeout(timeout, closed).await {
                Err(_) => probe.error = Some(format!("no close within {timeout:?}")),
                Ok(Err(e)) => probe.error = Some(e),
                Ok(Ok(code)) => probe.close = code,
            }
        }
    }
    probe.ms = start.elapsed().as_secs_f64() * 1_000.0;
    probe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpointing_false_and_a_stop_ask_each_protocol_as_before() {
        let off: Endpointing = "false".parse().unwrap();
        assert_eq!(off.listen_param(), "&endpointing=false");
        assert_eq!(off.turn_detection(), serde_json::Value::Null);
        assert_eq!(off.riva_stop_ms(), None);
        let ms: Endpointing = "800".parse().unwrap();
        assert_eq!(ms.listen_param(), "&endpointing=800");
        assert_eq!(
            ms.turn_detection(),
            serde_json::json!({"type": "server_vad", "silence_duration_ms": 800})
        );
        assert_eq!(ms.riva_stop_ms(), Some(800));
        assert!("soon".parse::<Endpointing>().is_err());
    }

    #[test]
    fn endpointing_unset_asks_no_protocol_for_a_stop() {
        let unset: Endpointing = "unset".parse().expect("unset parses");
        assert_eq!(unset.listen_param(), "", "no endpointing parameter");
        assert_eq!(
            unset.turn_detection(),
            serde_json::json!({"type": "server_vad"}),
            "server_vad without silence_duration_ms"
        );
        assert_eq!(unset.riva_stop_ms(), None, "no endpointing_config");
    }

    #[test]
    fn a_held_stream_is_ok_only_for_its_own_normal_close_with_finals_and_no_error() {
        let good = Held {
            finals: vec![(1.0, "hello".into())],
            errors: vec![],
            closed_by_client: true,
            close: Some((1000, String::new())),
            seconds: 2.0,
        };
        assert!(good.ok());
        for (why, bad) in [
            (
                "the server's close",
                Held {
                    closed_by_client: false,
                    ..good.clone()
                },
            ),
            (
                "an abnormal close",
                Held {
                    close: Some((1011, "NET-0001".into())),
                    ..good.clone()
                },
            ),
            (
                "no close frame",
                Held {
                    close: None,
                    ..good.clone()
                },
            ),
            (
                "no final",
                Held {
                    finals: vec![],
                    ..good.clone()
                },
            ),
            (
                "an error",
                Held {
                    errors: vec!["{}".into()],
                    ..good.clone()
                },
            ),
        ] {
            assert!(!bad.ok(), "{why}: {bad:?}");
        }
    }

    fn words(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_owned).collect()
    }

    fn finals(fs: &[&str]) -> Vec<String> {
        fs.iter().map(|f| (*f).to_owned()).collect()
    }

    #[test]
    fn normalising_keeps_letters_digits_and_apostrophes_inside_words() {
        let cases = [
            ("Hello, World!", "hello world"),
            ("DON'T 'EM", "don't em"),
            (
                "Don\u{2019}t stop\u{2014}it's \u{201c}Polly\u{2019}s\u{201d} turn.",
                "don't stop it's polly's turn",
            ),
            ("'Tis the 5th of May, 1920.", "tis the 5th of may 1920"),
            (
                "well-known  rich exotics,rejoicing",
                "well known rich exotics rejoicing",
            ),
            ("the boys' rooms", "the boys rooms"),
            ("  ", ""),
        ];
        for (text, want) in cases {
            assert_eq!(normalise(text), words(want), "{text:?}");
        }
    }

    /// tools/wer/fixtures/normalise.json, which bootstrap.py's tests read too.
    fn fixture() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../tools/wer/fixtures/normalise.json")).unwrap()
    }

    /// NFC first, and a combining mark stays inside its word: a virama,
    /// Thai's tone marks, Arabic's harakat; a precomposed nukta letter meets
    /// the model's base letter and nukta as one word.
    #[test]
    fn normalising_keeps_a_combining_mark_inside_its_word() {
        for case in fixture()["normalise"].as_array().unwrap() {
            let want: Vec<String> = serde_json::from_value(case["words"].clone()).unwrap();
            assert_eq!(
                normalise(case["text"].as_str().unwrap()),
                want,
                "{}",
                case["script"]
            );
        }
    }

    /// The rule before combining marks were kept, which the English word error rates were
    /// scored with.
    fn normalise_before(text: &str) -> Vec<String> {
        let lower = text.to_lowercase().replace(['\u{2018}', '\u{2019}'], "'");
        let kept: String = lower
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '\'' {
                    c
                } else {
                    ' '
                }
            })
            .collect();
        kept.split_whitespace()
            .map(|w| w.trim_matches('\''))
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect()
    }

    /// The LibriSpeech references normalise as they did: the parity clips'
    /// and a mixed-case line in the references' style.
    #[test]
    fn the_librispeech_references_normalise_as_before() {
        let clips: serde_json::Value = serde_json::from_str(include_str!(
            "../../backend-ort/tests/fixtures/librispeech/clips.json"
        ))
        .unwrap();
        let mut texts: Vec<String> = clips
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["text"].as_str().unwrap().to_owned())
            .collect();
        texts.push("Here she would stay, comforted; POLLY'S first rapturous entrance.".into());
        assert_eq!(texts.len(), 5);
        for t in &texts {
            assert_eq!(normalise(t), normalise_before(t), "{t}");
        }
    }

    /// CER: the normalised text's characters, spaces dropped, aligned as
    /// words are. A hand-counted Japanese pair: \u{826f} for \u{3044}, \u{3059}
    /// for \u{3057}, and \u{305f} inserted.
    #[test]
    fn characters_align_as_words_do_with_spaces_dropped() {
        let f = &fixture()["cer"];
        let (r, h) = (
            characters(&normalise(f["reference"].as_str().unwrap())),
            characters(&normalise(f["hypothesis"].as_str().unwrap())),
        );
        let e = errors(&r, &h);
        let n = |k: &str| f[k].as_u64().unwrap() as usize;
        assert_eq!(
            (e.words, e.substitutions, e.deletions, e.insertions),
            (
                n("characters"),
                n("substitutions"),
                n("deletions"),
                n("insertions")
            )
        );
        assert_eq!(characters(&words("ab c")), words("a b c"));
    }

    /// `--language` adds Deepgram's `language` to the query; without it the
    /// query is as it was.
    #[test]
    fn the_stream_query_carries_a_language_only_when_asked() {
        assert_eq!(
            stream_query("linear16", 16_000, 320, Endpointing::Off, None),
            "encoding=linear16&sample_rate=16000&model=voxasr-320&interim_results=false&endpointing=false"
        );
        assert_eq!(
            stream_query("mulaw", 8_000, 160, Endpointing::Unset, None),
            "encoding=mulaw&sample_rate=8000&model=voxasr-160&interim_results=false"
        );
        assert_eq!(
            stream_query("linear16", 16_000, 320, Endpointing::Ms(800), Some("de-DE")),
            "encoding=linear16&sample_rate=16000&model=voxasr-320&interim_results=false&endpointing=800&language=de-DE"
        );
        assert!(
            stream_query("linear16", 16_000, 80, Endpointing::Off, Some("multi"))
                .ends_with("&language=multi")
        );
    }

    #[test]
    fn errors_count_the_fewest_edits() {
        let e = |r: &str, h: &str| errors(&words(r), &words(h));
        assert_eq!(
            e("a b c", "a b c"),
            Errors {
                words: 3,
                ..Errors::default()
            }
        );
        let x = e("a b c d", "a x c");
        assert_eq!(
            (x.words, x.substitutions, x.deletions, x.insertions),
            (4, 1, 1, 0)
        );
        assert_eq!(e("a b", "a b c").insertions, 1);
        assert_eq!(e("a b c", "").deletions, 3);
        let x = e("", "a b");
        assert_eq!((x.words, x.insertions), (0, 2));
        // A deletion and an insertion, not three substitutions.
        assert_eq!(e("the cat sat", "cat sat on").edits(), 2);
        assert_eq!(e("a b c d", "a x c").wer(), 50.0);
    }

    #[test]
    fn a_boundary_inside_a_word_of_the_whole_is_a_split() {
        let s = |f: &[&str], whole: &str| splits(&finals(f), whole);
        let one = |split| {
            Some(Splits {
                boundaries: 1,
                split,
            })
        };
        assert_eq!(
            s(&["it was com", "forted and"], "it was comforted and"),
            one(1)
        );
        assert_eq!(
            s(&["exotics, re", "joicing the"], "exotics, rejoicing the"),
            one(1)
        );
        assert_eq!(s(&["Com", "Forted"], "comforted"), one(1), "case aside");
        assert_eq!(s(&["exotics,", "rejoicing"], "exotics, rejoicing"), one(0));
        assert_eq!(
            s(&["exotics", ", rejoicing"], "exotics, rejoicing"),
            one(0),
            "punctuation alone"
        );
        assert_eq!(
            s(
                &["a lar", "ge tree", "stood there"],
                "a large tree stood there"
            ),
            Some(Splits {
                boundaries: 2,
                split: 1
            })
        );
        assert_eq!(
            s(&["", "a b", ""], "a b"),
            Some(Splits::default()),
            "empty finals"
        );
        assert_eq!(
            s(&["all black", "."], "all black."),
            one(0),
            "a final of punctuation alone, last"
        );
        assert_eq!(
            s(&["all", ",", "black"], "all, black"),
            Some(Splits {
                boundaries: 2,
                split: 0
            })
        );
        assert_eq!(s(&["a b"], "a c"), None, "other words");
        assert_eq!(
            s(&["a", "bc"], "ab c"),
            None,
            "the same letters, other words"
        );
    }

    #[test]
    fn decoding_equals_the_sessions_chunks_and_tail() {
        // A tone with noise in it, as a client would send it.
        let x: Vec<f32> = (0..16_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.4 * (t * 440.0 * std::f32::consts::TAU).sin()
                    + 0.05 * ((i * 7919) % 97) as f32 / 97.0
            })
            .collect();
        let linear16: Vec<u8> = x
            .iter()
            .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
            .collect();
        let mulaw: Vec<u8> = x.iter().step_by(2).map(|s| crate::mulaw(*s)).collect();
        for (encoding, rate, bytes, chunk) in [
            (Encoding::Linear16, 16_000, &linear16, 640),
            (Encoding::Mulaw, 8_000, &mulaw, 160),
            (Encoding::Mulaw, 8_000, &mulaw, 97),
        ] {
            let mut session = Input::new(encoding, rate).unwrap();
            let mut want = Vec::new();
            for c in bytes.chunks(chunk) {
                session.push(c, &mut want);
            }
            want.extend(session.tail());
            let got = decode(encoding, rate, bytes).unwrap();
            assert_eq!(got.len(), want.len(), "{encoding:?} in {chunk}-byte chunks");
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{encoding:?} in {chunk}-byte chunks: not the same samples"
            );
        }
        assert!(decode(Encoding::Mulaw, 8_001, &mulaw).is_err());
    }
}
