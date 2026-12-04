//! Riva's gRPC `StreamingRecognize` (voxasr-riva): the load's Riva lane and
//! the WER harness's.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use futures_util::Stream;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{Mutex, mpsc, watch};
use tokio::time::Instant;
use tonic::Code;
use tonic::transport::{Channel, Endpoint, Uri};
use voxasr_audio::Encoding;
use voxasr_riva::AudioEncoding;
use voxasr_riva::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;
use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
use voxasr_riva::asr::{
    EndpointingConfig, RecognitionConfig, StreamingRecognitionConfig, StreamingRecognitionResult,
    StreamingRecognizeRequest,
};

use crate::{Config, Lane, RATE, Riva, Rng, Shown, Totals, linear16, mulaw_8k, sent_at};

/// A client over the one connection `io`: a call's channel is its own
/// connection, as each `/v1` call is its own socket.
async fn client<S>(
    addr: SocketAddr,
    io: S,
) -> Result<RivaSpeechRecognitionClient<Channel>, tonic::transport::Error>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let slot = Arc::new(std::sync::Mutex::new(Some(io)));
    let connector = tower::service_fn(move |_: Uri| {
        let io = slot.lock().unwrap().take();
        async move {
            io.map(TokioIo::new)
                .ok_or_else(|| std::io::Error::other("a call's one connection is gone"))
        }
    });
    let channel = Endpoint::from_shared(format!("http://{addr}"))
        .expect("an address is a URI's authority")
        .connect_with_connector(connector)
        .await?;
    Ok(RivaSpeechRecognitionClient::new(channel))
}

/// The stream's first message: its config, the fields `Riva` names and the
/// fixed rest.
fn config_request(riva: &Riva, encoding: Encoding, rate: u32) -> StreamingRecognizeRequest {
    let encoding = match encoding {
        Encoding::Linear16 => AudioEncoding::LinearPcm,
        Encoding::Mulaw => AudioEncoding::Mulaw,
        Encoding::Alaw => AudioEncoding::Alaw,
    };
    StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::StreamingConfig(
            StreamingRecognitionConfig {
                config: Some(RecognitionConfig {
                    encoding: encoding.into(),
                    sample_rate_hertz: rate as i32,
                    language_code: riva.language_code.clone(),
                    max_alternatives: 1,
                    audio_channel_count: 1,
                    enable_word_time_offsets: true,
                    enable_automatic_punctuation: riva.punctuation,
                    model: riva.model.clone(),
                    verbatim_transcripts: true,
                    endpointing_config: riva.stop_ms.map(|ms| EndpointingConfig {
                        stop_history: Some(i32::try_from(ms).unwrap_or(i32::MAX)),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                interim_results: true,
            },
        )),
        ..Default::default()
    }
}

fn audio(bytes: Vec<u8>) -> StreamingRecognizeRequest {
    StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::AudioContent(bytes)),
        ..Default::default()
    }
}

/// The requests a channel's receiver gives, as the stream tonic sends; its
/// end is the client's end of the stream.
fn requests(
    rx: mpsc::Receiver<StreamingRecognizeRequest>,
) -> impl Stream<Item = StreamingRecognizeRequest> + Send + 'static {
    futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|m| (m, rx)) })
}

/// `m` sent unless the server has ended the stream first: whether it went.
async fn send(
    tx: &mpsc::Sender<StreamingRecognizeRequest>,
    ended: &mut watch::Receiver<bool>,
    m: StreamingRecognizeRequest,
) -> bool {
    tokio::select! {
        biased;
        _ = ended.changed() => false,
        r = tx.send(m) => r.is_ok(),
    }
}

/// A status as a broken call's cause: its code and message.
fn status_text(status: &tonic::Status) -> String {
    match status.message() {
        "" => format!("grpc {:?}", status.code()),
        m => format!("grpc {:?}: {m}", status.code()),
    }
}

/// Words of a transcript: those holding a letter or digit, so a server's
/// punctuation, or an empty word its removal leaves, moves no count.
fn count(transcript: &str) -> usize {
    transcript.split_whitespace().filter(|w| is_word(w)).count()
}

fn is_word(w: &str) -> bool {
    w.chars().any(char::is_alphanumeric)
}

/// A result's words timed: an interim's showing, or a final's words, each
/// from the send of its end to its first showing.
fn result_words(
    result: &StreamingRecognitionResult,
    shown: &mut Shown,
    sent: &[Instant],
    per_chunk: usize,
    now: Instant,
) -> Vec<(Instant, f64)> {
    let Some(alt) = result.alternatives.first() else {
        return Vec::new();
    };
    if !result.is_final {
        shown.interim(count(&alt.transcript), now);
        return Vec::new();
    }
    let words: Vec<_> = alt.words.iter().filter(|w| is_word(&w.word)).collect();
    let n = match (alt.words.len(), words.len()) {
        (0, _) => count(&alt.transcript),
        (_, n) => n,
    };
    let firsts = shown.last(n, now);
    words
        .into_iter()
        .zip(firsts)
        .filter_map(|(w, first)| {
            let samples = usize::try_from(w.end_time).ok()? * RATE / 1000;
            let at = sent_at(sent, samples, per_chunk)?;
            Some((
                first,
                first.saturating_duration_since(at).as_secs_f64() * 1e3,
            ))
        })
        .collect()
}

/// One call of the load over `io`: the config, audio at real time until
/// `stop`, the client's end of the stream, and every word's latency.
/// Whether it sent all its audio.
pub(crate) async fn call<S>(
    config: &Config,
    io: S,
    totals: &Mutex<Totals>,
    rng: &mut Rng,
    t0: Instant,
    stop: Instant,
    lane: Lane,
) -> bool
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let mut client = match client(config.addr, io).await {
        Ok(c) => c,
        Err(_) => {
            let mut t = totals.lock().await;
            t.broken += 1;
            *t.broken_by.entry("handshake failed".into()).or_default() += 1;
            return false;
        }
    };
    let clip = &config.clips[rng.below(config.clips.len() as u64) as usize];
    let offset = rng.below(clip.len() as u64) as usize;
    let per_chunk = crate::chunk_samples(config.chunk);
    let (encoding, rate) = if config.telephony {
        (Encoding::Mulaw, 8_000)
    } else {
        (Encoding::Linear16, 16_000)
    };
    let (tx, rx) = mpsc::channel(1);
    // When each chunk went, by chunk index.
    let sent: Arc<std::sync::Mutex<Vec<Instant>>> = Arc::default();
    // The server's end of the stream stops the sending: a server that ends its
    // side without resetting the stream leaves the sends going through. tonic's
    // own server resets it, so the tests' fake cannot show this.
    let (done, mut ended) = watch::channel(false);
    let sender = {
        let sent = sent.clone();
        let first = config_request(&config.riva, encoding, rate);
        async move {
            if !send(&tx, &mut ended, first).await {
                return (false, None);
            }
            let start = Instant::now();
            let mut k = 0usize;
            loop {
                let due = start + config.chunk * k as u32;
                if due >= stop {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = ended.changed() => return (false, None),
                    () = tokio::time::sleep_until(due) => {}
                }
                let chunk: Vec<f32> = (0..per_chunk)
                    .map(|i| clip[(offset + k * per_chunk + i) % clip.len()])
                    .collect();
                let bytes = if config.telephony {
                    mulaw_8k(&chunk)
                } else {
                    linear16(&chunk)
                };
                if !send(&tx, &mut ended, audio(bytes)).await {
                    return (false, None);
                }
                sent.lock().unwrap().push(Instant::now());
                k += 1;
            }
            let at = Instant::now();
            drop(tx);
            (true, Some(at))
        }
    };
    let receiver = async {
        let mut shown = Shown::default();
        let mut found = Vec::new();
        let mut answered = false;
        let outcome = async {
            let mut answers = client.streaming_recognize(requests(rx)).await?.into_inner();
            while let Some(answer) = answers.message().await? {
                answered = true;
                let now = Instant::now();
                let sent = sent.lock().unwrap();
                for result in &answer.results {
                    found.extend(result_words(result, &mut shown, &sent, per_chunk, now));
                }
            }
            Ok::<(), tonic::Status>(())
        }
        .await;
        let _ = done.send(true);
        (outcome, answered, found, Instant::now())
    };
    let ((sent_ok, close_sent), (outcome, answered, found, closed_at)) =
        tokio::join!(sender, receiver);
    let mut t = totals.lock().await;
    if let Err(status) = &outcome
        && !answered
        && matches!(status.code(), Code::ResourceExhausted | Code::Unavailable)
    {
        t.refused += 1;
        drop(t);
        tokio::time::sleep(Duration::from_millis(500)).await;
        return false;
    }
    t.calls += 1;
    if lane == Lane::MassClosed
        && let Some(sent) = close_sent
    {
        t.mass_close_ms
            .push(closed_at.saturating_duration_since(sent).as_secs_f64() * 1e3);
        t.mass_closed_at
            .push(closed_at.saturating_duration_since(t0).as_secs_f64());
    }
    t.words.extend(
        found
            .into_iter()
            .map(|(first, ms)| (first.saturating_duration_since(t0).as_secs_f64(), ms)),
    );
    if !(sent_ok && outcome.is_ok()) {
        t.broken += 1;
        let how = match &outcome {
            Ok(()) => "grpc Ok".to_owned(),
            Err(status) => status_text(status),
        };
        let how = match sent_ok {
            true => how,
            false => format!("{how}, with audio still to send"),
        };
        *t.broken_by.entry(how).or_default() += 1;
    }
    sent_ok
}

/// One utterance streamed in messages of `chunk` bytes, one every
/// `interval` (zero: as fast as the server takes them), then the stream's
/// end: every final's transcript, in order.
pub async fn transcribe(
    addr: SocketAddr,
    riva: &Riva,
    encoding: Encoding,
    rate: u32,
    bytes: &[u8],
    chunk: usize,
    interval: Duration,
) -> Result<Vec<String>, String> {
    Ok(results(addr, riva, encoding, rate, bytes, chunk, interval)
        .await?
        .iter()
        .map(|r| r["transcript"].as_str().unwrap_or_default().to_owned())
        .collect())
}

/// As `transcribe`, every final whole: its transcript, its words with their
/// times in seconds of the stream's audio, and `arrived_s`, its arrival in
/// seconds from the start of the sending, as `/v1`'s kept finals.
pub async fn results(
    addr: SocketAddr,
    riva: &Riva,
    encoding: Encoding,
    rate: u32,
    bytes: &[u8],
    chunk: usize,
    interval: Duration,
) -> Result<Vec<serde_json::Value>, String> {
    let tcp = tokio::net::TcpStream::connect(addr)
        .await
        .map_err(|e| e.to_string())?;
    results_over(addr, tcp, riva, encoding, rate, bytes, chunk, interval).await
}

/// As `results`, over the one connection `io`.
#[allow(clippy::too_many_arguments)]
pub async fn results_over<S>(
    addr: SocketAddr,
    io: S,
    riva: &Riva,
    encoding: Encoding,
    rate: u32,
    bytes: &[u8],
    chunk: usize,
    interval: Duration,
) -> Result<Vec<serde_json::Value>, String>
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let mut client = client(addr, io).await.map_err(|e| e.to_string())?;
    let (tx, rx) = mpsc::channel(1);
    let (done, mut ended) = watch::channel(false);
    let first = config_request(riva, encoding, rate);
    let start = Instant::now();
    let sender = async move {
        let gone = "the server ended the stream before its audio's end".to_owned();
        if !send(&tx, &mut ended, first).await {
            return Err(gone);
        }
        for (k, c) in bytes.chunks(chunk.max(1)).enumerate() {
            if !interval.is_zero() {
                tokio::time::sleep_until(start + interval * k as u32).await;
            }
            if !send(&tx, &mut ended, audio(c.to_vec())).await {
                return Err(gone);
            }
        }
        Ok(())
    };
    let receiver = async {
        let finals = async {
            let mut answers = client.streaming_recognize(requests(rx)).await?.into_inner();
            let mut finals = Vec::new();
            while let Some(answer) = answers.message().await? {
                let arrived_s = start.elapsed().as_secs_f64();
                for r in answer.results.iter().filter(|r| r.is_final) {
                    finals.push(kept(r, arrived_s));
                }
            }
            Ok::<_, tonic::Status>(finals)
        }
        .await;
        let _ = done.send(true);
        finals.map_err(|s| status_text(&s))
    };
    let (sent, got) = tokio::join!(sender, receiver);
    let finals = got?;
    sent?;
    Ok(finals)
}

/// A final as `results` keeps it; its words' times are in ms of the stream's
/// audio (riva_asr.proto's `WordInfo`).
fn kept(result: &StreamingRecognitionResult, arrived_s: f64) -> serde_json::Value {
    let alt = result.alternatives.first();
    let words: Vec<_> = alt
        .map_or(&[][..], |a| &a.words[..])
        .iter()
        .map(|w| {
            serde_json::json!({
                "word": w.word,
                "start": f64::from(w.start_time) / 1000.0,
                "end": f64::from(w.end_time) / 1000.0,
            })
        })
        .collect();
    serde_json::json!({
        "transcript": alt.map_or("", |a| a.transcript.as_str()),
        "words": words,
        "arrived_s": arrived_s,
    })
}
