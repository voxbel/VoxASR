//! A fake Riva server, written from riva_asr.proto's contract: a stream's
//! first message is its config and every later one audio; interims carry a
//! transcript, finals the words with their times in ms of the stream's audio.
//! It answers each stream by a script from the audio it has received, and
//! keeps what each stream sent.

use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::time::Instant;

use futures_util::Stream;
use tonic::{Code, Request, Response, Status, Streaming};
use voxasr_riva::AudioEncoding;
use voxasr_riva::asr::riva_speech_recognition_server::{
    RivaSpeechRecognition, RivaSpeechRecognitionServer,
};
use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
use voxasr_riva::asr::{
    RecognitionConfig, RecognizeRequest, RecognizeResponse, RivaSpeechRecognitionConfigRequest,
    RivaSpeechRecognitionConfigResponse, SpeechRecognitionAlternative, StreamingRecognitionConfig,
    StreamingRecognitionResult, StreamingRecognizeRequest, StreamingRecognizeResponse, WordInfo,
};

#[derive(Debug, Clone, Copy)]
pub struct Script {
    /// Word `i` ends `(i + 1) * word` into the stream's audio.
    pub word: Duration,
    /// The interim holding a word comes this long after its end's audio.
    pub interim: Duration,
    /// A segment's final comes this long after its last interim.
    pub final_after: Duration,
    /// Words a segment.
    pub segment: usize,
    /// Each segment's final leaves out its last word, which opens the next
    /// segment, as a server's cut of a long segment does.
    pub cut: bool,
    /// Each stream refused at its open with this code, before any answer.
    pub refuse: Option<Code>,
    /// Each stream ended with this code and "scripted" once this many words
    /// have come, after the interims of the words before.
    pub fail_after: Option<(usize, Code)>,
    /// Each stream ended with OK once this many words have come, before the
    /// client's end.
    pub end_after: Option<usize>,
    /// Words that open each segment's final word list and each answer's
    /// transcript, without a letter or digit: a server's punctuation, or
    /// punctuation taken out leaving an empty word.
    pub lead: &'static [&'static str],
    /// Each word its index alone: digits without a letter, as a number.
    pub digits: bool,
    /// The first this many segments' finals carry no word list, as from a
    /// server that sends no word times.
    pub bare_finals: usize,
}

pub const SCRIPT: Script = Script {
    word: Duration::from_millis(200),
    interim: Duration::from_millis(30),
    final_after: Duration::from_millis(50),
    segment: 4,
    cut: false,
    refuse: None,
    fail_after: None,
    end_after: None,
    lead: &[],
    digits: false,
    bare_finals: 0,
};

impl Script {
    /// A word's audio in bytes, in the encoding and at the rate `config` names.
    pub fn word_bytes(&self, config: &RecognitionConfig) -> usize {
        let per_sample = match config.encoding() {
            AudioEncoding::LinearPcm => 2,
            _ => 1,
        };
        (self.word.as_secs_f64() * f64::from(config.sample_rate_hertz) * f64::from(per_sample))
            .round() as usize
    }
}

/// What one stream sent.
#[derive(Debug, Default, Clone)]
pub struct Sent {
    pub config: Option<StreamingRecognitionConfig>,
    /// Each audio message's length in bytes.
    pub audio: Vec<usize>,
    /// Messages out of the contract's order: a config after the first
    /// message, audio before the config, or an empty message.
    pub out_of_order: usize,
    /// The client ended its side of the stream.
    pub ended: bool,
}

impl Sent {
    /// The words `script` shows this stream for the audio it sent, where the
    /// script neither fails nor ends the stream first.
    pub fn words(&self, script: &Script) -> usize {
        match self.config.as_ref().and_then(|c| c.config.as_ref()) {
            Some(c) => self.audio.iter().sum::<usize>() / script.word_bytes(c),
            None => 0,
        }
    }
}

#[derive(Clone)]
pub struct Fake {
    pub script: Script,
    pub streams: Arc<Mutex<Vec<Sent>>>,
}

impl Fake {
    pub fn new(script: Script) -> Self {
        Self {
            script,
            streams: Arc::default(),
        }
    }

    pub fn service(&self) -> RivaSpeechRecognitionServer<Fake> {
        RivaSpeechRecognitionServer::new(self.clone())
    }

    pub fn sent(&self) -> Vec<Sent> {
        self.streams.lock().unwrap().clone()
    }
}

type Answer = Result<StreamingRecognizeResponse, Status>;

impl Script {
    fn name(&self, i: usize) -> String {
        if self.digits {
            i.to_string()
        } else {
            format!("w{i}")
        }
    }

    fn word(&self, i: usize) -> WordInfo {
        let ms = self.word.as_millis() as i32;
        WordInfo {
            start_time: i as i32 * ms,
            end_time: (i as i32 + 1) * ms,
            word: self.name(i),
            ..Default::default()
        }
    }
}

/// An answer for `words`: an interim, or a final with its word list unless
/// `bare`.
fn answer(words: std::ops::Range<usize>, is_final: bool, bare: bool, script: &Script) -> Answer {
    let (w, lead) = (script.word, script.lead);
    let at = words.start as i32 * w.as_millis() as i32;
    let transcript = lead
        .iter()
        .filter(|l| !l.is_empty())
        .map(|l| l.to_string())
        .chain(words.clone().map(|i| script.name(i)))
        .collect::<Vec<_>>()
        .join(" ");
    let words = if is_final && !bare {
        lead.iter()
            .map(|l| WordInfo {
                start_time: at,
                end_time: at,
                word: l.to_string(),
                ..Default::default()
            })
            .chain(words.map(|i| script.word(i)))
            .collect()
    } else {
        Vec::new()
    };
    Ok(StreamingRecognizeResponse {
        results: vec![StreamingRecognitionResult {
            alternatives: vec![SpeechRecognitionAlternative {
                transcript,
                words,
                ..Default::default()
            }],
            is_final,
            ..Default::default()
        }],
        id: None,
    })
}

#[tonic::async_trait]
impl RivaSpeechRecognition for Fake {
    async fn recognize(
        &self,
        _: Request<RecognizeRequest>,
    ) -> Result<Response<RecognizeResponse>, Status> {
        Err(Status::unimplemented("streaming only"))
    }

    type StreamingRecognizeStream = Pin<Box<dyn Stream<Item = Answer> + Send>>;

    async fn streaming_recognize(
        &self,
        request: Request<Streaming<StreamingRecognizeRequest>>,
    ) -> Result<Response<Self::StreamingRecognizeStream>, Status> {
        let script = self.script;
        if let Some(code) = script.refuse {
            return Err(Status::new(code, "at capacity"));
        }
        let mut requests = request.into_inner();
        let streams = self.streams.clone();
        let index = {
            let mut s = streams.lock().unwrap();
            s.push(Sent::default());
            s.len() - 1
        };
        let (out, answers) = tokio::sync::mpsc::unbounded_channel::<Answer>();
        // Answers go in the order they are made, as a server's results follow
        // its audio: each no sooner than the one before.
        let (queue, mut queued) = tokio::sync::mpsc::unbounded_channel::<(Instant, Answer)>();
        tokio::spawn(async move {
            while let Some((at, a)) = queued.recv().await {
                tokio::time::sleep_until(at).await;
                if out.send(a).is_err() {
                    break;
                }
            }
        });
        tokio::spawn(async move {
            let mut tail = Instant::now();
            let mut later = |after: Duration, a: Answer| {
                tail = (Instant::now() + after).max(tail);
                let _ = queue.send((tail, a));
            };
            let (mut received, mut shown, mut open) = (0usize, 0usize, 0usize);
            let mut finals = 0usize;
            let mut word_bytes = usize::MAX;
            while let Ok(Some(m)) = requests.message().await {
                let mut s = streams.lock().unwrap();
                let sent = &mut s[index];
                match m.streaming_request {
                    Some(StreamingRequest::StreamingConfig(c)) => {
                        if sent.config.is_some() || !sent.audio.is_empty() {
                            sent.out_of_order += 1;
                            continue;
                        }
                        word_bytes =
                            script.word_bytes(c.config.as_ref().expect("a recognition config"));
                        sent.config = Some(c);
                    }
                    Some(StreamingRequest::AudioContent(b)) => {
                        if sent.config.is_none() {
                            sent.out_of_order += 1;
                        }
                        sent.audio.push(b.len());
                        received += b.len();
                    }
                    None => sent.out_of_order += 1,
                }
                drop(s);
                while received >= (shown + 1).saturating_mul(word_bytes) {
                    shown += 1;
                    if let Some((n, code)) = script.fail_after
                        && n == shown
                    {
                        later(Duration::ZERO, Err(Status::new(code, "scripted")));
                        return;
                    }
                    if script.end_after == Some(shown) {
                        return;
                    }
                    later(script.interim, answer(open..shown, false, false, &script));
                    if shown - open == script.segment {
                        let carried = if script.cut { shown - 1 } else { shown };
                        later(
                            script.interim + script.final_after,
                            answer(open..carried, true, finals < script.bare_finals, &script),
                        );
                        finals += 1;
                        open = carried;
                    }
                }
            }
            streams.lock().unwrap()[index].ended = true;
            if open < shown {
                later(
                    script.final_after,
                    answer(open..shown, true, finals < script.bare_finals, &script),
                );
            }
        });
        let answers =
            futures_util::stream::unfold(
                answers,
                |mut a| async move { a.recv().await.map(|m| (m, a)) },
            );
        Ok(Response::new(Box::pin(answers)))
    }

    async fn get_riva_speech_recognition_config(
        &self,
        _: Request<RivaSpeechRecognitionConfigRequest>,
    ) -> Result<Response<RivaSpeechRecognitionConfigResponse>, Status> {
        Err(Status::unimplemented("streaming only"))
    }
}
