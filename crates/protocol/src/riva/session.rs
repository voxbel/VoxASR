//! One `StreamingRecognize` stream from its config to its end, and a
//! `Recognize` file's response.
//!
//! Where Riva's documentation leaves a value open, VoxASR's choice:
//! - one result a response;
//! - an interim's `stability` is 1.0, since greedy RNNT never revises a
//!   token, and a final's is 0, the proto's "not set";
//! - `confidence` is 0, the proto's "not set";
//! - `audio_processed` is the client's audio stepped so far, in seconds;
//! - a final goes out at each endpoint and at the stream's end when it has
//!   words, and for each `force_eou` always;
//! - without `enable_automatic_punctuation`, the model's punctuation is taken
//!   out of the transcript and words, their case kept.

use std::sync::Arc;

use voxasr_engine::engine::{Cause, Event, Input, Token};
use voxasr_engine::text::Text;
use voxasr_riva::RequestId;
use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
use voxasr_riva::asr::{
    RecognizeResponse, SpeechRecognitionAlternative, SpeechRecognitionResult,
    StreamingRecognitionResult, StreamingRecognizeRequest, StreamingRecognizeResponse, WordInfo,
};

use super::params::Params;
use crate::deepgram::words::{Timeline, words};
use crate::padding::Padding;

/// What every Riva stream of a lookahead shares.
pub struct Setup {
    pub text: Arc<Text>,
    pub timeline: Timeline,
}

/// What the server does for a stream, in order: a response to the client,
/// input for its engine stream, or the stream's end.
pub type Action = crate::Action<StreamingRecognizeResponse, Ending>;

/// How a stream ends; nothing follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ending {
    /// With OK.
    Ok,
    /// With INTERNAL and this message.
    Internal(String),
    /// With INVALID_ARGUMENT and this message.
    InvalidArgument(String),
}

/// A stream's messages after its first: audio, never another config.
pub const NOT_FIRST: &str = "streaming_config: the first message carries StreamingRecognitionConfig and every later one audio_content";

pub struct Session {
    setup: Arc<Setup>,
    interim_results: bool,
    word_times: bool,
    punctuation: bool,
    /// `Params::auto`.
    auto: Option<u32>,
    id: Option<RequestId>,
    audio: voxasr_audio::Input,
    /// Samples the decoder owes that a finish's tail gave the stream
    /// already: dropped as the decoder brings them out.
    skip: usize,
    utterance: u64,
    tokens: Vec<Token>,
    /// The client's audio stepped so far, in seconds.
    processed: f64,
    padding: Padding,
    closing: bool,
    done: bool,
}

impl Session {
    /// `params.audio` is the stream's (`Params::streaming` requires it), and
    /// `id` the first message's, which every response carries.
    pub fn new(setup: Arc<Setup>, params: &Params, id: Option<RequestId>) -> Self {
        let (encoding, rate) = params.audio.expect("a stream's config gives its audio");
        Self {
            setup,
            interim_results: params.interim_results,
            word_times: params.word_times,
            punctuation: params.punctuation,
            auto: params.auto,
            id,
            audio: voxasr_audio::Input::new(encoding, rate).expect("Params checked the rate"),
            skip: 0,
            utterance: 0,
            tokens: Vec::new(),
            processed: 0.0,
            padding: Padding::default(),
            closing: false,
            done: false,
        }
    }

    /// The stream's end was asked or the stream has ended: audio is ignored.
    pub fn closing(&self) -> bool {
        self.closing || self.done
    }

    /// One message's `audio_content`.
    pub fn audio(&mut self, bytes: &[u8]) -> Vec<Action> {
        if self.closing() || bytes.is_empty() {
            return Vec::new();
        }
        let mut samples = Vec::new();
        self.audio.push(bytes, &mut samples);
        let given = self.skip.min(samples.len());
        samples.drain(..given);
        self.skip -= given;
        if samples.is_empty() {
            return Vec::new();
        }
        vec![Action::Engine(Input::Audio(samples))]
    }

    /// A message after the stream's first: its audio, then a finish if its
    /// `runtime_config` sets `force_eou`; a second config ends the stream.
    pub fn request(&mut self, m: &StreamingRecognizeRequest) -> Vec<Action> {
        let mut out = match &m.streaming_request {
            Some(StreamingRequest::AudioContent(b)) => self.audio(b),
            Some(StreamingRequest::StreamingConfig(_)) => {
                self.done = true;
                return vec![Action::Close(Ending::InvalidArgument(NOT_FIRST.into()))];
            }
            None => Vec::new(),
        };
        if m.runtime_config
            .get("force_eou")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
        {
            out.extend(self.force_eou());
        }
        out
    }

    /// `runtime_config`'s `force_eou`: a final for the audio so far, the
    /// stream going on: a finish.
    pub fn force_eou(&mut self) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        let tail = self.owed();
        self.skip += tail.len();
        vec![Action::Engine(Input::Finish { tail })]
    }

    /// The client's half-close, a drain or the idle timeout: the last final,
    /// then the stream's end.
    pub fn close(&mut self) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        self.closing = true;
        vec![Action::Engine(Input::Close { tail: self.owed() })]
    }

    /// The engine stream ended without a close.
    pub fn lost(&mut self, why: impl Into<String>) -> Vec<Action> {
        if self.done {
            return Vec::new();
        }
        self.done = true;
        vec![Action::Close(Ending::Internal(why.into()))]
    }

    fn owed(&self) -> Vec<f32> {
        let mut tail = self.audio.tail();
        tail.drain(..self.skip.min(tail.len()));
        tail
    }

    pub fn event(&mut self, event: Event) -> Vec<Action> {
        if self.done {
            return Vec::new();
        }
        match event {
            Event::Partial {
                utterance, tokens, ..
            } => {
                self.follow(utterance);
                self.tokens.extend(tokens);
                if !self.interim_results || self.tokens.is_empty() {
                    return Vec::new();
                }
                let transcript = self.transcript(&self.tokens);
                vec![self.response(transcript, Vec::new(), false, None)]
            }
            Event::Final {
                utterance,
                tokens,
                cause,
                language,
                prompt,
                ..
            } => {
                self.follow(utterance);
                self.utterance = utterance + 1;
                self.tokens.clear();
                if tokens.is_empty() && cause != Cause::Finish {
                    return Vec::new();
                }
                let transcript = self.transcript(&tokens);
                let words = if self.word_times {
                    self.words(&tokens)
                } else {
                    Vec::new()
                };
                let detected = language.as_deref().filter(|_| at_auto(self.auto, prompt));
                vec![self.response(transcript, located(words, detected), true, detected)]
            }
            Event::Stepped { frames } => {
                if let Some(last) = frames.checked_sub(1) {
                    let t = self.padding.client(self.setup.timeline.frame_end(last));
                    self.processed = self.processed.max(t);
                }
                Vec::new()
            }
            Event::Padded { at, samples } => {
                self.padding.add(at, samples);
                Vec::new()
            }
            Event::Closed => {
                self.done = true;
                vec![Action::Close(Ending::Ok)]
            }
            Event::Failed(why) => self.lost(format!("the stream failed: {why}")),
            Event::Scored { .. } | Event::Voice { .. } => Vec::new(),
        }
    }

    /// Tokens for a later utterance start it afresh.
    fn follow(&mut self, utterance: u64) {
        if utterance != self.utterance {
            self.utterance = utterance;
            self.tokens.clear();
        }
    }

    fn transcript(&self, tokens: &[Token]) -> String {
        transcript(&self.setup.text, tokens, self.punctuation)
    }

    fn words(&self, tokens: &[Token]) -> Vec<WordInfo> {
        word_infos(&self.setup, tokens, self.punctuation, &self.padding)
    }

    fn response(
        &self,
        transcript: String,
        words: Vec<WordInfo>,
        is_final: bool,
        language: Option<&str>,
    ) -> Action {
        let last = words.last().map_or(0.0, |w| f64::from(w.end_time) / 1000.0);
        Action::Send(StreamingRecognizeResponse {
            results: vec![StreamingRecognitionResult {
                alternatives: vec![SpeechRecognitionAlternative {
                    transcript,
                    words,
                    language_code: language.map(str::to_owned).into_iter().collect(),
                    ..Default::default()
                }],
                is_final,
                stability: if is_final { 0.0 } else { 1.0 },
                audio_processed: self.processed.max(last) as f32,
                ..Default::default()
            }],
            id: self.id.clone(),
        })
    }
}

/// `tokens` as an utterance's text, its punctuation taken out unless asked
/// for.
fn transcript(text: &Text, tokens: &[Token], punctuation: bool) -> String {
    let ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
    let segment = text.segment(&ids);
    if punctuation {
        segment
    } else {
        plain(text, &segment)
    }
}

/// `s` without the model's punctuation marks, its words one space apart.
fn plain(text: &Text, s: &str) -> String {
    let kept: String = s.chars().filter(|&c| !text.is_punctuation(c)).collect();
    kept.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn word_infos(
    setup: &Setup,
    tokens: &[Token],
    punctuation: bool,
    padding: &Padding,
) -> Vec<WordInfo> {
    let ms = |t: f64| (padding.client(t) * 1000.0).round() as i32;
    words(&setup.text, &setup.timeline, tokens)
        .into_iter()
        .map(|w| WordInfo {
            start_time: ms(w.start),
            end_time: ms(w.end),
            word: if punctuation {
                w.punctuated_word
            } else {
                plain(&setup.text, &w.punctuated_word)
            },
            ..Default::default()
        })
        .collect()
}

/// A final whose last window stepped at `prompt` is under `auto`, auto's id.
fn at_auto(auto: Option<u32>, prompt: Option<u32>) -> bool {
    auto.is_some() && prompt == auto
}

/// `words`, each at the detected `language` where there is one.
fn located(mut words: Vec<WordInfo>, language: Option<&str>) -> Vec<WordInfo> {
    if let Some(l) = language {
        for w in &mut words {
            w.language_code = l.to_owned();
        }
    }
    words
}

/// `Recognize`'s answer for a file whose close gave `tokens`, of
/// `duration_s` seconds, `language` its detected locale and `stepped` the
/// prompt its last window stepped at: one result, as one stream's close
/// gives one final.
pub fn recognized(
    setup: &Setup,
    params: &Params,
    tokens: &[Token],
    duration_s: f64,
    id: Option<RequestId>,
    language: Option<&str>,
    stepped: Option<u32>,
) -> RecognizeResponse {
    let words = if params.word_times {
        word_infos(setup, tokens, params.punctuation, &Padding::default())
    } else {
        Vec::new()
    };
    let detected = language.filter(|_| at_auto(params.auto, stepped));
    RecognizeResponse {
        results: vec![SpeechRecognitionResult {
            alternatives: vec![SpeechRecognitionAlternative {
                transcript: transcript(&setup.text, tokens, params.punctuation),
                words: located(words, detected),
                language_code: detected.map(str::to_owned).into_iter().collect(),
                ..Default::default()
            }],
            audio_processed: duration_s as f32,
            ..Default::default()
        }],
        id,
    }
}

#[cfg(test)]
mod tests;
