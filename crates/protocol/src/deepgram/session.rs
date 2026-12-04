//! One `/v1/listen` connection from its first frame to its close.

use crate::WsClose;
use std::collections::VecDeque;
use std::sync::Arc;

use sha2::{Digest, Sha256};
use voxasr_audio::Encoding;
use voxasr_engine::engine::{Cause, Event, Input, Token};
use voxasr_engine::text::Text;

use super::params::Params;
use super::wire::{
    self, Client, ConfigureFailure, Error, Metadata, Model, Results, SpeechStarted, UtteranceEnd,
};
use super::words::{Timeline, Word, ms, words};
use crate::padding::Padding;

/// What every session of a server shares.
pub struct Setup {
    pub model: Model,
    pub text: Arc<Text>,
    pub timeline: Timeline,
    /// An utterance longer than this goes out as several finals.
    pub segment_s: f64,
}

/// What the server does for a session, in order: a text frame to the client,
/// input for its stream, or the socket's close.
pub type Action = crate::Action<String, WsClose>;

pub const NORMAL: u16 = 1000;
pub const POLICY: u16 = 1008;
pub const INTERNAL: u16 = 1011;

pub struct Session {
    setup: Arc<Setup>,
    params: Params,
    request_id: String,
    created: String,
    audio: voxasr_audio::Input,
    sha: Sha256,
    bytes: u64,
    /// 16 kHz samples given to the stream, a close's tail included.
    samples: u64,
    /// Where the last final ended, in seconds.
    cursor: f64,
    /// The engine utterance `tokens` belong to.
    utterance: u64,
    tokens: Vec<Token>,
    /// Of `tokens`, those already sent in an earlier final segment.
    sent: usize,
    started: bool,
    last_word_end: Option<f64>,
    utterance_end_due: bool,
    /// Per finish not yet answered: the audio's end at the ask.
    asks: VecDeque<f64>,
    /// A close was asked: the audio's end with its tail.
    closing: Option<f64>,
    /// Finishes' padding, which every time sent leaves out.
    padding: Padding,
    /// Samples the decoder owes that a finish's tail gave the stream
    /// already: dropped as the decoder brings them out.
    skip: usize,
    done: bool,
}

impl Session {
    pub fn new(setup: Arc<Setup>, params: Params, request_id: String, created: String) -> Self {
        let audio = voxasr_audio::Input::new(params.encoding, params.sample_rate)
            .expect("Params::parse checked the rate");
        Self {
            setup,
            params,
            request_id,
            created,
            audio,
            sha: Sha256::new(),
            bytes: 0,
            samples: 0,
            cursor: 0.0,
            utterance: 0,
            tokens: Vec::new(),
            sent: 0,
            started: false,
            last_word_end: None,
            utterance_end_due: false,
            asks: VecDeque::new(),
            closing: None,
            padding: Padding::default(),
            skip: 0,
            done: false,
        }
    }

    pub fn params(&self) -> &Params {
        &self.params
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// A close was asked or the session has ended: audio and text are ignored.
    pub fn closing(&self) -> bool {
        self.closing.is_some() || self.done
    }

    /// A binary frame. An empty one closes the stream, as Deepgram's
    /// pre-`CloseStream` clients do.
    pub fn audio(&mut self, bytes: &[u8]) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        if bytes.is_empty() {
            return self.close();
        }
        self.sha.update(bytes);
        self.bytes += bytes.len() as u64;
        let mut samples = Vec::new();
        self.audio.push(bytes, &mut samples);
        let given = self.skip.min(samples.len());
        samples.drain(..given);
        self.skip -= given;
        self.samples += samples.len() as u64;
        if samples.is_empty() {
            return Vec::new();
        }
        vec![Action::Engine(Input::Audio(samples))]
    }

    /// A text frame.
    pub fn text(&mut self, frame: &str) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        match Client::parse(frame) {
            Ok(Client::KeepAlive) => Vec::new(),
            Ok(Client::Finalize) => {
                // The finish keeps its tail in the stream, which goes on.
                let tail = self.owed();
                self.skip += tail.len();
                self.samples += tail.len() as u64;
                self.asks.push_back(Timeline::at(self.samples));
                vec![Action::Engine(Input::Finish { tail })]
            }
            Ok(Client::CloseStream) => self.close(),
            Ok(Client::Configure) => vec![send(&ConfigureFailure::keyterms(&self.request_id))],
            Err(why) => vec![send(&Error::schema(
                format!("not a KeepAlive, Finalize, CloseStream or Configure message: {why}"),
                frame,
            ))],
        }
    }

    /// End the stream as `CloseStream` does: the last results, `Metadata`,
    /// then a normal close. A drain does the same.
    pub fn close(&mut self) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        let tail = self.owed();
        self.samples += tail.len() as u64;
        self.closing = Some(Timeline::at(self.samples));
        vec![Action::Engine(Input::Close { tail })]
    }

    /// What the decoder owes for the audio so far that no finish has given
    /// the stream yet.
    fn owed(&self) -> Vec<f32> {
        let mut tail = self.audio.tail();
        tail.drain(..self.skip.min(tail.len()));
        tail
    }

    /// No audio for the server's idle timeout.
    pub fn idle(&mut self) -> Vec<Action> {
        self.end(INTERNAL, "NET-0001")
    }

    /// The stream ended without a close: the engine stopped or failed, or the
    /// session fell behind its events.
    pub fn lost(&mut self) -> Vec<Action> {
        self.end(INTERNAL, "NET-0000")
    }

    fn end(&mut self, code: u16, reason: &'static str) -> Vec<Action> {
        if self.done {
            return Vec::new();
        }
        self.done = true;
        vec![Action::Close(WsClose { code, reason })]
    }

    pub fn event(&mut self, event: Event) -> Vec<Action> {
        if self.done {
            return Vec::new();
        }
        let mut out = Vec::new();
        match event {
            Event::Partial {
                utterance, tokens, ..
            } => {
                self.follow(utterance);
                self.tokens.extend(tokens);
                self.speech_started(&mut out);
                self.cut_long(&mut out);
                if self.params.interim_results {
                    let (transcript, words) = self.pending(self.sent);
                    let end = words.last().map_or(self.cursor, |w| w.end.max(self.cursor));
                    out.push(self.results(end, false, false, false, (transcript, words), None));
                }
            }
            Event::Final {
                utterance,
                tokens,
                cause,
                language,
                ..
            } => {
                self.follow(utterance);
                let sent = self.sent.min(tokens.len());
                self.tokens = tokens;
                self.speech_started(&mut out);
                let (transcript, words) = self.pending(sent);
                let mut end = words.last().map_or(self.cursor, |w| w.end.max(self.cursor));
                match cause {
                    Cause::Endpoint => {}
                    Cause::Finish => end = end.max(self.asks.pop_front().unwrap_or(end)),
                    Cause::Close => end = end.max(self.closing.unwrap_or(end)),
                }
                let end = ms(end);
                out.push(
                    self.results(
                        end,
                        true,
                        cause == Cause::Endpoint,
                        cause == Cause::Finish,
                        (transcript, words),
                        language
                            .as_deref()
                            .filter(|_| self.params.multi())
                            .map(|l| l.split('-').next().unwrap_or(l)),
                    ),
                );
                self.cursor = end;
                self.utterance = utterance + 1;
                self.tokens.clear();
                self.sent = 0;
                self.started = false;
            }
            Event::Stepped { frames } => {
                // Judged on the audio stepped, which a client sending faster
                // than real time can be far ahead of.
                if let (Some(gap), Some(last), true, Some(f)) = (
                    self.params.utterance_end_ms,
                    self.last_word_end,
                    self.utterance_end_due,
                    frames.checked_sub(1),
                ) && ms(self.padding.client(self.setup.timeline.frame_end(f)))
                    >= ms(last + f64::from(gap) / 1000.0)
                {
                    self.utterance_end_due = false;
                    out.push(send(&UtteranceEnd::new(last)));
                }
            }
            Event::Closed => {
                out.push(send(&Metadata::new(
                    &self.setup.model,
                    &self.request_id,
                    hex(&self.sha.clone().finalize()),
                    &self.created,
                    ms(self.received_s()),
                )));
                out.extend(self.end(NORMAL, ""));
            }
            Event::Padded { at, samples } => self.padding.add(at, samples),
            // `/v1` never asks for a score, nor opens a stream with turn audio.
            Event::Scored { .. } | Event::Voice { .. } => {}
            Event::Failed(_) => out.extend(self.lost()),
        }
        out
    }

    /// Tokens for a later utterance start it afresh.
    fn follow(&mut self, utterance: u64) {
        if utterance != self.utterance {
            self.utterance = utterance;
            self.tokens.clear();
            self.sent = 0;
            self.started = false;
        }
    }

    fn speech_started(&mut self, out: &mut Vec<Action>) {
        if self.params.vad_events && !self.started && self.sent < self.tokens.len() {
            self.started = true;
            let t = self
                .setup
                .timeline
                .frame_start(self.tokens[self.sent].frame);
            out.push(send(&SpeechStarted::new(ms(self.padding.client(t)))));
        }
    }

    /// The tokens from `from` on, as transcript and words.
    fn pending(&mut self, from: usize) -> (String, Vec<Word>) {
        let s = &self.setup;
        let tokens = &self.tokens[from..];
        let ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
        let mut w = words(&s.text, &s.timeline, tokens);
        for word in &mut w {
            word.start = ms(self.padding.client(word.start));
            word.end = ms(self.padding.client(word.end));
        }
        if let Some(last) = w.last() {
            self.last_word_end = Some(last.end);
            self.utterance_end_due = true;
        }
        (s.text.segment(&ids), w)
    }

    /// An utterance past the segment length sends what it has up to its
    /// last word start as a final that is not the end of speech.
    fn cut_long(&mut self, out: &mut Vec<Action>) {
        let s = &self.setup;
        let Some(last) = self.tokens.last() else {
            return;
        };
        if self.padding.client(s.timeline.frame_end(last.frame)) - self.cursor < s.segment_s {
            return;
        }
        let Some(cut) =
            (self.sent + 1..self.tokens.len()).rfind(|&i| s.text.starts_word(self.tokens[i].id))
        else {
            return;
        };
        let end = ms(self
            .padding
            .client(s.timeline.frame_start(self.tokens[cut].frame))
            .max(self.cursor));
        let tail = self.tokens.split_off(cut);
        let (transcript, words) = self.pending(self.sent);
        out.push(self.results(end, true, false, false, (transcript, words), None));
        self.cursor = end;
        self.sent = self.tokens.len();
        self.tokens.extend(tail);
    }

    fn results(
        &self,
        end: f64,
        is_final: bool,
        speech_final: bool,
        from_finalize: bool,
        (transcript, words): (String, Vec<Word>),
        language: Option<&str>,
    ) -> Action {
        send(&Results::new(
            &self.setup.model,
            &self.request_id,
            ms(self.cursor),
            ms(end - self.cursor),
            is_final,
            speech_final,
            from_finalize,
            transcript,
            words,
            language,
        ))
    }

    fn received_s(&self) -> f64 {
        let samples = match self.params.encoding {
            Encoding::Linear16 => self.bytes / 2,
            Encoding::Mulaw | Encoding::Alaw => self.bytes,
        };
        samples as f64 / f64::from(self.params.sample_rate)
    }
}

fn send(message: &impl serde::Serialize) -> Action {
    Action::Send(wire::json(message))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::Value;
    use voxasr_engine::framing::Framing;

    use super::*;
    use crate::deepgram::wire::ModelInfo;
    use crate::deepgram::wire::tests::check;

    const HELLO: i32 = 1;
    const COMMA: i32 = 2;
    const WOR: i32 = 3;
    const LD: i32 = 4;
    const IT: i32 = 6;

    fn setup() -> Arc<Setup> {
        let pieces = [
            "<unk>",
            "\u{2581}Hello",
            ",",
            "\u{2581}wor",
            "ld",
            ".",
            "\u{2581}It",
        ];
        setup_with(
            Text::new(
                pieces.iter().map(|s| s.to_string()).collect(),
                &[".".into(), ",".into()],
            )
            .unwrap(),
        )
    }

    fn setup_with(text: Text) -> Arc<Setup> {
        Arc::new(Setup {
            model: Model {
                uuid: "00000000-0000-0000-0000-000000000001".into(),
                info: ModelInfo {
                    name: "tiny".into(),
                    version: "1".into(),
                    arch: "voxasr".into(),
                },
            },
            text: Arc::new(text),
            // Encoder frame j from 85 + 80 j ms to 165 + 80 j ms.
            timeline: Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160),
            segment_s: 10.0,
        })
    }

    fn session(query: &str) -> Session {
        Session::new(
            setup(),
            Params::parse(query).unwrap(),
            "req-1".into(),
            "2026-11-01T10:00:00.000Z".into(),
        )
    }

    fn toks(t: &[(i32, usize)]) -> Vec<Token> {
        t.iter().map(|&(id, frame)| Token { id, frame }).collect()
    }

    fn partial(utterance: u64, t: &[(i32, usize)]) -> Event {
        Event::Partial {
            utterance,
            tokens: toks(t),
            delta: String::new(),
        }
    }

    fn fin(utterance: u64, t: &[(i32, usize)], cause: Cause) -> Event {
        Event::Final {
            utterance,
            tokens: toks(t),
            text: String::new(),
            cause,
            language: None,
            prompt: None,
        }
    }

    /// The frames sent, each checked for its type's required fields.
    fn sent(actions: &[Action]) -> Vec<Value> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send(f) => Some(check(f)),
                _ => None,
            })
            .collect()
    }

    fn one(actions: &[Action]) -> Value {
        let mut v = sent(actions);
        assert_eq!(v.len(), 1, "{actions:?}");
        v.remove(0)
    }

    fn summary(r: &Value) -> (bool, bool, bool, &str, f64, f64) {
        (
            r["is_final"].as_bool().unwrap(),
            r["speech_final"].as_bool().unwrap(),
            r["from_finalize"].as_bool().unwrap(),
            r["channel"]["alternatives"][0]["transcript"]
                .as_str()
                .unwrap(),
            r["start"].as_f64().unwrap(),
            r["duration"].as_f64().unwrap(),
        )
    }

    fn pcm(samples: usize) -> Vec<u8> {
        (0..samples)
            .flat_map(|i| (((i % 50) as i16 - 25) * 300).to_le_bytes())
            .collect()
    }

    /// Every sample the stream gets, audio and finish and close tails.
    fn given(actions: &[Action]) -> usize {
        actions
            .iter()
            .map(|a| match a {
                Action::Engine(
                    Input::Audio(x) | Input::Finish { tail: x } | Input::Close { tail: x },
                ) => x.len(),
                _ => 0,
            })
            .sum()
    }

    /// A finish's tail is in the stream for good, the stream going on, so the
    /// samples the resampler owed it are not given again: with or without a
    /// Finalize, the stream gets the same audio.
    #[test]
    fn a_finalize_gives_its_tail_once() {
        let run = |finalize: bool| {
            let mut s = session("encoding=mulaw&sample_rate=8000");
            let mut actions = s.audio(&[0x55; 1000]);
            if finalize {
                actions.extend(s.text(r#"{"type":"Finalize"}"#));
            }
            actions.extend(s.audio(&[0x33; 1000]));
            actions.extend(s.text(r#"{"type":"CloseStream"}"#));
            given(&actions)
        };
        let tail = {
            let mut s = session("encoding=mulaw&sample_rate=8000");
            s.audio(&[0x55; 1000]);
            let Action::Engine(Input::Finish { tail }) = &s.text(r#"{"type":"Finalize"}"#)[0]
            else {
                panic!("a finish")
            };
            tail.len()
        };
        assert!(tail > 0, "8 kHz owes samples at a finish");
        assert_eq!(run(true), run(false));
    }

    /// A finish's padding is in the engine's frames, not in the
    /// client's audio. A piece the model emits on the padding ("ld") ends
    /// where the audio did, and a word after the padding loses it.
    #[test]
    fn times_leave_a_finishs_padding_out() {
        let mut s = session("encoding=linear16&sample_rate=16000&interim_results=false");
        s.audio(&pcm(16_000));
        let _ = s.text(r#"{"type":"Finalize"}"#);
        // 0.5 s of zeros after the client's first second.
        assert!(
            s.event(Event::Padded {
                at: 16_000,
                samples: 8_000
            })
            .is_empty()
        );
        let answer = one(&s.event(fin(0, &[(WOR, 5), (LD, 13)], Cause::Finish)));
        let words = |r: &Value| -> Vec<(String, f64, f64)> {
            r["channel"]["alternatives"][0]["words"]
                .as_array()
                .unwrap()
                .iter()
                .map(|w| {
                    (
                        w["punctuated_word"].as_str().unwrap().to_owned(),
                        w["start"].as_f64().unwrap(),
                        w["end"].as_f64().unwrap(),
                    )
                })
                .collect()
        };
        assert_eq!(words(&answer), [("world".to_owned(), 0.485, 1.0)]);
        assert_eq!(summary(&answer), (true, false, true, "world", 0.0, 1.0));
        // Frame 25 is 2.085 s to 2.165 s of the stream, 0.5 s of it padding.
        let next = one(&s.event(fin(1, &[(6, 25)], Cause::Endpoint)));
        assert_eq!(words(&next), [("It".to_owned(), 1.585, 1.665)]);
        assert_eq!(summary(&next), (true, true, false, "It", 1.0, 0.665));
    }

    #[test]
    fn a_mark_after_a_word_changes_its_punctuated_word_and_not_its_times() {
        let mut s = session("encoding=linear16&sample_rate=16000");
        let r = one(&s.event(fin(
            0,
            &[(HELLO, 1), (COMMA, 3), (WOR, 5), (LD, 6), (5, 9)],
            Cause::Endpoint,
        )));
        let words: Vec<_> = r["channel"]["alternatives"][0]["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| {
                (
                    w["word"].as_str().unwrap(),
                    w["punctuated_word"].as_str().unwrap(),
                    w["start"].as_f64().unwrap(),
                    w["end"].as_f64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            words,
            [
                ("hello", "Hello,", 0.165, 0.245),
                ("world", "world.", 0.485, 0.645)
            ]
        );
    }

    #[test]
    fn interim_results_grow_with_the_utterance_and_its_endpoint_ends_it() {
        let mut s = session("encoding=linear16&sample_rate=16000&interim_results=true");
        // A result runs to its last word's end, which the comma after it
        // does not move.
        let r = one(&s.event(partial(0, &[(HELLO, 0), (COMMA, 1)])));
        assert_eq!(summary(&r), (false, false, false, "Hello,", 0.0, 0.165));
        let r = one(&s.event(partial(0, &[(WOR, 3), (LD, 4)])));
        assert_eq!(
            summary(&r),
            (false, false, false, "Hello, world", 0.0, 0.485)
        );
        let words: Vec<_> = r["channel"]["alternatives"][0]["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| {
                (
                    w["word"].as_str().unwrap(),
                    w["punctuated_word"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(words, [("hello", "Hello,"), ("world", "world")]);
        let all = [(HELLO, 0), (COMMA, 1), (WOR, 3), (LD, 4)];
        let r = one(&s.event(fin(0, &all, Cause::Endpoint)));
        assert_eq!(summary(&r), (true, true, false, "Hello, world", 0.0, 0.485));
        // The next utterance's results start where the last final ended.
        let r = one(&s.event(partial(1, &[(IT, 20)])));
        assert_eq!(summary(&r), (false, false, false, "It", 0.485, 1.28));
        assert_eq!(r["metadata"]["request_id"], "req-1");

        let mut quiet = session("encoding=linear16&sample_rate=16000");
        assert!(sent(&quiet.event(partial(0, &[(HELLO, 0)]))).is_empty());
        let r = one(&quiet.event(fin(0, &[(HELLO, 0)], Cause::Endpoint)));
        assert_eq!(summary(&r), (true, true, false, "Hello", 0.0, 0.165));
    }

    #[test]
    fn audio_goes_to_the_stream_at_16_khz() {
        let mut s = session("encoding=mulaw&sample_rate=8000");
        let a = s.audio(&[0x55; 160]);
        let Action::Engine(Input::Audio(samples)) = &a[0] else {
            panic!("{a:?}")
        };
        // 20 ms at 8 kHz is 20 ms at 16 kHz once the resampler's tail is in.
        let Action::Engine(Input::Finish { tail }) = &s.text(r#"{"type":"Finalize"}"#)[0] else {
            panic!()
        };
        assert!(!tail.is_empty());
        assert_eq!(samples.len() + tail.len(), 320);
        let r = one(&s.event(fin(0, &[], Cause::Finish)));
        assert_eq!(summary(&r), (true, false, true, "", 0.0, 0.02));
    }

    #[test]
    fn every_finalize_is_answered_in_order_to_its_ask_even_when_empty() {
        let mut s = session("encoding=linear16&sample_rate=16000&interim_results=true");
        s.audio(&pcm(3200));
        assert_eq!(
            s.text(r#"{"type":"Finalize"}"#),
            [Action::Engine(Input::Finish { tail: vec![] })]
        );
        s.audio(&pcm(16_000));
        s.text(r#"{"type":"Finalize"}"#);
        let r = one(&s.event(fin(0, &[], Cause::Finish)));
        assert_eq!(summary(&r), (true, false, true, "", 0.0, 0.2));
        assert!(
            r["channel"]["alternatives"][0]["words"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        s.event(partial(1, &[(HELLO, 5)]));
        let r = one(&s.event(fin(1, &[(HELLO, 5)], Cause::Finish)));
        assert_eq!(summary(&r), (true, false, true, "Hello", 0.2, 1.0));
        // An endpoint in between is not an answer.
        s.text(r#"{"type":"Finalize"}"#);
        let r = one(&s.event(fin(2, &[(IT, 20)], Cause::Endpoint)));
        assert!(!summary(&r).2);
        let r = one(&s.event(fin(3, &[], Cause::Finish)));
        assert!(summary(&r).2);
    }

    #[test]
    fn a_close_sends_the_last_results_then_metadata_then_closes_normally() {
        let mut s = session("encoding=linear16&sample_rate=16000");
        let bytes = pcm(8000);
        s.audio(&bytes);
        assert_eq!(
            s.text(r#"{"type":"CloseStream"}"#),
            [Action::Engine(Input::Close { tail: vec![] })]
        );
        // Nothing after the close reaches the stream.
        assert!(s.audio(&bytes).is_empty());
        assert!(s.text(r#"{"type":"Finalize"}"#).is_empty());
        assert!(s.text(r#"{"type":"CloseStream"}"#).is_empty());
        let r = one(&s.event(fin(0, &[(HELLO, 1)], Cause::Close)));
        assert_eq!(summary(&r), (true, false, false, "Hello", 0.0, 0.5));
        let a = s.event(Event::Closed);
        let m = one(&a);
        assert_eq!(m["type"], "Metadata");
        assert_eq!(m["request_id"], "req-1");
        assert_eq!(m["created"], "2026-11-01T10:00:00.000Z");
        assert_eq!(m["duration"], 0.5);
        assert_eq!(m["sha256"], hex(&Sha256::digest(&bytes)));
        assert_eq!(
            a.last(),
            Some(&Action::Close(WsClose {
                code: NORMAL,
                reason: ""
            }))
        );
        assert!(s.event(Event::Closed).is_empty());
        assert!(s.idle().is_empty());
    }

    #[test]
    fn an_empty_binary_frame_closes_as_close_stream_does() {
        let mut s = session("encoding=mulaw&sample_rate=8000");
        s.audio(&[0x55; 80]);
        let a = s.audio(&[]);
        let [Action::Engine(Input::Close { tail })] = &a[..] else {
            panic!("{a:?}")
        };
        assert!(!tail.is_empty());
        assert!(s.closing());
    }

    #[test]
    fn keepalive_is_quiet_configure_is_refused_and_garbage_gets_a_schema_error() {
        let mut s = session("encoding=linear16&sample_rate=16000");
        assert!(s.text(r#"{"type":"KeepAlive"}"#).is_empty());
        let c = one(&s.text(r#"{"type":"Configure","keyterms":["VoxASR"]}"#));
        assert_eq!(
            (c["type"].as_str(), c["request_id"].as_str()),
            (Some("ConfigureFailure"), Some("req-1"))
        );
        for frame in ["hello", r#"{"type":"Flush"}"#] {
            let e = one(&s.text(frame));
            assert_eq!(e["variant"], "SchemaError");
            assert_eq!(e["message"], frame);
        }
        assert!(!s.closing());
        assert!(matches!(
            &s.audio(&pcm(10))[..],
            [Action::Engine(Input::Audio(_))]
        ));
    }

    #[test]
    fn speech_started_comes_once_per_utterance_at_its_first_token() {
        let q = "encoding=linear16&sample_rate=16000&interim_results=true&vad_events=true";
        let mut s = session(q);
        let v = sent(&s.event(partial(0, &[(HELLO, 10)])));
        assert_eq!(v.len(), 2);
        assert_eq!(
            (v[0]["type"].as_str(), v[0]["timestamp"].as_f64()),
            (Some("SpeechStarted"), Some(0.885))
        );
        assert_eq!(v[1]["type"], "Results");
        assert_eq!(sent(&s.event(partial(0, &[(WOR, 12)]))).len(), 1);
        assert_eq!(
            sent(&s.event(fin(0, &[(HELLO, 10), (WOR, 12)], Cause::Endpoint))).len(),
            1
        );
        // A finish answer with tokens no partial showed starts its utterance too.
        s.text(r#"{"type":"Finalize"}"#);
        let v = sent(&s.event(fin(1, &[(IT, 30)], Cause::Finish)));
        assert_eq!(
            (v[0]["type"].as_str(), v[0]["timestamp"].as_f64()),
            (Some("SpeechStarted"), Some(2.485))
        );
        // An empty answer does not.
        s.text(r#"{"type":"Finalize"}"#);
        assert_eq!(sent(&s.event(fin(2, &[], Cause::Finish))).len(), 1);

        let mut off = session("encoding=linear16&sample_rate=16000&interim_results=true");
        assert_eq!(sent(&off.event(partial(0, &[(HELLO, 10)]))).len(), 1);
    }

    fn ends(a: &[Action]) -> Vec<f64> {
        sent(a)
            .into_iter()
            .filter(|v| v["type"] == "UtteranceEnd")
            .map(|v| {
                assert_eq!(v["channel"], serde_json::json!([0, 1]));
                v["last_word_end"].as_f64().unwrap()
            })
            .collect()
    }

    fn stepped(frames: usize) -> Event {
        Event::Stepped { frames }
    }

    #[test]
    fn utterance_end_comes_once_its_gap_has_been_stepped() {
        let q = "encoding=linear16&sample_rate=16000&interim_results=true&utterance_end_ms=1000";
        let mut s = session(q);
        s.event(partial(0, &[(HELLO, 0)]));
        s.event(stepped(2));
        // The word ends at 0.165 s, so the gap is stepped once frame 12,
        // ending at 1.165 s, has been.
        assert!(ends(&s.event(stepped(12))).is_empty());
        assert_eq!(ends(&s.event(stepped(14))), [0.165]);
        assert!(ends(&s.event(stepped(40))).is_empty(), "once per gap");
        s.event(partial(0, &[(WOR, 41)]));
        assert!(ends(&s.event(stepped(54))).is_empty());
        assert_eq!(ends(&s.event(stepped(56))), [3.445]);

        let mut off = session("encoding=linear16&sample_rate=16000&interim_results=true");
        off.event(partial(0, &[(HELLO, 0)]));
        assert!(ends(&off.event(stepped(100))).is_empty());
    }

    #[test]
    fn audio_received_ahead_of_the_stream_ends_no_utterance() {
        // A client faster than real time: three seconds are in before the
        // stream has stepped its first word's window.
        let q = "encoding=linear16&sample_rate=16000&interim_results=true&utterance_end_ms=1000";
        let mut s = session(q);
        assert!(ends(&s.audio(&pcm(48_000))).is_empty());
        s.event(partial(0, &[(HELLO, 0)]));
        assert!(ends(&s.audio(&pcm(160))).is_empty());
        // Words keep coming as the stream catches up, each within a second
        // of the last: no end inside the speech.
        for k in 1..20 {
            assert!(ends(&s.event(stepped(2 * k))).is_empty(), "step {k}");
            s.event(partial(0, &[(WOR, 2 * k)]));
            assert!(ends(&s.audio(&pcm(160))).is_empty(), "step {k}");
        }
        s.event(stepped(40));
        assert!(ends(&s.event(stepped(50))).is_empty());
        assert_eq!(ends(&s.event(stepped(52))), [3.205]);
    }

    fn fin_in(utterance: u64, t: &[(i32, usize)], language: Option<&str>) -> Event {
        Event::Final {
            utterance,
            tokens: toks(t),
            text: String::new(),
            cause: Cause::Endpoint,
            language: language.map(str::to_owned),
            prompt: None,
        }
    }

    /// The alternative's `languages` and each word's `language`, absent as None.
    fn languages(r: &Value) -> (Option<&Value>, Vec<Option<&Value>>) {
        let alt = &r["channel"]["alternatives"][0];
        let words = alt["words"].as_array().unwrap();
        (
            alt.get("languages"),
            words.iter().map(|w| w.get("language")).collect(),
        )
    }

    /// Under `language=multi` a final carries its language as the tag's
    /// language alone, on the alternative and on each word, as Deepgram's
    /// streaming reference gives them; interims carry neither.
    #[test]
    fn under_multi_each_final_carries_its_language_and_each_word_too() {
        let all = [(HELLO, 0), (COMMA, 1), (WOR, 3), (LD, 4)];
        let mut s =
            session("encoding=linear16&sample_rate=16000&interim_results=true&language=multi");
        let r = one(&s.event(partial(0, &all)));
        assert_eq!(languages(&r), (None, vec![None, None]), "an interim");
        let r = one(&s.event(fin_in(0, &all, Some("de-DE"))));
        let de = serde_json::json!("de");
        assert_eq!(
            languages(&r),
            (Some(&serde_json::json!(["de"])), vec![Some(&de), Some(&de)])
        );
        let r = one(&s.event(fin_in(1, &[(IT, 20)], None)));
        assert_eq!(
            languages(&r),
            (None, vec![None]),
            "a final with no language"
        );
    }

    #[test]
    fn without_multi_no_final_carries_a_language() {
        for q in ["", "&language=de", "&language=de-DE"] {
            let mut s = session(&format!("encoding=linear16&sample_rate=16000{q}"));
            let r = one(&s.event(fin_in(0, &[(HELLO, 0)], Some("de-DE"))));
            assert_eq!(languages(&r), (None, vec![None]), "{q}");
        }
    }

    #[test]
    fn an_utterance_past_ten_seconds_goes_out_in_finals_cut_at_word_starts() {
        let mut s = session("encoding=linear16&sample_rate=16000&interim_results=true");
        // A word a second for 15 s, each in two pieces: frame 12 k + 1 starts it.
        let mut all = Vec::new();
        let mut finals = Vec::new();
        for k in 0..15 {
            let word = [(WOR, 12 * k + 1), (LD, 12 * k + 2)];
            all.extend(word);
            for r in sent(&s.event(partial(0, &word))) {
                if r["is_final"] == true {
                    finals.push(r);
                }
            }
        }
        for r in sent(&s.event(fin(0, &all, Cause::Endpoint))) {
            finals.push(r);
        }
        let shown: Vec<_> = finals.iter().map(summary).collect();
        // The cut comes at the first partial ending 10 s past the start, before
        // the word it carries: words 0 to 8 and then the rest.
        assert_eq!(shown.len(), 2, "{shown:?}");
        let (a, b) = (&shown[0], &shown[1]);
        assert_eq!((a.0, a.1, a.4), (true, false, 0.0));
        assert_eq!((b.0, b.1), (true, true));
        assert_eq!(a.4 + a.5, b.4, "segments tile");
        let count = |r: &Value| {
            r["channel"]["alternatives"][0]["words"]
                .as_array()
                .unwrap()
                .len()
        };
        assert_eq!(count(&finals[0]) + count(&finals[1]), 15);
        assert!(count(&finals[0]) >= 9 && count(&finals[1]) >= 1);
        assert!(
            finals[0]["channel"]["alternatives"][0]["words"]
                .as_array()
                .unwrap()
                .iter()
                .all(|w| w["end"].as_f64().unwrap() <= b.4)
        );
    }

    /// A long Chinese utterance, a character every 480 ms with no `▁`, is cut
    /// between two characters: each is a word start.
    #[test]
    fn a_long_chinese_utterance_is_cut_between_characters() {
        let pieces = crate::ZH_3_5;
        let mut s = Session::new(
            setup_with(crate::text_3_5(&pieces)),
            Params::parse("encoding=linear16&sample_rate=16000&interim_results=true").unwrap(),
            "req-1".into(),
            "2026-11-01T10:00:00.000Z".into(),
        );
        let mut all = Vec::new();
        let mut finals = Vec::new();
        for k in 0..30 {
            let one = [(1 + (k % 7) as i32, 6 * k + 1)];
            all.extend(one);
            finals.extend(
                sent(&s.event(partial(0, &one)))
                    .into_iter()
                    .filter(|r| r["is_final"] == true),
            );
        }
        finals.extend(sent(&s.event(fin(0, &all, Cause::Endpoint))));
        let text = |r: &Value| {
            r["channel"]["alternatives"][0]["transcript"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        let words = |r: &Value| {
            r["channel"]["alternatives"][0]["words"]
                .as_array()
                .unwrap()
                .len()
        };
        assert_eq!(finals.len(), 2, "{finals:?}");
        assert_eq!(words(&finals[0]) + words(&finals[1]), 30);
        let whole: String = all.iter().map(|&(id, _)| pieces[id as usize]).collect();
        assert_eq!(
            text(&finals[0]) + &text(&finals[1]),
            whole,
            "the two cut between characters"
        );
    }

    #[test]
    fn idle_and_a_lost_stream_close_with_deepgrams_codes() {
        let mut s = session("encoding=linear16&sample_rate=16000");
        assert_eq!(
            s.idle(),
            [Action::Close(WsClose {
                code: INTERNAL,
                reason: "NET-0001"
            })]
        );
        assert!(s.event(partial(0, &[(HELLO, 0)])).is_empty());
        let mut s = session("encoding=linear16&sample_rate=16000");
        assert_eq!(
            s.event(Event::Failed("backend".into())),
            [Action::Close(WsClose {
                code: INTERNAL,
                reason: "NET-0000"
            })]
        );
        let mut s = session("encoding=linear16&sample_rate=16000");
        assert_eq!(
            s.lost(),
            [Action::Close(WsClose {
                code: INTERNAL,
                reason: "NET-0000"
            })]
        );
    }
}
