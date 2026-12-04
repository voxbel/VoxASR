//! One `/v1/realtime?intent=transcription` connection from `session.created`
//! to its close.

use crate::WsClose;
use std::sync::Arc;

use base64::Engine as _;
use serde_json::{Value, json};
use voxasr_audio::Encoding;
use voxasr_engine::engine::{Cause, Event, Input, Token};
use voxasr_engine::prompts::Prompts;
use voxasr_engine::text::Text;

use super::config::{Config, Dialect, Turns};
use crate::deepgram::Timeline;
use crate::deepgram::words::ms;
use crate::padding::Padding;

/// What every session in one lookahead group shares.
pub struct Setup {
    pub lookahead_ms: u32,
    /// The server's lookaheads, which `session.update`'s model names one of.
    pub lookaheads: Vec<u32>,
    /// The lowest stop_ms at this lookahead.
    pub floor_ms: u32,
    pub text: Arc<Text>,
    pub timeline: Timeline,
    /// The release's language prompts, which a session's language is
    /// looked up in; None for a release without them.
    pub prompts: Option<Arc<Prompts>>,
}

impl Setup {
    /// A final whose last window stepped at `prompt` is under `auto`.
    fn auto(&self, prompt: Option<u32>) -> bool {
        let auto = self.prompts.as_ref().and_then(|p| p.id("auto"));
        auto.is_some() && prompt == auto
    }
}

/// What the server does for a session, in order: a text frame to the client,
/// input for its stream, the socket's close, or one of OpenAI's own.
pub type Action = crate::Action<String, WsClose, Extra>;

/// What only an OpenAI session asks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extra {
    /// Open the stream again in this lookahead group, before any audio has
    /// gone in; answer with `reopened` or `reopen_refused`.
    Reopen { lookahead_ms: u32 },
    /// An update named another lookahead once audio was in: kept as it was.
    IgnoredLookahead { asked_ms: u32 },
}

pub const NORMAL: u16 = 1000;
pub const INTERNAL: u16 = 1011;

/// Appended audio waits this long for the first update, which may name the
/// lookahead or the format.
const HOLD_S: f64 = 1.0;

pub struct Session {
    setup: Arc<Setup>,
    config: Config,
    id: String,
    events: u64,
    items: u64,
    /// The stream's stop_ms as last set.
    stop_ms: Option<u32>,
    /// The stream's prompt as last set; None is the server's.
    prompt: Option<u32>,
    /// Appended bytes held until the first update or `HOLD_S` of audio.
    held: Option<Vec<u8>>,
    updated: bool,
    reopening: bool,
    /// Audio has gone to the stream: its lookahead is fixed.
    audio_in: bool,
    decoder: Option<(Encoding, u32, voxasr_audio::Input)>,
    /// 16 kHz samples given to the stream, tails included.
    samples: u64,
    /// Audio appended since the last commit, clear or end of an item.
    uncommitted: bool,
    /// Tokens on frames below this were cleared.
    skip_below: usize,
    item: Option<String>,
    previous: Option<String>,
    tokens: Vec<Token>,
    started: bool,
    /// Where the last item ended, in seconds.
    cursor: f64,
    /// Per commit not yet answered: the audio's end at the ask.
    asks: std::collections::VecDeque<f64>,
    closing: Option<f64>,
    /// Finishes' padding, which every time sent leaves out.
    padding: Padding,
    /// Samples the decoder owes that a commit's tail gave the stream
    /// already: dropped as the decoder brings them out.
    skip: usize,
    done: bool,
}

impl Session {
    /// `config` as the connect set it; the server opens the stream with
    /// `stop_ms`.
    pub fn new(setup: Arc<Setup>, mut config: Config, id: String) -> Self {
        let stop_ms = config.stop_ms(setup.floor_ms);
        config.set_prompts(setup.prompts.clone());
        Self {
            setup,
            config,
            id,
            events: 0,
            items: 0,
            stop_ms,
            prompt: None,
            held: Some(Vec::new()),
            updated: false,
            reopening: false,
            audio_in: false,
            decoder: None,
            samples: 0,
            uncommitted: false,
            skip_below: 0,
            item: None,
            previous: None,
            tokens: Vec::new(),
            started: false,
            cursor: 0.0,
            asks: Default::default(),
            closing: None,
            padding: Padding::default(),
            skip: 0,
            done: false,
        }
    }

    /// The stream's stop_ms as it stands.
    pub fn stop_ms(&self) -> Option<u32> {
        self.stop_ms
    }

    /// The stream's prompt as it stands; None is the server's.
    pub fn prompt(&self) -> Option<u32> {
        self.prompt
    }

    /// The stop_ms a stream in a group whose floor is `floor_ms` opens with.
    pub fn stop_ms_at(&self, floor_ms: u32) -> Option<u32> {
        self.config.stop_ms(floor_ms)
    }

    pub fn lookahead_ms(&self) -> u32 {
        self.setup.lookahead_ms
    }

    /// A close was asked or the session has ended.
    pub fn closing(&self) -> bool {
        self.closing.is_some() || self.done
    }

    /// The first frame: `session.created`.
    pub fn start(&mut self) -> Vec<Action> {
        let mut session = self.config.ga_session();
        session["id"] = self.id.clone().into();
        vec![self.send(json!({"type": "session.created", "session": session}))]
    }

    /// A text frame.
    pub fn text(&mut self, frame: &str) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        let v: Value = match serde_json::from_str(frame) {
            Ok(v @ Value::Object(_)) => v,
            _ => return vec![self.error("invalid_json", "not a JSON object".into(), None, None)],
        };
        let event_id = v.get("event_id").and_then(Value::as_str).map(str::to_owned);
        let empty = Value::Object(Default::default());
        match v.get("type").and_then(Value::as_str) {
            Some("session.update") => {
                self.update(Dialect::Ga, v.get("session").unwrap_or(&empty), event_id)
            }
            Some("transcription_session.update") => {
                self.update(Dialect::Beta, v.get("session").unwrap_or(&empty), event_id)
            }
            Some("input_audio_buffer.append") => {
                match v
                    .get("audio")
                    .and_then(Value::as_str)
                    .and_then(|a| base64::engine::general_purpose::STANDARD.decode(a).ok())
                {
                    Some(bytes) => self.append(&bytes),
                    None => vec![self.error(
                        "invalid_value",
                        "audio must be base64".into(),
                        Some("audio".into()),
                        event_id,
                    )],
                }
            }
            Some("input_audio_buffer.commit") => self.commit(event_id),
            Some("input_audio_buffer.clear") => self.clear(),
            other => vec![self.error(
                "invalid_event",
                format!(
                    "{} is not a transcription session event",
                    other.unwrap_or("an event without a type")
                ),
                Some("type".into()),
                event_id,
            )],
        }
    }

    fn update(
        &mut self,
        dialect: Dialect,
        session: &Value,
        event_id: Option<String>,
    ) -> Vec<Action> {
        let result = match dialect {
            Dialect::Ga => self.config.update_ga(session),
            Dialect::Beta => self.config.update_beta(session),
        };
        if let Err(e) = result {
            return vec![self.error("invalid_value", e.message, Some(e.param), event_id)];
        }
        let reply = match dialect {
            Dialect::Ga => json!({"type": "session.updated", "session": self.config.ga_session()}),
            Dialect::Beta => {
                json!({"type": "transcription_session.updated", "session": self.config.beta_session()})
            }
        };
        let mut out = vec![self.send(reply)];
        // Before any audio this update releases, so the first update's
        // language holds from the stream's first window.
        if self.config.language_prompt() != self.prompt {
            self.prompt = self.config.language_prompt();
            out.push(Action::Engine(Input::Prompt(self.prompt)));
        }
        let named = self
            .config
            .model
            .as_deref()
            .and_then(|m| crate::named_lookahead(m, &self.setup.lookaheads))
            .filter(|&l| l != self.setup.lookahead_ms);
        self.updated = true;
        match named {
            Some(l) if !self.audio_in => {
                self.reopening = true;
                out.push(Action::Extra(Extra::Reopen { lookahead_ms: l }));
                return out;
            }
            Some(l) => out.push(Action::Extra(Extra::IgnoredLookahead { asked_ms: l })),
            None => {}
        }
        out.extend(self.endpointing());
        out.extend(self.release());
        out
    }

    /// The stream was opened again in `setup`'s group with `stop_ms`.
    pub fn reopened(&mut self, setup: Arc<Setup>) -> Vec<Action> {
        self.setup = setup;
        self.reopening = false;
        self.stop_ms = self.config.stop_ms(self.setup.floor_ms);
        self.release()
    }

    /// The group the update named cannot take the stream: as a refused connect.
    pub fn reopen_refused(&mut self, why: String) -> Vec<Action> {
        let mut out = vec![self.error("session_refused", why, None, None)];
        out.extend(self.end(NORMAL));
        out
    }

    fn endpointing(&mut self) -> Vec<Action> {
        let stop = self.config.stop_ms(self.setup.floor_ms);
        if stop == self.stop_ms {
            return Vec::new();
        }
        self.stop_ms = stop;
        vec![Action::Engine(Input::Endpointing(stop))]
    }

    fn append(&mut self, bytes: &[u8]) -> Vec<Action> {
        if bytes.is_empty() {
            return Vec::new();
        }
        self.uncommitted = true;
        if let Some(held) = &mut self.held {
            held.extend_from_slice(bytes);
            let per_s = f64::from(self.config.rate)
                * if self.config.encoding == Encoding::Linear16 {
                    2.0
                } else {
                    1.0
                };
            if held.len() as f64 / per_s >= HOLD_S && !self.reopening {
                return self.release();
            }
            return Vec::new();
        }
        self.decode(bytes)
    }

    /// The held audio into the stream, and nothing held from now on.
    fn release(&mut self) -> Vec<Action> {
        match self.held.take() {
            Some(held) => self.decode(&held),
            None => Vec::new(),
        }
    }

    fn decode(&mut self, bytes: &[u8]) -> Vec<Action> {
        let mut out = Vec::new();
        let (encoding, rate) = (self.config.encoding, self.config.rate);
        if self
            .decoder
            .as_ref()
            .is_some_and(|d| (d.0, d.1) != (encoding, rate))
        {
            let mut tail = self.decoder.take().map(|d| d.2.tail()).unwrap_or_default();
            tail.drain(..self.skip.min(tail.len()));
            self.skip = 0;
            if !tail.is_empty() {
                self.samples += tail.len() as u64;
                out.push(Action::Engine(Input::Audio(tail)));
            }
        }
        let d = self.decoder.get_or_insert_with(|| {
            (
                encoding,
                rate,
                voxasr_audio::Input::new(encoding, rate).expect("Config checked the rate"),
            )
        });
        let mut samples = Vec::new();
        d.2.push(bytes, &mut samples);
        self.audio_in |= !bytes.is_empty();
        let given = self.skip.min(samples.len());
        samples.drain(..given);
        self.skip -= given;
        if !samples.is_empty() {
            self.samples += samples.len() as u64;
            out.push(Action::Engine(Input::Audio(samples)));
        }
        out
    }

    /// What the resampler still owes for the audio so far that no commit has
    /// given the stream yet; later audio brings the owed samples out.
    fn owed(&self) -> Vec<f32> {
        let mut tail = self
            .decoder
            .as_ref()
            .map(|d| d.2.tail())
            .unwrap_or_default();
        tail.drain(..self.skip.min(tail.len()));
        tail
    }

    fn commit(&mut self, event_id: Option<String>) -> Vec<Action> {
        if !self.uncommitted {
            return vec![self.error(
                "input_audio_buffer_commit_empty",
                "the input audio buffer has no audio since the last commit".into(),
                None,
                event_id,
            )];
        }
        self.uncommitted = false;
        let mut out = self.release();
        // The finish keeps its tail in the stream, which goes on.
        let tail = self.owed();
        self.skip += tail.len();
        self.samples += tail.len() as u64;
        self.asks.push_back(Timeline::at(self.samples));
        out.push(Action::Engine(Input::Finish { tail }));
        out
    }

    fn clear(&mut self) -> Vec<Action> {
        let mut out = self.release();
        let t = Timeline::at(self.samples + self.owed().len() as u64);
        let tl = &self.setup.timeline;
        let (f0, step) = (tl.frame_start(0), tl.frame_start(1) - tl.frame_start(0));
        // The engine's frames count the finishes' padding before the clear.
        let at = self.padding.stream(t);
        self.skip_below = self
            .skip_below
            .max(((at - f0) / step).ceil().max(0.0) as usize);
        self.tokens.clear();
        self.item = None;
        self.started = false;
        self.uncommitted = false;
        self.cursor = t;
        out.push(self.send(json!({"type": "input_audio_buffer.cleared"})));
        out
    }

    /// End the stream: the last `.completed` for an open item, then a
    /// normal close. A drain and the idle timeout do the same.
    pub fn close(&mut self) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        let mut out = self.release();
        let tail = self.owed();
        self.samples += tail.len() as u64;
        self.closing = Some(Timeline::at(self.samples));
        out.push(Action::Engine(Input::Close { tail }));
        out
    }

    /// No frame from the client for the server's idle timeout.
    pub fn idle(&mut self) -> Vec<Action> {
        self.close()
    }

    /// The stream ended without a close.
    pub fn lost(&mut self) -> Vec<Action> {
        self.end(INTERNAL)
    }

    fn end(&mut self, code: u16) -> Vec<Action> {
        if self.done {
            return Vec::new();
        }
        self.done = true;
        vec![Action::Close(WsClose { code, reason: "" })]
    }

    pub fn event(&mut self, event: Event) -> Vec<Action> {
        if self.done {
            return Vec::new();
        }
        match event {
            Event::Partial { tokens, .. } => {
                let kept: Vec<Token> = tokens
                    .into_iter()
                    .filter(|t| t.frame >= self.skip_below)
                    .collect();
                if kept.is_empty() {
                    return Vec::new();
                }
                let mut out = self.open_item(kept[0]);
                let ids: Vec<i32> = kept.iter().map(|t| t.id).collect();
                let delta = self.setup.text.step(&ids);
                self.tokens.extend(kept);
                let item = self.item.clone();
                out.push(self.send(
                    json!({"type": "conversation.item.input_audio_transcription.delta",
                    "item_id": item, "content_index": 0, "delta": delta}),
                ));
                out
            }
            Event::Final {
                tokens,
                cause,
                language,
                prompt,
                ..
            } => {
                let kept: Vec<Token> = tokens
                    .into_iter()
                    .filter(|t| t.frame >= self.skip_below)
                    .collect();
                let detected = self.setup.auto(prompt).then_some(language);
                self.end_item(kept, cause, detected)
            }
            Event::Stepped { .. } => Vec::new(),
            // A transcription session never asks for a score, nor opens a
            // stream with turn audio.
            Event::Scored { .. } | Event::Voice { .. } => Vec::new(),
            Event::Padded { at, samples } => {
                self.padding.add(at, samples);
                Vec::new()
            }
            Event::Closed => self.end(NORMAL),
            Event::Failed(_) => self.lost(),
        }
    }

    fn turns_on(&self) -> bool {
        self.config.turns() != Turns::Off
    }

    /// The item for tokens from `first` on, with `speech_started` when turn
    /// detection is on.
    fn open_item(&mut self, first: Token) -> Vec<Action> {
        let mut out = Vec::new();
        if self.item.is_none() {
            self.items += 1;
            self.item = Some(format!("item_{}_{}", self.id, self.items));
        }
        if self.turns_on() && !self.started {
            self.started = true;
            let start = ms(self
                .padding
                .client(self.setup.timeline.frame_start(first.frame)));
            let item = self.item.clone();
            out.push(
                self.send(json!({"type": "input_audio_buffer.speech_started",
                "audio_start_ms": (start * 1000.0).round() as u64, "item_id": item})),
            );
        }
        out
    }

    /// `detected`: under `auto`, the final's detected language, if any.
    fn end_item(
        &mut self,
        kept: Vec<Token>,
        cause: Cause,
        detected: Option<Option<String>>,
    ) -> Vec<Action> {
        let mut out = Vec::new();
        let tl = &self.setup.timeline;
        let last_end = kept
            .last()
            .map(|t| self.padding.client(tl.frame_end(t.frame)));
        let end = match cause {
            Cause::Endpoint => last_end.unwrap_or(self.cursor),
            Cause::Finish => self
                .asks
                .pop_front()
                .unwrap_or(self.cursor)
                .max(last_end.unwrap_or(0.0)),
            Cause::Close => self
                .closing
                .unwrap_or(self.cursor)
                .max(last_end.unwrap_or(0.0)),
        };
        let speech = !kept.is_empty();
        if speech || cause == Cause::Finish {
            if let Some(&first) = kept.first().or(self.tokens.first()) {
                out.extend(self.open_item(first));
            } else if self.item.is_none() {
                self.items += 1;
                self.item = Some(format!("item_{}_{}", self.id, self.items));
            }
            let item = self.item.clone();
            if cause == Cause::Endpoint && self.started {
                let stop = f64::from(self.stop_ms.unwrap_or(0)) / 1000.0;
                let audio_end = ((end + stop) * 1000.0).round() as u64;
                out.push(
                    self.send(json!({"type": "input_audio_buffer.speech_stopped",
                    "audio_end_ms": audio_end, "item_id": item})),
                );
            }
            if cause != Cause::Close {
                let previous = self.previous.clone();
                out.push(self.send(json!({"type": "input_audio_buffer.committed",
                    "item_id": item, "previous_item_id": previous})));
            }
            let ids: Vec<i32> = kept.iter().map(|t| t.id).collect();
            let transcript = self.setup.text.segment(&ids);
            let seconds = ms(end - self.cursor).max(0.0);
            let mut completed = json!({"type": "conversation.item.input_audio_transcription.completed",
                "item_id": item, "content_index": 0, "transcript": transcript,
                "usage": {"type": "duration", "seconds": seconds}});
            if let Some(language) = &detected {
                completed["languages"] = super::detected(language.as_deref());
            }
            out.push(self.send(completed));
            self.previous = item;
        }
        if cause == Cause::Endpoint {
            self.uncommitted = false;
        }
        self.cursor = end.max(self.cursor);
        self.item = None;
        self.tokens.clear();
        self.started = false;
        out
    }

    fn send(&mut self, mut event: Value) -> Action {
        self.events += 1;
        event["event_id"] = format!("event_{}_{}", self.id, self.events).into();
        Action::Send(event.to_string())
    }

    fn error(
        &mut self,
        code: &str,
        message: String,
        param: Option<String>,
        event_id: Option<String>,
    ) -> Action {
        self.send(
            json!({"type": "error", "error": {"type": "invalid_request_error", "code": code,
            "message": message, "param": param, "event_id": event_id}}),
        )
    }
}

#[cfg(test)]
mod tests;
