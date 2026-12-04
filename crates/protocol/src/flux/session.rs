//! One `/v2/listen` connection: the turn
//! state on top of an engine stream with no endpointing.

use crate::WsClose;
use std::sync::Arc;

use voxasr_engine::engine::{Cause, Event, Input, Token};
use voxasr_engine::text::Text;
use voxasr_engine::voice::VoiceState;

use super::params::{Params, Thresholds};
use super::wire::{self, Client, Server, ThresholdsOut, TurnInfo};
use crate::deepgram::words::{Timeline, ms, words};
use crate::padding::Padding;

/// What every session of a server shares.
pub struct Setup {
    pub text: Arc<Text>,
    pub timeline: Timeline,
    /// A pause this long (the detector's silence while no token has come)
    /// makes the stream due for scoring, and due again every `rescore_ms`
    /// while it lasts.
    pub pause_ms: u32,
    pub rescore_ms: u32,
}

/// What the server does for a session, in order: a text frame to the client,
/// input for its stream, or the socket's close, with a code and reason or with
/// no status.
pub type Action = crate::Action<String, Option<WsClose>>;

pub const POLICY: u16 = 1008;
pub const INTERNAL: u16 = 1011;

/// An `Update` this often, in the client's audio.
const UPDATE_S: f64 = 0.25;
/// How much of the audio before a turn's first word the scorer hears.
const TURN_LEAD_S: f64 = 0.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Initial,
    Open,
    /// `EagerEndOfTurn` sent; no token since.
    Eager,
}

/// What a finish asked for is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pending {
    Eager,
    End(&'static str),
}

pub struct Session {
    setup: Arc<Setup>,
    thresholds: Thresholds,
    keyterms: Vec<String>,
    request_id: String,
    audio: voxasr_audio::Input,
    /// Samples the decoder owes that a finish's tail gave the stream already.
    skip: usize,
    padding: Padding,
    sequence_id: u32,
    turn_index: u32,
    state: State,
    /// The turn's tokens from engine utterances that have ended.
    done: Vec<Token>,
    /// The engine utterance under way, and its tokens so far.
    utterance: u64,
    open: Vec<Token>,
    /// Tokens seen in all: an ask answered after a token is stale.
    seen: u64,
    /// Stream seconds: the end of the last token, and of the last step.
    token_end: f64,
    stepped: f64,
    /// The detector's last `Voice` event, in the client's samples: how much
    /// it has heard, and where the client's silence starts (`None` while it
    /// speaks).
    heard: u64,
    silent_from: Option<u64>,
    /// The detector's state as the engine shares it every tick.
    voice: Option<Arc<VoiceState>>,
    /// The pause the next ask waits for.
    next_ask_ms: u32,
    /// The ask outstanding: its id and `seen` at the ask.
    asked: Option<(u64, u64)>,
    ask_id: u64,
    /// The turn model's latest probability for the open turn.
    probability: f32,
    pending: Option<Pending>,
    /// The client's seconds at which the next `Update` is due.
    next_update: f64,
    closing: bool,
    done_session: bool,
}

impl Session {
    pub fn new(setup: Arc<Setup>, params: Params, request_id: String) -> Self {
        let audio = voxasr_audio::Input::new(params.encoding, params.sample_rate)
            .expect("Params::parse checked the rate");
        let next_ask_ms = setup.pause_ms;
        Self {
            setup,
            thresholds: params.thresholds,
            keyterms: params.keyterms,
            request_id,
            audio,
            skip: 0,
            padding: Padding::default(),
            sequence_id: 0,
            turn_index: 0,
            state: State::Initial,
            done: Vec::new(),
            utterance: 0,
            open: Vec::new(),
            seen: 0,
            token_end: 0.0,
            stepped: 0.0,
            heard: 0,
            silent_from: Some(0),
            voice: None,
            next_ask_ms,
            asked: None,
            ask_id: 0,
            probability: 0.0,
            pending: None,
            next_update: UPDATE_S,
            closing: false,
            done_session: false,
        }
    }

    /// Reads the detector's state from the engine's shared value as well as
    /// its `Voice` events.
    pub fn with_voice(mut self, voice: Arc<VoiceState>) -> Self {
        self.voice = Some(voice);
        self
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// A close was asked or the session has ended: audio and text are ignored.
    pub fn closing(&self) -> bool {
        self.closing || self.done_session
    }

    /// `Connected`, the session's first message.
    pub fn connected(&mut self) -> Vec<Action> {
        vec![self.send(Server::Connected)]
    }

    fn send(&mut self, m: Server) -> Action {
        let text = m.json(&self.request_id, self.sequence_id);
        self.sequence_id += 1;
        Action::Send(text)
    }

    pub fn audio(&mut self, bytes: &[u8]) -> Vec<Action> {
        if self.closing() {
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
        let mut out = vec![Action::Engine(Input::Audio(samples))];
        self.pause(&mut out);
        out
    }

    pub fn text(&mut self, frame: &str) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        match Client::parse(frame) {
            Ok(Client::KeepAlive) => Vec::new(),
            Ok(Client::CloseStream) => self.close(),
            Ok(Client::ForceEndTurn) => self.force(),
            Ok(Client::Configure(c)) => self.configure(c),
            Err(why) => {
                self.done_session = true;
                vec![
                    self.send(Server::Error {
                        code: "UNPARSABLE_CLIENT_MESSAGE",
                        description: why,
                    }),
                    Action::Close(Some(WsClose {
                        code: POLICY,
                        reason: "UNPARSABLE_CLIENT_MESSAGE",
                    })),
                ]
            }
        }
    }

    /// `CloseStream`, or a drain: the close decodes what the stream has, its
    /// last `Update` goes out, and the socket closes with no status.
    pub fn close(&mut self) -> Vec<Action> {
        if self.closing() {
            return Vec::new();
        }
        self.closing = true;
        vec![Action::Engine(Input::Close { tail: self.owed() })]
    }

    /// Neither audio nor a message for the idle limit.
    pub fn idle(&mut self) -> Vec<Action> {
        self.end("NET-0001")
    }

    /// The stream ended without a close.
    pub fn lost(&mut self) -> Vec<Action> {
        self.end("NET-0000")
    }

    fn end(&mut self, reason: &'static str) -> Vec<Action> {
        if self.done_session {
            return Vec::new();
        }
        self.done_session = true;
        vec![Action::Close(Some(WsClose {
            code: INTERNAL,
            reason,
        }))]
    }

    fn owed(&self) -> Vec<f32> {
        let mut tail = self.audio.tail();
        tail.drain(..self.skip.min(tail.len()));
        tail
    }

    /// A finish on the audio so far, for `why`, so that the turn's last word
    /// is in its text.
    fn finish(&mut self, why: Pending) -> Action {
        let tail = self.owed();
        self.skip += tail.len();
        self.pending = Some(why);
        self.asked = None;
        Action::Engine(Input::Finish { tail })
    }

    fn force(&mut self) -> Vec<Action> {
        match (self.state, self.pending) {
            (State::Initial, _) => vec![self.send(Server::Warning {
                code: "FORCE_END_TURN_NO_ACTIVE_TURN",
                description: "no turn is open".into(),
            })],
            (_, Some(Pending::Eager)) => {
                self.pending = Some(Pending::End("manual"));
                Vec::new()
            }
            (_, Some(Pending::End(_))) => Vec::new(),
            (State::Eager, None) => self.end_turn("manual"),
            (State::Open, None) => vec![self.finish(Pending::End("manual"))],
        }
    }

    fn configure(&mut self, c: Result<wire::Configure, String>) -> Vec<Action> {
        let mut t = self.thresholds.clone();
        let checked = c.and_then(|c| {
            t.eager = c.eager.or(t.eager);
            t.eot = c.eot.unwrap_or(t.eot);
            t.timeout_ms = c.timeout_ms.unwrap_or(t.timeout_ms);
            t.check().map_err(|e| e.0)?;
            Ok(c.keyterms)
        });
        match checked {
            Ok(keyterms) => {
                self.thresholds = t;
                if let Some(k) = keyterms {
                    self.keyterms = k;
                }
                let m = Server::ConfigureSuccess {
                    thresholds: ThresholdsOut {
                        eager_eot_threshold: self.thresholds.eager,
                        eot_threshold: self.thresholds.eot,
                        eot_timeout_ms: self.thresholds.timeout_ms,
                    },
                    keyterms: self.keyterms.clone(),
                };
                vec![self.send(m)]
            }
            Err(description) => vec![self.send(Server::ConfigureFailure {
                code: "INVALID_CONFIGURATION",
                description,
            })],
        }
    }

    pub fn event(&mut self, event: Event) -> Vec<Action> {
        if self.done_session {
            return Vec::new();
        }
        let mut out = Vec::new();
        match event {
            Event::Partial {
                utterance, tokens, ..
            } => {
                if utterance != self.utterance {
                    self.utterance = utterance;
                    self.open.clear();
                }
                if tokens.is_empty() {
                    return out;
                }
                self.open.extend(tokens);
                self.tokens_came(&mut out);
            }
            Event::Final { tokens, cause, .. } => {
                let had = self.open.len();
                self.open = tokens;
                if self.open.len() > had {
                    if cause == Cause::Finish {
                        // A finish's pieces on the client's audio restart the
                        // pause; on its padding they leave it running
                        // (`pieces_end`).
                        if self.pieces_end() {
                            self.next_ask_ms = self.setup.pause_ms;
                        }
                    } else {
                        self.tokens_came(&mut out);
                    }
                }
                self.done.append(&mut self.open);
                self.utterance += 1;
                match (cause, self.pending.take()) {
                    (Cause::Finish, Some(Pending::Eager)) => {
                        self.state = State::Eager;
                        let m = self.turn_info("EagerEndOfTurn", None);
                        out.push(self.send(m));
                        // The timeout waited for the finish: the silence may
                        // have passed it meanwhile.
                        self.pause(&mut out);
                    }
                    (Cause::Finish, Some(Pending::End(trigger))) => {
                        out.extend(self.end_turn(trigger));
                    }
                    (Cause::Close, _) => {
                        let m = self.turn_info("Update", None);
                        out.push(self.send(m));
                    }
                    (_, pending) => self.pending = pending,
                }
            }
            Event::Stepped { frames } => {
                if let Some(f) = frames.checked_sub(1) {
                    self.stepped = self.setup.timeline.frame_end(f);
                }
                let now = self.padding.client(self.stepped);
                if now >= self.next_update {
                    while self.next_update <= now {
                        self.next_update += UPDATE_S;
                    }
                    let m = self.turn_info("Update", None);
                    out.push(self.send(m));
                }
                self.pause(&mut out);
            }
            Event::Scored { id, probability } => {
                if self
                    .asked
                    .is_some_and(|(asked, seen)| asked == id && seen == self.seen)
                {
                    self.asked = None;
                    self.probability = probability;
                    self.decide(&mut out);
                } else if self.asked.is_some_and(|(asked, _)| asked == id) {
                    self.asked = None;
                }
            }
            Event::Voice { heard, silent_from } => {
                self.heard = heard;
                self.silent_from = silent_from;
                self.pause(&mut out);
            }
            Event::Padded { at, samples } => self.padding.add(at, samples),
            Event::Closed => {
                self.done_session = true;
                out.push(Action::Close(None));
            }
            Event::Failed(why) => {
                self.done_session = true;
                out.push(self.send(Server::Error {
                    code: "INTERNAL_SERVER_ERROR",
                    description: why,
                }));
                out.push(Action::Close(Some(WsClose {
                    code: INTERNAL,
                    reason: "NET-0000",
                })));
            }
        }
        out
    }

    /// The pause's start from the open pieces. A piece a finish lands on its
    /// padding is part of the finished text, not a token that came: the
    /// pause runs on from the last piece on the client's audio, so
    /// `eot_timeout_ms` counts the client's silence however late the finish
    /// ran. True when the start moved.
    fn pieces_end(&mut self) -> bool {
        let was = self.token_end;
        if let Some(end) = self
            .open
            .iter()
            .rev()
            .map(|t| self.setup.timeline.frame_end(t.frame))
            .find(|&end| !self.padding.holds(end))
        {
            self.token_end = self.token_end.max(end);
        }
        self.token_end != was
    }

    /// New tokens of the utterance under way.
    fn tokens_came(&mut self, out: &mut Vec<Action>) {
        self.pieces_end();
        let last = self.open.last().expect("tokens came");
        // A window's tokens come before its `Stepped`: the window is stepped.
        self.stepped = self.stepped.max(self.setup.timeline.window_end(last.frame));
        self.seen += 1;
        self.next_ask_ms = self.setup.pause_ms;
        match self.state {
            State::Eager => {
                // Before any change to the transcript: the eager text stands.
                let m = self.turn_info_of("TurnResumed", None, &self.done.clone());
                out.push(self.send(m));
                self.state = State::Open;
            }
            State::Initial => {
                if !self.transcript(&self.turn_tokens()).is_empty() {
                    self.state = State::Open;
                    self.probability = 0.0;
                    let m = self.turn_info("StartOfTurn", None);
                    out.push(self.send(m));
                }
            }
            State::Open => {}
        }
    }

    /// The client's silence by the detector while no token has come, each
    /// counted to where its source has reached, a finish's padding left out:
    /// due for a score, or over.
    fn pause(&mut self, out: &mut Vec<Action>) {
        if self.state == State::Initial || self.pending.is_some() || self.closing {
            return;
        }
        let tokens = self.padding.client(self.stepped) - self.padding.client(self.token_end);
        let (heard, silent_from) = self.detector();
        let voice = silent_from.map_or(0.0, |from| heard.saturating_sub(from) as f64 / 16_000.0);
        let silence = tokens.min(voice);
        let pause_ms = (silence * 1000.0).max(0.0).round() as u32;
        if pause_ms >= self.thresholds.timeout_ms {
            if self.state == State::Eager {
                out.extend(self.end_turn("timeout"));
            } else {
                out.push(self.finish(Pending::End("timeout")));
            }
            return;
        }
        if self.asked.is_none() && pause_ms >= self.next_ask_ms {
            self.ask_id += 1;
            self.asked = Some((self.ask_id, self.seen));
            self.next_ask_ms = pause_ms + self.setup.rescore_ms;
            out.push(Action::Engine(Input::Score {
                id: self.ask_id,
                pause_ms,
                from: self.turn_from(),
            }));
        }
    }

    /// The detector's newest state as one pair, from its shared value or its
    /// last `Voice` event: the one that has heard more.
    fn detector(&self) -> (u64, Option<u64>) {
        let event = (self.heard, self.silent_from);
        match self.voice.as_ref().map(|v| v.read()) {
            Some(shared) if shared.0 >= event.0 => shared,
            _ => event,
        }
    }

    /// The client's sample the scorer hears the open turn from: 200 ms
    /// before its first word, a finish's padding not counted, as Smart Turn's
    /// authors run it.
    fn turn_from(&self) -> u64 {
        let tokens = self.turn_tokens();
        let s = &self.setup;
        let Some(first) = words(&s.text, &s.timeline, &tokens).into_iter().next() else {
            return 0;
        };
        let start = self.padding.client(first.start) - TURN_LEAD_S;
        (start.max(0.0) * 16_000.0).round() as u64
    }

    /// A score for the open turn.
    fn decide(&mut self, out: &mut Vec<Action>) {
        if self.pending.is_some() {
            return;
        }
        // Scores come as f32: an f64 threshold of 0.7 is above 0.7_f32.
        let p = self.probability;
        let eot = self.thresholds.eot as f32;
        let eager = self.thresholds.eager.map(|e| e as f32);
        match self.state {
            State::Initial => {}
            State::Open if p >= eot => out.push(self.finish(Pending::End("model"))),
            State::Open if eager.is_some_and(|e| p >= e) => out.push(self.finish(Pending::Eager)),
            State::Open => {}
            State::Eager if p >= eot => out.extend(self.end_turn("model")),
            State::Eager => {}
        }
    }

    /// `EndOfTurn`, and the next turn starts from nothing.
    fn end_turn(&mut self, trigger: &'static str) -> Vec<Action> {
        let m = self.turn_info("EndOfTurn", Some(trigger));
        let sent = self.send(m);
        self.turn_index += 1;
        self.state = State::Initial;
        self.done.clear();
        self.open.clear();
        self.probability = 0.0;
        self.asked = None;
        self.pending = None;
        self.next_ask_ms = self.setup.pause_ms;
        vec![sent]
    }

    fn turn_tokens(&self) -> Vec<Token> {
        self.done.iter().chain(&self.open).copied().collect()
    }

    fn transcript(&self, tokens: &[Token]) -> String {
        let ids: Vec<i32> = tokens.iter().map(|t| t.id).collect();
        self.setup.text.segment(&ids)
    }

    fn turn_info(&self, event: &'static str, trigger: Option<&'static str>) -> Server {
        let tokens = if self.state == State::Initial && event == "Update" {
            Vec::new()
        } else {
            self.turn_tokens()
        };
        self.turn_info_of(event, trigger, &tokens)
    }

    fn turn_info_of(
        &self,
        event: &'static str,
        trigger: Option<&'static str>,
        tokens: &[Token],
    ) -> Server {
        let s = &self.setup;
        let client = |t: f64| ms(self.padding.client(t));
        let words: Vec<wire::Word> = words(&s.text, &s.timeline, tokens)
            .into_iter()
            .map(|w| wire::Word {
                word: w.punctuated_word,
                confidence: w.confidence,
                start: client(w.start),
                end: client(w.end),
            })
            .collect();
        let end = client(self.stepped);
        let start = words.first().map_or(end, |w| w.start);
        Server::TurnInfo(TurnInfo {
            event,
            turn_index: self.turn_index,
            audio_window_start: start,
            audio_window_end: end,
            transcript: self.transcript(tokens),
            words,
            end_of_turn_confidence: (f64::from(self.probability) * 10_000.0).round() / 10_000.0,
            trigger,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;
    use voxasr_engine::framing::Framing;
    use voxasr_engine::voice::VoiceState;

    use super::*;

    const HELLO: i32 = 1;
    const WOR: i32 = 3;
    /// A word start with no letters: its text is empty.
    const BARE: i32 = 7;

    fn setup() -> Arc<Setup> {
        let pieces = [
            "<unk>",
            "\u{2581}Hello",
            ",",
            "\u{2581}wor",
            "ld",
            ".",
            "\u{2581}It",
            "\u{2581}",
        ];
        Arc::new(Setup {
            text: Arc::new(
                Text::new(
                    pieces.iter().map(|s| s.to_string()).collect(),
                    &[".".into(), ",".into()],
                )
                .unwrap(),
            ),
            // Encoder frame j from 85 + 80 j ms to 165 + 80 j ms.
            timeline: Timeline::new(Framing::new(25, 25, 16, 2).unwrap(), 160),
            pause_ms: 160,
            rescore_ms: 320,
        })
    }

    /// A session whose detector has heard silence from the stream's start,
    /// past every step: its pause is the token gap alone.
    fn session(q: &str) -> Session {
        let mut s = bare(q);
        assert_eq!(s.event(voice(600_000, Some(0))), []);
        s
    }

    /// A session with no report from the detector yet.
    fn bare(q: &str) -> Session {
        let params = Params::parse(&format!("encoding=linear16&sample_rate=16000&{q}")).unwrap();
        Session::new(setup(), params, "req-1".into())
    }

    /// The detector's report, in the client's milliseconds.
    fn voice(heard_ms: u64, silent_from_ms: Option<u64>) -> Event {
        Event::Voice {
            heard: heard_ms * 16,
            silent_from: silent_from_ms.map(|ms| ms * 16),
        }
    }

    fn partial(utterance: u64, t: &[(i32, usize)]) -> Event {
        Event::Partial {
            utterance,
            tokens: t.iter().map(|&(id, frame)| Token { id, frame }).collect(),
            delta: String::new(),
        }
    }

    fn finished(utterance: u64, t: &[(i32, usize)]) -> Event {
        Event::Final {
            prompt: None,
            utterance,
            tokens: t.iter().map(|&(id, frame)| Token { id, frame }).collect(),
            text: String::new(),
            cause: Cause::Finish,
            language: None,
        }
    }

    fn messages(actions: &[Action]) -> Vec<Value> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send(t) => Some(serde_json::from_str(t).unwrap()),
                _ => None,
            })
            .collect()
    }

    /// The turn events among `actions`, `Update` left out.
    fn turns(actions: &[Action]) -> Vec<String> {
        messages(actions)
            .iter()
            .filter(|m| m["type"] == "TurnInfo" && m["event"] != "Update")
            .map(|m| m["event"].as_str().unwrap().to_owned())
            .collect()
    }

    fn asks(actions: &[Action]) -> Vec<(u64, u32)> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Engine(Input::Score { id, pause_ms, .. }) => Some((*id, *pause_ms)),
                _ => None,
            })
            .collect()
    }

    fn finishes(actions: &[Action]) -> usize {
        actions
            .iter()
            .filter(|a| matches!(a, Action::Engine(Input::Finish { .. })))
            .count()
    }

    /// "Hello" at frame 0, then a step to the end of frame 3: 240 ms of
    /// pause, due for a score.
    fn asked(s: &mut Session) -> (Vec<Action>, u64) {
        let mut all = s.event(partial(0, &[(HELLO, 0)]));
        let stepped = s.event(Event::Stepped { frames: 4 });
        let ask = asks(&stepped);
        assert_eq!(ask.len(), 1, "{stepped:?}");
        assert_eq!(ask[0].1, 240);
        all.extend(stepped);
        (all, ask[0].0)
    }

    /// 20 ms of the client's linear16 audio at 16 kHz.
    fn chunk() -> Vec<u8> {
        vec![0; 640]
    }

    /// Speech resuming before its `Voice` event reaches the session gives no
    /// ask: the session reads the audio the detector has heard and where its
    /// silence began as one pair, never the one from the engine's shared state
    /// and the other from the last `Voice` event.
    #[test]
    fn speech_resuming_before_its_voice_event_gives_no_ask() {
        let state = Arc::new(VoiceState::default());
        let mut s = bare("").with_voice(Arc::clone(&state));
        s.event(partial(0, &[(HELLO, 0)]));
        s.event(voice(300, Some(200)));
        // Frame 9 ends at 885 ms; the detector's silence is 100 ms.
        assert_eq!(asks(&s.event(Event::Stepped { frames: 10 })), []);
        // Speech came back at 400 ms; its Voice event has not arrived.
        state.write(1_000 * 16, None);
        assert_eq!(asks(&s.audio(&chunk())), []);
        assert_eq!(asks(&s.event(Event::Stepped { frames: 11 })), []);
    }

    /// The session reads the detector's shared state on each client audio
    /// message: a pause in silence is asked with no `Voice` event, once that
    /// state's silence reaches the turn pause.
    #[test]
    fn the_detectors_shared_state_makes_the_ask_on_an_audio_message() {
        let state = Arc::new(VoiceState::default());
        let mut s = bare("").with_voice(Arc::clone(&state));
        s.event(partial(0, &[(HELLO, 0)]));
        assert_eq!(asks(&s.event(Event::Stepped { frames: 10 })), []);
        state.write(459 * 16, Some(300 * 16));
        assert_eq!(asks(&s.audio(&chunk())), [], "159 ms of silence");
        state.write(460 * 16, Some(300 * 16));
        let got = s.audio(&chunk());
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [160]);
    }

    /// A gap between tokens while the detector
    /// hears the client speak is no pause: nothing is asked, and no timeout
    /// runs.
    #[test]
    fn a_token_gap_inside_speech_is_never_asked() {
        let mut s = bare("");
        let mut all = s.event(partial(0, &[(HELLO, 0)]));
        all.extend(s.event(voice(9_000, None)));
        // Frame 99 ends at 8.085 s: 7.9 s since "Hello", past the 5 s timeout.
        for frames in 1..=100 {
            all.extend(s.event(Event::Stepped { frames }));
        }
        assert_eq!(asks(&all), []);
        assert_eq!(finishes(&all), 0);
    }

    /// A pause in the detector's silence is asked once that silence, counted
    /// in what the detector has heard, reaches the turn pause.
    #[test]
    fn a_pause_in_silence_is_asked_at_the_turn_pause() {
        let mut s = bare("");
        s.event(partial(0, &[(HELLO, 0)]));
        // "Hello" ends at 165 ms; frame 3 at 405 ms.
        let mut all = s.event(Event::Stepped { frames: 4 });
        all.extend(s.event(voice(459, Some(300))));
        assert_eq!(asks(&all), [], "159 ms of silence");
        let got = s.event(voice(460, Some(300)));
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [160]);
    }

    /// A token in the detector's silence holds the ask until the gap since
    /// it reaches the turn pause too.
    #[test]
    fn a_token_in_the_detectors_silence_holds_the_ask() {
        let mut s = bare("");
        s.event(partial(0, &[(HELLO, 0)]));
        s.event(voice(1_000, Some(200)));
        s.event(partial(0, &[(WOR, 5)]));
        // "wor" at frame 5 ends at 565 ms; frame 6 at 645 ms.
        let got = s.event(Event::Stepped { frames: 7 });
        assert_eq!(asks(&got), [], "80 ms since the token");
        let got = s.event(Event::Stepped { frames: 8 });
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [160]);
    }

    /// `eot_timeout_ms` counts the same pause: none while the detector hears
    /// speech, and the timeout once its silence reaches it.
    #[test]
    fn the_timeout_counts_the_detectors_silence() {
        let mut s = bare("eot_timeout_ms=1000");
        s.event(partial(0, &[(HELLO, 0)]));
        s.event(voice(3_000, None));
        // Frame 35 ends at 2.965 s: 2.8 s since "Hello".
        let got = s.event(Event::Stepped { frames: 36 });
        assert_eq!(finishes(&got), 0);
        let got = s.event(voice(3_999, Some(3_000)));
        assert_eq!(finishes(&got), 0, "999 ms of silence");
        let got = s.event(voice(4_000, Some(3_000)));
        assert_eq!(finishes(&got), 1);
    }

    #[test]
    fn a_score_asked_before_a_newer_token_is_ignored() {
        let mut s = session("eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        s.event(partial(0, &[(WOR, 4)]));
        let got = s.event(Event::Scored {
            id,
            probability: 0.95,
        });
        assert_eq!(
            finishes(&got),
            0,
            "the score was for a pause the token ended: {got:?}"
        );
    }

    #[test]
    fn a_score_past_both_thresholds_ends_the_turn_with_no_eager_event() {
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.7");
        let (mut all, id) = asked(&mut s);
        let scored = s.event(Event::Scored {
            id,
            probability: 0.9,
        });
        assert_eq!(finishes(&scored), 1);
        all.extend(scored);
        all.extend(s.event(finished(0, &[(HELLO, 0)])));
        assert_eq!(turns(&all), ["StartOfTurn", "EndOfTurn"]);
        assert_eq!(messages(&all).last().unwrap()["trigger"], "model");
    }

    /// An eager end, then: the end's text is the eager text.
    fn eager(q: &str) -> (Session, Vec<Action>) {
        let mut s = session(q);
        let (mut all, id) = asked(&mut s);
        let scored = s.event(Event::Scored {
            id,
            probability: 0.4,
        });
        assert_eq!(finishes(&scored), 1);
        all.extend(scored);
        all.extend(s.event(finished(0, &[(HELLO, 0)])));
        assert_eq!(turns(&all), ["StartOfTurn", "EagerEndOfTurn"]);
        (s, all)
    }

    #[test]
    fn force_end_turn_after_an_eager_end_ends_at_once_on_the_eager_text() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.7");
        let got = s.text(r#"{"type":"ForceEndTurn"}"#);
        assert_eq!(
            finishes(&got),
            0,
            "no token since the eager finish: {got:?}"
        );
        let end = messages(&got).pop().unwrap();
        assert_eq!(
            (end["event"].as_str(), end["trigger"].as_str()),
            (Some("EndOfTurn"), Some("manual"))
        );
        assert_eq!(end["transcript"], "Hello");
    }

    #[test]
    fn the_timeout_after_an_eager_end_ends_the_turn_without_another_finish() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.7&eot_timeout_ms=600");
        let got = s.event(Event::Stepped { frames: 9 });
        assert_eq!(finishes(&got), 0, "{got:?}");
        let end = messages(&got)
            .into_iter()
            .find(|m| m["event"] == "EndOfTurn")
            .unwrap_or_else(|| panic!("{got:?}"));
        assert_eq!(
            (end["trigger"].as_str(), end["transcript"].as_str()),
            (Some("timeout"), Some("Hello"))
        );
    }

    /// The pause is the client's silence (Flux's eot_timeout_ms): the eager finish's padding
    /// counts toward neither the asks nor the timeout.
    #[test]
    fn a_finishs_padding_is_not_pause() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.9&eot_timeout_ms=600");
        // The client's audio stopped at 405 ms; the finish padded 320 ms.
        s.event(Event::Padded {
            at: 6_480,
            samples: 5_120,
        });
        // Frame 10 ends at 965 ms of the stream, 645 ms of the client's
        // audio: 480 ms since "Hello" ended at 165 ms.
        let early = s.event(Event::Stepped { frames: 11 });
        assert_eq!(asks(&early), [], "{early:?}");
        assert_eq!(turns(&early), Vec::<String>::new(), "{early:?}");
        // Frame 11: 560 ms of the client's silence, the next ask.
        let ask = s.event(Event::Stepped { frames: 12 });
        assert_eq!(asks(&ask).iter().map(|a| a.1).collect::<Vec<_>>(), [560]);
        assert_eq!(turns(&ask), Vec::<String>::new(), "{ask:?}");
        // Frame 12: 640 ms, past the timeout.
        let end = s.event(Event::Stepped { frames: 13 });
        assert_eq!(turns(&end), ["EndOfTurn"], "{end:?}");
    }

    /// `pieces_end`: a piece a finish lands on its padding is part of the
    /// finished text, so an eager finish run late in the client's silence
    /// leaves the pause where the client's last speech ended, and
    /// `eot_timeout_ms` counts from there.
    #[test]
    fn a_late_eager_finish_leaves_the_timeout_on_the_clients_silence() {
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.9&eot_timeout_ms=1200");
        let (_, id) = asked(&mut s);
        // The answer comes late: frame 9 ends at 885 ms, 720 ms since "Hello"
        // ended at 165 ms.
        let late = s.event(Event::Stepped { frames: 10 });
        assert_eq!(turns(&late), Vec::<String>::new(), "{late:?}");
        let scored = s.event(Event::Scored {
            id,
            probability: 0.4,
        });
        assert_eq!(finishes(&scored), 1, "{scored:?}");
        // The finish pads 320 ms at 885 ms; its last piece, frame 11, ends
        // at 1,045 ms of the stream, on the padding.
        s.event(Event::Padded {
            at: 14_160,
            samples: 5_120,
        });
        let eager = s.event(finished(0, &[(HELLO, 0), (BARE, 11)]));
        assert_eq!(turns(&eager), ["EagerEndOfTurn"], "{eager:?}");
        // Frame 18 ends at 1,605 ms of the stream, 1,285 ms of the client's
        // audio: 1,120 ms since "Hello".
        let before = s.event(Event::Stepped { frames: 19 });
        assert_eq!(turns(&before), Vec::<String>::new(), "{before:?}");
        // Frame 19: 1,365 ms of the client's audio, 1,200 ms since "Hello".
        let end = s.event(Event::Stepped { frames: 20 });
        assert_eq!(turns(&end), ["EndOfTurn"], "{end:?}");
        let m = messages(&end).pop().unwrap();
        assert_eq!(m["trigger"], "timeout", "{m}");
    }

    /// A prompt eager finish whose last piece is on its padding leaves the
    /// pause running from the client's last speech, so the next ask comes a
    /// rescore after the one that made the finish (`pieces_end`),
    /// not a second ask at the same pause.
    #[test]
    fn a_prompt_eager_finish_on_its_padding_keeps_the_rescore_cadence() {
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.9&eot_timeout_ms=5000");
        let (_, id) = asked(&mut s);
        let scored = s.event(Event::Scored {
            id,
            probability: 0.4,
        });
        assert_eq!(finishes(&scored), 1, "{scored:?}");
        // The finish pads 320 ms at 405 ms, where the steps had reached; its
        // last piece, frame 5, ends at 565 ms of the stream, on the padding.
        s.event(Event::Padded {
            at: 6_480,
            samples: 5_120,
        });
        let landed = s.event(finished(0, &[(HELLO, 0), (BARE, 5)]));
        assert_eq!(turns(&landed), ["EagerEndOfTurn"], "{landed:?}");
        assert_eq!(asks(&landed), [], "{landed:?}");
        // Frame 10 ends at 965 ms of the stream, 645 ms of the client's
        // audio: 480 ms since "Hello" ended at 165 ms.
        for frames in 5..=11 {
            let got = s.event(Event::Stepped { frames });
            assert_eq!(asks(&got), [], "step to frame {}: {got:?}", frames - 1);
        }
        // Frame 11: 725 ms of the client's audio, 560 ms of pause.
        let due = s.event(Event::Stepped { frames: 12 });
        assert_eq!(
            asks(&due).iter().map(|a| a.1).collect::<Vec<_>>(),
            [560],
            "{due:?}"
        );
    }

    /// An eager finish that lands after the client's silence has passed
    /// `eot_timeout_ms` ends the turn as it lands: the timeout waited for
    /// it, and nothing after it need come.
    #[test]
    fn an_eager_finish_landing_past_the_timeout_ends_the_turn_at_once() {
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.9&eot_timeout_ms=1200");
        let (_, id) = asked(&mut s);
        s.event(Event::Stepped { frames: 10 });
        let scored = s.event(Event::Scored {
            id,
            probability: 0.4,
        });
        assert_eq!(finishes(&scored), 1, "{scored:?}");
        s.event(Event::Padded {
            at: 14_160,
            samples: 5_120,
        });
        // Frame 20 ends at 1,765 ms of the stream, 1,445 ms of the client's
        // audio, 1,280 ms since "Hello": past the timeout, the finish in flight.
        let waiting = s.event(Event::Stepped { frames: 21 });
        assert_eq!(turns(&waiting), Vec::<String>::new(), "{waiting:?}");
        let landed = s.event(finished(0, &[(HELLO, 0), (BARE, 11)]));
        assert_eq!(
            turns(&landed),
            ["EagerEndOfTurn", "EndOfTurn"],
            "{landed:?}"
        );
        let m = messages(&landed).pop().unwrap();
        assert_eq!(m["trigger"], "timeout", "{m}");
    }

    /// A finish's last pieces can land on its padding: they are the finished
    /// text, and the pause runs on from the last piece on the client's
    /// audio (`pieces_end`).
    #[test]
    fn a_piece_on_the_padding_does_not_restart_the_pause() {
        let mut s = session("eot_threshold=0.7&eot_timeout_ms=600");
        let (_, id) = asked(&mut s);
        s.event(Event::Scored {
            id,
            probability: 0.0,
        });
        s.event(partial(0, &[(HELLO, 0), (WOR, 2)]));
        let forced = s.text(r#"{"type":"ForceEndTurn"}"#);
        assert_eq!(finishes(&forced), 1);
        // The client's audio stopped at 405 ms; the finish padded 320 ms and
        // its last piece, frame 4, ends at 485 ms, on the padding.
        s.event(Event::Padded {
            at: 6_480,
            samples: 5_120,
        });
        s.event(finished(0, &[(HELLO, 0), (WOR, 2), (BARE, 4)]));
        s.event(partial(1, &[(WOR, 5)]));
        // Frame 5 ends at 565 ms, on the padding too.
        // Frame 12 ends at 1,125 ms, 805 ms of the client's audio: 480 ms
        // since "wor", frame 2, ended at 325 ms, and the first ask is due
        // at 160 ms.
        let got = s.event(Event::Stepped { frames: 13 });
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [480]);
    }

    /// Where each ask has the scorer hear the turn from, as client samples.
    fn froms(actions: &[Action]) -> Vec<u64> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Engine(Input::Score { from, .. }) => Some(*from),
                _ => None,
            })
            .collect()
    }

    /// `turn_from`: the scorer hears the open turn from 200 ms
    /// before its first word.
    #[test]
    fn an_ask_has_the_turn_heard_from_200_ms_before_its_first_word() {
        let mut s = session("eot_threshold=0.7");
        // "Hello" at frame 5 starts at 485 ms: heard from 285 ms.
        s.event(partial(0, &[(HELLO, 5)]));
        s.event(partial(0, &[(WOR, 6)]));
        let got = s.event(Event::Stepped { frames: 10 });
        assert_eq!(froms(&got), [4_560], "{got:?}");
    }

    /// A finish's padding before the turn is not the client's audio: the
    /// next turn's start leaves it out.
    #[test]
    fn a_turns_start_leaves_a_finishs_padding_out() {
        let mut s = session("eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        s.event(Event::Scored {
            id,
            probability: 0.0,
        });
        assert_eq!(finishes(&s.text(r#"{"type":"ForceEndTurn"}"#)), 1);
        // The client's audio stopped at 405 ms; the finish padded 320 ms.
        s.event(Event::Padded {
            at: 6_480,
            samples: 5_120,
        });
        s.event(finished(0, &[(HELLO, 0)]));
        // "wor" at frame 10 starts at 885 ms of the stream, 565 ms of the
        // client's audio: heard from 365 ms.
        s.event(partial(1, &[(WOR, 10)]));
        let got = s.event(Event::Stepped { frames: 14 });
        assert_eq!(froms(&got), [5_840], "{got:?}");
    }

    #[test]
    fn a_token_after_an_eager_end_resumes_the_turn_on_the_eager_text() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.7");
        let got = s.event(partial(1, &[(WOR, 6)]));
        let m = messages(&got);
        assert_eq!(m.len(), 1, "{m:?}");
        assert_eq!(
            (m[0]["event"].as_str(), m[0]["transcript"].as_str()),
            (Some("TurnResumed"), Some("Hello"))
        );
    }

    #[test]
    fn a_turn_starts_only_on_a_token_with_text() {
        let mut s = session("eot_threshold=0.7");
        assert_eq!(setup().text.segment(&[BARE]), "");
        let got = s.event(partial(0, &[(BARE, 0)]));
        assert!(
            turns(&got).is_empty(),
            "StartOfTurn is never empty: {got:?}"
        );
        let got = s.event(partial(0, &[(HELLO, 1)]));
        let m = messages(&got);
        assert_eq!(
            (m[0]["event"].as_str(), m[0]["transcript"].as_str()),
            (Some("StartOfTurn"), Some("Hello"))
        );
    }

    fn closed_with(utterance: u64, t: &[(i32, usize)]) -> Event {
        Event::Final {
            prompt: None,
            utterance,
            tokens: t.iter().map(|&(id, frame)| Token { id, frame }).collect(),
            text: String::new(),
            cause: Cause::Close,
            language: None,
        }
    }

    fn sent_events(actions: &[Action]) -> Vec<(String, String)> {
        messages(actions)
            .iter()
            .filter(|m| m["type"] == "TurnInfo")
            .map(|m| {
                (
                    m["event"].as_str().unwrap().to_owned(),
                    m["transcript"].as_str().unwrap().to_owned(),
                )
            })
            .collect()
    }

    fn pair(e: &str, t: &str) -> (String, String) {
        (e.to_owned(), t.to_owned())
    }

    #[test]
    fn a_close_bringing_words_after_an_eager_end_resumes_the_turn_first() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.7");
        s.close();
        let got = s.event(closed_with(1, &[(WOR, 6)]));
        assert_eq!(
            sent_events(&got),
            [pair("TurnResumed", "Hello"), pair("Update", "Hello wor")],
            "TurnResumed before any change to the transcript"
        );
    }

    #[test]
    fn a_close_bringing_the_streams_first_words_starts_a_turn() {
        let mut s = session("eot_threshold=0.7");
        s.close();
        let got = s.event(closed_with(0, &[(HELLO, 0)]));
        assert_eq!(
            sent_events(&got),
            [pair("StartOfTurn", "Hello"), pair("Update", "Hello")]
        );
    }

    /// The `TurnInfo` messages of `actions` from the first `StartOfTurn` on.
    fn turn_infos(actions: &[Action]) -> Vec<Value> {
        messages(actions)
            .into_iter()
            .filter(|m| m["type"] == "TurnInfo")
            .skip_while(|m| m["event"] != "StartOfTurn")
            .collect()
    }

    /// Checks that every message in `infos` starts its window at `start`
    /// seconds, its first word's start.
    fn all_start_at(infos: &[Value], start: f64) {
        assert!(!infos.is_empty());
        for m in infos {
            assert_eq!(m["audio_window_start"].as_f64(), Some(start), "{m}");
            assert_eq!(m["words"][0]["start"].as_f64(), Some(start), "{m}");
        }
    }

    /// Every `TurnInfo` of a turn starts its window
    /// at the turn's first word, however many steps after the stream's first
    /// audio that word comes and however many steps the turn runs. A window's
    /// tokens come before its `Stepped`, so the word can start past the last
    /// audio stepped.
    #[test]
    fn every_turn_info_starts_at_its_turns_first_word() {
        let mut s = session("eot_threshold=0.9");
        let mut all = Vec::new();
        for frames in 1..=2 {
            all.extend(s.event(Event::Stepped { frames }));
        }
        // "Hello" at frame 3, from 325 ms; frame 1 ended at 245 ms.
        all.extend(s.event(partial(0, &[(HELLO, 3)])));
        for frames in 4..=12 {
            all.extend(s.event(Event::Stepped { frames }));
        }
        all.extend(s.event(partial(0, &[(WOR, 12)])));
        for frames in 13..=20 {
            all.extend(s.event(Event::Stepped { frames }));
        }
        let infos = turn_infos(&all);
        assert!(infos.len() >= 5, "a StartOfTurn and Updates: {infos:?}");
        all_start_at(&infos, 0.325);
    }

    /// After an eager end, a token resumes the turn: `TurnResumed` and every
    /// message after it start where the turn's first word did.
    #[test]
    fn a_resumed_turn_starts_at_its_first_word() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.9");
        let mut all = s.event(partial(1, &[(WOR, 6)]));
        assert_eq!(turns(&all), ["TurnResumed"], "{all:?}");
        for frames in 7..=12 {
            all.extend(s.event(Event::Stepped { frames }));
        }
        let infos: Vec<Value> = messages(&all)
            .into_iter()
            .filter(|m| m["type"] == "TurnInfo")
            .collect();
        assert!(infos.len() >= 2, "{infos:?}");
        // "Hello" at frame 0, from 85 ms.
        all_start_at(&infos, 0.085);
    }

    /// A turn after a finish starts at its first word in the client's audio,
    /// the finish's padding left out.
    #[test]
    fn a_turn_after_a_finish_starts_at_its_first_word_in_the_clients_audio() {
        let mut s = session("eot_threshold=0.9&eot_timeout_ms=600");
        s.event(partial(0, &[(HELLO, 0)]));
        assert_eq!(finishes(&s.event(Event::Stepped { frames: 9 })), 1);
        let end = s.event(finished(0, &[(HELLO, 0)]));
        assert_eq!(turns(&end), ["EndOfTurn"], "{end:?}");
        // The client's audio stopped at 805 ms; the finish padded 320 ms.
        s.event(Event::Padded {
            at: 12_880,
            samples: 5_120,
        });
        let mut all = Vec::new();
        for frames in 10..=19 {
            all.extend(s.event(Event::Stepped { frames }));
        }
        // "wor" at frame 20: 1,685 ms of the stream, 1,365 ms of the client's
        // audio; frame 18 ended at 1,605 ms of the stream.
        all.extend(s.event(partial(1, &[(WOR, 20)])));
        for frames in 21..=28 {
            all.extend(s.event(Event::Stepped { frames }));
        }
        let infos = turn_infos(&all);
        assert!(infos.len() >= 3, "{infos:?}");
        all_start_at(&infos, 1.365);
    }

    /// Runs windows `windows` as the engine does at this setup's 2 encoder
    /// frames a window: a window's tokens of `tokens`, then its `Stepped`.
    /// The `TurnInfo` messages sent, each with the window it went in.
    fn run_windows(
        s: &mut Session,
        windows: std::ops::RangeInclusive<usize>,
        utterance: u64,
        tokens: &[(i32, usize)],
    ) -> Vec<(usize, Value)> {
        let mut sent = Vec::new();
        for k in windows {
            let mut got = Vec::new();
            let mine: Vec<(i32, usize)> = tokens.iter().copied().filter(|t| t.1 / 2 == k).collect();
            if !mine.is_empty() {
                got.extend(s.event(partial(utterance, &mine)));
            }
            got.extend(s.event(Event::Stepped {
                frames: 2 * (k + 1),
            }));
            sent.extend(in_window(k, &got));
        }
        sent
    }

    fn in_window(k: usize, actions: &[Action]) -> Vec<(usize, Value)> {
        messages(actions)
            .into_iter()
            .filter(|m| m["type"] == "TurnInfo")
            .map(|m| (k, m))
            .collect()
    }

    /// Where window `k` ends in the stream, in ms: frame j ends at
    /// 165 + 80 j ms, and window k's last frame is 2 k + 1.
    fn window_end_ms(k: usize) -> u64 {
        85 + 160 * (k as u64 + 1)
    }

    /// Checks that every message in `sent` ends its window at `end_ms` of its
    /// window, and that one with no words starts there too.
    fn all_end_at(sent: &[(usize, Value)], end_ms: impl Fn(usize) -> u64) {
        assert!(!sent.is_empty());
        for (k, m) in sent {
            let end = end_ms(*k) as f64 / 1000.0;
            assert_eq!(m["audio_window_end"].as_f64(), Some(end), "window {k}: {m}");
            assert!(
                m["audio_window_start"].as_f64().unwrap() <= end,
                "window {k}: {m}"
            );
            if m["words"].as_array().unwrap().is_empty() {
                assert_eq!(
                    m["audio_window_start"].as_f64(),
                    Some(end),
                    "window {k}: {m}"
                );
            }
        }
    }

    /// Every `TurnInfo` ends its window at the last
    /// audio stepped, and before a turn starts its window there too. A
    /// window's tokens come before its `Stepped`, so a message sent on a
    /// token ends where the token's window does, past the token's own frame.
    #[test]
    fn every_turn_info_ends_at_the_last_audio_stepped() {
        let mut s = session("eot_threshold=0.9");
        // "Hello" at frame 6 and "wor" at frame 14: windows 3 and 7, each
        // on its window's first frame.
        let sent = run_windows(&mut s, 0..=10, 0, &[(HELLO, 6), (WOR, 14)]);
        let before = sent
            .iter()
            .take_while(|(_, m)| m["event"] != "StartOfTurn")
            .inspect(|(_, m)| assert_eq!(m["words"], Value::Array(vec![]), "{m}"))
            .count();
        assert!(before >= 2, "Updates before the turn: {sent:?}");
        let started = sent.iter().find(|(_, m)| m["event"] == "StartOfTurn");
        assert_eq!(started.map(|m| m.0), Some(3), "{sent:?}");
        all_end_at(&sent, window_end_ms);
    }

    /// A message sent on a token ends where the `Stepped` right after it, from
    /// the same step, does, wherever in its window the token falls.
    #[test]
    fn a_token_s_message_ends_where_its_step_s_message_does() {
        // Window 4 is frames 8 and 9; its step, to 885 ms, sends an `Update`.
        for frame in [8, 9] {
            let mut s = session("eot_threshold=0.9");
            run_windows(&mut s, 0..=3, 0, &[]);
            let start = messages(&s.event(partial(0, &[(HELLO, frame)])));
            let step = messages(&s.event(Event::Stepped { frames: 10 }));
            let events = |m: &[Value]| m.iter().map(|m| m["event"].clone()).collect::<Vec<_>>();
            assert_eq!(events(&start), ["StartOfTurn"], "frame {frame}: {start:?}");
            assert_eq!(events(&step), ["Update"], "frame {frame}: {step:?}");
            let end = start[0]["audio_window_end"].as_f64().unwrap();
            assert_eq!(
                step[0]["audio_window_end"].as_f64(),
                Some(end),
                "frame {frame}"
            );
            assert!(
                start[0]["audio_window_start"].as_f64().unwrap() <= end,
                "frame {frame}: {start:?}"
            );
        }
    }

    /// `TurnResumed` goes on a token: it ends where the token's window does.
    #[test]
    fn a_resumed_turn_ends_at_the_last_audio_stepped() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.9");
        // `eager` stepped to frame 4; "wor" at frame 6, window 3's first.
        let sent = run_windows(&mut s, 2..=5, 1, &[(WOR, 6)]);
        let resumed = sent.iter().find(|(_, m)| m["event"] == "TurnResumed");
        assert_eq!(resumed.map(|m| m.0), Some(3), "{sent:?}");
        all_end_at(&sent, window_end_ms);
    }

    /// After a finish, every `TurnInfo` ends at the last audio stepped in the
    /// client's audio: inside the finish's padding at the padding's start,
    /// past it less the padding.
    #[test]
    fn a_turn_info_after_a_finish_ends_at_the_last_audio_stepped_in_the_clients_audio() {
        let mut s = session("eot_threshold=0.9&eot_timeout_ms=600");
        let mut sent = run_windows(&mut s, 0..=3, 0, &[(HELLO, 0)]);
        // Window 4 steps to 885 ms, 720 ms after "Hello" ended.
        let got = s.event(Event::Stepped { frames: 10 });
        assert_eq!(finishes(&got), 1, "{got:?}");
        sent.extend(in_window(4, &got));
        // The client's audio stopped at 885 ms; the finish pads 320 ms, which
        // windows 5 and 6 step through.
        s.event(Event::Padded {
            at: 14_160,
            samples: 5_120,
        });
        sent.extend(run_windows(&mut s, 5..=6, 0, &[]));
        let end = s.event(finished(0, &[(HELLO, 0)]));
        assert_eq!(turns(&end), ["EndOfTurn"], "{end:?}");
        sent.extend(in_window(6, &end));
        // "wor" at frame 16, window 8's first.
        let next = run_windows(&mut s, 7..=10, 1, &[(WOR, 16)]);
        let started = next.iter().find(|(_, m)| m["event"] == "StartOfTurn");
        assert_eq!(started.map(|m| m.0), Some(8), "{next:?}");
        assert_eq!(next[0].1["words"], Value::Array(vec![]), "{next:?}");
        sent.extend(next);
        all_end_at(&sent, |k| match window_end_ms(k) {
            e if e <= 885 => e,
            e if e <= 1205 => 885,
            e => e - 320,
        });
    }

    #[test]
    fn a_mark_after_a_word_changes_its_text_and_not_its_times() {
        let mut s = session("eot_threshold=0.7");
        let got = s.event(partial(0, &[(HELLO, 1), (2, 3), (WOR, 5), (4, 6), (5, 9)]));
        let m = messages(&got).pop().unwrap();
        let words: Vec<_> = m["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| {
                (
                    w["word"].as_str().unwrap(),
                    w["start"].as_f64().unwrap(),
                    w["end"].as_f64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            words,
            [("Hello,", 0.165, 0.245), ("world.", 0.485, 0.645)],
            "{m}"
        );
    }

    #[test]
    fn a_start_s_window_holds_its_words() {
        let mut s = session("eot_threshold=0.7");
        let got = s.event(partial(0, &[(HELLO, 0)]));
        let m = messages(&got).pop().unwrap();
        let (start, end) = (
            m["audio_window_start"].as_f64().unwrap(),
            m["audio_window_end"].as_f64().unwrap(),
        );
        for w in m["words"].as_array().unwrap() {
            let (ws, we) = (w["start"].as_f64().unwrap(), w["end"].as_f64().unwrap());
            assert!(
                start <= ws && we <= end,
                "{w} outside [{start}, {end}]: {m}"
            );
        }
    }

    #[test]
    fn an_open_turns_timeout_runs_a_finish_and_ends_on_it() {
        let mut s = session("eot_threshold=0.7&eot_timeout_ms=600");
        s.event(partial(0, &[(HELLO, 0)]));
        let got = s.event(Event::Stepped { frames: 9 });
        assert_eq!(finishes(&got), 1, "{got:?}");
        assert!(
            turns(&got).is_empty(),
            "the end waits for the finish: {got:?}"
        );
        let got = s.event(finished(0, &[(HELLO, 0)]));
        let end = messages(&got).pop().unwrap();
        assert_eq!(
            (end["event"].as_str(), end["trigger"].as_str()),
            (Some("EndOfTurn"), Some("timeout"))
        );
    }

    #[test]
    fn the_next_turn_starts_from_nothing_and_asks_afresh() {
        let mut s = session("eot_threshold=0.7&eot_timeout_ms=600");
        s.event(partial(0, &[(HELLO, 0)]));
        s.event(Event::Stepped { frames: 9 });
        s.event(finished(0, &[(HELLO, 0)]));
        let got = s.event(partial(1, &[(WOR, 20)]));
        assert_eq!(sent_events(&got), [pair("StartOfTurn", "wor")]);
        assert_eq!(messages(&got)[0]["turn_index"], 1);
        // frame 20 ends at 1.765 s; frame 21 at 1.845 s: 80 ms, not due.
        assert!(asks(&s.event(Event::Stepped { frames: 22 })).is_empty());
        let got = s.event(Event::Stepped { frames: 23 });
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [160]);
    }

    #[test]
    fn force_end_turn_during_an_eager_finish_makes_it_the_manual_end() {
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        s.event(Event::Scored {
            id,
            probability: 0.4,
        });
        assert!(s.text(r#"{"type":"ForceEndTurn"}"#).is_empty());
        let got = s.event(finished(0, &[(HELLO, 0)]));
        let m = messages(&got);
        assert_eq!(m.len(), 1, "{m:?}");
        assert_eq!(
            (m[0]["event"].as_str(), m[0]["trigger"].as_str()),
            (Some("EndOfTurn"), Some("manual"))
        );
    }

    #[test]
    fn a_close_sends_its_last_update_then_closes_with_no_status() {
        let mut s = session("eot_threshold=0.7");
        s.event(partial(0, &[(HELLO, 0)]));
        let asked_close = s.close();
        assert!(matches!(
            asked_close[..],
            [Action::Engine(Input::Close { .. })]
        ));
        let got = s.event(closed_with(0, &[(HELLO, 0)]));
        assert_eq!(sent_events(&got), [pair("Update", "Hello")]);
        assert_eq!(s.event(Event::Closed), [Action::Close(None)]);
    }

    #[test]
    fn an_end_score_after_an_eager_end_needs_no_second_finish() {
        let (mut s, _) = eager("eager_eot_threshold=0.3&eot_threshold=0.7");
        // The first ask was at 240 ms; the next is due at 560: frame 7 ends then.
        let got = s.event(Event::Stepped { frames: 8 });
        let ask = asks(&got);
        assert_eq!(ask.iter().map(|a| a.1).collect::<Vec<_>>(), [560]);
        let got = s.event(Event::Scored {
            id: ask[0].0,
            probability: 0.9,
        });
        assert_eq!(finishes(&got), 0, "{got:?}");
        assert_eq!(sent_events(&got), [pair("EndOfTurn", "Hello")]);
    }

    #[test]
    fn nothing_is_asked_while_a_finish_is_under_way() {
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.7&eot_timeout_ms=600");
        let (_, id) = asked(&mut s);
        s.event(Event::Scored {
            id,
            probability: 0.4,
        });
        let got = s.event(Event::Stepped { frames: 20 });
        assert!(asks(&got).is_empty() && finishes(&got) == 0, "{got:?}");
    }

    #[test]
    fn a_stale_answer_leaves_the_turn_to_be_scored_again() {
        let mut s = session("eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        s.event(partial(0, &[(WOR, 4)]));
        s.event(Event::Scored {
            id,
            probability: 0.95,
        });
        // "wor" at frame 4 ends at 0.485 s; frame 6 at 0.645 s: 160 ms.
        let got = s.event(Event::Stepped { frames: 7 });
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [160]);
    }

    #[test]
    fn asks_come_at_the_pause_then_every_rescore_and_a_token_starts_them_again() {
        let mut s = session("eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        s.event(Event::Scored {
            id,
            probability: 0.1,
        });
        assert!(
            asks(&s.event(Event::Stepped { frames: 6 })).is_empty(),
            "400 ms: not yet"
        );
        let got = s.event(Event::Stepped { frames: 8 });
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [560]);
        s.event(Event::Scored {
            id: asks(&got)[0].0,
            probability: 0.1,
        });
        s.event(partial(0, &[(WOR, 8)]));
        // "wor" at frame 8 ends at 0.805 s; frame 10 at 0.965 s.
        let got = s.event(Event::Stepped { frames: 11 });
        assert_eq!(asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(), [160]);
    }

    #[test]
    fn a_finals_last_pieces_start_the_pause_afresh() {
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        s.event(Event::Scored {
            id,
            probability: 0.4,
        });
        // The finish brings "wor" at frame 6, ending at 0.645 s.
        s.event(finished(0, &[(HELLO, 0), (WOR, 6)]));
        let got = s.event(Event::Stepped { frames: 13 });
        assert_eq!(
            asks(&got).iter().map(|a| a.1).collect::<Vec<_>>(),
            [480],
            "the pause counts from the final's last piece"
        );
    }

    #[test]
    fn padding_is_taken_out_of_the_times_sent() {
        let mut s = session("eot_threshold=0.7");
        s.event(partial(0, &[(HELLO, 0)]));
        // 100 ms of a finish's padding after the first 200 ms.
        s.event(Event::Padded {
            at: 3_200,
            samples: 1_600,
        });
        s.event(partial(0, &[(WOR, 6)]));
        let got = s.event(Event::Stepped { frames: 8 });
        let update = messages(&got)
            .into_iter()
            .find(|m| m["event"] == "Update")
            .unwrap();
        let wor = &update["words"][1];
        assert_eq!(wor["word"], "wor");
        assert_eq!(
            wor["start"], 0.465,
            "frame 6 starts at 0.565 s of stream: {update}"
        );
    }

    #[test]
    fn a_finishs_tail_is_given_to_the_stream_once() {
        let given = |force: bool| -> usize {
            let params = Params::parse("encoding=mulaw&sample_rate=8000").unwrap();
            let mut s = Session::new(setup(), params, "req-1".into());
            let mut all = s.audio(&[0x7fu8; 801]);
            if force {
                s.event(partial(0, &[(HELLO, 0)]));
                all.extend(s.text(r#"{"type":"ForceEndTurn"}"#));
            }
            all.extend(s.audio(&[0x7fu8; 803]));
            all.extend(s.close());
            all.iter()
                .map(|a| match a {
                    Action::Engine(Input::Audio(x)) => x.len(),
                    Action::Engine(Input::Finish { tail } | Input::Close { tail }) => tail.len(),
                    _ => 0,
                })
                .sum()
        };
        assert_eq!(given(true), given(false));
    }

    #[test]
    fn scores_at_a_threshold_count() {
        let mut s = session("eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        let got = s.event(Event::Scored {
            id,
            probability: 0.7,
        });
        assert_eq!(finishes(&got), 1, "0.7 is at the end threshold: {got:?}");
        let mut s = session("eager_eot_threshold=0.3&eot_threshold=0.7");
        let (_, id) = asked(&mut s);
        let got = s.event(Event::Scored {
            id,
            probability: 0.3,
        });
        assert_eq!(finishes(&got), 1, "0.3 is at the eager threshold: {got:?}");
    }
}
