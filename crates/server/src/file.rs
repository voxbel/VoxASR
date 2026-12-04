//! One file path for OpenAI's file transcription and Riva's `Recognize`:
//! the decoded body fed to the engine at
//! its pace in the largest loaded lookahead, ending with its close's final, a
//! drain's error or the engine's. Each protocol parses its request and writes
//! its answer.

use std::sync::Arc;

use axum::body::Bytes;
use tokio::sync::{mpsc, watch};
use voxasr_audio::{AudioError, Encoding};
use voxasr_engine::engine::{self, Cause, Event, Input, Token};

use crate::connect::{self, Ask, Refused};
use crate::{Live, Lookahead, Serving, State};

/// The audio a file's stream is sent at a time, in tenths of a second.
const CHUNKS_PER_S: u32 = 10;

/// A file's admission: in the largest loaded lookahead, endpointing off, at
/// a file's lower priority, its session counted under `protocol`.
pub(crate) fn admit<'a>(
    s: &Arc<State>,
    serving: &'a Serving,
    protocol: &'static str,
) -> Result<(Opened, &'a Lookahead), Refused> {
    let lookahead = &serving.lookaheads[&serving.file_ms];
    let ask = Ask {
        background: true,
        ..Ask::default()
    };
    let (stream, live) = connect::admit(s, serving, lookahead, ask, protocol)?;
    Ok((Opened { stream, live }, lookahead))
}

/// An admitted file's stream and its count, until its audio is read.
pub(crate) struct Opened {
    stream: engine::Session,
    live: Live,
}

impl Opened {
    /// The run of `feed` at `prompt`, None the server's, ending early once
    /// `close_all` says the drain timeout has passed.
    pub(crate) fn run(
        self,
        feed: Feed,
        close_all: watch::Receiver<bool>,
        prompt: Option<u32>,
    ) -> Run {
        let engine::Session { input, events, .. } = self.stream;
        Run {
            close_all,
            _live: self.live,
            input,
            events,
            first: prompt.map(|p| Input::Prompt(Some(p))),
            feed,
            last: None,
        }
    }
}

/// A file's stream: its audio sent as the engine takes it, its events read.
pub(crate) struct Run {
    close_all: watch::Receiver<bool>,
    _live: Live,
    input: mpsc::Sender<(std::time::Instant, Input)>,
    events: mpsc::Receiver<Event>,
    /// Sent before the audio: the file's prompt.
    first: Option<Input>,
    feed: Feed,
    /// The close's final, kept until the stream ends.
    last: Option<Done>,
}

/// A file's text: its close's final.
pub(crate) struct Done {
    pub(crate) tokens: Vec<Token>,
    pub(crate) text: String,
    /// The final's detected language, the tag's locale.
    pub(crate) language: Option<String>,
    /// The prompt its last window stepped at.
    pub(crate) prompt: Option<u32>,
}

pub(crate) enum Step {
    Delta(String),
    Done(Done),
    End(End),
}

/// A file that ends without its text.
pub(crate) enum End {
    /// The drain timeout passed; the client may try another server.
    Shutdown,
    Failed(String),
}

impl End {
    pub(crate) fn message(&self) -> String {
        match self {
            End::Shutdown => "the server is shutting down".into(),
            End::Failed(why) => format!("the file's stream failed: {why}"),
        }
    }
}

impl Run {
    pub(crate) async fn next(&mut self) -> Step {
        loop {
            tokio::select! {
                biased;
                e = self.events.recv() => match e {
                    Some(Event::Partial { delta, .. }) if !delta.is_empty() => {
                        return Step::Delta(delta);
                    }
                    Some(Event::Final { tokens, text, cause: Cause::Close, language, prompt, .. }) => {
                        self.last = Some(Done { tokens, text, language, prompt });
                    }
                    // A file never finishes, so no padding comes.
                    Some(
                        Event::Partial { .. }
                        | Event::Final { .. }
                        | Event::Stepped { .. }
                        | Event::Padded { .. }
                        | Event::Scored { .. }
                        | Event::Voice { .. },
                    ) => {}
                    Some(Event::Closed) => {
                        return match self.last.take() {
                            Some(done) => Step::Done(done),
                            None => Step::End(End::Failed("it closed without its text".into())),
                        };
                    }
                    Some(Event::Failed(why)) => return Step::End(End::Failed(why)),
                    None => return Step::End(End::Failed("the engine ended it".into())),
                },
                permit = self.input.reserve(), if !self.feed.closed => match permit {
                    Ok(p) => {
                        let next = self.first.take().unwrap_or_else(|| self.feed.next());
                        p.send((std::time::Instant::now(), next));
                    }
                    Err(_) => return Step::End(End::Failed("the engine stopped".into())),
                },
                () = closed(&mut self.close_all) => return Step::End(End::Shutdown),
            }
        }
    }
}

/// Once the drain timeout has passed; never if the server goes first.
pub(crate) async fn closed(close_all: &mut watch::Receiver<bool>) {
    while !*close_all.borrow_and_update() {
        if close_all.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
    }
}

/// A file's audio as its stream takes it: a tenth of a second of 16 kHz
/// samples at a time, then the close with what the resampler still owes.
pub(crate) struct Feed {
    decoder: voxasr_audio::Input,
    audio: Bytes,
    at: usize,
    /// Bytes a tenth of a second holds.
    chunk: usize,
    width: usize,
    rate: u32,
    closed: bool,
}

impl Feed {
    pub(crate) fn new(encoding: Encoding, rate: u32, audio: Bytes) -> Result<Self, AudioError> {
        let width = match encoding {
            Encoding::Linear16 => 2,
            Encoding::Mulaw | Encoding::Alaw => 1,
        };
        Ok(Self {
            decoder: voxasr_audio::Input::new(encoding, rate)?,
            audio,
            at: 0,
            chunk: (rate / CHUNKS_PER_S).max(1) as usize * width,
            width,
            rate,
            closed: false,
        })
    }

    /// The audio's length.
    pub(crate) fn seconds(&self) -> f64 {
        (self.audio.len() / self.width) as f64 / f64::from(self.rate)
    }

    /// The next input; the close once the audio is all sent.
    fn next(&mut self) -> Input {
        let end = (self.at + self.chunk).min(self.audio.len());
        if self.at == end {
            self.closed = true;
            return Input::Close {
                tail: self.decoder.tail(),
            };
        }
        let mut samples = Vec::new();
        self.decoder.push(&self.audio[self.at..end], &mut samples);
        self.at = end;
        Input::Audio(samples)
    }
}

#[cfg(test)]
mod tests;
