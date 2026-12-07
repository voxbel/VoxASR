//! Where an engine's endpointer decided, in a stream's audio. A
//! `speech_final` reaches a client later, by the tick and the compute, and
//! its `Results` end at the utterance's last word, not here.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use voxasr_engine::admission::Refusal;
use voxasr_engine::backend::Backend;
use voxasr_engine::clock::SystemClock;
use voxasr_engine::engine::{Cause, Config, Engine, Event, Handle, Input, StreamConfig};
use voxasr_engine::framing::Framing;

/// Samples a second: the engine's audio.
pub const RATE: usize = 16_000;

/// For each endpoint final in a stream's `events`, the samples after which
/// the window that ended it could run.
pub fn fires(events: &[Event], framing: Framing, hop: usize, win: usize) -> Vec<usize> {
    let mut ended = false;
    let mut out = Vec::new();
    for e in events {
        match e {
            Event::Final {
                cause: Cause::Endpoint,
                ..
            } => ended = true,
            // A window's `Stepped` follows its other events, and a window ends
            // one utterance at most: the endpointer judges each window once.
            Event::Stepped { frames } if ended => {
                let k = frames / framing.frames() - 1;
                out.push(framing.samples_for(k, hop, win));
                ended = false;
            }
            _ => {}
        }
    }
    out
}

/// One stream: its 16 kHz audio, loaded when the stream starts, and the
/// endpointing it runs with.
pub struct Stream {
    pub id: String,
    pub audio: Box<dyn FnOnce() -> Result<Vec<f32>, String> + Send>,
    pub endpointing_ms: u32,
}

/// Each stream's events, `concurrency` streams at a time, through an engine
/// that `build` makes on the engine's own thread.
pub async fn run<B, F>(
    build: F,
    lookahead_ms: u32,
    streams: Vec<Stream>,
    concurrency: usize,
) -> Result<Vec<(String, Vec<Event>)>, String>
where
    B: Backend + 'static,
    F: FnOnce() -> Result<(Config, B), String> + Send + 'static,
{
    let stop = Arc::new(AtomicBool::new(false));
    let (started, handle) = tokio::sync::oneshot::channel();
    let thread = std::thread::Builder::new()
        .name("engine".into())
        .spawn({
            let stop = stop.clone();
            move || {
                let built = build().and_then(|(config, backend)| {
                    Engine::new(config, backend, Arc::new(SystemClock)).map_err(|e| e.to_string())
                });
                let (mut engine, handle) = match built {
                    Ok(built) => built,
                    Err(e) => return drop(started.send(Err(e))),
                };
                if started.send(Ok(handle)).is_err() {
                    return;
                }
                while !stop.load(Ordering::Relaxed) {
                    if engine.tick().steps.is_empty() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    let handle = handle
        .await
        .map_err(|_| "the engine thread ended before it ran".to_string())??;
    let gate = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
    let mut tasks = tokio::task::JoinSet::new();
    for (n, s) in streams.into_iter().enumerate() {
        let (gate, handle) = (gate.clone(), handle.clone());
        tasks.spawn(async move {
            let _permit = gate.acquire_owned().await.expect("never closed");
            let id = s.id.clone();
            (n, id, one(&handle, lookahead_ms, s).await)
        });
    }
    let mut done = Vec::new();
    while let Some(d) = tasks.join_next().await {
        done.push(d);
    }
    stop.store(true, Ordering::Relaxed);
    thread
        .join()
        .map_err(|_| "the engine thread panicked".to_string())?;
    let mut got = done
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    got.sort_by_key(|(n, ..)| *n);
    got.into_iter()
        .map(|(_, id, events)| {
            events
                .map(|e| (id.clone(), e))
                .map_err(|e| format!("{id}: {e}"))
        })
        .collect()
}

/// One stream's events up to its close, its audio sent as fast as the
/// engine takes it.
async fn one(handle: &Handle, lookahead_ms: u32, s: Stream) -> Result<Vec<Event>, String> {
    let samples = tokio::task::spawn_blocking(s.audio)
        .await
        .map_err(|e| e.to_string())??;
    let config = StreamConfig {
        lookahead_ms,
        endpointing_ms: Some(s.endpointing_ms),
        background: false,
        turn_audio: false,
        isolate: false,
        word_hold_windows: 0,
        prompt: None,
    };
    let session = loop {
        match handle.open(config) {
            Ok(session) => break session,
            // A closed stream's slot comes back only at the end of the
            // engine's tick, after its last event reached its session.
            Err(Refusal::Full | Refusal::GroupFull { .. }) => {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            Err(e) => return Err(e.to_string()),
        }
    };
    let (input, mut events) = (session.input, session.events);
    let send = async move {
        let gone = |_| "the engine ended the stream".to_string();
        for chunk in samples.chunks(RATE / 50) {
            input
                .send((Instant::now(), Input::Audio(chunk.to_vec())))
                .await
                .map_err(gone)?;
        }
        input
            .send((Instant::now(), Input::Close { tail: Vec::new() }))
            .await
            .map_err(gone)
    };
    let receive = async {
        let mut out = Vec::new();
        while let Some(e) = events.recv().await {
            match e {
                Event::Closed => return Ok(out),
                Event::Failed(why) => return Err(why),
                e => out.push(e),
            }
        }
        Err("the stream ended without a close".to_string())
    };
    let (sent, got) = tokio::join!(send, receive);
    sent?;
    got
}

#[cfg(test)]
mod tests {
    use voxasr_engine::engine::Token;

    use super::*;

    const HOP: usize = 160;
    const WIN: usize = 400;

    fn final_(cause: Cause) -> Event {
        Event::Final {
            prompt: None,
            utterance: 0,
            tokens: vec![Token { id: 1, frame: 1 }],
            text: "hello".into(),
            cause,
            language: None,
        }
    }

    fn partial() -> Event {
        Event::Partial {
            utterance: 0,
            tokens: vec![Token { id: 1, frame: 1 }],
            delta: "hello".into(),
        }
    }

    #[test]
    fn an_endpoint_fires_where_the_window_that_ended_it_could_run() {
        // Two encoder frames a window: the endpoint came in the window
        // ending at frame 6, the third.
        let f = Framing::new(25, 25, 16, 2).unwrap();
        let events = [
            partial(),
            Event::Stepped { frames: 2 },
            Event::Stepped { frames: 4 },
            final_(Cause::Endpoint),
            Event::Stepped { frames: 6 },
            partial(),
            Event::Stepped { frames: 8 },
            final_(Cause::Endpoint),
            Event::Stepped { frames: 10 },
            Event::Stepped { frames: 12 },
            final_(Cause::Close),
            Event::Closed,
        ];
        // Window k needs feature frames up to 25 + 16k, the last of them
        // centred on sample 160 * (24 + 16k), and half an STFT window past it.
        assert_eq!(
            fires(&events, f, HOP, WIN),
            [160 * (24 + 16 * 2) + 200, 160 * (24 + 16 * 4) + 200]
        );
        assert_eq!(f.samples_for(2, HOP, WIN), 160 * (24 + 16 * 2) + 200);
    }

    #[test]
    fn a_finish_or_a_close_is_no_endpoint() {
        let f = Framing::new(25, 25, 16, 2).unwrap();
        let events = [
            partial(),
            final_(Cause::Finish),
            Event::Stepped { frames: 2 },
            partial(),
            Event::Stepped { frames: 4 },
            final_(Cause::Close),
            Event::Closed,
        ];
        assert_eq!(fires(&events, f, HOP, WIN), Vec::<usize>::new());
    }
}
