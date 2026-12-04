//! One loop for every protocol's session. The
//! protocol names where it differs, its hooks; the transport carries the
//! client's messages and the session's; the loop does the rest, the same for
//! each.

use std::collections::VecDeque;
use std::future::Future;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::time::Instant;
use voxasr_engine::engine::{self, Event, Input};
use voxasr_protocol::Action;

use crate::Live;
use crate::pending::Pending;

/// What a transport hands the loop.
#[derive(Debug)]
pub(crate) enum Incoming<M> {
    /// A client message for the session.
    Message(M),
    /// A ping, which only some protocols count as activity.
    Ping,
    /// The client will send nothing more and still reads (a gRPC stream's
    /// end); a WebSocket has none.
    HalfClose,
    /// The client went away: the session ends with nothing sent.
    Gone,
}

/// A WebSocket or a gRPC stream.
pub(crate) trait Transport {
    type In;
    type Out;
    type Close;
    /// The client's next message. Cancel-safe: the loop waits on it in a
    /// select.
    fn next(&mut self) -> impl Future<Output = Incoming<Self::In>> + Send;
    /// Whether `m` went; it did not when the client has gone.
    fn send(&mut self, m: Self::Out) -> impl Future<Output = bool> + Send;
    fn close(&mut self, close: Self::Close) -> impl Future<Output = ()> + Send;
}

/// One answer of a protocol's session.
pub(crate) type Actions<P> =
    Vec<Action<<P as Protocol>::Out, <P as Protocol>::Close, <P as Protocol>::Extra>>;

/// A protocol's session and where it differs, its hooks.
pub(crate) trait Protocol: Send {
    type In: Send;
    type Out: Send;
    type Close: Send;
    type Extra: Send;

    /// The session's first messages (Flux's `Connected`, OpenAI's
    /// `session.created`).
    fn start(&mut self) -> Actions<Self>;
    fn event(&mut self, event: Event) -> Actions<Self>;
    /// The engine ended the stream.
    fn lost(&mut self) -> Actions<Self>;
    /// The server is draining.
    fn drain(&mut self) -> Actions<Self>;
    /// No activity for `idle_timeout`.
    fn idle(&mut self) -> Actions<Self>;
    fn idle_timeout(&self) -> Duration;
    /// The client's half-close.
    fn half_close(&mut self) -> Actions<Self>;
    /// A client message: whether it counts as activity for the idle timer,
    /// and the session's answer.
    fn message(&mut self, m: Self::In) -> (bool, Actions<Self>);
    /// Whether a ping counts as activity.
    fn ping_is_activity(&self) -> bool {
        false
    }
    /// The session has asked its stream to close: the client is read no more.
    fn closing(&self) -> bool;
    /// What one protocol alone asks; its answer runs after the actions
    /// already there.
    fn extra(
        &mut self,
        extra: Self::Extra,
        stream: &mut Stream,
        pending: &mut Pending,
    ) -> impl Future<Output = Actions<Self>> + Send;
}

/// The engine stream's two ends, as a session's loop holds them.
pub(crate) struct Stream {
    pub(crate) input: mpsc::Sender<(std::time::Instant, Input)>,
    pub(crate) events: mpsc::Receiver<Event>,
}

/// One session until it ends: the session's first messages, then, in this
/// order, the engine's events; room in the engine's queue for what the
/// session holds; the drain; the client's next message, read only while the
/// queue has room and the session is not closing; and the idle timer, which
/// runs only while the client is read.
pub(crate) async fn drive<P, T>(mut transport: T, live: Live, stream: engine::Session, mut p: P)
where
    P: Protocol,
    T: Transport<In = P::In, Out = P::Out>,
    P::Close: Into<T::Close>,
{
    let state = live.0.clone();
    let mut stream = Stream {
        input: stream.input,
        events: stream.events,
    };
    let mut pending = Pending::default();
    let mut close_all = state.close_all.subscribe();
    let mut draining = false;
    let mut half_closed = false;
    let idle_timeout = p.idle_timeout();
    let idle = tokio::time::sleep(idle_timeout);
    tokio::pin!(idle);
    let mut actions: VecDeque<_> = p.start().into();
    // When the actions being run arose: a window's lag counts from here.
    let mut at = std::time::Instant::now();
    loop {
        while let Some(a) = actions.pop_front() {
            match a {
                Action::Send(m) => {
                    if !transport.send(m).await {
                        return;
                    }
                }
                Action::Engine(i) => pending.push(at, i),
                Action::Close(close) => {
                    transport.close(close.into()).await;
                    return;
                }
                Action::Extra(x) => {
                    let more = p.extra(x, &mut stream, &mut pending).await;
                    actions.extend(more);
                }
            }
        }
        let reading = pending.has_room() && !p.closing() && !half_closed;
        actions = tokio::select! {
            biased;
            e = stream.events.recv() => match e {
                Some(e) => p.event(e),
                None => p.lost(),
            },
            permit = stream.input.reserve(), if !pending.is_empty() => {
                match permit {
                    Ok(permit) => permit.send(pending.pop().expect("pending")),
                    Err(_) => pending.clear(),
                }
                Vec::new()
            }
            changed = close_all.changed(), if !draining => {
                draining = true;
                if changed.is_ok() && *close_all.borrow() { p.drain() } else { Vec::new() }
            }
            m = transport.next(), if reading => match m {
                Incoming::Message(m) => {
                    let (active, out) = p.message(m);
                    if active {
                        idle.as_mut().reset(Instant::now() + idle_timeout);
                    }
                    out
                }
                Incoming::Ping => {
                    if p.ping_is_activity() {
                        idle.as_mut().reset(Instant::now() + idle_timeout);
                    }
                    Vec::new()
                }
                Incoming::HalfClose => {
                    half_closed = true;
                    p.half_close()
                }
                Incoming::Gone => return,
            },
            () = &mut idle, if reading => p.idle(),
        }
        .into();
        at = std::time::Instant::now();
    }
}

/// A WebSocket frame for a session.
#[derive(Debug)]
pub(crate) enum Frame {
    Text(axum::extract::ws::Utf8Bytes),
    Binary(axum::body::Bytes),
}

/// A WebSocket (Deepgram, Flux, OpenAI Realtime): its text and binary frames
/// and pings in, text frames and a close out. A pong is nothing to the
/// session; a close frame or an error is the client gone.
pub(crate) struct Ws<S>(pub(crate) S);

impl<S> Transport for Ws<S>
where
    S: futures_util::Stream<Item = Result<axum::extract::ws::Message, axum::Error>>
        + futures_util::Sink<axum::extract::ws::Message, Error = axum::Error>
        + Unpin
        + Send,
{
    type In = Frame;
    type Out = String;
    type Close = Option<voxasr_protocol::WsClose>;

    async fn next(&mut self) -> Incoming<Frame> {
        use axum::extract::ws::Message;
        use futures_util::StreamExt;
        loop {
            return match self.0.next().await {
                Some(Ok(Message::Text(t))) => Incoming::Message(Frame::Text(t)),
                Some(Ok(Message::Binary(b))) => Incoming::Message(Frame::Binary(b)),
                Some(Ok(Message::Ping(_))) => Incoming::Ping,
                Some(Ok(Message::Pong(_))) => continue,
                Some(Ok(Message::Close(_)) | Err(_)) | None => Incoming::Gone,
            };
        }
    }

    async fn send(&mut self, m: String) -> bool {
        use futures_util::SinkExt;
        self.0
            .send(axum::extract::ws::Message::Text(m.into()))
            .await
            .is_ok()
    }

    async fn close(&mut self, close: Self::Close) {
        use futures_util::SinkExt;
        let frame = close.map(|c| axum::extract::ws::CloseFrame {
            code: c.code,
            reason: c.reason.into(),
        });
        let _ = self.0.send(axum::extract::ws::Message::Close(frame)).await;
    }
}
