//! `/v1/realtime?intent=transcription`: the upgrade's checks, then one task per
//! socket between the client, its protocol session and its engine stream. File
//! transcription is in `file`.

pub(crate) mod file;

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::{RawQuery, State as Extract};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::{Sink, Stream};
use serde_json::json;
use voxasr_engine::engine;
use voxasr_protocol::WsClose;
use voxasr_protocol::openai::{Config, Connect, Extra, Session, Setup};

use crate::connect::{self, Ask, Refused};
use crate::drive::{Actions, Frame, Protocol, Stream as DriveStream, Ws, drive};
use crate::pending::Pending;
use crate::{Live, Lookahead, Serving, State};

/// Base64 audio frames are tens of milliseconds; this bounds what one socket holds.
const MAX_MESSAGE: usize = 4 << 20;

/// The subprotocol a browser client offers its key in (OpenAI's WebSocket guide).
const KEY_PROTOCOL: &str = "openai-insecure-api-key.";

pub(crate) async fn realtime(
    Extract(s): Extract<Arc<State>>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if let Err(r) = connect::key(&s, key(&headers)) {
        return refusal(&r);
    }
    let bad = |e: voxasr_protocol::deepgram::ParamError| {
        s.metrics.refused("bad_request");
        refuse(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            e.0,
        )
    };
    let connect = match Connect::parse(query.as_deref().unwrap_or("")) {
        Ok(c) => c,
        Err(e) => return bad(e),
    };
    let serving = match connect::warmth(&s) {
        Ok(serving) => serving,
        Err(r) => return refusal(&r),
    };
    // The release's lookaheads are known once it is read: after the warmth.
    let asked = match connect.lookahead_ms(&serving.served) {
        Ok(asked) => asked,
        Err(e) => return bad(e),
    };
    let lookahead = match connect::lookahead(&s, serving, asked) {
        Ok(lookahead) => lookahead,
        Err(r) => return refusal(&r),
    };
    let session = Session::new(
        setup(serving, lookahead),
        Config::for_model(connect.model),
        uuid::Uuid::new_v4().simple().to_string(),
    );
    let ask = Ask {
        endpointing_ms: session.stop_ms(),
        word_hold: true,
        ..Ask::default()
    };
    let (stream, live) = match connect::admit(&s, serving, lookahead, ask, "realtime") {
        Ok(admitted) => admitted,
        Err(r) => return refusal(&r),
    };
    ws.protocols(["realtime"])
        .max_message_size(MAX_MESSAGE)
        .max_frame_size(MAX_MESSAGE)
        .on_upgrade(move |socket| run(socket, live, stream, session))
}

/// A connect's refusal as OpenAI answers it.
pub(crate) fn refusal(r: &Refused) -> Response {
    let (status, kind, code) = match r {
        Refused::Unauthorized => (
            StatusCode::UNAUTHORIZED,
            "invalid_request_error",
            "invalid_api_key",
        ),
        Refused::NotLoaded { .. } => (
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
        ),
        Refused::WarmingUp | Refused::Admission(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "unavailable",
        ),
    };
    refuse(status, kind, code, r.to_string())
}

fn setup(serving: &Serving, lookahead: &Lookahead) -> Arc<Setup> {
    Arc::new(Setup {
        lookahead_ms: lookahead.ms,
        lookaheads: serving.served.clone(),
        floor_ms: lookahead.floor_ms,
        text: lookahead.text.clone(),
        timeline: lookahead.timeline,
        prompts: serving.prompts.clone(),
    })
}

/// `Authorization: Bearer <key>`, or the key in an `openai-insecure-api-key.`
/// subprotocol.
pub(crate) fn key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let (scheme, key) = auth.split_once(' ')?;
        return scheme.eq_ignore_ascii_case("bearer").then(|| key.trim());
    }
    let protocols = headers.get(header::SEC_WEBSOCKET_PROTOCOL)?.to_str().ok()?;
    protocols
        .split(',')
        .map(str::trim)
        .find_map(|p| p.strip_prefix(KEY_PROTOCOL))
}

pub(crate) fn refuse(status: StatusCode, kind: &str, code: &str, message: String) -> Response {
    error(status, kind, code, message, None)
}

/// OpenAI's error body.
pub(crate) fn error(
    status: StatusCode,
    kind: &str,
    code: &str,
    message: String,
    param: Option<&str>,
) -> Response {
    let body = json!({"error": {"type": kind, "code": code, "message": message, "param": param}});
    (
        status,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        )],
        body.to_string(),
    )
        .into_response()
}

/// One Realtime session's socket, its engine stream and its protocol
/// session, until the socket closes.
pub(crate) async fn run<S>(socket: S, live: Live, stream: engine::Session, session: Session)
where
    S: Stream<Item = Result<Message, axum::Error>>
        + Sink<Message, Error = axum::Error>
        + Unpin
        + Send,
{
    let state = live.0.clone();
    drive(Ws(socket), live, stream, Realtime { session, state }).await;
}

/// Realtime's hooks: its first message is `session.created`; text frames
/// are activity, and binary frames are counted and dropped, not activity;
/// its idle timeout finishes as a close does; its extras reopen the stream
/// in another lookahead group and count an update that named one once
/// audio was in.
struct Realtime {
    session: Session,
    state: Arc<State>,
}

impl Protocol for Realtime {
    type In = Frame;
    type Out = String;
    type Close = WsClose;
    type Extra = Extra;

    fn start(&mut self) -> Actions<Self> {
        self.session.start()
    }
    fn event(&mut self, event: engine::Event) -> Actions<Self> {
        self.session.event(event)
    }
    fn lost(&mut self) -> Actions<Self> {
        self.session.lost()
    }
    fn drain(&mut self) -> Actions<Self> {
        self.session.close()
    }
    fn idle(&mut self) -> Actions<Self> {
        self.session.idle()
    }
    fn idle_timeout(&self) -> std::time::Duration {
        self.state.idle_timeout
    }
    fn half_close(&mut self) -> Actions<Self> {
        Vec::new()
    }
    fn message(&mut self, m: Frame) -> (bool, Actions<Self>) {
        match m {
            Frame::Text(t) => (true, self.session.text(&t)),
            // OpenAI's protocol is text only; Pipecat's optional keepalive
            // sends raw PCM, which is not audio for the session.
            Frame::Binary(_) => {
                self.state.metrics.binary_frame();
                (false, Vec::new())
            }
        }
    }
    fn closing(&self) -> bool {
        self.session.closing()
    }
    async fn extra(
        &mut self,
        extra: Extra,
        stream: &mut DriveStream,
        pending: &mut Pending,
    ) -> Actions<Self> {
        match extra {
            Extra::Reopen { lookahead_ms } => {
                let state = &self.state;
                let found = state
                    .serving
                    .get()
                    .and_then(|s| s.lookaheads.get(&lookahead_ms).map(|l| (s, l)));
                let Some((serving, lookahead)) = found else {
                    return self.session.reopen_refused(format!(
                        "the {lookahead_ms} ms lookahead is not loaded here"
                    ));
                };
                let setup = setup(serving, lookahead);
                // The stream left behind holds its slot until it is dropped.
                let (closed, _) = tokio::sync::mpsc::channel(1);
                drop(std::mem::replace(&mut stream.input, closed));
                pending.clear();
                let endpointing_ms = self.session.stop_ms_at(setup.floor_ms);
                let prompt = self.session.prompt();
                match connect::reopen(state, serving, lookahead, endpointing_ms, prompt).await {
                    Ok(next) => {
                        stream.input = next.input;
                        stream.events = next.events;
                        self.session.reopened(setup)
                    }
                    Err(r) => self.session.reopen_refused(r.to_string()),
                }
            }
            Extra::IgnoredLookahead { asked_ms } => {
                tracing::info!(
                    asked_ms,
                    kept_ms = self.session.lookahead_ms(),
                    "a Realtime update named another lookahead once audio was in"
                );
                self.state.metrics.ignored_lookahead();
                Vec::new()
            }
        }
    }
}
