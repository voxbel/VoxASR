//! `/v2/listen`: the upgrade's checks, then one task per socket between the
//! client, its turn session and its engine stream.

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::{RawQuery, State as Extract};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use futures_util::{Sink, Stream};
use voxasr_engine::engine;
use voxasr_protocol::flux::{Params, Session, Setup};
use voxasr_protocol::{Never, WsClose};

use crate::connect::{self, Ask};
use crate::deepgram::{MAX_MESSAGE, header_value, key, refusal, refuse};
use crate::drive::{Actions, Frame, Protocol, Stream as DriveStream, Ws, drive};
use crate::pending::Pending;
use crate::{Live, State};

pub(crate) async fn listen(
    Extract(s): Extract<Arc<State>>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    let request_id = uuid::Uuid::new_v4().to_string();
    if let Err(r) = connect::key(&s, key(&headers)) {
        return refusal(&r, &request_id);
    }
    let params = match Params::parse(query.as_deref().unwrap_or("")) {
        Ok(p) => p,
        Err(e) => {
            s.metrics.refused("bad_request");
            return refuse(StatusCode::BAD_REQUEST, "Bad Request", e.0, &request_id);
        }
    };
    if s.turns.vad.is_none() {
        s.metrics.refused("unavailable");
        return refuse(
            StatusCode::SERVICE_UNAVAILABLE,
            "SERVICE_UNAVAILABLE",
            "this server has no voice detector for /v2's pause: start it with --turn-vad".into(),
            &request_id,
        );
    }
    let serving = match connect::warmth(&s) {
        Ok(serving) => serving,
        Err(r) => return refusal(&r, &request_id),
    };
    let lookahead = match connect::lookahead(&s, serving, None) {
        Ok(lookahead) => lookahead,
        Err(r) => return refusal(&r, &request_id),
    };
    if params.isolate && !serving.handle.isolating() {
        s.metrics.refused("bad_request");
        return refuse(
            StatusCode::BAD_REQUEST,
            "Bad Request",
            "isolate=true needs a running isolator: start the server with --isolator-streams"
                .into(),
            &request_id,
        );
    }
    let ask = Ask {
        turn_audio: true,
        isolate: params.isolate,
        ..Ask::default()
    };
    let (stream, live) = match connect::admit(&s, serving, lookahead, ask, "flux") {
        Ok(admitted) => admitted,
        Err(r) => return refusal(&r, &request_id),
    };
    tracing::debug!(request_id = %request_id, stream = stream.id, "/v2 stream opened");
    let setup = Arc::new(Setup {
        text: lookahead.text.clone(),
        timeline: lookahead.timeline,
        pause_ms: u32::try_from(s.turns.pause.as_millis()).unwrap_or(u32::MAX),
        rescore_ms: u32::try_from(s.turns.rescore.as_millis()).unwrap_or(u32::MAX),
    });
    let isolated = stream.isolated;
    let mut session = Session::new(setup, params, request_id.clone());
    if let Some(voice) = &stream.voice {
        session = session.with_voice(Arc::clone(voice));
    }
    let mut response = ws
        .protocols(["token"])
        .max_message_size(MAX_MESSAGE)
        .max_frame_size(MAX_MESSAGE)
        .on_upgrade(move |socket| run(socket, live, stream, session));
    response
        .headers_mut()
        .insert("dg-request-id", header_value(&request_id));
    if isolated {
        response
            .headers_mut()
            .insert("voxasr-isolate", HeaderValue::from_static("on"));
    }
    response
}

/// One `/v2/listen` session's socket, its engine stream and its protocol
/// session, until the socket closes.
pub(crate) async fn run<S>(socket: S, live: Live, stream: engine::Session, flux: Session)
where
    S: Stream<Item = Result<Message, axum::Error>>
        + Sink<Message, Error = axum::Error>
        + Unpin
        + Send,
{
    let idle_timeout = live.0.turns.idle_timeout;
    drive(
        Ws(socket),
        live,
        stream,
        Flux {
            session: flux,
            idle_timeout,
        },
    )
    .await;
}

/// `/v2/listen`'s hooks: its first message is `Connected`; pings are
/// activity too, as Flux has no `KeepAlive`; its own idle timeout closes
/// 1011 with `NET-0001`.
struct Flux {
    session: Session,
    idle_timeout: std::time::Duration,
}

impl Protocol for Flux {
    type In = Frame;
    type Out = String;
    type Close = Option<WsClose>;
    type Extra = Never;

    fn start(&mut self) -> Actions<Self> {
        self.session.connected()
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
        self.idle_timeout
    }
    fn half_close(&mut self) -> Actions<Self> {
        Vec::new()
    }
    fn message(&mut self, m: Frame) -> (bool, Actions<Self>) {
        match m {
            Frame::Binary(b) => (true, self.session.audio(&b)),
            Frame::Text(t) => (true, self.session.text(&t)),
        }
    }
    fn ping_is_activity(&self) -> bool {
        true
    }
    fn closing(&self) -> bool {
        self.session.closing()
    }
    async fn extra(&mut self, never: Never, _: &mut DriveStream, _: &mut Pending) -> Actions<Self> {
        match never {}
    }
}
