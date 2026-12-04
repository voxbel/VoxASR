//! `/v1/listen`: the upgrade's checks, then one task per socket between the
//! client, its protocol session and its engine stream.

use std::sync::Arc;

use axum::extract::ws::{Message, WebSocketUpgrade};
use axum::extract::{RawQuery, State as Extract};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::{Sink, Stream};
use voxasr_engine::engine;
use voxasr_protocol::deepgram::wire::{self, Refusal as Body};
use voxasr_protocol::deepgram::{Params, Session, Setup};
use voxasr_protocol::{Never, WsClose};

use crate::connect::{self, Ask, Refused};
use crate::drive::{Actions, Frame, Protocol, Stream as DriveStream, Ws, drive};
use crate::pending::Pending;
use crate::{Live, State};

/// Audio frames are tens of milliseconds; this bounds what one socket holds.
pub(crate) const MAX_MESSAGE: usize = 4 << 20;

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
    let bad = |e: voxasr_protocol::deepgram::ParamError| {
        s.metrics.refused("bad_request");
        refuse(StatusCode::BAD_REQUEST, "Bad Request", e.0, &request_id)
    };
    let params = match Params::parse(query.as_deref().unwrap_or("")) {
        Ok(p) => p,
        Err(e) => return bad(e),
    };
    let serving = match connect::warmth(&s) {
        Ok(serving) => serving,
        Err(r) => return refusal(&r, &request_id),
    };
    // The release's lookaheads are known once it is read: after the warmth.
    let asked = match params.lookahead_ms(&serving.served) {
        Ok(asked) => asked,
        Err(e) => return bad(e),
    };
    let prompt = match params.prompt(serving.prompts.as_deref()) {
        Ok(prompt) => prompt,
        Err(e) => return bad(e),
    };
    let lookahead = match connect::lookahead(&s, serving, asked) {
        Ok(lookahead) => lookahead,
        Err(r) => return refusal(&r, &request_id),
    };
    let ask = Ask {
        endpointing_ms: params.endpointing_ms,
        word_hold: true,
        prompt,
        ..Ask::default()
    };
    let (stream, live) = match connect::admit(&s, serving, lookahead, ask, "deepgram") {
        Ok(admitted) => admitted,
        Err(r) => return refusal(&r, &request_id),
    };
    let setup = Arc::new(Setup {
        model: crate::model(&serving.package, lookahead.ms),
        text: lookahead.text.clone(),
        timeline: lookahead.timeline,
        segment_s: serving.segment_s,
    });
    let created = rfc3339_millis(std::time::SystemTime::now());
    let session = Session::new(setup, params, request_id.clone(), created);
    let mut response = ws
        .protocols(["token"])
        .max_message_size(MAX_MESSAGE)
        .max_frame_size(MAX_MESSAGE)
        .on_upgrade(move |socket| run(socket, live, stream, session));
    response
        .headers_mut()
        .insert("dg-request-id", header_value(&request_id));
    response
}

/// A connect's refusal as Deepgram answers it.
pub(crate) fn refusal(r: &Refused, request_id: &str) -> Response {
    let (status, code) = match r {
        Refused::Unauthorized => (StatusCode::UNAUTHORIZED, "INVALID_AUTH"),
        Refused::NotLoaded { .. } => (StatusCode::BAD_REQUEST, "Bad Request"),
        Refused::WarmingUp | Refused::Admission(_) => {
            (StatusCode::SERVICE_UNAVAILABLE, "SERVICE_UNAVAILABLE")
        }
    };
    refuse(status, code, r.to_string(), request_id)
}

/// `t` as RFC 3339 in UTC to the millisecond, `1970-01-01T00:00:00.000Z`,
/// any sub-millisecond time cut off; an instant before the epoch reads as
/// the epoch.
pub(crate) fn rfc3339_millis(t: std::time::SystemTime) -> String {
    let since = t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let secs = since.as_secs();
    let (days, rest) = (secs / 86_400, secs % 86_400);
    let (year, month, day) = civil(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60,
        since.subsec_millis()
    )
}

/// The proleptic Gregorian date `days` after 1970-01-01: Howard Hinnant's
/// civil_from_days (http://howardhinnant.github.io/date_algorithms.html),
/// for days at or after the epoch.
fn civil(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    (year, month, day)
}

/// `Authorization: Token <key>` or `Bearer <key>`, or the key after `token`
/// in `Sec-WebSocket-Protocol`.
pub(crate) fn key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let (scheme, key) = auth.split_once(' ')?;
        return ["token", "bearer"]
            .contains(&scheme.to_ascii_lowercase().as_str())
            .then(|| key.trim());
    }
    let protocols = headers.get(header::SEC_WEBSOCKET_PROTOCOL)?.to_str().ok()?;
    let mut it = protocols.split(',').map(str::trim);
    (it.next()? == "token").then(|| it.next()).flatten()
}

pub(crate) fn refuse(
    status: StatusCode,
    code: &'static str,
    message: String,
    request_id: &str,
) -> Response {
    let body = wire::json(&Body {
        err_code: code,
        err_msg: message.clone(),
        request_id: request_id.to_owned(),
    });
    (
        status,
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            ),
            (
                header::HeaderName::from_static("dg-error"),
                header_value(&message),
            ),
            (
                header::HeaderName::from_static("dg-request-id"),
                header_value(request_id),
            ),
        ],
        body,
    )
        .into_response()
}

pub(crate) fn header_value(s: &str) -> HeaderValue {
    HeaderValue::from_str(s).unwrap_or_else(|_| HeaderValue::from_static("invalid header text"))
}

/// One session's socket, its engine stream and its protocol session, until
/// the socket closes.
pub(crate) async fn run<S>(socket: S, live: Live, stream: engine::Session, dg: Session)
where
    S: Stream<Item = Result<Message, axum::Error>>
        + Sink<Message, Error = axum::Error>
        + Unpin
        + Send,
{
    let idle_timeout = live.0.idle_timeout;
    drive(
        Ws(socket),
        live,
        stream,
        Listen {
            session: dg,
            idle_timeout,
        },
    )
    .await;
}

/// `/v1/listen`'s hooks: its audio and text frames are activity; its idle
/// timeout closes 1011 with `NET-0001` and the drain finishes as a close.
struct Listen {
    session: Session,
    idle_timeout: std::time::Duration,
}

impl Protocol for Listen {
    type In = Frame;
    type Out = String;
    type Close = WsClose;
    type Extra = Never;

    fn start(&mut self) -> Actions<Self> {
        Vec::new()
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
    fn closing(&self) -> bool {
        self.session.closing()
    }
    async fn extra(&mut self, never: Never, _: &mut DriveStream, _: &mut Pending) -> Actions<Self> {
        match never {}
    }
}
