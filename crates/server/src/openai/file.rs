//! `POST /v1/audio/transcriptions`: the upload's
//! checks, then the file as one background stream in the largest loaded
//! lookahead, answered whole or as server-sent events.

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State as Extract;
use axum::extract::multipart::{Multipart, MultipartError, MultipartRejection};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use voxasr_protocol::openai::file::{self as wire, Request};

use super::{error, key, refusal, refuse};
use crate::State;
use crate::connect::{self, Refused};
use crate::file::{self, End, Feed, Run, Step, closed};

/// Non-file fields a body may carry beyond its file: a bound on the upload
/// as a whole, which the file's own limit leaves open.
pub(crate) const FIELDS_BYTES: usize = 1 << 20;

pub(crate) async fn transcriptions(
    Extract(s): Extract<Arc<State>>,
    headers: HeaderMap,
    multipart: Result<Multipart, MultipartRejection>,
) -> Response {
    if let Err(r) = connect::key(&s, key(&headers)) {
        return file_refusal(&r);
    }
    let serving = match connect::warmth(&s) {
        Ok(serving) => serving,
        Err(r) => return file_refusal(&r),
    };
    let mut multipart = match multipart {
        Ok(m) => m,
        Err(e) => return bad_request(&s, None, e.body_text()),
    };
    // Admitted before the upload, so uploads in memory are bounded by
    // --max-streams and a full server refuses before the body is sent.
    let (opened, lookahead) = match file::admit(&s, serving, "file") {
        Ok(admitted) => admitted,
        Err(r) => return file_refusal(&r),
    };
    let setup = wire::Setup {
        text: lookahead.text.clone(),
        timeline: lookahead.timeline,
        floor_ms: lookahead.floor_ms,
    };
    let mut close_all = s.close_all.subscribe();
    let uploaded = tokio::select! {
        u = upload(&s, &mut multipart) => u,
        () = closed(&mut close_all) => Err(response(&End::Shutdown)),
    };
    let (request, file, kind) = match uploaded {
        Ok(u) => u,
        Err(response) => return response,
    };
    let Some(file) = file else {
        return bad_request(&s, Some("file"), "the request has no file".into());
    };
    let sound = match voxasr_audio::file::sound(&file, kind.as_deref()) {
        Ok(sound) => sound,
        Err(e) => return bad_request(&s, Some("file"), e.0),
    };
    let feed = match Feed::new(sound.encoding, sound.rate, file.slice_ref(sound.bytes)) {
        Ok(feed) => feed,
        Err(e) => return bad_request(&s, Some("file"), e.to_string()),
    };
    let language = match request.language(serving.prompts.as_deref(), serving.prompt) {
        Ok(language) => language,
        Err(e) => return bad_request(&s, Some(&e.param), e.message),
    };
    let duration_s = feed.seconds();
    let run = opened.run(feed, close_all, language.prompt);
    if request.stream {
        return sse(run);
    }
    let mut run = run;
    loop {
        match run.next().await {
            Step::Delta(_) => {}
            Step::Done(done) => {
                let (kind, body) = setup.body(
                    &request,
                    &wire::Heard {
                        tokens: &done.tokens,
                        text: &done.text,
                        language: done.language.as_deref(),
                        prompt: done.prompt,
                    },
                    duration_s,
                    &language,
                );
                return (
                    [(header::CONTENT_TYPE, HeaderValue::from_static(kind))],
                    body,
                )
                    .into_response();
            }
            Step::End(end) => return response(&end),
        }
    }
}

/// The request's fields, its file and the file part's type, the file
/// refused once it passes the limit, before the rest arrives, and the
/// upload refused once it sends nothing for the idle timeout.
async fn upload(
    s: &State,
    multipart: &mut Multipart,
) -> Result<(Request, Option<Bytes>, Option<String>), Response> {
    let mut request = Request::default();
    let (mut file, mut kind) = (None, None);
    while let Some(mut field) = within(s, multipart.next_field()).await? {
        let name = field.name().unwrap_or_default().to_owned();
        if name == "file" {
            kind = field.content_type().map(str::to_owned);
            let mut bytes = Vec::new();
            while let Some(chunk) = within(s, field.chunk()).await? {
                if bytes.len() + chunk.len() > s.max_file_bytes {
                    s.metrics.refused("too_large");
                    return Err(refuse(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "invalid_request_error",
                        "file_too_large",
                        format!(
                            "the file is larger than this server's limit of {} bytes",
                            s.max_file_bytes
                        ),
                    ));
                }
                bytes.extend_from_slice(&chunk);
            }
            file = Some(Bytes::from(bytes));
        } else {
            let value = within(s, field.text()).await?;
            if let Err(e) = request.field(&name, &value) {
                return Err(bad_request(s, Some(&e.param), e.message));
            }
        }
    }
    Ok((request, file, kind))
}

/// One read of the upload, refused if it stalls for the idle timeout.
async fn within<T>(
    s: &State,
    read: impl Future<Output = Result<T, MultipartError>>,
) -> Result<T, Response> {
    match tokio::time::timeout(s.idle_timeout, read).await {
        Ok(read) => read.map_err(|e| multipart_error(s, &e)),
        Err(_) => {
            s.metrics.refused("upload_stalled");
            Err(refuse(
                StatusCode::REQUEST_TIMEOUT,
                "invalid_request_error",
                "timeout",
                format!(
                    "the upload sent nothing for {} ms",
                    s.idle_timeout.as_millis()
                ),
            ))
        }
    }
}

fn multipart_error(s: &State, e: &MultipartError) -> Response {
    if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
        s.metrics.refused("too_large");
        return refuse(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "request_too_large",
            e.body_text(),
        );
    }
    bad_request(s, None, e.body_text())
}

fn bad_request(s: &State, param: Option<&str>, message: String) -> Response {
    s.metrics.refused("bad_request");
    error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_value",
        message,
        param,
    )
}

/// A connect's refusal for a file: a 503 says when to try again.
pub(crate) fn file_refusal(r: &Refused) -> Response {
    match r {
        Refused::Unauthorized => refusal(r),
        _ => retry(refusal(r)),
    }
}

/// OpenAI's SDK and LiveKit retry a 503 after `Retry-After`.
fn retry(mut r: Response) -> Response {
    r.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    r
}

/// A file's end as OpenAI answers it.
fn response(end: &End) -> Response {
    match end {
        End::Shutdown => retry(refuse(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "unavailable",
            end.message(),
        )),
        End::Failed(_) => refuse(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "server_error",
            end.message(),
        ),
    }
}

/// `stream=true`: each delta as it comes, then the text and `[DONE]`; a
/// failure after the first block is an `error` block.
fn sse(run: Run) -> Response {
    let blocks = futures_util::stream::unfold(Some(run), |run| async move {
        let mut run = run?;
        let block = match run.next().await {
            Step::Delta(d) => return Some((Ok::<_, Infallible>(wire::delta(&d)), Some(run))),
            Step::Done(done) => format!("{}{}", wire::done(&done.text), wire::DONE),
            Step::End(end) => wire::stream_error(&end.message()),
        };
        Some((Ok(block), None))
    });
    (
        [
            (
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        Body::from_stream(blocks),
    )
        .into_response()
}
