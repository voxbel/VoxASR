//! NVIDIA Riva's gRPC speech recognition on its own port: the request's checks,
//! then one task per stream between the client, its protocol session and its
//! engine stream.

use std::pin::Pin;
use std::sync::Arc;

use futures_util::{Stream, StreamExt};
use tokio::sync::mpsc;
use tonic::metadata::MetadataMap;
use tonic::{Request, Response, Status, Streaming};
use voxasr_engine::admission::Refusal;
use voxasr_engine::engine;
use voxasr_protocol::Never;
use voxasr_protocol::riva::{
    Ending, LANGUAGE, Languages, NOT_FIRST, Params, Session, Setup, UNSET_STOP_MS, recognized,
};
use voxasr_riva::asr::riva_speech_recognition_config_response::Config;
use voxasr_riva::asr::riva_speech_recognition_server::RivaSpeechRecognition;
use voxasr_riva::asr::streaming_recognize_request::StreamingRequest;
use voxasr_riva::asr::{
    RecognizeRequest, RecognizeResponse, RivaSpeechRecognitionConfigRequest,
    RivaSpeechRecognitionConfigResponse, StreamingRecognizeRequest, StreamingRecognizeResponse,
};

use crate::connect::{self, Ask, Refused};
use crate::drive::{Actions, Incoming, Protocol, Stream as DriveStream, Transport, drive};
use crate::file::{self, End, Feed, Step};
use crate::pending::Pending;
use crate::{Live, Lookahead, Serving, State};

pub(crate) struct Riva(pub(crate) Arc<State>);

type Answers = Pin<Box<dyn Stream<Item = Result<StreamingRecognizeResponse, Status>> + Send>>;

impl Riva {
    /// The checks every call makes first: its key, then the warmth.
    fn serving(&self, metadata: &MetadataMap) -> Result<&Serving, Status> {
        connect::key(&self.0, key(metadata)).map_err(|r| refusal(&r))?;
        connect::warmth(&self.0).map_err(|r| refusal(&r))
    }

    fn invalid(&self, why: impl std::fmt::Display) -> Status {
        self.0.metrics.refused("bad_request");
        Status::invalid_argument(why.to_string())
    }
}

/// `authorization: Bearer <key>`, as NVIDIA's hosted API takes it.
fn key(metadata: &MetadataMap) -> Option<&str> {
    let auth = metadata.get("authorization")?.to_str().ok()?;
    let (scheme, key) = auth.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| key.trim())
}

/// A connect's refusal as a Riva status: a draining server is unavailable,
/// a full one out of room.
pub(crate) fn refusal(r: &Refused) -> Status {
    match r {
        Refused::Unauthorized => Status::unauthenticated(r.to_string()),
        Refused::WarmingUp | Refused::Admission(Refusal::Draining | Refusal::Stopped) => {
            Status::unavailable(r.to_string())
        }
        Refused::NotLoaded { asked_ms, loaded } => {
            let loaded: Vec<String> = loaded.iter().map(|ms| format!("voxasr-{ms}")).collect();
            Status::invalid_argument(format!(
                "model: the {asked_ms} ms lookahead is not loaded here; this server runs {}",
                loaded.join(", ")
            ))
        }
        Refused::Admission(_) => Status::resource_exhausted(r.to_string()),
    }
}

/// What a request's language_code is looked up against.
fn languages(serving: &Serving) -> Languages<'_> {
    Languages {
        prompts: serving.prompts.as_deref(),
    }
}

fn setup(lookahead: &Lookahead) -> Arc<Setup> {
    Arc::new(Setup {
        text: lookahead.text.clone(),
        timeline: lookahead.timeline,
    })
}

fn not_first() -> Status {
    Status::invalid_argument(NOT_FIRST)
}

#[tonic::async_trait]
impl RivaSpeechRecognition for Riva {
    /// A whole file in one request, run as OpenAI's file is: in the largest
    /// loaded lookahead, endpointing off, one result.
    async fn recognize(
        &self,
        request: Request<RecognizeRequest>,
    ) -> Result<Response<RecognizeResponse>, Status> {
        let serving = self.serving(request.metadata())?;
        let request = request.into_inner();
        let config = request.config.unwrap_or_default();
        let params = Params::recognize(&config, &serving.served, languages(serving))
            .map_err(|e| self.invalid(e))?;
        let file = request.audio;
        // A WAV's RIFF header wins over the config.
        let (encoding, rate, at) = if file.starts_with(b"RIFF") {
            let sound = voxasr_audio::file::sound(&file, None)
                .map_err(|e| self.invalid(format!("audio: {e}")))?;
            let at = sound.bytes.as_ptr() as usize - file.as_ptr() as usize;
            (sound.encoding, sound.rate, at..at + sound.bytes.len())
        } else {
            let (encoding, rate) = params.audio.ok_or_else(|| {
                self.invalid("sample_rate_hertz: is required for raw audio, which cannot give its own rate; a WAV file's header gives it")
            })?;
            (encoding, rate, 0..file.len())
        };
        let (opened, lookahead) = file::admit(&self.0, serving, "riva").map_err(|r| refusal(&r))?;
        let setup = setup(lookahead);
        let feed = Feed::new(encoding, rate, axum::body::Bytes::from(file).slice(at))
            .map_err(|e| self.invalid(format!("audio: {e}")))?;
        let duration_s = feed.seconds();
        let mut run = opened.run(feed, self.0.close_all.subscribe(), params.prompt);
        loop {
            match run.next().await {
                Step::Delta(_) => {}
                Step::Done(done) => {
                    return Ok(Response::new(recognized(
                        &setup,
                        &params,
                        &done.tokens,
                        duration_s,
                        request.id,
                        done.language.as_deref(),
                        done.prompt,
                    )));
                }
                Step::End(end @ End::Shutdown) => return Err(Status::unavailable(end.message())),
                Step::End(end) => return Err(Status::internal(end.message())),
            }
        }
    }

    type StreamingRecognizeStream = Answers;

    async fn streaming_recognize(
        &self,
        request: Request<Streaming<StreamingRecognizeRequest>>,
    ) -> Result<Response<Answers>, Status> {
        let serving = self.serving(request.metadata())?;
        let mut requests = request.into_inner();
        let first = match requests.next().await {
            Some(m) => m?,
            None => {
                return Err(self.invalid("streaming_config: the stream ended before its config"));
            }
        };
        let Some(StreamingRequest::StreamingConfig(config)) = &first.streaming_request else {
            self.0.metrics.refused("bad_request");
            return Err(not_first());
        };
        let params = Params::streaming(config, &serving.served, languages(serving))
            .map_err(|e| self.invalid(e))?;
        let lookahead =
            connect::lookahead(&self.0, serving, params.lookahead_ms).map_err(|r| refusal(&r))?;
        let ask = Ask {
            endpointing_ms: Some(params.stop_ms.unwrap_or(UNSET_STOP_MS)),
            word_hold: true,
            prompt: params.prompt,
            ..Ask::default()
        };
        let (stream, live) =
            connect::admit(&self.0, serving, lookahead, ask, "riva").map_err(|r| refusal(&r))?;
        let session = Session::new(setup(lookahead), &params, first.id);
        let (out, answers) = mpsc::channel(32);
        tokio::spawn(run(requests, live, stream, session, out));
        let answers =
            futures_util::stream::unfold(
                answers,
                |mut a| async move { a.recv().await.map(|m| (m, a)) },
            );
        Ok(Response::new(Box::pin(answers)))
    }

    async fn get_riva_speech_recognition_config(
        &self,
        request: Request<RivaSpeechRecognitionConfigRequest>,
    ) -> Result<Response<RivaSpeechRecognitionConfigResponse>, Status> {
        let serving = self.serving(request.metadata())?;
        // A release's full locales, `de-DE` and not `de` or `auto`; the
        // English release's one.
        let locales: Vec<&str> = match &serving.prompts {
            Some(p) => p
                .dictionary
                .iter()
                .map(|(k, _)| k.as_str())
                .filter(|k| {
                    k.split_once('-')
                        .is_some_and(|(l, r)| !l.is_empty() && !r.is_empty())
                })
                .collect(),
            None => vec![LANGUAGE],
        };
        let model_config = serving
            .lookaheads
            .keys()
            .flat_map(|ms| {
                locales.iter().map(move |locale| Config {
                    model_name: format!("voxasr-{ms}"),
                    parameters: [
                        ("language_code".to_owned(), (*locale).to_owned()),
                        ("lookahead_ms".to_owned(), ms.to_string()),
                        ("type".to_owned(), "online".to_owned()),
                    ]
                    .into(),
                })
            })
            .collect();
        Ok(Response::new(RivaSpeechRecognitionConfigResponse {
            model_config,
        }))
    }
}

/// One stream's requests, its engine stream and its protocol session, until
/// the stream ends.
pub(crate) async fn run<R>(
    requests: R,
    live: Live,
    stream: engine::Session,
    session: Session,
    out: mpsc::Sender<Result<StreamingRecognizeResponse, Status>>,
) where
    R: Stream<Item = Result<StreamingRecognizeRequest, Status>> + Unpin + Send,
{
    let idle_timeout = live.0.idle_timeout;
    drive(
        Grpc { requests, out },
        live,
        stream,
        Recognizer {
            session,
            idle_timeout,
        },
    )
    .await;
}

/// A gRPC bidirectional stream: the requests in, the responses and the
/// stream's end out. The client's end of its requests is a half-close.
struct Grpc<R> {
    requests: R,
    out: mpsc::Sender<Result<StreamingRecognizeResponse, Status>>,
}

impl<R> Transport for Grpc<R>
where
    R: Stream<Item = Result<StreamingRecognizeRequest, Status>> + Unpin + Send,
{
    type In = StreamingRecognizeRequest;
    type Out = StreamingRecognizeResponse;
    type Close = Ending;

    async fn next(&mut self) -> Incoming<StreamingRecognizeRequest> {
        match self.requests.next().await {
            Some(Ok(m)) => Incoming::Message(m),
            None => Incoming::HalfClose,
            Some(Err(_)) => Incoming::Gone,
        }
    }

    async fn send(&mut self, r: StreamingRecognizeResponse) -> bool {
        self.out.send(Ok(r)).await.is_ok()
    }

    /// Dropping the sender ends the response stream with OK.
    async fn close(&mut self, end: Ending) {
        let status = match end {
            Ending::Ok => return,
            Ending::Internal(why) => Status::internal(why),
            Ending::InvalidArgument(why) => Status::invalid_argument(why),
        };
        let _ = self.out.send(Err(status)).await;
    }
}

/// Riva's hooks: every request is activity; the idle timeout, the client's
/// half-close and the drain each finish as a close does.
struct Recognizer {
    session: Session,
    idle_timeout: std::time::Duration,
}

impl Protocol for Recognizer {
    type In = StreamingRecognizeRequest;
    type Out = StreamingRecognizeResponse;
    type Close = Ending;
    type Extra = Never;

    fn start(&mut self) -> Actions<Self> {
        Vec::new()
    }
    fn event(&mut self, event: engine::Event) -> Actions<Self> {
        self.session.event(event)
    }
    fn lost(&mut self) -> Actions<Self> {
        self.session.lost("the engine ended the stream")
    }
    fn drain(&mut self) -> Actions<Self> {
        self.session.close()
    }
    fn idle(&mut self) -> Actions<Self> {
        self.session.close()
    }
    fn idle_timeout(&self) -> std::time::Duration {
        self.idle_timeout
    }
    fn half_close(&mut self) -> Actions<Self> {
        self.session.close()
    }
    fn message(&mut self, m: StreamingRecognizeRequest) -> (bool, Actions<Self>) {
        (true, self.session.request(&m))
    }
    fn closing(&self) -> bool {
        self.session.closing()
    }
    async fn extra(&mut self, never: Never, _: &mut DriveStream, _: &mut Pending) -> Actions<Self> {
        match never {}
    }
}
