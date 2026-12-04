// Each test binary that includes this uses part of it.
#![allow(dead_code)]

//! A local Hugging Face, answering as huggingface.co does (recorded with
//! curl on 2026-11-25, without a token): the model API and resolve on one
//! host, 127.0.0.1, and LFS files redirected to a CDN on another, 127.0.0.2.
//! A 403 is huggingface_hub's reading of a token without access
//! (`hf_raise_for_status`), not a recording.

use std::collections::BTreeMap;
use std::path::{Path as FsPath, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Path, RawQuery, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use rustls::pki_types::CertificateDer;
use serde_json::json;
use sha2::{Digest, Sha256};

pub struct File {
    pub bytes: Vec<u8>,
    pub lfs: bool,
    /// What the listing gives instead of the truth.
    pub listed_bytes: Option<u64>,
    pub listed_hash: Option<String>,
}

impl File {
    pub fn plain(bytes: &[u8]) -> Self {
        Self {
            bytes: bytes.to_vec(),
            lfs: false,
            listed_bytes: None,
            listed_hash: None,
        }
    }

    pub fn lfs(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            lfs: true,
            listed_bytes: None,
            listed_hash: None,
        }
    }

    fn sha256(&self) -> String {
        hex(&Sha256::digest(&self.bytes))
    }
}

#[derive(Default)]
pub struct Repo {
    pub branches: BTreeMap<String, String>,
    pub commits: BTreeMap<String, BTreeMap<String, File>>,
    pub gated: bool,
    pub private: bool,
}

#[derive(Debug, Default, Clone)]
pub struct Behaviour {
    /// The CDN's next answer ends after this many bytes, the connection dropped.
    pub cut_after: Option<usize>,
    /// The CDN answers a Range with the whole file.
    pub ignore_range: bool,
    /// The CDN sends 4 KiB this often.
    pub trickle: Option<Duration>,
    /// A file resolve answers 404 EntryNotFound for, though the listing has it.
    pub hide: Option<String>,
    /// The CDN answers a Range with a 206 from this many bytes earlier.
    pub range_early: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Seen {
    pub host: &'static str,
    pub path: String,
    pub range: Option<String>,
    pub authorization: Option<String>,
    /// Body bytes the answer carries, for a file.
    pub sends: usize,
}

struct Shared {
    repos: BTreeMap<String, Repo>,
    blobs: BTreeMap<(String, String, String), String>,
    token: Option<String>,
    behaviour: Mutex<Behaviour>,
    seen: Mutex<Vec<Seen>>,
    sent: AtomicUsize,
    cdn: String,
}

pub struct Hub {
    pub endpoint: String,
    pub cert: CertificateDer<'static>,
    /// The certificate as PEM, for `SSL_CERT_FILE`.
    pub cert_pem: PathBuf,
    shared: Arc<Shared>,
}

impl Hub {
    pub fn seen(&self) -> Vec<Seen> {
        self.shared.seen.lock().unwrap().clone()
    }

    /// LFS body bytes sent by the CDN so far.
    pub fn sent(&self) -> usize {
        self.shared.sent.load(Ordering::SeqCst)
    }

    pub fn behave(&self, b: Behaviour) {
        *self.shared.behaviour.lock().unwrap() = b;
    }
}

/// `repos` by `<owner>/<name>`, private and gated ones opened by `token`,
/// its certificate written to `dir`.
pub async fn serve(
    dir: &FsPath,
    repos: BTreeMap<String, Repo>,
    token: Option<&str>,
    behaviour: Behaviour,
) -> Hub {
    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into(), "127.0.0.2".into()]).unwrap();
    let (c, k) = (dir.join("hub-cert.pem"), dir.join("hub-key.pem"));
    std::fs::write(&c, cert.pem()).unwrap();
    std::fs::write(&k, signing_key.serialize_pem()).unwrap();
    let config = voxasr_server::tls::config(&c, &k).unwrap();
    let mut blobs = BTreeMap::new();
    for (id, repo) in &repos {
        for (commit, files) in &repo.commits {
            for (name, f) in files {
                blobs.insert(
                    (id.clone(), commit.clone(), name.clone()),
                    git_blob(&f.bytes),
                );
            }
        }
    }
    let cdn_tcp = tokio::net::TcpListener::bind("127.0.0.2:0").await.unwrap();
    let cdn = format!("https://127.0.0.2:{}", cdn_tcp.local_addr().unwrap().port());
    let shared = Arc::new(Shared {
        repos,
        blobs,
        token: token.map(str::to_owned),
        behaviour: Mutex::new(behaviour),
        seen: Mutex::new(Vec::new()),
        sent: AtomicUsize::new(0),
        cdn,
    });
    let hub = axum::Router::new()
        .route("/api/models/{owner}/{name}/revision/{rev}", get(api))
        .route("/{owner}/{name}/resolve/{commit}/{*file}", get(resolve))
        .route(
            "/api/resolve-cache/models/{owner}/{name}/{commit}/{*file}",
            get(resolve_cache),
        )
        .with_state(shared.clone());
    let cdn_app = axum::Router::new()
        .route("/cdn/{sha}", get(from_cdn))
        .with_state(shared.clone());
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("https://127.0.0.1:{}", tcp.local_addr().unwrap().port());
    tokio::spawn(
        axum::serve(voxasr_server::tls::Listener::new(tcp, config.clone()), hub).into_future(),
    );
    tokio::spawn(
        axum::serve(voxasr_server::tls::Listener::new(cdn_tcp, config), cdn_app).into_future(),
    );
    Hub {
        endpoint,
        cert: cert.der().clone(),
        cert_pem: c,
        shared,
    }
}

/// `git hash-object` of `bytes`: the blob SHA-1 the listing's `blobId` is.
pub fn git_blob(bytes: &[u8]) -> String {
    use std::io::Write;
    let mut git = std::process::Command::new("git")
        .args(["hash-object", "--stdin"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("git");
    git.stdin.take().unwrap().write_all(bytes).unwrap();
    let out = git.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap().trim().to_owned()
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn record(s: &Shared, host: &'static str, path: String, headers: &HeaderMap, sends: usize) {
    let get = |h: &str| {
        headers
            .get(h)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    s.seen.lock().unwrap().push(Seen {
        host,
        path,
        range: get("range"),
        authorization: get("authorization"),
        sends,
    });
}

fn authorized(s: &Shared, headers: &HeaderMap) -> bool {
    let got = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    s.token
        .as_ref()
        .is_some_and(|t| got == Some(&format!("Bearer {t}")))
}

fn refuse(status: StatusCode, code: Option<&str>, message: &str, body: String) -> Response {
    let mut r = (status, body).into_response();
    if let Some(c) = code {
        r.headers_mut().insert("x-error-code", c.parse().unwrap());
    }
    r.headers_mut()
        .insert("x-error-message", message.parse().unwrap());
    r
}

fn no_repo() -> Response {
    let m = "Invalid username or password.";
    refuse(
        StatusCode::UNAUTHORIZED,
        None,
        m,
        json!({ "error": m }).to_string(),
    )
}

fn no_rev(rev: &str) -> Response {
    let m = format!("Invalid rev id: {rev}");
    refuse(
        StatusCode::NOT_FOUND,
        Some("RevisionNotFound"),
        &m,
        json!({ "error": m }).to_string(),
    )
}

/// A repository's check before its files: unknown or private without
/// the token, as unknown.
fn repo<'a>(s: &'a Shared, id: &str, headers: &HeaderMap) -> Result<&'a Repo, Box<Response>> {
    match s.repos.get(id) {
        Some(r) if !r.private || authorized(s, headers) => Ok(r),
        _ => Err(Box::new(no_repo())),
    }
}

/// Gated: a 401 without a token, a 403 with one that is not granted.
fn gate(s: &Shared, id: &str, r: &Repo, headers: &HeaderMap) -> Result<(), Box<Response>> {
    if !r.gated || authorized(s, headers) {
        return Ok(());
    }
    let (status, m) = match headers.contains_key(header::AUTHORIZATION) {
        false => (
            StatusCode::UNAUTHORIZED,
            format!(
                "Access to model {id} is restricted. You must have access to it and be authenticated to access it. Please log in."
            ),
        ),
        true => (
            StatusCode::FORBIDDEN,
            format!("Access to model {id} is restricted and you are not in the authorized list."),
        ),
    };
    Err(Box::new(refuse(status, Some("GatedRepo"), &m, m.clone())))
}

fn commit<'a>(r: &'a Repo, rev: &str) -> Option<(&'a str, &'a BTreeMap<String, File>)> {
    let c = r.branches.get(rev).map(String::as_str).unwrap_or(rev);
    r.commits.get_key_value(c).map(|(k, v)| (k.as_str(), v))
}

async fn api(
    Path((owner, name, rev)): Path<(String, String, String)>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    State(s): State<Arc<Shared>>,
) -> Response {
    let id = format!("{owner}/{name}");
    record(
        &s,
        "hub",
        format!(
            "/api/models/{id}/revision/{rev}?{}",
            query.clone().unwrap_or_default()
        ),
        &headers,
        0,
    );
    let r = match repo(&s, &id, &headers) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    let Some((sha, files)) = commit(r, &rev) else {
        return no_rev(&rev);
    };
    let blobs = query.is_some_and(|q| q.split('&').any(|kv| kv == "blobs=true"));
    let siblings: Vec<_> = files
        .iter()
        .map(|(n, f)| match blobs {
            false => json!({ "rfilename": n }),
            true => {
                let size = f.listed_bytes.unwrap_or(f.bytes.len() as u64);
                let blob = s.blobs[&(id.clone(), sha.to_owned(), n.clone())].clone();
                let mut v = json!({ "rfilename": n, "blobId": blob, "size": size });
                if f.lfs {
                    let sha256 = f.listed_hash.clone().unwrap_or_else(|| f.sha256());
                    v["lfs"] = json!({ "sha256": sha256, "size": size, "pointerSize": 135 });
                } else if let Some(h) = &f.listed_hash {
                    v["blobId"] = json!(h);
                }
                v
            }
        })
        .collect();
    let body = json!({ "_id": "0", "id": id, "private": r.private, "gated": r.gated, "sha": sha, "siblings": siblings });
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn resolve(
    Path((owner, name, rev, file)): Path<(String, String, String, String)>,
    headers: HeaderMap,
    State(s): State<Arc<Shared>>,
) -> Response {
    let id = format!("{owner}/{name}");
    record(
        &s,
        "hub",
        format!("/{id}/resolve/{rev}/{file}"),
        &headers,
        0,
    );
    let r = match repo(&s, &id, &headers) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    if let Err(e) = gate(&s, &id, r, &headers) {
        return *e;
    }
    let Some((sha, files)) = commit(r, &rev) else {
        return no_rev(&rev);
    };
    let hidden = s.behaviour.lock().unwrap().hide.clone();
    let Some(f) = files
        .get(&file)
        .filter(|_| hidden.as_deref() != Some(file.as_str()))
    else {
        return refuse(
            StatusCode::NOT_FOUND,
            Some("EntryNotFound"),
            "Entry not found",
            "Entry not found".into(),
        );
    };
    let blob = &s.blobs[&(id.clone(), sha.to_owned(), file.clone())];
    let (status, location) = match f.lfs {
        true => (
            StatusCode::FOUND,
            format!("{}/cdn/{}?X-Amz-Signature=signed", s.cdn, f.sha256()),
        ),
        false => (
            StatusCode::TEMPORARY_REDIRECT,
            format!("/api/resolve-cache/models/{id}/{sha}/{file}?etag=%22{blob}%22"),
        ),
    };
    let etag = match f.lfs {
        true => f.sha256(),
        false => blob.clone(),
    };
    (
        status,
        [
            (header::LOCATION, location),
            (
                header::HeaderName::from_static("x-repo-commit"),
                sha.to_owned(),
            ),
            (
                header::HeaderName::from_static("x-linked-size"),
                f.bytes.len().to_string(),
            ),
            (
                header::HeaderName::from_static("x-linked-etag"),
                format!("\"{etag}\""),
            ),
        ],
    )
        .into_response()
}

async fn resolve_cache(
    Path((owner, name, sha, file)): Path<(String, String, String, String)>,
    headers: HeaderMap,
    State(s): State<Arc<Shared>>,
) -> Response {
    let id = format!("{owner}/{name}");
    let r = match repo(&s, &id, &headers) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    if let Err(e) = gate(&s, &id, r, &headers) {
        return *e;
    }
    let Some(f) = r.commits.get(&sha).and_then(|files| files.get(&file)) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let (response, sends) = body(&f.bytes, &headers, &Behaviour::default(), None);
    record(
        &s,
        "hub",
        format!("/api/resolve-cache/models/{id}/{sha}/{file}"),
        &headers,
        sends,
    );
    response
}

async fn from_cdn(
    Path(sha): Path<String>,
    headers: HeaderMap,
    State(s): State<Arc<Shared>>,
) -> Response {
    let found = s
        .repos
        .values()
        .flat_map(|r| r.commits.values())
        .flat_map(|files| files.values())
        .find(|f| f.lfs && f.sha256() == sha);
    let Some(f) = found else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let b = std::mem::take(&mut s.behaviour.lock().unwrap().cut_after);
    let mut behaviour = s.behaviour.lock().unwrap().clone();
    behaviour.cut_after = b;
    let (response, sends) = body(&f.bytes, &headers, &behaviour, Some(s.clone()));
    record(&s, "cdn", format!("/cdn/{sha}"), &headers, sends);
    response
}

/// `bytes` from the start a Range asks for, as `behaviour` sends them; the
/// response and how many body bytes it carries.
fn body(
    bytes: &[u8],
    headers: &HeaderMap,
    behaviour: &Behaviour,
    counter: Option<Arc<Shared>>,
) -> (Response, usize) {
    let from = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|r| r.strip_prefix("bytes="))
        .and_then(|r| r.strip_suffix('-'))
        .and_then(|n| n.parse::<usize>().ok())
        .filter(|&n| !behaviour.ignore_range && n > 0 && n < bytes.len())
        .map(|n| n.saturating_sub(behaviour.range_early.unwrap_or(0)));
    let start = from.unwrap_or(0);
    let rest = bytes[start..].to_vec();
    let sends = behaviour
        .cut_after
        .map_or(rest.len(), |c| c.min(rest.len()));
    let chunks: Vec<Vec<u8>> = rest[..sends].chunks(4096).map(<[u8]>::to_vec).collect();
    let (cut, trickle) = (behaviour.cut_after.is_some(), behaviour.trickle);
    let stream =
        futures_util::stream::unfold((chunks.into_iter(), false), move |(mut rest, done)| {
            let counter = counter.clone();
            async move {
                if done {
                    return None;
                }
                match rest.next() {
                    Some(chunk) => {
                        if let Some(d) = trickle {
                            tokio::time::sleep(d).await;
                        }
                        if let Some(c) = &counter {
                            c.sent.fetch_add(chunk.len(), Ordering::SeqCst);
                        }
                        Some((Ok(chunk), (rest, false)))
                    }
                    None if cut => Some((Err(std::io::Error::other("cut")), (rest, true))),
                    None => None,
                }
            }
        });
    let mut r = Response::new(Body::from_stream(stream));
    if let Some(n) = from {
        *r.status_mut() = StatusCode::PARTIAL_CONTENT;
        r.headers_mut().insert(
            header::CONTENT_RANGE,
            format!("bytes {n}-{}/{}", bytes.len() - 1, bytes.len())
                .parse()
                .unwrap(),
        );
    }
    r.headers_mut()
        .insert(header::ACCEPT_RANGES, "bytes".parse().unwrap());
    (r, sends)
}
