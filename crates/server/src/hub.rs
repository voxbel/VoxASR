//! `--model <owner>/<name>[@<revision>]`: a
//! Hugging Face repository's release, its four files fetched into
//! `<cache>/models/<owner>/<name>/<commit>/`, each checked against the hash
//! the revision's listing publishes before it is renamed into place.
//! `release.json` goes in last, so a directory without one is incomplete.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rustls::pki_types::CertificateDer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use voxasr_model::release::FILES;

use crate::Error;
use crate::fetch::{Timeouts, hex, tls};

pub const ENDPOINT: &str = "https://huggingface.co";
/// What a cache directory holds once every file is in.
pub const RECORD: &str = "release.json";
/// A model listing is tens of kilobytes; this bounds what a wrong endpoint can send.
const MAX_LISTING: u64 = 16 << 20;
/// How often a fetch waiting on another's lock tries it, and the stop flag.
const LOCK_POLL: Duration = Duration::from_millis(100);

/// A Hugging Face repository and the revision asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repo {
    pub owner: String,
    pub name: String,
    /// A branch, tag or commit; `main` when none is given.
    pub revision: Option<String>,
}

impl Repo {
    /// `<owner>/<name>[@<revision>]`, each part in Hugging Face's grammar
    /// (huggingface_hub's `validate_repo_id`), else `None`.
    pub fn parse(s: &str) -> Option<Self> {
        let (id, revision) = match s.split_once('@') {
            Some((id, rev)) => (id, Some(rev)),
            None => (s, None),
        };
        let (owner, name) = id.split_once('/')?;
        let ok = segment(owner)
            && segment(name)
            && name.len() <= 96
            && !id.contains("--")
            && !id.contains("..")
            && !id.ends_with(".git");
        if !ok || revision.is_some_and(|r| !revision_ok(r)) {
            return None;
        }
        Some(Self {
            owner: owner.into(),
            name: name.into(),
            revision: revision.map(str::to_owned),
        })
    }

    pub fn revision(&self) -> &str {
        self.revision.as_deref().unwrap_or("main")
    }
}

impl fmt::Display for Repo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}@{}", self.owner, self.name, self.revision())
    }
}

/// Letters, digits, `_`, `.` and `-`, starting and ending with a letter,
/// digit or `_`.
fn segment(s: &str) -> bool {
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let b = s.as_bytes();
    !b.is_empty()
        && word(b[0])
        && word(b[b.len() - 1])
        && b.iter().all(|&c| word(c) || c == b'.' || c == b'-')
}

/// A branch, tag or commit that is also a path under the cache's `refs/`.
fn revision_ok(r: &str) -> bool {
    !r.is_empty()
        && r.split('/').all(|s| !s.is_empty() && s != "." && s != "..")
        && r.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-/".contains(&c))
}

fn is_commit(r: &str) -> bool {
    r.len() == 40 && r.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

/// `HF_TOKEN`: sent, never shown.
#[derive(Clone)]
pub struct Token(String);

impl Token {
    pub fn new(s: String) -> Option<Self> {
        (!s.is_empty()).then_some(Self(s))
    }
}

impl fmt::Debug for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Token(..)")
    }
}

/// A file of the revision, as its listing gives it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Listed {
    pub bytes: u64,
    /// The git blob SHA-1, `blobId`.
    pub blob: String,
    /// `lfs.sha256`, for a file in LFS.
    pub lfs: Option<String>,
}

/// A file in the cache: its listing and its SHA-256, which the runtime
/// file's key takes whether the file was fetched or read from a folder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cached {
    pub listed: Listed,
    pub sha256: String,
}

/// `release.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub repository: String,
    pub commit: String,
    pub files: BTreeMap<String, Cached>,
}

/// A release in the cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fetched {
    pub dir: PathBuf,
    pub record: Record,
}

#[derive(Deserialize)]
struct Info {
    sha: String,
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(rename = "blobId")]
    blob_id: Option<String>,
    size: Option<u64>,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    sha256: String,
}

/// One file of a repository at a commit, with its size and SHA-256.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pinned {
    pub owner: String,
    pub name: String,
    pub commit: String,
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
}

impl Pinned {
    fn repo(&self) -> Repo {
        Repo {
            owner: self.owner.clone(),
            name: self.name.clone(),
            revision: Some(self.commit.clone()),
        }
    }

    fn listed(&self) -> Listed {
        Listed {
            bytes: self.bytes,
            blob: String::new(),
            lfs: Some(self.sha256.clone()),
        }
    }

    /// `path` checked against the pin: its size, then its SHA-256.
    pub fn check(&self, path: &Path, stop: &AtomicBool) -> Result<(), Error> {
        let fail = |why: String| Error::Release(format!("{}: {why}", path.display()));
        let mut f = std::fs::File::open(path).map_err(io(path))?;
        let bytes = f.metadata().map_err(io(path))?.len();
        if bytes != self.bytes {
            return Err(fail(format!(
                "{bytes} bytes, and {} at {} has {}",
                self.file,
                self.repo(),
                self.bytes
            )));
        }
        let mut hash = Hashes::new(bytes);
        hash.feed_from(&mut f, bytes, stop).map_err(io(path))?;
        hash.check(&self.listed())
            .map_err(|why| fail(format!("{why}, for {} at {}", self.file, self.repo())))
    }
}

pub struct Hub {
    agent: ureq::Agent,
    endpoint: String,
    token: Option<Token>,
}

impl Hub {
    /// `HF_ENDPOINT` or huggingface.co, `HF_TOKEN` if set, the system's roots.
    pub fn from_env() -> Result<Self, Error> {
        let found = rustls_native_certs::load_native_certs();
        if found.certs.is_empty() {
            return Err(Error::Release(format!(
                "no root certificates: {:?}",
                found.errors
            )));
        }
        let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| ENDPOINT.into());
        let token = std::env::var("HF_TOKEN").ok().and_then(Token::new);
        Self::new(&endpoint, token, found.certs, Timeouts::default())
    }

    /// `endpoint` is https: the token goes to it.
    pub fn new(
        endpoint: &str,
        token: Option<Token>,
        roots: Vec<CertificateDer<'static>>,
        timeouts: Timeouts,
    ) -> Result<Self, Error> {
        let endpoint = endpoint.trim_end_matches('/');
        if !endpoint.starts_with("https://") {
            return Err(Error::Release(format!(
                "HF_ENDPOINT {endpoint}: an endpoint is https, as HF_TOKEN goes to it"
            )));
        }
        let agent = ureq::Agent::config_builder()
            .tls_config(tls(roots))
            .https_only(true)
            .http_status_as_error(false)
            // The token goes to Hugging Face's own host, never to the CDN
            // an LFS file redirects to (its URL is signed).
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::SameHost)
            .timeout_connect(Some(timeouts.connect))
            .timeout_per_read(Some(timeouts.read))
            .build()
            .new_agent();
        Ok(Self {
            agent,
            endpoint: endpoint.into(),
            token,
        })
    }

    /// `repo`'s release in `cache`, fetched unless it is there already.
    /// `stop` set ends the fetch at its next read.
    pub fn fetch(&self, repo: &Repo, cache: &Path, stop: &AtomicBool) -> Result<Fetched, Error> {
        let base = cache.join("models").join(&repo.owner).join(&repo.name);
        let _lock = lock(&base, repo, stop)?;
        let asked = repo.revision();
        let pinned = is_commit(asked);
        let ref_file = base.join("refs").join(asked);
        let (commit, listing) = if pinned {
            tracing::info!(repository = %repo, "the revision is a commit");
            (asked.to_owned(), None)
        } else if let Some(commit) = read_ref(&ref_file)? {
            tracing::info!(repository = %repo, commit, "the revision's commit, from the cache");
            (commit, None)
        } else {
            let (commit, listing) = self.listing(repo, asked)?;
            tracing::info!(repository = %repo, commit, "the revision's commit, from Hugging Face");
            (commit, Some(listing))
        };
        let dir = base.join(&commit);
        if let Some(record) = read_record(&dir)? {
            return Ok(Fetched { dir, record });
        }
        let at = Repo {
            revision: Some(commit.clone()),
            ..repo.clone()
        };
        let listing = match listing {
            Some(l) => l,
            None => self.listing(repo, &commit)?.1,
        };
        // Every file is looked for before any is fetched.
        let mut wanted = Vec::new();
        for file in FILES {
            let listed = listing.get(file).ok_or_else(|| {
                Error::Release(format!("{at} {file}: not in the revision's files"))
            })?;
            wanted.push((file, listed.clone()));
        }
        std::fs::create_dir_all(&dir).map_err(io(&dir))?;
        let mut files = BTreeMap::new();
        for (file, listed) in wanted {
            let path = dir.join(file);
            let whole = match path.is_file() {
                true => check_whole(&at, file, &path, &listed, stop)?,
                false => None,
            };
            let sha256 = match whole {
                Some(sha256) => sha256,
                None => {
                    let url = format!(
                        "{}/{}/{}/resolve/{commit}/{file}",
                        self.endpoint, repo.owner, repo.name
                    );
                    self.download(&at, file, &url, &path, &listed, stop)?
                }
            };
            files.insert(file.to_owned(), Cached { listed, sha256 });
        }
        let record = Record {
            repository: format!("{}/{}", repo.owner, repo.name),
            commit: commit.clone(),
            files,
        };
        let bytes = serde_json::to_vec_pretty(&record).expect("a record serialises");
        publish(&dir.join(RECORD), &bytes)?;
        if !pinned {
            if let Some(parent) = ref_file.parent() {
                std::fs::create_dir_all(parent).map_err(io(parent))?;
            }
            publish(&ref_file, commit.as_bytes())?;
        }
        Ok(Fetched { dir, record })
    }

    /// `pinned`'s file at `<cache>/models/<owner>/<name>/<commit>/<file>`: fetched unless a copy there checks
    /// against the pin, under the repository's lock.
    pub fn fetch_pinned(
        &self,
        pinned: &Pinned,
        cache: &Path,
        stop: &AtomicBool,
    ) -> Result<PathBuf, Error> {
        let repo = pinned.repo();
        let base = cache.join("models").join(&repo.owner).join(&repo.name);
        let _lock = lock(&base, &repo, stop)?;
        let dir = base.join(&pinned.commit);
        let path = dir.join(&pinned.file);
        let listed = pinned.listed();
        if path.is_file() && check_whole(&repo, &pinned.file, &path, &listed, stop)?.is_some() {
            tracing::info!(repository = %repo, file = pinned.file, "the pinned file, from the cache");
            return Ok(path);
        }
        std::fs::create_dir_all(&dir).map_err(io(&dir))?;
        let url = format!(
            "{}/{}/{}/resolve/{}/{}",
            self.endpoint, repo.owner, repo.name, pinned.commit, pinned.file
        );
        self.download(&repo, &pinned.file, &url, &path, &listed, stop)?;
        Ok(path)
    }

    fn get(&self, url: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        let request = self.agent.get(url);
        match &self.token {
            Some(Token(t)) => request.header("Authorization", format!("Bearer {t}")),
            None => request,
        }
    }

    /// The commit `revision` names, and its files.
    fn listing(
        &self,
        repo: &Repo,
        revision: &str,
    ) -> Result<(String, BTreeMap<String, Listed>), Error> {
        let at = Repo {
            revision: Some(revision.into()),
            ..repo.clone()
        };
        let url = format!(
            "{}/api/models/{}/{}/revision/{}?blobs=true",
            self.endpoint,
            repo.owner,
            repo.name,
            revision.replace('/', "%2F")
        );
        let fail = |why: String| Error::Release(format!("{at}, reading its files: {why}"));
        let mut response = self.get(&url).call().map_err(|e| fail(e.to_string()))?;
        let status = response.status().as_u16();
        if status != 200 {
            return Err(fail(refusal(&mut response, self.token.is_some(), None)));
        }
        let body = response
            .body_mut()
            .with_config()
            .limit(MAX_LISTING)
            .read_to_vec()
            .map_err(|e| fail(e.to_string()))?;
        let info: Info = serde_json::from_slice(&body).map_err(|e| fail(e.to_string()))?;
        if !is_commit(&info.sha) {
            return Err(fail(format!("a commit of {:?}", info.sha)));
        }
        let mut files = BTreeMap::new();
        for s in info.siblings {
            let (Some(bytes), Some(blob)) = (s.size, s.blob_id) else {
                return Err(fail(format!("{}: no size or blobId listed", s.rfilename)));
            };
            files.insert(
                s.rfilename,
                Listed {
                    bytes,
                    blob,
                    lfs: s.lfs.map(|l| l.sha256),
                },
            );
        }
        Ok((info.sha, files))
    }

    /// `url` into `path` through `path.part`, resuming a part an earlier
    /// fetch left; its SHA-256 once the listing's hash checks.
    fn download(
        &self,
        at: &Repo,
        file: &str,
        url: &str,
        path: &Path,
        listed: &Listed,
        stop: &AtomicBool,
    ) -> Result<String, Error> {
        let fail = |why: String| Error::Release(format!("{at} {file}: {why}"));
        let part = path.with_file_name(format!("{file}.part"));
        let mut out = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&part)
            .map_err(io(&part))?;
        let mut have = out.metadata().map_err(io(&part))?.len();
        if have > listed.bytes {
            out.set_len(0).map_err(io(&part))?;
            have = 0;
        }
        let mut hash = Hashes::new(listed.bytes);
        hash.feed_from(&mut out, have, stop).map_err(io(&part))?;
        let t0 = Instant::now();
        let resumed = have;
        if have < listed.bytes {
            let mut request = self.get(url);
            if have > 0 {
                request = request.header("Range", format!("bytes={have}-"));
            }
            let mut response = request.call().map_err(|e| fail(e.to_string()))?;
            match response.status().as_u16() {
                200 => {
                    if have > 0 {
                        out.set_len(0).map_err(io(&part))?;
                        hash = Hashes::new(listed.bytes);
                        have = 0;
                    }
                }
                206 if have > 0 => {
                    let range = response
                        .headers()
                        .get("content-range")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if !range.starts_with(&format!("bytes {have}-")) {
                        return Err(fail(format!(
                            "asked from byte {have}, sent the range {range:?}"
                        )));
                    }
                }
                _ => {
                    return Err(fail(refusal(
                        &mut response,
                        self.token.is_some(),
                        Some(file),
                    )));
                }
            }
            tracing::info!(repository = %at, file, bytes = listed.bytes, from = have, "fetching");
            out.seek(SeekFrom::Start(have)).map_err(io(&part))?;
            let mut body = response
                .body_mut()
                .with_config()
                .limit(listed.bytes - have + 1)
                .reader();
            let mut buf = vec![0u8; 1 << 20];
            loop {
                if stop.load(Ordering::Relaxed) {
                    return Err(fail("stopped: the server is shutting down".into()));
                }
                let n = match body.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(e) => {
                        return Err(fail(format!(
                            "{e}, at byte {have} of {}; the next start resumes from there",
                            listed.bytes
                        )));
                    }
                };
                if have + n as u64 > listed.bytes {
                    drop(out);
                    let _ = std::fs::remove_file(&part);
                    return Err(fail(format!(
                        "more than the {} bytes the revision lists",
                        listed.bytes
                    )));
                }
                out.write_all(&buf[..n]).map_err(io(&part))?;
                hash.update(&buf[..n]);
                have += n as u64;
            }
        }
        if have != listed.bytes {
            return Err(fail(format!(
                "{have} of the {} bytes the revision lists; the next start resumes from there",
                listed.bytes
            )));
        }
        if let Err(why) = hash.check(listed) {
            drop(out);
            let _ = std::fs::remove_file(&part);
            return Err(fail(why));
        }
        out.sync_all().map_err(io(&part))?;
        std::fs::rename(&part, path).map_err(io(path))?;
        tracing::info!(
            repository = %at,
            file,
            bytes = listed.bytes,
            resumed_from = resumed,
            seconds = t0.elapsed().as_secs_f64(),
            "fetched"
        );
        Ok(hash.sha256())
    }
}

/// Hugging Face's answer other than 200, in words: the status, its
/// `X-Error-Code` and `X-Error-Message`, and what to do.
fn refusal(
    response: &mut ureq::http::Response<ureq::Body>,
    token: bool,
    file: Option<&str>,
) -> String {
    let status = response.status().as_u16();
    let header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(clean)
    };
    let code = header("x-error-code");
    let message = header("x-error-message");
    let said = match (&code, &message) {
        (Some(c), Some(m)) => format!(" ({c}: {m})"),
        (Some(c), None) => format!(" ({c})"),
        (None, Some(m)) => format!(" ({m})"),
        (None, None) => String::new(),
    };
    let what = match (status, code.as_deref(), file) {
        (_, Some("RevisionNotFound"), _) => "no such revision".to_owned(),
        (_, Some("EntryNotFound"), Some(f)) => format!("no {f} in the revision"),
        (_, Some("GatedRepo"), _) => match token {
            true => "a gated repository HF_TOKEN's account has not been granted".into(),
            false => "a gated repository: accept its terms on Hugging Face and set HF_TOKEN".into(),
        },
        (401 | 404, _, None) => match token {
            true => "no such repository that HF_TOKEN can read; a folder is given as an absolute path or ./<path>".into(),
            false => "no such repository, or a private one, which needs HF_TOKEN; a folder is given as an absolute path or ./<path>".into(),
        },
        (401, _, _) => match token {
            true => "HF_TOKEN was refused".into(),
            false => "it needs HF_TOKEN".into(),
        },
        (403, _, _) => "access refused for HF_TOKEN's account".into(),
        _ => "refused".into(),
    };
    format!("Hugging Face answered {status}{said}: {what}")
}

/// A server's text in a message: one line, printable, bounded.
fn clean(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).take(200).collect()
}

/// SHA-256 and the git blob SHA-1 of a file of `bytes`, fed in order.
struct Hashes {
    sha256: Sha256,
    blob: ring::digest::Context,
}

impl Hashes {
    fn new(bytes: u64) -> Self {
        let mut blob = ring::digest::Context::new(&ring::digest::SHA1_FOR_LEGACY_USE_ONLY);
        blob.update(format!("blob {bytes}\0").as_bytes());
        Self {
            sha256: Sha256::new(),
            blob,
        }
    }

    fn update(&mut self, b: &[u8]) {
        self.sha256.update(b);
        self.blob.update(b);
    }

    /// The first `n` bytes of `file`, from its start.
    fn feed_from(
        &mut self,
        file: &mut std::fs::File,
        n: u64,
        stop: &AtomicBool,
    ) -> std::io::Result<()> {
        file.seek(SeekFrom::Start(0))?;
        let mut left = n;
        let mut buf = vec![0u8; 1 << 20];
        while left > 0 {
            if stop.load(Ordering::Relaxed) {
                return Err(std::io::Error::other(
                    "stopped: the server is shutting down",
                ));
            }
            let k = buf.len().min(usize::try_from(left).unwrap_or(usize::MAX));
            file.read_exact(&mut buf[..k])?;
            self.update(&buf[..k]);
            left -= k as u64;
        }
        Ok(())
    }

    /// Against the listing: `lfs.sha256` for a file in LFS, else `blobId`.
    fn check(&self, listed: &Listed) -> Result<(), String> {
        let blob = hex(self.blob.clone().finish().as_ref());
        match &listed.lfs {
            Some(want) => {
                let got = self.sha256();
                (got == *want)
                    .then_some(())
                    .ok_or_else(|| format!("SHA-256 {got}, and the revision lists {want}"))
            }
            None => (blob == listed.blob).then_some(()).ok_or_else(|| {
                format!(
                    "git blob SHA-1 {blob}, and the revision lists {}",
                    listed.blob
                )
            }),
        }
    }

    fn sha256(&self) -> String {
        hex(&self.sha256.clone().finalize())
    }
}

/// A file already under its name, from a fetch that stopped before its
/// record: hashed again, its SHA-256 for the record; or, its bytes not
/// the listing's, removed to be fetched again.
fn check_whole(
    at: &Repo,
    file: &str,
    path: &Path,
    listed: &Listed,
    stop: &AtomicBool,
) -> Result<Option<String>, Error> {
    let mut f = std::fs::File::open(path).map_err(io(path))?;
    let bytes = f.metadata().map_err(io(path))?.len();
    let why = match bytes == listed.bytes {
        false => Err(format!(
            "{bytes} bytes, and the revision lists {}",
            listed.bytes
        )),
        true => {
            let mut hash = Hashes::new(bytes);
            hash.feed_from(&mut f, bytes, stop).map_err(io(path))?;
            hash.check(listed).map(|()| hash.sha256())
        }
    };
    match why {
        Ok(sha256) => Ok(Some(sha256)),
        Err(why) => {
            drop(f);
            std::fs::remove_file(path).map_err(io(path))?;
            tracing::warn!(
                repository = %at,
                file,
                path = %path.display(),
                why,
                "a file in the cache is not the revision's, so it is fetched again"
            );
            Ok(None)
        }
    }
}

fn read_ref(path: &Path) -> Result<Option<String>, Error> {
    match std::fs::read_to_string(path) {
        Ok(s) if is_commit(s.trim()) => Ok(Some(s.trim().to_owned())),
        Ok(s) => Err(Error::Release(format!(
            "{}: {s:?} is not a commit",
            path.display()
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io(path)(e)),
    }
}

fn read_record(dir: &Path) -> Result<Option<Record>, Error> {
    let path = dir.join(RECORD);
    match std::fs::read(&path) {
        Ok(b) => serde_json::from_slice(&b)
            .map(Some)
            .map_err(|e| Error::Release(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io(&path)(e)),
    }
}

/// `bytes` written whole under a name of this process's own, then renamed
/// to `path`.
fn publish(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let part = path.with_file_name(format!(
        ".{}.{}.part",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        std::process::id()
    ));
    let mut f = std::fs::File::create(&part).map_err(io(&part))?;
    f.write_all(bytes).map_err(io(&part))?;
    f.sync_all().map_err(io(&part))?;
    std::fs::rename(&part, path).map_err(io(path))
}

/// Holds `<base>/.lock` until dropped: one fetch at a time writes a
/// repository's `.part` files, which a restart resumes.
fn lock(base: &Path, repo: &Repo, stop: &AtomicBool) -> Result<std::fs::File, Error> {
    std::fs::create_dir_all(base).map_err(io(base))?;
    let at = base.join(".lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&at)
        .map_err(io(&at))?;
    let mut said = false;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => {}
            Err(std::fs::TryLockError::Error(e)) => return Err(io(&at)(e)),
        }
        if stop.load(Ordering::Relaxed) {
            return Err(Error::Release(format!(
                "{repo}: stopped waiting for another fetch's lock, the server is shutting down"
            )));
        }
        if !said {
            tracing::info!(lock = %at.display(), "waiting for another fetch of the repository");
            said = true;
        }
        std::thread::sleep(LOCK_POLL);
    }
}

fn io(path: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::Release(format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests;
