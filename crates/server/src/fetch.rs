//! `--model <https URL>`: the manifest at
//! `<url>/manifest.json`, then every file it lists, each checked against its
//! size and SHA-256 before it goes into `<cache>/packages/<the manifest's
//! SHA-256>`. The manifest goes in last, so a directory without one is
//! incomplete.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rustls::pki_types::CertificateDer;
use sha2::{Digest, Sha256};
use voxasr_model::{MANIFEST, Manifest};

use crate::Error;

/// A manifest is a few kilobytes; this bounds what a wrong URL can send.
const MAX_MANIFEST: u64 = 1 << 20;

pub struct Fetcher {
    agent: ureq::Agent,
}

impl Fetcher {
    /// Trusting the system's roots, `SSL_CERT_FILE` and `SSL_CERT_DIR` included.
    pub fn native() -> Result<Self, Error> {
        Self::native_with(Timeouts::default())
    }

    /// `native`, with `timeouts`.
    pub fn native_with(timeouts: Timeouts) -> Result<Self, Error> {
        let found = rustls_native_certs::load_native_certs();
        if found.certs.is_empty() {
            return Err(Error::Fetch(format!(
                "no root certificates: {:?}",
                found.errors
            )));
        }
        Ok(Self::with(found.certs, timeouts))
    }

    pub fn with_roots(roots: Vec<CertificateDer<'static>>) -> Self {
        Self::with(roots, Timeouts::default())
    }

    pub fn with(roots: Vec<CertificateDer<'static>>, timeouts: Timeouts) -> Self {
        let agent = ureq::Agent::config_builder()
            .tls_config(tls(roots))
            .https_only(true)
            .timeout_connect(Some(timeouts.connect))
            .timeout_per_read(Some(timeouts.read))
            .build()
            .new_agent();
        Self { agent }
    }

    pub(crate) fn agent(&self) -> &ureq::Agent {
        &self.agent
    }

    /// The package at `url`, fetched into `cache` unless it is there already.
    /// `stop` set ends the fetch at its next read.
    pub fn package(&self, url: &str, cache: &Path, stop: &AtomicBool) -> Result<PathBuf, Error> {
        let base = url.trim_end_matches('/');
        if !base.starts_with("https://") {
            return Err(Error::Fetch(format!("{url}: a package URL is https")));
        }
        let manifest = self.get(&format!("{base}/{MANIFEST}"), MAX_MANIFEST)?;
        let parsed: Manifest = serde_json::from_slice(&manifest)
            .map_err(|e| Error::Fetch(format!("{base}/{MANIFEST}: {e}")))?;
        let sha = hex(&Sha256::digest(&manifest));
        let dir = cache.join("packages").join(&sha);
        if dir.join(MANIFEST).is_file() {
            return Ok(dir);
        }
        // Every name is checked before anything is fetched.
        let files = parsed
            .files
            .iter()
            .map(|(name, entry)| match voxasr_model::inside(name) {
                Some(relative) => Ok((name, relative, entry)),
                None => Err(Error::Fetch(format!(
                    "{name} is not a path inside the package"
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let staging = cache.join("downloads").join(&sha);
        std::fs::create_dir_all(&staging).map_err(io(&staging))?;
        // A part of this process's own, should another share the cache
        // without the server's lock.
        let pid = std::process::id();
        for (name, relative, entry) in files {
            let dst = dir.join(relative);
            if std::fs::metadata(&dst).is_ok_and(|m| m.len() == entry.bytes) {
                continue;
            }
            let part = staging.join(format!(
                "{}.{pid}.part",
                hex(&Sha256::digest(name.as_bytes()))
            ));
            let url = format!("{base}/{}", escape(name));
            self.download(&url, &part, entry.bytes, &entry.sha256, stop)?;
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent).map_err(io(parent))?;
            }
            std::fs::rename(&part, &dst).map_err(io(&dst))?;
        }
        std::fs::create_dir_all(&dir).map_err(io(&dir))?;
        let part = staging.join(format!("manifest.{pid}.part"));
        std::fs::write(&part, &manifest).map_err(io(&part))?;
        std::fs::rename(&part, dir.join(MANIFEST)).map_err(io(&dir.join(MANIFEST)))?;
        let _ = std::fs::remove_dir(&staging);
        Ok(dir)
    }

    fn get(&self, url: &str, limit: u64) -> Result<Vec<u8>, Error> {
        let mut response = self
            .agent
            .get(url)
            .call()
            .map_err(|e| Error::Fetch(format!("{url}: {e}")))?;
        response
            .body_mut()
            .with_config()
            .limit(limit)
            .read_to_vec()
            .map_err(|e| Error::Fetch(format!("{url}: {e}")))
    }

    /// `url` into `part`, refused unless it is `bytes` long with `sha256`.
    fn download(
        &self,
        url: &str,
        part: &Path,
        bytes: u64,
        sha256: &str,
        stop: &AtomicBool,
    ) -> Result<(), Error> {
        let fail = |why: String| Error::Fetch(format!("{url}: {why}"));
        let mut response = self
            .agent
            .get(url)
            .call()
            .map_err(|e| fail(e.to_string()))?;
        let mut body = response.body_mut().with_config().limit(bytes + 1).reader();
        let mut file = std::fs::File::create(part).map_err(io(part))?;
        let mut hasher = Sha256::new();
        let mut got = 0u64;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            if stop.load(Ordering::Relaxed) {
                drop(file);
                let _ = std::fs::remove_file(part);
                return Err(fail("stopped: the server is shutting down".into()));
            }
            let n = body.read(&mut buf).map_err(|e| fail(e.to_string()))?;
            if n == 0 {
                break;
            }
            got += n as u64;
            if got > bytes {
                break;
            }
            hasher.update(&buf[..n]);
            file.write_all(&buf[..n]).map_err(io(part))?;
        }
        file.sync_all().map_err(io(part))?;
        if got != bytes {
            let _ = std::fs::remove_file(part);
            return Err(fail(format!(
                "{got} bytes or more, the manifest says {bytes}"
            )));
        }
        if hex(&hasher.finalize()) != sha256 {
            let _ = std::fs::remove_file(part);
            return Err(fail("does not match its SHA-256 in the manifest".into()));
        }
        Ok(())
    }
}

/// How long a connect, and a wait for the next bytes, may take.
#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    pub connect: Duration,
    pub read: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(30),
            read: Duration::from_secs(60),
        }
    }
}

/// rustls trusting only `roots`.
pub(crate) fn tls(roots: Vec<CertificateDer<'static>>) -> ureq::tls::TlsConfig {
    // ureq's rustls takes the process's provider; ring, as the server's own TLS.
    let _ = rustls::crypto::ring::default_provider().install_default();
    let roots = roots
        .iter()
        .map(|c| ureq::tls::Certificate::from_der(c.as_ref()).to_owned())
        .collect();
    ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::Rustls)
        .root_certs(ureq::tls::RootCerts::Specific(Arc::new(roots)))
        .build()
}

/// An I/O error, with the path it happened on.
fn io(path: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::Fetch(format!("{}: {e}", path.display()))
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A listed name as a URL path, each segment percent-encoded.
fn escape(name: &str) -> String {
    name.split('/')
        .map(|seg| {
            seg.bytes()
                .map(|b| match b {
                    b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                        (b as char).to_string()
                    }
                    _ => format!("%{b:02X}"),
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "fake")]
    use std::collections::BTreeMap;
    #[cfg(feature = "fake")]
    use std::sync::Mutex;
    #[cfg(feature = "fake")]
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(feature = "fake")]
    use axum::extract::{Path as UrlPath, State};
    #[cfg(feature = "fake")]
    use axum::http::StatusCode;
    #[cfg(feature = "fake")]
    use axum::routing::get;

    use super::*;

    /// Files served at `https://127.0.0.1:<port>/pkg/<name>`, with a count
    /// of the requests for each.
    #[cfg(feature = "fake")]
    #[derive(Default)]
    struct Served {
        files: Mutex<BTreeMap<String, Vec<u8>>>,
        hits: Mutex<BTreeMap<String, usize>>,
        all: AtomicUsize,
    }

    #[cfg(feature = "fake")]
    async fn file(
        UrlPath(name): UrlPath<String>,
        State(s): State<Arc<Served>>,
    ) -> Result<Vec<u8>, StatusCode> {
        s.all.fetch_add(1, Ordering::SeqCst);
        *s.hits.lock().unwrap().entry(name.clone()).or_default() += 1;
        s.files
            .lock()
            .unwrap()
            .get(&name)
            .cloned()
            .ok_or(StatusCode::NOT_FOUND)
    }

    /// An https server for `files`, and a fetcher that trusts only it.
    #[cfg(feature = "fake")]
    async fn serve(files: BTreeMap<String, Vec<u8>>) -> (String, Arc<Served>, Fetcher) {
        let rcgen::CertifiedKey { cert, signing_key } =
            rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let (c, k) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
        std::fs::write(&c, cert.pem()).unwrap();
        std::fs::write(&k, signing_key.serialize_pem()).unwrap();
        let config = crate::tls::config(&c, &k).unwrap();
        let served = Arc::new(Served {
            files: Mutex::new(files),
            ..Served::default()
        });
        let app = axum::Router::new()
            .route("/pkg/{*name}", get(file))
            .with_state(served.clone());
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = tcp.local_addr().unwrap().port();
        tokio::spawn(axum::serve(crate::tls::Listener::new(tcp, config), app).into_future());
        (
            format!("https://127.0.0.1:{port}/pkg"),
            served,
            Fetcher::with_roots(vec![cert.der().clone()]),
        )
    }

    /// The fake package's files, by name.
    #[cfg(feature = "fake")]
    fn package_files() -> BTreeMap<String, Vec<u8>> {
        let dir = tempfile::tempdir().unwrap();
        crate::fake::write_package(dir.path()).unwrap();
        std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| {
                let e = e.unwrap();
                (
                    e.file_name().to_string_lossy().into_owned(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect()
    }

    /// The fake package over https, `slow` sent 256 bytes every 30 ms, and
    /// nothing after `stall_after` bytes if given; a fetcher trusting only
    /// it, with a read timeout of 300 ms.
    #[cfg(feature = "fake")]
    async fn serve_slowly(slow: &'static str, stall_after: Option<usize>) -> (String, Fetcher) {
        use futures_util::StreamExt;
        let files = package_files();
        assert!(files[slow].len() > 4096, "{slow} takes over 300 ms to send");
        let rcgen::CertifiedKey { cert, signing_key } =
            rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let (c, k) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
        std::fs::write(&c, cert.pem()).unwrap();
        std::fs::write(&k, signing_key.serialize_pem()).unwrap();
        let config = crate::tls::config(&c, &k).unwrap();
        let app = axum::Router::new()
            .route(
                "/pkg/{*name}",
                get(
                    move |UrlPath(name): UrlPath<String>,
                          State(files): State<Arc<BTreeMap<String, Vec<u8>>>>| async move {
                        let Some(bytes) = files.get(&name).cloned() else {
                            return Err(StatusCode::NOT_FOUND);
                        };
                        if name != slow {
                            return Ok(axum::body::Body::from(bytes));
                        }
                        let chunks: Vec<Vec<u8>> = bytes.chunks(256).map(<[u8]>::to_vec).collect();
                        let stream = futures_util::stream::iter(chunks.into_iter().enumerate())
                            .then(move |(i, chunk)| async move {
                                if stall_after.is_some_and(|n| i * 256 >= n) {
                                    std::future::pending::<()>().await;
                                }
                                tokio::time::sleep(Duration::from_millis(30)).await;
                                Ok::<_, std::io::Error>(chunk)
                            });
                        Ok(axum::body::Body::from_stream(stream))
                    },
                ),
            )
            .with_state(Arc::new(files));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = tcp.local_addr().unwrap().port();
        tokio::spawn(axum::serve(crate::tls::Listener::new(tcp, config), app).into_future());
        let timeouts = Timeouts {
            connect: Duration::from_secs(5),
            read: Duration::from_millis(300),
        };
        (
            format!("https://127.0.0.1:{port}/pkg"),
            Fetcher::with(vec![cert.der().clone()], timeouts),
        )
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_slower_than_the_read_timeout_but_steady_is_fetched() {
        let (url, fetcher) = serve_slowly("mel_fb.bin", None).await;
        let cache = tempfile::tempdir().unwrap();
        let t0 = std::time::Instant::now();
        let dir = fetch(Arc::new(fetcher), url, cache.path().into())
            .await
            .unwrap();
        assert!(
            t0.elapsed() > Duration::from_millis(600),
            "{:?}",
            t0.elapsed()
        );
        voxasr_model::Package::open(&dir).unwrap();
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_that_stops_for_longer_than_the_read_timeout_is_refused_naming_it() {
        let (url, fetcher) = serve_slowly("mel_fb.bin", Some(1024)).await;
        let cache = tempfile::tempdir().unwrap();
        let t0 = std::time::Instant::now();
        let e = fetch(Arc::new(fetcher), url, cache.path().into())
            .await
            .unwrap_err();
        assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
        assert!(e.to_string().contains("mel_fb.bin"), "{e}");
    }

    #[cfg(feature = "fake")]
    async fn fetch(f: Arc<Fetcher>, url: String, cache: PathBuf) -> Result<PathBuf, Error> {
        tokio::task::spawn_blocking(move || f.package(&url, &cache, &AtomicBool::new(false)))
            .await
            .unwrap()
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_package_is_fetched_once_and_opens() {
        let files = package_files();
        let (url, served, fetcher) = serve(files.clone()).await;
        let fetcher = Arc::new(fetcher);
        let cache = tempfile::tempdir().unwrap();
        let dir = fetch(fetcher.clone(), url.clone(), cache.path().into())
            .await
            .unwrap();
        let sha = hex(&Sha256::digest(&files[MANIFEST]));
        assert_eq!(dir, cache.path().join("packages").join(&sha));
        voxasr_model::Package::open(&dir).unwrap();
        assert!(served.hits.lock().unwrap().values().all(|&n| n == 1));
        assert_eq!(served.all.load(Ordering::SeqCst), files.len());
        assert!(!cache.path().join("downloads").join(&sha).exists());
        // A second start asks for the manifest and nothing else.
        let again = fetch(fetcher, url, cache.path().into()).await.unwrap();
        assert_eq!(again, dir);
        assert_eq!(served.all.load(Ordering::SeqCst), files.len() + 1);
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_that_does_not_match_its_hash_never_goes_in() {
        let mut files = package_files();
        let tokens = files.get_mut("tokens.txt").unwrap();
        tokens[0] ^= 1;
        let (url, _, fetcher) = serve(files.clone()).await;
        let cache = tempfile::tempdir().unwrap();
        let e = fetch(Arc::new(fetcher), url, cache.path().into())
            .await
            .unwrap_err();
        assert!(
            e.to_string().contains("tokens.txt") && e.to_string().contains("SHA-256"),
            "{e}"
        );
        let sha = hex(&Sha256::digest(&files[MANIFEST]));
        let dir = cache.path().join("packages").join(sha);
        assert!(!dir.join("tokens.txt").exists() && !dir.join(MANIFEST).exists());
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_of_another_size_never_goes_in() {
        let mut files = package_files();
        files
            .get_mut("tokens.txt")
            .unwrap()
            .extend_from_slice(b"more");
        let (url, _, fetcher) = serve(files).await;
        let cache = tempfile::tempdir().unwrap();
        let e = fetch(Arc::new(fetcher), url, cache.path().into())
            .await
            .unwrap_err();
        assert!(
            e.to_string().contains("tokens.txt") && e.to_string().contains("bytes"),
            "{e}"
        );
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_manifest_naming_a_path_outside_the_package_is_refused() {
        let mut files = package_files();
        let mut manifest: serde_json::Value = serde_json::from_slice(&files[MANIFEST]).unwrap();
        // Sorted after every real file, so a check per download would have
        // fetched them all first.
        manifest["files"]["zz/../../escape"] = serde_json::json!({"bytes": 1, "sha256": "00"});
        files.insert(MANIFEST.into(), serde_json::to_vec(&manifest).unwrap());
        let (url, served, fetcher) = serve(files).await;
        let cache = tempfile::tempdir().unwrap();
        let e = fetch(Arc::new(fetcher), url, cache.path().into())
            .await
            .unwrap_err();
        assert!(e.to_string().contains("zz/../../escape"), "{e}");
        assert_eq!(served.all.load(Ordering::SeqCst), 1, "the manifest alone");
        assert!(
            !served
                .hits
                .lock()
                .unwrap()
                .keys()
                .any(|k| k.contains("escape"))
        );
        assert!(
            !cache.path().join("packages").exists(),
            "nothing was written"
        );
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn only_https_is_fetched() {
        let (url, served, fetcher) = serve(package_files()).await;
        let plain = url.replacen("https://", "http://", 1);
        let cache = tempfile::tempdir().unwrap();
        let e = fetch(Arc::new(fetcher), plain, cache.path().into())
            .await
            .unwrap_err();
        assert!(e.to_string().contains("https"), "{e}");
        assert_eq!(served.all.load(Ordering::SeqCst), 0);
    }

    #[cfg(feature = "fake")]
    #[tokio::test(flavor = "multi_thread")]
    async fn an_io_error_names_its_path() {
        let (url, _, fetcher) = serve(package_files()).await;
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("cache");
        std::fs::write(&cache, b"a file, not a directory").unwrap();
        let e = fetch(Arc::new(fetcher), url, cache.clone())
            .await
            .unwrap_err();
        assert!(
            e.to_string()
                .contains(&cache.join("downloads").display().to_string()),
            "{e}"
        );
    }

    #[test]
    fn names_are_escaped_segment_by_segment() {
        assert_eq!(escape("encoder-r1.onnx"), "encoder-r1.onnx");
        assert_eq!(escape("sub dir/a+b.bin"), "sub%20dir/a%2Bb.bin");
    }
}
