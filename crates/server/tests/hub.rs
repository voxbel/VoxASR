//! A Hugging Face release fetched into the cache, against a local server
//! answering as huggingface.co does.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sha2::{Digest, Sha256};
use voxasr_server::fetch::Timeouts;
use voxasr_server::hub::{Fetched, Hub, Pinned, Repo, Token};
use voxasr_server::isolator::{IsolatorOptions, weights};

#[path = "common/hub.rs"]
mod fake;
use fake::{Behaviour, File};

const MAIN: &str = "1111111111111111111111111111111111111111";
const OLD: &str = "2222222222222222222222222222222222222222";
const TOKEN: &str = "hf_voxasrtesttoken0123456789";

/// The release's four files: JSON of their own, and weights large enough
/// to cut midway.
fn files(seed: u8) -> BTreeMap<String, File> {
    let weights: Vec<u8> = (0..300_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 ^ seed)
        .collect();
    BTreeMap::from([
        (
            "config.json".into(),
            File::plain(format!("{{\"c\":{seed}}}").as_bytes()),
        ),
        ("processor_config.json".into(), File::plain(b"{\"p\":1}")),
        ("tokenizer.json".into(), File::plain(b"{\"t\":[1,2,3]}")),
        ("model.safetensors".into(), File::lfs(weights)),
        ("README.md".into(), File::plain(b"# not fetched\n")),
    ])
}

fn repo_with(edit: impl FnOnce(&mut fake::Repo)) -> BTreeMap<String, fake::Repo> {
    let mut r = fake::Repo {
        branches: BTreeMap::from([("main".into(), MAIN.into())]),
        commits: BTreeMap::from([(MAIN.into(), files(1)), (OLD.into(), files(2))]),
        ..Default::default()
    };
    edit(&mut r);
    BTreeMap::from([("acme/asr".into(), r)])
}

struct Setup {
    _dir: tempfile::TempDir,
    cache: PathBuf,
    hub: fake::Hub,
    client: Arc<Hub>,
}

async fn setup(
    repos: BTreeMap<String, fake::Repo>,
    serve_token: Option<&str>,
    send_token: Option<&str>,
    behaviour: Behaviour,
) -> Setup {
    let dir = tempfile::tempdir().unwrap();
    let hub = fake::serve(dir.path(), repos, serve_token, behaviour).await;
    let timeouts = Timeouts {
        connect: Duration::from_secs(5),
        read: Duration::from_secs(5),
    };
    let token = send_token.and_then(|t| Token::new(t.into()));
    let client =
        Arc::new(Hub::new(&hub.endpoint, token, vec![hub.cert.clone()], timeouts).unwrap());
    Setup {
        cache: dir.path().join("cache"),
        _dir: dir,
        hub,
        client,
    }
}

fn repo(s: &str) -> Repo {
    Repo::parse(s).unwrap()
}

/// The fetch, off the runtime, with what it logged.
async fn fetch(s: &Setup, name: &str) -> (Result<Fetched, String>, String) {
    let (client, cache, r) = (s.client.clone(), s.cache.clone(), repo(name));
    tokio::task::spawn_blocking(move || {
        logged(|| client.fetch(&r, &cache, &AtomicBool::new(false)))
    })
    .await
    .unwrap()
}

/// `f`'s result as text, and every line it logged.
fn logged<T>(f: impl FnOnce() -> Result<T, voxasr_server::Error>) -> (Result<T, String>, String) {
    let buf = Arc::new(Mutex::new(Vec::new()));
    let writer = {
        let buf = buf.clone();
        move || Sink(buf.clone())
    };
    let subscriber = tracing_subscriber::fmt()
        .with_writer(writer)
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .finish();
    let out = tracing::subscriber::with_default(subscriber, f).map_err(|e| e.to_string());
    let log = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    (out, log)
}

struct Sink(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Sink {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn sha256(b: &[u8]) -> String {
    fake::hex(&Sha256::digest(b))
}

/// Every file under `dir`, relative to it.
fn tree(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p.strip_prefix(dir).unwrap().display().to_string());
            }
        }
    }
    out.sort();
    out
}

fn release_files() -> [&'static str; 4] {
    [
        "config.json",
        "model.safetensors",
        "processor_config.json",
        "tokenizer.json",
    ]
}

#[tokio::test(flavor = "multi_thread")]
async fn no_revision_resolves_main_and_a_later_start_reads_its_commit_from_the_cache() {
    let s = setup(repo_with(|_| {}), None, None, Behaviour::default()).await;
    let (got, log) = fetch(&s, "acme/asr").await;
    let got = got.unwrap();
    let dir = s.cache.join("models/acme/asr").join(MAIN);
    assert_eq!(got.dir, dir);
    assert!(
        log.contains(&format!("commit=\"{MAIN}\"")) && log.contains("from Hugging Face"),
        "{log}"
    );
    let want = files(1);
    for f in release_files() {
        assert_eq!(std::fs::read(dir.join(f)).unwrap(), want[f].bytes, "{f}");
        assert_eq!(got.record.files[f].sha256, sha256(&want[f].bytes), "{f}");
    }
    assert_eq!(
        tree(&s.cache.join("models/acme/asr")),
        [
            ".lock".to_owned(),
            format!("{MAIN}/config.json"),
            format!("{MAIN}/model.safetensors"),
            format!("{MAIN}/processor_config.json"),
            format!("{MAIN}/release.json"),
            format!("{MAIN}/tokenizer.json"),
            "refs/main".into(),
        ]
    );
    // A folder of the same files keys the runtime file as the fetch does.
    let folder = voxasr_model::release::cache::hash_folder(&dir).unwrap();
    for (f, sha) in &folder.0 {
        assert_eq!(&got.record.files[f].sha256, sha, "{f}");
    }
    let asked = s.hub.seen();
    assert_eq!(
        asked[0].path,
        "/api/models/acme/asr/revision/main?blobs=true"
    );
    assert_eq!(
        asked
            .iter()
            .filter(|r| r.path.contains("/api/models/"))
            .count(),
        1
    );
    assert!(!asked.iter().any(|r| r.path.contains("README")));

    let (again, log) = fetch(&s, "acme/asr").await;
    assert_eq!(again.unwrap(), got);
    assert_eq!(s.hub.seen().len(), asked.len(), "no request");
    assert!(
        log.contains(&format!("commit=\"{MAIN}\"")) && log.contains("from the cache"),
        "{log}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commit_given_is_fetched_as_it_is_and_records_no_ref() {
    let s = setup(repo_with(|_| {}), None, None, Behaviour::default()).await;
    let (got, _) = fetch(&s, &format!("acme/asr@{OLD}")).await;
    let got = got.unwrap();
    assert_eq!(got.dir, s.cache.join("models/acme/asr").join(OLD));
    assert_eq!(
        std::fs::read(got.dir.join("config.json")).unwrap(),
        b"{\"c\":2}"
    );
    assert_eq!(
        s.hub.seen()[0].path,
        format!("/api/models/acme/asr/revision/{OLD}?blobs=true")
    );
    assert!(!s.cache.join("models/acme/asr/refs").exists());
    let n = s.hub.seen().len();
    fetch(&s, &format!("acme/asr@{OLD}")).await.0.unwrap();
    assert_eq!(s.hub.seen().len(), n, "no request");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_branch_with_a_slash_is_asked_for_encoded_and_recorded_under_refs() {
    let s = setup(
        repo_with(|r| {
            r.branches.insert("refs/pr/1".into(), OLD.into());
        }),
        None,
        None,
        Behaviour::default(),
    )
    .await;
    let (got, _) = fetch(&s, "acme/asr@refs/pr/1").await;
    assert_eq!(got.unwrap().dir, s.cache.join("models/acme/asr").join(OLD));
    assert_eq!(
        s.hub.seen()[0].path,
        "/api/models/acme/asr/revision/refs/pr/1?blobs=true",
        "the server decodes %2F"
    );
    assert_eq!(
        std::fs::read_to_string(s.cache.join("models/acme/asr/refs/refs/pr/1")).unwrap(),
        OLD
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_whose_hash_is_not_the_listings_never_goes_in() {
    for (file, kind) in [
        ("model.safetensors", "SHA-256"),
        ("tokenizer.json", "git blob SHA-1"),
    ] {
        let s = setup(
            repo_with(|r| {
                let f = r.commits.get_mut(MAIN).unwrap().get_mut(file).unwrap();
                f.listed_hash = Some(match f.lfs {
                    true => "0".repeat(64),
                    false => "0".repeat(40),
                });
            }),
            None,
            None,
            Behaviour::default(),
        )
        .await;
        let e = fetch(&s, "acme/asr").await.0.unwrap_err();
        assert!(
            e.contains(&format!("acme/asr@{MAIN} {file}: {kind}")) && e.contains(&"0".repeat(40)),
            "{e}"
        );
        let left = tree(&s.cache.join("models/acme/asr").join(MAIN));
        assert!(!left.iter().any(|p| p.starts_with(file)), "{left:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_body_longer_than_the_listing_never_goes_in() {
    let s = setup(
        repo_with(|r| {
            let f = r.commits.get_mut(MAIN).unwrap();
            f.get_mut("model.safetensors").unwrap().listed_bytes = Some(1000);
        }),
        None,
        None,
        Behaviour::default(),
    )
    .await;
    let e = fetch(&s, "acme/asr").await.0.unwrap_err();
    assert!(
        e.contains("model.safetensors: more than the 1000 bytes"),
        "{e}"
    );
    let left = tree(&s.cache.join("models/acme/asr").join(MAIN));
    assert!(
        !left.iter().any(|p| p.starts_with("model.safetensors")),
        "{left:?}"
    );
}

/// A cut-short fetch leaves its part; the next start asks for the rest
/// with a Range and the CDN sends only that.
#[tokio::test(flavor = "multi_thread")]
async fn a_restart_after_a_cut_short_fetch_resumes_from_its_part() {
    let behaviour = Behaviour {
        cut_after: Some(100_000),
        ..Default::default()
    };
    let s = setup(repo_with(|_| {}), None, None, behaviour).await;
    let e = fetch(&s, "acme/asr").await.0.unwrap_err();
    assert!(
        e.contains(&format!("acme/asr@{MAIN} model.safetensors:"))
            && e.contains("the next start resumes"),
        "{e}"
    );
    let dir = s.cache.join("models/acme/asr").join(MAIN);
    assert!(!dir.join("model.safetensors").exists() && !dir.join("release.json").exists());
    let part = std::fs::metadata(dir.join("model.safetensors.part"))
        .unwrap()
        .len();
    assert!(part > 0 && part <= 100_000, "{part}");
    let before = s.hub.seen().len();

    let (got, log) = fetch(&s, "acme/asr").await;
    let got = got.unwrap();
    let want = &files(1)["model.safetensors"].bytes;
    assert_eq!(&std::fs::read(dir.join("model.safetensors")).unwrap(), want);
    assert_eq!(got.record.files["model.safetensors"].sha256, sha256(want));
    let after = &s.hub.seen()[before..];
    let cdn: Vec<_> = after.iter().filter(|r| r.host == "cdn").collect();
    assert_eq!(cdn.len(), 1, "{after:?}");
    assert_eq!(
        cdn[0].range.as_deref(),
        Some(format!("bytes={part}-").as_str())
    );
    assert_eq!(cdn[0].sends as u64, want.len() as u64 - part);
    assert!(log.contains(&format!("resumed_from={part}")), "{log}");
    // The JSON files were whole after the first start: hashed again, not fetched.
    assert!(!after.iter().any(|r| r.path.contains(".json")), "{after:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_answers_a_range_with_the_whole_file_starts_it_again() {
    let behaviour = Behaviour {
        cut_after: Some(100_000),
        ..Default::default()
    };
    let s = setup(repo_with(|_| {}), None, None, behaviour).await;
    fetch(&s, "acme/asr").await.0.unwrap_err();
    s.hub.behave(Behaviour {
        ignore_range: true,
        ..Default::default()
    });
    let got = fetch(&s, "acme/asr").await.0.unwrap();
    let want = &files(1)["model.safetensors"].bytes;
    assert_eq!(
        &std::fs::read(got.dir.join("model.safetensors")).unwrap(),
        want
    );
}

/// A 206 from another offset than the one asked is refused, naming both,
/// and the part is left as it was.
#[tokio::test(flavor = "multi_thread")]
async fn a_range_answered_from_another_offset_is_refused_and_the_part_kept() {
    let behaviour = Behaviour {
        cut_after: Some(100_000),
        ..Default::default()
    };
    let s = setup(repo_with(|_| {}), None, None, behaviour).await;
    fetch(&s, "acme/asr").await.0.unwrap_err();
    let part = s
        .cache
        .join("models/acme/asr")
        .join(MAIN)
        .join("model.safetensors.part");
    let before = std::fs::read(&part).unwrap();
    s.hub.behave(Behaviour {
        range_early: Some(1000),
        ..Default::default()
    });
    let e = fetch(&s, "acme/asr").await.0.unwrap_err();
    let (from, sent) = (before.len(), before.len() - 1000);
    assert!(
        e.contains(&format!(
            "acme/asr@{MAIN} model.safetensors: asked from byte {from}, sent the range \"bytes {sent}-299999/300000\""
        )),
        "{e}"
    );
    assert_eq!(std::fs::read(&part).unwrap(), before);
}

/// A file under its name with bytes other than the listing's, left by a
/// fetch that stopped before its record, is fetched again.
#[tokio::test(flavor = "multi_thread")]
async fn a_whole_file_that_is_not_the_listings_is_fetched_again() {
    for (file, damaged) in [
        ("tokenizer.json", b"{\"t\":[1,2,4]}".to_vec()),
        ("config.json", b"{}".to_vec()),
    ] {
        let s = setup(repo_with(|_| {}), None, None, Behaviour::default()).await;
        let dir = s.cache.join("models/acme/asr").join(MAIN);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(file), &damaged).unwrap();
        let (got, log) = fetch(&s, "acme/asr").await;
        let got = got.unwrap();
        let want = &files(1)[file].bytes;
        assert_eq!(&std::fs::read(dir.join(file)).unwrap(), want, "{file}");
        assert_eq!(got.record.files[file].sha256, sha256(want), "{file}");
        assert!(
            s.hub
                .seen()
                .iter()
                .any(|r| r.path.ends_with(&format!("/{file}"))),
            "{file} fetched again"
        );
        assert!(
            log.contains(&format!("file=\"{file}\"")) && log.contains("fetched again"),
            "{log}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_token_goes_to_hugging_face_not_its_cdn_and_is_never_logged() {
    let s = setup(
        repo_with(|r| {
            r.gated = true;
            r.private = true;
        }),
        Some(TOKEN),
        Some(TOKEN),
        Behaviour::default(),
    )
    .await;
    let (got, log) = fetch(&s, "acme/asr").await;
    got.unwrap();
    let seen = s.hub.seen();
    let bearer = format!("Bearer {TOKEN}");
    for r in &seen {
        match r.host {
            "hub" => assert_eq!(r.authorization.as_deref(), Some(bearer.as_str()), "{r:?}"),
            _ => assert_eq!(r.authorization, None, "{r:?}"),
        }
    }
    assert!(seen.iter().any(|r| r.host == "cdn"));
    assert!(!log.contains(TOKEN), "{log}");
    assert!(log.contains("fetched"), "the log was captured: {log}");
    assert!(!format!("{:?}", Token::new(TOKEN.into()).unwrap()).contains(TOKEN));
}

#[test]
fn an_endpoint_other_than_https_is_refused() {
    let e = Hub::new("http://127.0.0.1:1", None, Vec::new(), Timeouts::default())
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("http://127.0.0.1:1") && e.contains("https"),
        "{e}"
    );
}

/// What a refusal case sets up, asks for and expects.
type Case = (
    &'static str,
    BTreeMap<String, fake::Repo>,
    Option<&'static str>,
    Behaviour,
    &'static str,
    String,
);

/// Each refusal names the repository, the revision and, where one is
/// asked for, the file; with a token, the token appears in none.
#[tokio::test(flavor = "multi_thread")]
async fn each_refusal_names_the_repository_the_revision_and_the_file() {
    let cases: Vec<Case> = vec![
        (
            "no such repository",
            repo_with(|_| {}),
            None,
            Behaviour::default(),
            "acme/nothing",
            "acme/nothing@main, reading its files: Hugging Face answered 401 (Invalid username or password.): no such repository, or a private one, which needs HF_TOKEN; a folder is given as an absolute path or ./<path>".into(),
        ),
        (
            "private, no token",
            repo_with(|r| r.private = true),
            None,
            Behaviour::default(),
            "acme/asr",
            "acme/asr@main, reading its files: Hugging Face answered 401 (Invalid username or password.): no such repository, or a private one, which needs HF_TOKEN".into(),
        ),
        (
            "no such revision",
            repo_with(|_| {}),
            None,
            Behaviour::default(),
            "acme/asr@v9",
            "acme/asr@v9, reading its files: Hugging Face answered 404 (RevisionNotFound: Invalid rev id: v9): no such revision".into(),
        ),
        (
            "gated, no token",
            repo_with(|r| r.gated = true),
            None,
            Behaviour::default(),
            "acme/asr",
            format!("acme/asr@{MAIN} config.json: Hugging Face answered 401 (GatedRepo: Access to model acme/asr is restricted. You must have access to it and be authenticated to access it. Please log in.): a gated repository: accept its terms on Hugging Face and set HF_TOKEN"),
        ),
        (
            "gated, a token not granted",
            repo_with(|r| r.gated = true),
            Some("hf_notgranted"),
            Behaviour::default(),
            "acme/asr",
            format!("acme/asr@{MAIN} config.json: Hugging Face answered 403 (GatedRepo: Access to model acme/asr is restricted and you are not in the authorized list.): a gated repository HF_TOKEN's account has not been granted"),
        ),
        (
            "a file not in the listing",
            repo_with(|r| {
                r.commits.get_mut(MAIN).unwrap().remove("processor_config.json");
            }),
            None,
            Behaviour::default(),
            "acme/asr",
            format!("acme/asr@{MAIN} processor_config.json: not in the revision's files"),
        ),
        (
            "a file resolve does not have",
            repo_with(|_| {}),
            None,
            Behaviour {
                hide: Some("tokenizer.json".into()),
                ..Default::default()
            },
            "acme/asr",
            format!("acme/asr@{MAIN} tokenizer.json: Hugging Face answered 404 (EntryNotFound: Entry not found): no tokenizer.json in the revision"),
        ),
    ];
    for (what, repos, token, behaviour, name, want) in cases {
        let s = setup(repos, Some(TOKEN), token, behaviour).await;
        let (got, log) = fetch(&s, name).await;
        let e = got.err().unwrap_or_else(|| panic!("{what}: fetched"));
        assert!(e.contains(&want), "{what}:\n got {e}\nwant {want}");
        if let Some(t) = token {
            assert!(!e.contains(t) && !log.contains(t), "{what}: {e}\n{log}");
        }
        assert!(
            !s.cache
                .join("models/acme")
                .join(name.rsplit('/').next().unwrap())
                .join(MAIN)
                .join("release.json")
                .exists()
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_set_stop_ends_the_fetch_at_its_next_read_and_keeps_the_part() {
    let behaviour = Behaviour {
        trickle: Some(Duration::from_millis(20)),
        ..Default::default()
    };
    let s = setup(repo_with(|_| {}), None, None, behaviour).await;
    let stop = Arc::new(AtomicBool::new(false));
    let (client, cache, flag) = (s.client.clone(), s.cache.clone(), stop.clone());
    let task = tokio::task::spawn_blocking(move || client.fetch(&repo("acme/asr"), &cache, &flag));
    while s.hub.sent() == 0 {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let t0 = std::time::Instant::now();
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    let e = task.await.unwrap().err().unwrap().to_string();
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
    assert!(e.contains("model.safetensors: stopped"), "{e}");
    let part = s
        .cache
        .join("models/acme/asr")
        .join(MAIN)
        .join("model.safetensors.part");
    assert!(part.is_file());
}

#[tokio::test(flavor = "multi_thread")]
async fn two_fetches_at_once_fetch_each_file_once() {
    let behaviour = Behaviour {
        trickle: Some(Duration::from_millis(2)),
        ..Default::default()
    };
    let s = setup(repo_with(|_| {}), None, None, behaviour).await;
    let (a, b) = tokio::join!(fetch(&s, "acme/asr"), fetch(&s, "acme/asr"));
    assert_eq!(a.0.unwrap(), b.0.unwrap());
    let cdn = s.hub.seen().iter().filter(|r| r.host == "cdn").count();
    assert_eq!(cdn, 1);
}

/// The isolator's weights: one LFS file of `inworld/voice-isolator` at `MAIN`, and its pin.
fn isolator_repo(bytes: Vec<u8>) -> BTreeMap<String, fake::Repo> {
    let r = fake::Repo {
        commits: BTreeMap::from([(
            MAIN.into(),
            BTreeMap::from([("denoiser_realtime.safetensors".into(), File::lfs(bytes))]),
        )]),
        ..Default::default()
    };
    BTreeMap::from([("inworld/voice-isolator".into(), r)])
}

fn isolator_weights() -> Vec<u8> {
    (0..200_000u32)
        .map(|i| (i.wrapping_mul(2_246_822_519) >> 24) as u8)
        .collect()
}

fn isolator_options(bytes: &[u8]) -> IsolatorOptions {
    IsolatorOptions {
        streams: 1,
        weights: None,
        pin: Pinned {
            commit: MAIN.into(),
            bytes: bytes.len() as u64,
            sha256: sha256(bytes),
            ..voxasr_server::isolator::pin()
        },
    }
}

/// `weights` off the runtime, against the mirror, with what it logged.
async fn isolator_fetch(s: &Setup, options: &IsolatorOptions) -> (Result<PathBuf, String>, String) {
    let (endpoint, cert, cache) = (s.hub.endpoint.clone(), s.hub.cert.clone(), s.cache.clone());
    let options = options.clone();
    tokio::task::spawn_blocking(move || {
        let hub = move || {
            let timeouts = Timeouts {
                connect: Duration::from_secs(5),
                read: Duration::from_secs(5),
            };
            Hub::new(&endpoint, None, vec![cert], timeouts)
        };
        logged(|| weights(&options, &cache, hub, &AtomicBool::new(false)))
    })
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn the_isolators_weights_are_fetched_once_and_then_served_from_the_cache() {
    let bytes = isolator_weights();
    let s = setup(
        isolator_repo(bytes.clone()),
        None,
        None,
        Behaviour::default(),
    )
    .await;
    let options = isolator_options(&bytes);
    let (got, _) = isolator_fetch(&s, &options).await;
    let path = got.unwrap();
    assert_eq!(
        path,
        s.cache.join(format!(
            "models/inworld/voice-isolator/{MAIN}/denoiser_realtime.safetensors"
        ))
    );
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let asked = s.hub.seen().len();
    assert!(asked > 0);
    let (again, log) = isolator_fetch(&s, &options).await;
    assert_eq!(again.unwrap(), path);
    assert_eq!(
        s.hub.seen().len(),
        asked,
        "a restart asked the hub again: {log}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn isolator_weights_not_the_pins_are_refused_naming_the_file() {
    let bytes = isolator_weights();
    let s = setup(
        isolator_repo(bytes.clone()),
        None,
        None,
        Behaviour::default(),
    )
    .await;
    let mut options = isolator_options(&bytes);
    options.pin.sha256 = sha256(b"another file");
    let (got, _) = isolator_fetch(&s, &options).await;
    let err = got.unwrap_err();
    assert!(
        err.starts_with("the isolator: the weights: inworld/voice-isolator@")
            && err.contains("denoiser_realtime.safetensors: SHA-256"),
        "{err}"
    );
    let dir = s
        .cache
        .join(format!("models/inworld/voice-isolator/{MAIN}"));
    assert!(
        !dir.join("denoiser_realtime.safetensors").exists(),
        "{:?}",
        tree(&dir)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_weights_file_given_is_checked_against_the_pin_and_never_fetched() {
    let bytes = isolator_weights();
    let s = setup(
        isolator_repo(bytes.clone()),
        None,
        None,
        Behaviour::default(),
    )
    .await;
    let dir = tempfile::tempdir().unwrap();
    let given = dir.path().join("weights.safetensors");
    let mut options = isolator_options(&bytes);
    options.weights = Some(given.clone());

    std::fs::write(&given, &bytes).unwrap();
    let (got, _) = isolator_fetch(&s, &options).await;
    assert_eq!(got.unwrap(), given);

    let mut changed = bytes.clone();
    changed[1000] ^= 1;
    std::fs::write(&given, &changed).unwrap();
    let (got, _) = isolator_fetch(&s, &options).await;
    let err = got.unwrap_err();
    assert!(
        err.starts_with(&format!(
            "the isolator: --isolator-weights {}: SHA-256",
            given.display()
        )),
        "{err}"
    );

    std::fs::write(&given, &bytes[..1000]).unwrap();
    let (got, _) = isolator_fetch(&s, &options).await;
    let err = got.unwrap_err();
    assert!(err.contains("1000 bytes"), "{err}");
    assert!(s.hub.seen().is_empty(), "a given file fetched");
}

#[tokio::test(flavor = "multi_thread")]
async fn two_starts_sharing_a_cache_fetch_the_isolators_weights_once() {
    let behaviour = Behaviour {
        trickle: Some(Duration::from_millis(2)),
        ..Default::default()
    };
    let bytes = isolator_weights();
    let s = setup(isolator_repo(bytes.clone()), None, None, behaviour).await;
    let options = isolator_options(&bytes);
    let (a, b) = tokio::join!(isolator_fetch(&s, &options), isolator_fetch(&s, &options));
    let (a, b) = (a.0.unwrap(), b.0.unwrap());
    assert_eq!(a, b);
    assert_eq!(std::fs::read(&a).unwrap(), bytes);
    let cdn = s.hub.seen().iter().filter(|r| r.host == "cdn").count();
    assert_eq!(cdn, 1);
}
