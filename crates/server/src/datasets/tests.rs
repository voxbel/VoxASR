//! The fetch against a local https server serving archives laid out as
//! OpenSLR's LibriSpeech ones are: `LibriSpeech/<set>/<speaker>/<chapter>/`,
//! each utterance a `.flac` beside its chapter's transcript.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use axum::extract::{Path as UrlPath, State};
use axum::http::StatusCode;
use axum::routing::get;

use super::*;

/// A LibriSpeech file name's utterance id.
fn stem(file: &str) -> &str {
    file.strip_suffix(".flac").expect("<id>.flac")
}

fn sha(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

/// A gzipped tar of `files` (path, bytes) under `LibriSpeech/<set>/`.
fn archive(set: &str, files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut tar = tar::Builder::new(gz);
    for (name, bytes) in files {
        let mut h = tar::Header::new_gnu();
        h.set_size(bytes.len() as u64);
        h.set_mode(0o644);
        h.set_cksum();
        tar.append_data(
            &mut h,
            format!("LibriSpeech/{set}/{name}"),
            bytes.as_slice(),
        )
        .unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap()
}

/// An utterance's path in its chapter, and some bytes of its own.
fn utterance(id: &str) -> (String, Vec<u8>) {
    let mut parts = id.split('-');
    let (speaker, chapter) = (parts.next().unwrap(), parts.next().unwrap());
    (
        format!("{speaker}/{chapter}/{id}.flac"),
        format!("fLaC {id}").repeat(50).into_bytes(),
    )
}

struct Served {
    files: BTreeMap<String, Vec<u8>>,
    hits: AtomicUsize,
}

async fn file(
    UrlPath(name): UrlPath<String>,
    State(s): State<Arc<Served>>,
) -> Result<Vec<u8>, StatusCode> {
    s.hits.fetch_add(1, Ordering::SeqCst);
    s.files.get(&name).cloned().ok_or(StatusCode::NOT_FOUND)
}

/// A file of `files` 8 KiB at a time, 50 ms apart: about 160 KB/s.
async fn slow(
    UrlPath(name): UrlPath<String>,
    State(s): State<Arc<Served>>,
) -> Result<axum::body::Body, StatusCode> {
    s.hits.fetch_add(1, Ordering::SeqCst);
    let bytes = s.files.get(&name).cloned().ok_or(StatusCode::NOT_FOUND)?;
    let chunks = futures_util::stream::unfold((bytes, 0), |(bytes, at)| async move {
        if at >= bytes.len() {
            return None;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let end = (at + 8192).min(bytes.len());
        let chunk = axum::body::Bytes::copy_from_slice(&bytes[at..end]);
        Some((Ok::<_, std::io::Error>(chunk), (bytes, end)))
    });
    Ok(axum::body::Body::from_stream(chunks))
}

/// `n` bytes no compressor shrinks, the same each call.
fn noise(n: usize) -> Vec<u8> {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

/// `files` over https at `<base>/<name>`, and at `<base>/slow/<name>` 8 KiB
/// at a time; the base, the request count and a
/// fetcher trusting only this server.
async fn serve(files: BTreeMap<String, Vec<u8>>) -> (String, Arc<Served>, Fetcher) {
    serve_timed(files, crate::fetch::Timeouts::default()).await
}

/// `serve`, its fetcher on `timeouts`.
async fn serve_timed(
    files: BTreeMap<String, Vec<u8>>,
    timeouts: crate::fetch::Timeouts,
) -> (String, Arc<Served>, Fetcher) {
    let rcgen::CertifiedKey { cert, signing_key } =
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (c, k) = (dir.path().join("cert.pem"), dir.path().join("key.pem"));
    std::fs::write(&c, cert.pem()).unwrap();
    std::fs::write(&k, signing_key.serialize_pem()).unwrap();
    let config = crate::tls::config(&c, &k).unwrap();
    let served = Arc::new(Served {
        files,
        hits: AtomicUsize::new(0),
    });
    let app = axum::Router::new()
        .route("/{name}", get(file))
        .route("/slow/{name}", get(slow))
        .with_state(served.clone());
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = tcp.local_addr().unwrap().port();
    tokio::spawn(axum::serve(crate::tls::Listener::new(tcp, config), app).into_future());
    (
        format!("https://127.0.0.1:{port}"),
        served,
        Fetcher::with(vec![cert.der().clone()], timeouts),
    )
}

/// Two sets, each with two utterances wanted and one not, beside a
/// transcript; the archives, the files wanted, and the unwanted's ids.
struct Sets {
    archives: BTreeMap<String, Vec<u8>>,
    wanted: Vec<Wanted>,
    unwanted: Vec<String>,
}

fn sets() -> Sets {
    let mut archives = BTreeMap::new();
    let (mut wanted, mut unwanted) = (Vec::new(), Vec::new());
    for (set, ids, other) in [
        (
            "dev-clean",
            ["84-121123-0000", "84-121123-0001"],
            "84-121123-0002",
        ),
        (
            "dev-other",
            ["116-288045-0000", "700-122866-0003"],
            "116-288045-0001",
        ),
    ] {
        let mut p = ids[0].split('-');
        let (speaker, chapter) = (p.next().unwrap(), p.next().unwrap());
        let mut files = vec![(
            format!("{speaker}/{chapter}/{speaker}-{chapter}.trans.txt"),
            format!("{} GO DO YOU HEAR\n", ids[0]).into_bytes(),
        )];
        for id in ids.iter().chain([&other]) {
            files.push(utterance(id));
        }
        for id in ids {
            wanted.push(Wanted {
                set: set.into(),
                file: format!("{id}.flac"),
                sha256: sha(&utterance(id).1),
            });
        }
        unwanted.push(other.to_string());
        let named: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        archives.insert(format!("{set}.tar.gz"), archive(set, &named));
    }
    Sets {
        archives,
        wanted,
        unwanted,
    }
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// The code's archives for `served`, at `base`.
fn archives_at(base: &str, served: &BTreeMap<String, Vec<u8>>) -> Vec<Archive> {
    ["dev-clean", "dev-other"]
        .map(|set| {
            let bytes = &served[&format!("{set}.tar.gz")];
            Archive {
                set: leak(set.into()),
                urls: Box::leak(vec![leak(format!("{base}/{set}.tar.gz"))].into_boxed_slice()),
                bytes: bytes.len() as u64,
                sha256: leak(sha(bytes)),
            }
        })
        .to_vec()
}

async fn run(
    f: Arc<Fetcher>,
    archives: Vec<Archive>,
    wanted: Vec<Wanted>,
    dir: PathBuf,
) -> Result<(), String> {
    tokio::task::spawn_blocking(move || {
        fetch(&f, &archives, &wanted, &dir, &AtomicBool::new(false)).map_err(|e| e.to_string())
    })
    .await
    .unwrap()
}

/// Every file under `dir`, relative to it.
fn tree(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            match p.is_dir() {
                true => stack.push(p),
                false => out.push(p.strip_prefix(dir).unwrap().display().to_string()),
            }
        }
    }
    out.sort();
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn only_the_wanted_utterances_are_kept_and_a_second_fetch_asks_for_nothing() {
    let s = sets();
    let (base, served, fetcher) = serve(s.archives.clone()).await;
    let f = Arc::new(fetcher);
    let dir = tempfile::tempdir().unwrap();
    let archives = archives_at(&base, &s.archives);
    run(
        f.clone(),
        archives.clone(),
        s.wanted.clone(),
        dir.path().into(),
    )
    .await
    .unwrap();
    let mut want: Vec<String> = s
        .wanted
        .iter()
        .map(|w| format!("{}/{}", w.set, w.file))
        .collect();
    want.sort();
    assert_eq!(
        tree(dir.path()),
        want,
        "the wanted files alone, no archive, no part"
    );
    for w in &s.wanted {
        assert_eq!(
            std::fs::read(w.path(dir.path())).unwrap(),
            utterance(stem(&w.file)).1
        );
    }
    assert!(
        s.unwanted
            .iter()
            .all(|id| !want.iter().any(|p| p.contains(id.as_str())))
    );
    assert!(present(dir.path(), &s.wanted));
    assert_eq!(served.hits.load(Ordering::SeqCst), 2);
    run(f, archives, s.wanted, dir.path().into()).await.unwrap();
    assert_eq!(served.hits.load(Ordering::SeqCst), 2, "no request");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_archive_not_as_the_code_gives_it_leaves_nothing_under_a_name() {
    let s = sets();
    let (base, _, fetcher) = serve(s.archives.clone()).await;
    let f = Arc::new(fetcher);
    for (what, edit) in [
        (
            "SHA-256",
            (|a: &mut Archive| a.sha256 = leak("0".repeat(64))) as fn(&mut Archive),
        ),
        ("bytes", |a: &mut Archive| a.bytes -= 1),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut archives = archives_at(&base, &s.archives);
        edit(&mut archives[0]);
        let e = run(f.clone(), archives, s.wanted.clone(), dir.path().into())
            .await
            .unwrap_err();
        assert!(e.contains("dev-clean") && e.contains(what), "{e}");
        assert!(
            tree(dir.path()).is_empty(),
            "{what}: {:?}",
            tree(dir.path())
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wanted_file_of_another_hash_or_missing_from_its_archive_is_refused_naming_it() {
    let s = sets();
    let (base, _, fetcher) = serve(s.archives.clone()).await;
    let f = Arc::new(fetcher);
    let archives = archives_at(&base, &s.archives);
    let dir = tempfile::tempdir().unwrap();
    let mut wanted = s.wanted.clone();
    wanted[1].sha256 = "0".repeat(64);
    let e = run(f.clone(), archives.clone(), wanted, dir.path().into())
        .await
        .unwrap_err();
    assert!(
        e.contains(&s.wanted[1].file) && e.contains("SHA-256"),
        "{e}"
    );
    assert!(
        !tree(dir.path()).iter().any(|p| p.ends_with(".flac")),
        "{:?}",
        tree(dir.path())
    );
    let mut wanted = s.wanted.clone();
    wanted.push(Wanted {
        set: "dev-other".into(),
        file: "999-1-0000.flac".into(),
        sha256: "0".repeat(64),
    });
    let e = run(f, archives, wanted, dir.path().into())
        .await
        .unwrap_err();
    assert!(
        e.contains("dev-other: 999-1-0000.flac is not in its archive"),
        "{e}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_set_stop_ends_the_fetch_before_any_other_url() {
    let s = sets();
    let (base, served, fetcher) = serve(s.archives.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let archives = with_urls(archives_at(&base, &s.archives), |a| {
        vec![a.urls[0].to_owned(), a.urls[0].to_owned()]
    });
    let (wanted, at) = (s.wanted.clone(), dir.path().to_path_buf());
    let e = tokio::task::spawn_blocking(move || {
        fetch(&fetcher, &archives, &wanted, &at, &AtomicBool::new(true)).unwrap_err()
    })
    .await
    .unwrap();
    assert!(e.to_string().contains("stopped"), "{e}");
    assert_eq!(
        served.hits.load(Ordering::SeqCst),
        0,
        "no request once stopped"
    );
    assert!(tree(dir.path()).iter().all(|p| !p.ends_with(".flac")));
}

/// A stop set part way through an archive ends the fetch at its next read,
/// within a second, and keeps nothing of it.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_set_mid_archive_ends_the_fetch_within_a_second() {
    let s = sets();
    // Three megabytes ahead of the wanted files: about 20 s at the slow route's rate.
    let ids = ["84-121123-0000", "84-121123-0001"];
    let mut files = vec![("84/121123/filler.flac".to_owned(), noise(3 << 20))];
    files.extend(ids.map(utterance));
    let named: Vec<(&str, Vec<u8>)> = files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
    let mut served = s.archives.clone();
    served.insert("dev-clean.tar.gz".into(), archive("dev-clean", &named));
    let (base, hits, fetcher) = serve(served.clone()).await;
    let archives = with_urls(archives_at(&base, &served), |a| {
        let slow = a.urls[0].replacen(&base, &format!("{base}/slow"), 1);
        vec![slow.clone(), slow]
    });
    let wanted: Vec<Wanted> = s
        .wanted
        .iter()
        .filter(|w| w.set == "dev-clean")
        .cloned()
        .collect();
    let (dir, stop) = (
        tempfile::tempdir().unwrap(),
        Arc::new(AtomicBool::new(false)),
    );
    let (at, set) = (dir.path().to_path_buf(), stop.clone());
    let fetching = tokio::task::spawn_blocking(move || {
        fetch(&fetcher, &archives, &wanted, &at, &set).map_err(|e| e.to_string())
    });
    while hits.hits.load(Ordering::SeqCst) == 0 {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    stop.store(true, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    let e = tokio::time::timeout(std::time::Duration::from_secs(5), fetching)
        .await
        .expect("the fetch ended within 5 s of the stop")
        .unwrap()
        .unwrap_err();
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(1),
        "{:?} after the stop",
        t0.elapsed()
    );
    assert!(e.contains("stopped"), "{e}");
    assert_eq!(hits.hits.load(Ordering::SeqCst), 1, "no URL after the stop");
    assert!(
        tree(dir.path()).iter().all(|p| !p.ends_with(".flac")),
        "{:?}",
        tree(dir.path())
    );
}

/// A wanted file under its name with other bytes is not the file: its set
/// is fetched again and the file replaced.
#[tokio::test(flavor = "multi_thread")]
async fn a_wanted_path_holding_other_bytes_is_fetched_over() {
    let s = sets();
    let (base, served, fetcher) = serve(s.archives.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    for w in &s.wanted {
        std::fs::create_dir_all(w.path(dir.path()).parent().unwrap()).unwrap();
        std::fs::write(w.path(dir.path()), utterance(stem(&w.file)).1).unwrap();
    }
    let wrong = &s.wanted[0];
    std::fs::write(wrong.path(dir.path()), b"other bytes").unwrap();
    run(
        Arc::new(fetcher),
        archives_at(&base, &s.archives),
        s.wanted.clone(),
        dir.path().into(),
    )
    .await
    .unwrap();
    assert_eq!(
        served.hits.load(Ordering::SeqCst),
        1,
        "{}'s set alone",
        wrong.file
    );
    assert_eq!(
        std::fs::read(wrong.path(dir.path())).unwrap(),
        utterance(stem(&wrong.file)).1
    );
}

/// What follows the tar's end is the archive's too: bytes there, more than
/// the decoder takes ahead, count to its size and hash.
#[tokio::test(flavor = "multi_thread")]
async fn bytes_after_the_tars_end_count_to_the_archives_size_and_hash() {
    let s = sets();
    let ids = ["84-121123-0000", "84-121123-0001"];
    let mut tar = tar::Builder::new(Vec::new());
    for (name, bytes) in ids.map(utterance) {
        let mut h = tar::Header::new_gnu();
        h.set_size(bytes.len() as u64);
        h.set_mode(0o644);
        h.set_cksum();
        tar.append_data(
            &mut h,
            format!("LibriSpeech/dev-clean/{name}"),
            bytes.as_slice(),
        )
        .unwrap();
    }
    let mut raw = tar.into_inner().unwrap();
    raw.extend(noise(256 << 10));
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    gz.write_all(&raw).unwrap();
    let mut served = s.archives.clone();
    served.insert("dev-clean.tar.gz".into(), gz.finish().unwrap());
    let (base, _, fetcher) = serve(served.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    run(
        Arc::new(fetcher),
        archives_at(&base, &served),
        s.wanted.clone(),
        dir.path().into(),
    )
    .await
    .unwrap();
    assert!(present(dir.path(), &s.wanted));
}

/// `archives` with each one's URLs as `urls` gives them.
fn with_urls(archives: Vec<Archive>, urls: impl Fn(&Archive) -> Vec<String>) -> Vec<Archive> {
    archives
        .into_iter()
        .map(|a| Archive {
            urls: Box::leak(
                urls(&a)
                    .into_iter()
                    .map(leak)
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            ..a
        })
        .collect()
}

/// A mirror that is down, or serves another archive, gives way to the next
/// URL; the archive the code gives is kept and nothing of the other.
#[tokio::test(flavor = "multi_thread")]
async fn a_url_that_fails_gives_way_to_the_next() {
    let s = sets();
    let mut served = s.archives.clone();
    served.insert(
        "other.tar.gz".into(),
        archive("dev-clean", &[("84/121123/x.flac", vec![7; 99])]),
    );
    let (base, hits, fetcher) = serve(served).await;
    let f = Arc::new(fetcher);
    let dir = tempfile::tempdir().unwrap();
    let archives = with_urls(archives_at(&base, &s.archives), |a| {
        vec![
            format!("{base}/missing.tar.gz"),
            format!("{base}/other.tar.gz"),
            a.urls[0].to_owned(),
            a.urls[0].to_owned(),
        ]
    });
    run(f, archives, s.wanted.clone(), dir.path().into())
        .await
        .unwrap();
    let mut want: Vec<String> = s
        .wanted
        .iter()
        .map(|w| format!("{}/{}", w.set, w.file))
        .collect();
    want.sort();
    assert_eq!(tree(dir.path()), want);
    assert_eq!(
        hits.hits.load(Ordering::SeqCst),
        6,
        "three URLs a set, none after the one that gave it"
    );
}

/// With every URL failing, the error names each one and why.
#[tokio::test(flavor = "multi_thread")]
async fn every_url_failing_is_refused_naming_each() {
    let s = sets();
    let (base, _, fetcher) = serve(s.archives.clone()).await;
    let dir = tempfile::tempdir().unwrap();
    let archives = with_urls(archives_at(&base, &s.archives), |a| {
        vec![
            format!("{base}/missing.tar.gz"),
            format!("{base}/dev-other.tar.gz"),
        ]
        .into_iter()
        .map(|u| {
            if a.set == "dev-clean" {
                u
            } else {
                a.urls[0].to_owned()
            }
        })
        .collect()
    });
    let e = run(Arc::new(fetcher), archives, s.wanted, dir.path().into())
        .await
        .unwrap_err();
    assert!(
        e.contains(&format!("{base}/missing.tar.gz: ")) && e.contains("404"),
        "{e}"
    );
    assert!(
        e.contains(&format!("{base}/dev-other.tar.gz: ")) && e.contains("bytes the code gives"),
        "{e}"
    );
    assert!(
        tree(dir.path()).iter().all(|p| !p.ends_with(".flac")),
        "{:?}",
        tree(dir.path())
    );
}

/// The list is calibration's utterances, each once, every hash 64 hex digits.
#[test]
fn the_list_is_every_utterance_the_windows_name() {
    let list = librispeech();
    let named: Vec<(&str, &str)> = list
        .iter()
        .map(|w| (w.set.as_str(), stem(&w.file)))
        .collect();
    let want: Vec<(&str, &str)> = voxasr_model::calibration::utterances(Kind::LibriSpeech)
        .into_iter()
        .collect();
    assert_eq!(named, want);
    assert!(list.iter().all(|w| {
        w.sha256.len() == 64
            && w.sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }));
}

/// tools/wer/prepare.py fetches the same archives for the WER harness and
/// the package's calibration; both give each the same SHA-256.
#[test]
fn guard_the_archives_are_prepare_pys() {
    let prepare = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/wer/prepare.py"),
    )
    .unwrap();
    assert_eq!(ARCHIVES.map(|a| a.set), ["dev-clean", "dev-other"]);
    for a in ARCHIVES {
        assert!(
            prepare.contains(&format!("\"{}\": \"{}\"", a.set, a.sha256)),
            "{}: {}",
            a.set,
            a.sha256
        );
        assert!(
            a.urls
                .iter()
                .all(|u| u.ends_with(&format!("/resources/12/{}.tar.gz", a.set)))
        );
    }
}

/// The code's archives from OpenSLR itself give every listed utterance:
///
///     VOXASR_DATASETS=<empty dir> cargo nextest run -p voxasr-server --all-features \
///         --run-ignored only -E 'test(probe_openslr_)'
#[test]
#[ignore = "a probe: fetches about 650 MB from OpenSLR; run it by name"]
fn probe_openslr_gives_every_listed_utterance() {
    let dir = PathBuf::from(std::env::var_os("VOXASR_DATASETS").expect("VOXASR_DATASETS"));
    let t0 = std::time::Instant::now();
    let wanted = librispeech();
    fetch(
        &Fetcher::native().unwrap(),
        &ARCHIVES,
        &wanted,
        &dir,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(present(&dir, &wanted));
    assert_eq!(tree(&dir).len(), wanted.len());
    println!(
        "{} files in {:.0} s",
        wanted.len(),
        t0.elapsed().as_secs_f64()
    );
    // Each decodes as ffmpeg decodes it.
    let mut samples = 0;
    for w in &wanted {
        let path = w.path(&dir);
        let ours = voxasr_audio::flac::decode(&std::fs::read(&path).unwrap()).unwrap();
        let out = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(&path)
            .args(["-f", "s16le", "-"])
            .output()
            .expect("ffmpeg runs");
        assert!(out.status.success(), "{}", path.display());
        let theirs: Vec<i16> = out
            .stdout
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert!(ours == theirs, "{}: not ffmpeg's samples", path.display());
        samples += ours.len();
    }
    println!("{samples} samples, each as ffmpeg decodes it");
}

/// A source whose connect hangs (TEST-NET-1 answers nothing) gives way to the
/// next within the calibration fetch's connect timeout, seconds.
#[tokio::test(flavor = "multi_thread")]
async fn a_url_that_does_not_answer_gives_way_within_seconds() {
    let s = sets();
    let (base, _, fetcher) = serve_timed(s.archives.clone(), TIMEOUTS).await;
    let f = Arc::new(fetcher);
    let dir = tempfile::tempdir().unwrap();
    let archives = with_urls(archives_at(&base, &s.archives), |a| {
        vec![
            "https://192.0.2.1/archive.tar.gz".into(),
            a.urls[0].to_owned(),
        ]
    });
    let t0 = std::time::Instant::now();
    run(f, archives, s.wanted, dir.path().into()).await.unwrap();
    let took = t0.elapsed();
    assert!(
        took < std::time::Duration::from_secs(15),
        "{took:?} for two unanswered connects"
    );
}

/// fleurs.sha256 lists every recording the FLEURS windows name, each with a
/// SHA-256, under its configuration.
#[test]
fn the_fleurs_list_is_every_recording_its_windows_name() {
    let list = wanted(Kind::Fleurs);
    let named: Vec<(&str, &str)> = list
        .iter()
        .map(|w| (w.set.as_str(), w.file.as_str()))
        .collect();
    let want: Vec<(&str, &str)> = voxasr_model::calibration::utterances(Kind::Fleurs)
        .into_iter()
        .collect();
    assert_eq!(named, want);
    assert!(
        list.iter()
            .all(|w| w.file.ends_with(".wav") && w.sha256.len() == 64)
    );
    assert_eq!(wanted(Kind::LibriSpeech), librispeech());
}

/// The FLEURS archives are the six configurations' dev sets at the pinned
/// revision, 1,193,604,703 bytes in all.
#[test]
fn the_fleurs_archives_are_the_six_dev_sets_at_the_pinned_revision() {
    let sets = FLEURS_ARCHIVES.map(|a| a.set);
    assert_eq!(
        sets,
        ["en_us", "de_de", "es_419", "fr_fr", "ja_jp", "cmn_hans_cn"]
    );
    assert_eq!(
        FLEURS_ARCHIVES.iter().map(|a| a.bytes).sum::<u64>(),
        1_193_604_703
    );
    for a in FLEURS_ARCHIVES {
        assert_eq!(
            a.urls,
            [format!(
                "https://huggingface.co/datasets/google/fleurs/resolve/\
                 70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/{}/audio/dev.tar.gz",
                a.set
            )],
            "{}",
            a.set
        );
        assert_eq!(a.sha256.len(), 64, "{}", a.set);
    }
    assert_eq!(archives(Kind::Fleurs), FLEURS_ARCHIVES);
    assert_eq!(archives(Kind::LibriSpeech), ARCHIVES);
}

/// A gzipped tar of `files` under `dev/`, as FLEURS's dev archives hold them.
fn fleurs_archive(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut tar = tar::Builder::new(gz);
    for (name, bytes) in files {
        let mut h = tar::Header::new_gnu();
        h.set_size(bytes.len() as u64);
        h.set_mode(0o644);
        h.set_cksum();
        tar.append_data(&mut h, format!("dev/{name}"), bytes.as_slice())
            .unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap()
}

/// A listed `.wav` is kept by its file name, the others in its archive left;
/// one whose bytes are not its listed hash is refused, naming it.
#[tokio::test(flavor = "multi_thread")]
async fn a_listed_wav_is_kept_by_its_file_name_and_one_of_another_hash_refused() {
    let rec = |n: &str| format!("RIFF {n}").repeat(40).into_bytes();
    let files = [
        ("1.wav", rec("1")),
        ("2.wav", rec("2")),
        ("3.wav", rec("3")),
    ];
    let tarball = fleurs_archive(
        &files
            .iter()
            .map(|(n, b)| (*n, b.clone()))
            .collect::<Vec<_>>(),
    );
    let served = BTreeMap::from([("en_us.tar.gz".to_owned(), tarball.clone())]);
    let (base, _, fetcher) = serve(served).await;
    let f = Arc::new(fetcher);
    let archives = vec![Archive {
        set: "en_us",
        urls: Box::leak(vec![leak(format!("{base}/en_us.tar.gz"))].into_boxed_slice()),
        bytes: tarball.len() as u64,
        sha256: leak(sha(&tarball)),
    }];
    let want = |file: &str, bytes: &[u8]| Wanted {
        set: "en_us".into(),
        file: file.into(),
        sha256: sha(bytes),
    };
    let dir = tempfile::tempdir().unwrap();
    let wanted = vec![want("1.wav", &files[0].1), want("3.wav", &files[2].1)];
    run(
        f.clone(),
        archives.clone(),
        wanted.clone(),
        dir.path().into(),
    )
    .await
    .unwrap();
    assert_eq!(tree(dir.path()), ["en_us/1.wav", "en_us/3.wav"]);
    assert_eq!(
        std::fs::read(dir.path().join("en_us/3.wav")).unwrap(),
        files[2].1
    );
    let other = tempfile::tempdir().unwrap();
    let e = run(
        f,
        archives,
        vec![want("2.wav", b"other bytes")],
        other.path().into(),
    )
    .await
    .unwrap_err();
    assert!(e.contains("2.wav") && e.contains("SHA-256"), "{e}");
    assert!(tree(other.path()).is_empty(), "{:?}", tree(other.path()));
}
