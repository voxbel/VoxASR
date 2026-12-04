//! The server from a model maker's release, on the fake backend standing for
//! the cuda backend: the synthetic release, the real names and shapes scaled
//! down, converted into the runtime cache, then served.
#![cfg(feature = "fake")]

use std::ffi::OsStr;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sha2::Digest;
use tokio::io::AsyncBufReadExt;

fn release() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    voxasr_model::synthetic::write_release(dir.path());
    dir
}

/// A start of `voxasr serve` with `args`, or what it logged before it exited.
struct Started {
    child: tokio::process::Child,
    addr: SocketAddr,
    log: Arc<Mutex<String>>,
}

impl Started {
    fn log(&self) -> String {
        self.log.lock().unwrap().clone()
    }

    async fn stop(mut self) {
        let pid = self.child.id().unwrap().to_string();
        assert!(
            std::process::Command::new("kill")
                .args(["-TERM", &pid])
                .status()
                .unwrap()
                .success()
        );
        let status = tokio::time::timeout(Duration::from_secs(15), self.child.wait())
            .await
            .unwrap()
            .unwrap();
        assert!(status.success(), "{status}");
    }
}

async fn serve(args: &[&OsStr]) -> Result<Started, String> {
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
        .args([
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--grpc-port",
            "0",
        ])
        .args(args)
        .env_clear()
        .env("RUST_LOG", "info")
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut lines = tokio::io::BufReader::new(child.stderr.take().unwrap()).lines();
    let log = Arc::new(Mutex::new(String::new()));
    let addr = loop {
        let line = tokio::time::timeout(Duration::from_secs(60), lines.next_line())
            .await
            .expect("a log line")
            .unwrap();
        let Some(line) = line else {
            return Err(log.lock().unwrap().clone());
        };
        log.lock().unwrap().push_str(&format!("{line}\n"));
        if line.contains(" ready ")
            && let Some(rest) = line.split("addr=").nth(1)
        {
            break rest.split_whitespace().next().unwrap().parse().unwrap();
        }
    };
    let into = log.clone();
    tokio::spawn(async move {
        while let Ok(Some(line)) = lines.next_line().await {
            into.lock().unwrap().push_str(&format!("{line}\n"));
        }
    });
    Ok(Started { child, addr, log })
}

/// `--fake --model <release> --cache <cache>` and `more`.
async fn fake(release: &Path, cache: &Path, more: &[&str]) -> Result<Started, String> {
    let mut args = vec![
        OsStr::new("--fake"),
        OsStr::new("--model"),
        release.as_os_str(),
        OsStr::new("--cache"),
        cache.as_os_str(),
    ];
    args.extend(more.iter().map(OsStr::new));
    serve(&args).await
}

fn runtime_files(cache: &Path) -> Vec<PathBuf> {
    let mut out: Vec<_> = std::fs::read_dir(cache.join("runtime"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

fn line_with<'a>(log: &'a str, what: &str) -> &'a str {
    log.lines()
        .find(|l| l.contains(what))
        .unwrap_or_else(|| panic!("a line with {what:?} in\n{log}"))
}

/// GET `path`: the status and the whole response.
async fn get(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    tokio::io::AsyncWriteExt::write_all(
        &mut s,
        format!("GET {path} HTTP/1.1\r\nhost: x\r\nconnection: close\r\n\r\n").as_bytes(),
    )
    .await
    .unwrap();
    let mut out = String::new();
    tokio::io::AsyncReadExt::read_to_string(&mut s, &mut out)
        .await
        .unwrap();
    (out.split_whitespace().nth(1).unwrap().parse().unwrap(), out)
}

async fn ready(addr: SocketAddr) -> u16 {
    get(addr, "/ready").await.0
}

/// The calibration phase's seconds in `/metrics`, if there.
async fn calibration_seconds(addr: SocketAddr) -> Option<f64> {
    let (status, m) = get(addr, "/metrics").await;
    assert_eq!(status, 200, "{m}");
    m.lines()
        .find_map(|l| l.strip_prefix(r#"voxasr_startup_seconds{phase="calibration"} "#))
        .map(|v| v.trim().parse().unwrap())
}

/// A directory of the fake backend's calibration audio, or an empty one.
fn calibration_audio(with_it: bool) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    if with_it {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/tests/fixtures/steps.flac");
        std::fs::create_dir_all(dir.path().join("synthetic")).unwrap();
        std::fs::copy(fixture, dir.path().join("synthetic/steps.flac")).unwrap();
    }
    dir
}

fn scales_files(cache: &Path) -> Vec<PathBuf> {
    let mut out: Vec<_> = std::fs::read_dir(cache.join("scales"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

/// A release with no FP8 scales known calibrates at its first start, before
/// it is ready: the scales go to `<cache>/scales/<sha256 of
/// model.safetensors>.json`, the runtime file is FP8, and the start log says
/// so and where the scales came from. A later start takes the cache's scales
/// and calibrates nothing.
#[tokio::test(flavor = "multi_thread")]
async fn a_release_calibrates_at_its_first_start_and_a_later_start_takes_the_cache() {
    let (release, cache, audio) = (
        release(),
        tempfile::tempdir().unwrap(),
        calibration_audio(true),
    );
    let args = ["--calibration-audio", audio.path().to_str().unwrap()];
    let started = fake(release.path(), cache.path(), &args).await.unwrap();
    let log = started.log();
    let sha: String =
        sha2::Sha256::digest(std::fs::read(release.path().join("model.safetensors")).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
    let file = cache.path().join("scales").join(format!("{sha}.json"));
    assert_eq!(scales_files(cache.path()), std::slice::from_ref(&file));
    let line = line_with(&log, "the encoder's precision");
    for part in ["asked=\"auto\"", "running=\"fp8\"", "scales=\"calibrated"] {
        assert!(line.contains(part), "{part:?} in {line}");
    }
    let calibrated = log
        .find("FP8 scales calibrated")
        .expect("a calibration line");
    assert!(
        calibrated < log.find(" ready ").unwrap(),
        "calibrated before ready:\n{log}"
    );
    let logged: f64 = line_with(&log, "FP8 scales calibrated")
        .split_whitespace()
        .find_map(|w| w.strip_prefix("seconds="))
        .expect("the calibration's seconds")
        .parse()
        .unwrap();
    let phase = calibration_seconds(started.addr)
        .await
        .expect("the calibration phase in /metrics");
    assert!(
        (phase - logged).abs() <= 1e-9 * logged.max(1.0),
        "{phase} s in /metrics, {logged} s logged"
    );
    let files = runtime_files(cache.path());
    assert_eq!(files.len(), 1, "{files:?}");
    assert!(files[0].to_str().unwrap().ends_with(".fp8.safetensors"));
    assert_eq!(ready(started.addr).await, 200);
    started.stop().await;

    let again = fake(release.path(), cache.path(), &args).await.unwrap();
    let log = again.log();
    let line = line_with(&log, "the encoder's precision");
    assert!(
        line.contains("running=\"fp8\"")
            && line.contains(&format!("scales=\"{}\"", file.display())),
        "{line}"
    );
    assert!(!log.contains("FP8 scales calibrated"), "{log}");
    assert!(line_with(&log, "the runtime file").contains("made=\"found\""));
    assert_eq!(calibration_seconds(again.addr).await, None);
    again.stop().await;
}

/// A release with the language prompt under `--precision fp8` calibrates
/// on FLEURS's windows: its first start's scales are taken for FLEURS's
/// windows and refused for LibriSpeech's.
#[tokio::test(flavor = "multi_thread")]
async fn a_prompted_releases_first_fp8_start_writes_scales_of_fleurs_windows() {
    use voxasr_model::calibration::{Kind, read_scales};
    let (release, cache, audio) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        calibration_audio(true),
    );
    voxasr_model::synthetic::write_prompted(release.path());
    let args = [
        "--precision",
        "fp8",
        "--calibration-audio",
        audio.path().to_str().unwrap(),
    ];
    let started = fake(release.path(), cache.path(), &args).await.unwrap();
    let log = started.log();
    assert!(
        line_with(&log, "the encoder's precision").contains("running=\"fp8\""),
        "{log}"
    );
    started.stop().await;
    let sha: String =
        sha2::Sha256::digest(std::fs::read(release.path().join("model.safetensors")).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
    assert!(
        matches!(read_scales(cache.path(), &sha, Kind::Fleurs), Ok(Some(_))),
        "FLEURS's windows: {:?}",
        read_scales(cache.path(), &sha, Kind::Fleurs)
    );
    let other = read_scales(cache.path(), &sha, Kind::LibriSpeech);
    assert!(other.is_err(), "LibriSpeech's windows: {other:?}");
}

/// Under `--precision auto` a release with the language prompt runs fp16 and
/// calibrates nothing, its audio there or not, since its architecture's FP8 is
/// more than 0.3 points of word error rate over fp16 in some languages; the
/// start log says so and names `--precision fp8`. Scales an FP8 start left in
/// the cache do not move it.
#[tokio::test(flavor = "multi_thread")]
async fn a_prompted_release_runs_fp16_under_auto_without_calibrating() {
    let (release, cache, audio) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        calibration_audio(true),
    );
    voxasr_model::synthetic::write_prompted(release.path());
    let audio = ["--calibration-audio", audio.path().to_str().unwrap()];
    let fp16 = |log: &str| {
        let line = line_with(log, "the encoder's precision");
        for part in [
            "asked=\"auto\"",
            "running=\"fp16\"",
            "architecture runs fp16 under auto",
            "--precision fp8",
        ] {
            assert!(line.contains(part), "{part:?} in {line}");
        }
        for other in ["no FP8 activation scales", "calibration did not run"] {
            assert!(!line.contains(other), "{other:?} in {line}");
        }
        assert!(!log.contains("calibrating FP8"), "{log}");
    };
    let started = fake(release.path(), cache.path(), &audio).await.unwrap();
    fp16(&started.log());
    assert!(scales_files(cache.path()).is_empty());
    let files = runtime_files(cache.path());
    assert_eq!(files.len(), 1, "{files:?}");
    assert!(files[0].to_str().unwrap().ends_with(".fp16.safetensors"));
    assert_eq!(ready(started.addr).await, 200);
    started.stop().await;

    let fp8 = [&["--precision", "fp8"][..], &audio[..]].concat();
    let started = fake(release.path(), cache.path(), &fp8).await.unwrap();
    assert!(line_with(&started.log(), "the encoder's precision").contains("running=\"fp8\""));
    started.stop().await;
    assert_eq!(scales_files(cache.path()).len(), 1);
    let again = fake(release.path(), cache.path(), &audio).await.unwrap();
    fp16(&again.log());
    again.stop().await;
}

/// With no FP8 scales and a calibration that cannot run, `--precision auto`
/// runs fp16 and the start log says why calibration did not run; nothing
/// goes under scales/.
#[tokio::test(flavor = "multi_thread")]
async fn a_calibration_that_cannot_run_serves_fp16_and_the_log_says_why() {
    let (release, cache, audio) = (
        release(),
        tempfile::tempdir().unwrap(),
        calibration_audio(false),
    );
    let started = fake(
        release.path(),
        cache.path(),
        &["--calibration-audio", audio.path().to_str().unwrap()],
    )
    .await
    .unwrap();
    let log = started.log();
    let line = line_with(&log, "the encoder's precision");
    for part in [
        "asked=\"auto\"",
        "running=\"fp16\"",
        "calibration did not run",
        "lacks 1 of its 1 files",
    ] {
        assert!(line.contains(part), "{part:?} in {line}");
    }
    assert!(scales_files(cache.path()).is_empty());
    let files = runtime_files(cache.path());
    assert_eq!(files.len(), 1, "{files:?}");
    assert!(files[0].to_str().unwrap().ends_with(".fp16.safetensors"));
    assert_eq!(ready(started.addr).await, 200);
    started.stop().await;
}

/// `--precision fp16` neither calibrates nor reads the audio.
#[tokio::test(flavor = "multi_thread")]
async fn fp16_on_a_release_does_not_calibrate() {
    let (release, cache, audio) = (
        release(),
        tempfile::tempdir().unwrap(),
        calibration_audio(true),
    );
    let started = fake(
        release.path(),
        cache.path(),
        &[
            "--precision",
            "fp16",
            "--calibration-audio",
            audio.path().to_str().unwrap(),
        ],
    )
    .await
    .unwrap();
    let log = started.log();
    assert!(line_with(&log, "the encoder's precision").contains("running=\"fp16\""));
    assert!(!log.contains("calibrat"), "{log}");
    assert!(scales_files(cache.path()).is_empty());
    started.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_later_start_on_the_cache_maps_the_runtime_file_without_converting() {
    let (release, cache) = (release(), tempfile::tempdir().unwrap());
    fake(release.path(), cache.path(), &[])
        .await
        .unwrap()
        .stop()
        .await;
    let file = runtime_files(cache.path()).remove(0);
    let written = std::fs::metadata(&file).unwrap().modified().unwrap();
    let again = fake(release.path(), cache.path(), &[]).await.unwrap();
    let made = line_with(&again.log(), "the runtime file").to_owned();
    assert!(made.contains("made=\"found\""), "{made}");
    assert_eq!(runtime_files(cache.path()), std::slice::from_ref(&file));
    assert_eq!(
        std::fs::metadata(&file).unwrap().modified().unwrap(),
        written
    );
    again.stop().await;
}

/// `--precision fp8` with no scales and a calibration that cannot run is
/// refused, naming why and fp16.
#[tokio::test(flavor = "multi_thread")]
async fn fp8_on_a_release_with_no_calibration_is_refused_naming_why_and_fp16() {
    let (release, cache, audio) = (
        release(),
        tempfile::tempdir().unwrap(),
        calibration_audio(false),
    );
    let log = fake(
        release.path(),
        cache.path(),
        &[
            "--precision",
            "fp8",
            "--calibration-audio",
            audio.path().to_str().unwrap(),
        ],
    )
    .await
    .err()
    .expect("refused");
    let line = line_with(&log, "--precision fp8");
    assert!(
        line.contains("calibration did not run")
            && line.contains("lacks 1 of its 1 files")
            && line.contains("--precision fp16"),
        "{line}"
    );
    assert!(runtime_files(cache.path()).is_empty(), "nothing converted");
    assert!(scales_files(cache.path()).is_empty());
}

/// A release with no card the cuda backend runs on (no CUDA device 64 on
/// any host) is refused as a package is, naming why, with ONNX Runtime's
/// library given for the turn models.
#[tokio::test(flavor = "multi_thread")]
async fn a_release_with_no_usable_card_is_refused_naming_why() {
    let release = release();
    let args = [
        OsStr::new("--model"),
        release.path().as_os_str(),
        OsStr::new("--cache"),
        OsStr::new("/nonexistent-cache"),
        OsStr::new("--ort-dylib"),
        OsStr::new("o"),
        OsStr::new("--cuda-device"),
        OsStr::new("64"),
    ];
    let log = serve(&args).await.err().expect("refused");
    let line = line_with(&log, "ERROR");
    assert!(line.contains("no card the cuda backend runs on"), "{line}");
    for gone in ["ONNX Runtime", "the CPU", "--device"] {
        assert!(!line.contains(gone), "{gone:?} in {line}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_folder_with_neither_a_package_nor_a_release_is_refused_naming_both() {
    let (dir, cache) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let log = fake(dir.path(), cache.path(), &[])
        .await
        .err()
        .expect("refused");
    let line = line_with(&log, "ERROR");
    assert!(
        line.contains("manifest.json") && line.contains("config.json"),
        "{line}"
    );
}

/// What a stream's closing Metadata tells the client of the model: its
/// uuid, then the model info's name, version and arch, and the whole
/// message.
async fn model_info(addr: SocketAddr) -> (String, [String; 3], String) {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;
    let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
    let url = format!("ws://{addr}/v1/listen?encoding=linear16&sample_rate=16000");
    let (mut ws, _) = tokio_tungstenite::client_async(url, tcp).await.unwrap();
    ws.send(Message::Text(r#"{"type":"CloseStream"}"#.into()))
        .await
        .unwrap();
    while let Some(m) = ws.next().await {
        let Ok(Message::Text(t)) = m else { continue };
        let v: serde_json::Value = serde_json::from_str(&t).unwrap();
        if v["type"] == "Metadata" {
            let uuid = v["models"][0].as_str().unwrap().to_owned();
            let info = &v["model_info"][&uuid];
            let field = |k: &str| info[k].as_str().unwrap().to_owned();
            return (
                uuid.clone(),
                [field("name"), field("version"), field("arch")],
                t.to_string(),
            );
        }
    }
    panic!("no Metadata")
}

/// A release's model info names it without the server's paths: a folder by
/// its last component, or by `<repository>@<commit>` where it holds the
/// record of a fetch of these very files. Its version and uuid come from
/// its files: the same files in two folders give the same ones, other
/// weights others.
#[tokio::test(flavor = "multi_thread")]
async fn a_release_tells_clients_its_name_and_files_not_the_servers_paths() {
    let root = tempfile::tempdir().unwrap();
    let info_of = |dir: PathBuf| async move {
        let cache = tempfile::tempdir().unwrap();
        let started = fake(&dir, cache.path(), &[]).await.unwrap();
        let info = model_info(started.addr).await;
        started.stop().await;
        info
    };
    let a = root.path().join("srv/models/nemotron-a");
    let b = root.path().join("elsewhere/nemotron-b");
    for d in [&a, &b] {
        std::fs::create_dir_all(d).unwrap();
        voxasr_model::synthetic::write_release(d);
    }
    let (ua, ia, whole) = info_of(a.clone()).await;
    let (ub, ib, _) = info_of(b.clone()).await;
    assert_eq!(ia[0], "voxasr-160");
    assert_eq!(ia[2], "nemotron-a");
    assert_eq!(ib[2], "nemotron-b");
    assert_eq!(
        (&ua, &ia[1]),
        (&ub, &ib[1]),
        "the same files, the same uuid and version"
    );
    assert!(
        !whole.contains("srv/models") && !whole.contains(root.path().to_str().unwrap()),
        "{whole}"
    );

    // Other weights: another uuid and version.
    let c = root.path().join("nemotron-c");
    std::fs::create_dir_all(&c).unwrap();
    voxasr_model::synthetic::write_release_with(
        &c,
        |_| {},
        |data| {
            data.get_mut("joint.head.bias").unwrap()[0] += 1.0;
        },
    );
    let (uc, ic, _) = info_of(c).await;
    assert_ne!(uc, ua);
    assert_ne!(ic[1], ia[1]);

    // A fetched release's folder, its record naming these files.
    let hashes: serde_json::Map<String, serde_json::Value> = [
        "config.json",
        "model.safetensors",
        "processor_config.json",
        "tokenizer.json",
    ]
    .iter()
    .map(|f| {
        let sha = sha2::Sha256::digest(std::fs::read(a.join(f)).unwrap());
        let sha: String = sha.iter().map(|b| format!("{b:02x}")).collect();
        (
            f.to_string(),
            serde_json::json!({"listed": {"bytes": 0, "blob": "", "lfs": null}, "sha256": sha}),
        )
    })
    .collect();
    let record = |files: serde_json::Map<String, serde_json::Value>| serde_json::json!({"repository": "acme/asr", "commit": "3333333333333333333333333333333333333333", "files": files});
    std::fs::write(
        a.join("release.json"),
        serde_json::to_vec(&record(hashes.clone())).unwrap(),
    )
    .unwrap();
    let (ur, ir, _) = info_of(a.clone()).await;
    assert_eq!(ir[2], "acme/asr@3333333333333333333333333333333333333333");
    assert_eq!((&ur, &ir[1]), (&ua, &ia[1]));
    // A record of other files names nothing.
    let mut other = hashes;
    other.insert("model.safetensors".into(), serde_json::json!({"listed": {"bytes": 0, "blob": "", "lfs": null}, "sha256": "0".repeat(64)}));
    std::fs::write(
        a.join("release.json"),
        serde_json::to_vec(&record(other)).unwrap(),
    )
    .unwrap();
    assert_eq!(info_of(a).await.1[2], "nemotron-a");
}

/// `voxasr calibrate` with `args`: its exit status and what it logged.
async fn calibrate(args: &[&OsStr]) -> (std::process::ExitStatus, String) {
    let out = tokio::time::timeout(
        Duration::from_secs(120),
        tokio::process::Command::new(env!("CARGO_BIN_EXE_voxasr"))
            .arg("calibrate")
            .args(args)
            .env_clear()
            .env("RUST_LOG", "info")
            .output(),
    )
    .await
    .expect("calibrate ends")
    .unwrap();
    (
        out.status,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// `voxasr calibrate` makes the scales a first start would, into the
/// cache, and a start then takes them without calibrating; run again it
/// finds them and calibrates nothing.
#[tokio::test(flavor = "multi_thread")]
async fn calibrate_fills_the_cache_a_start_then_takes() {
    let (release, cache, audio) = (
        release(),
        tempfile::tempdir().unwrap(),
        calibration_audio(true),
    );
    let args = [
        OsStr::new("--fake"),
        OsStr::new("--model"),
        release.path().as_os_str(),
        OsStr::new("--cache"),
        cache.path().as_os_str(),
        OsStr::new("--calibration-audio"),
        audio.path().as_os_str(),
    ];
    let (status, log) = calibrate(&args).await;
    assert!(status.success(), "{status}\n{log}");
    let files = scales_files(cache.path());
    assert_eq!(files.len(), 1, "{files:?}");
    assert!(log.contains("FP8 scales calibrated"), "{log}");
    assert!(
        runtime_files(cache.path()).is_empty(),
        "no FP8 runtime file made: {log}"
    );
    let (status, log) = calibrate(&args).await;
    assert!(status.success(), "{status}\n{log}");
    assert!(!log.contains("FP8 scales calibrated"), "{log}");
    assert!(
        line_with(&log, "FP8 scales").contains(&files[0].display().to_string()),
        "{log}"
    );
    let started = fake(release.path(), cache.path(), &[]).await.unwrap();
    let log = started.log();
    let line = line_with(&log, "the encoder's precision");
    assert!(
        line.contains("running=\"fp8\"") && line.contains(&files[0].display().to_string()),
        "{line}"
    );
    assert!(!log.contains("FP8 scales calibrated"), "{log}");
    started.stop().await;
}

/// A calibration that cannot run fails naming why, and writes nothing; a
/// package, whose FP8 scales are its own, is refused.
#[tokio::test(flavor = "multi_thread")]
async fn calibrate_fails_naming_why_and_refuses_a_package() {
    let (release, cache, audio) = (
        release(),
        tempfile::tempdir().unwrap(),
        calibration_audio(false),
    );
    let (status, log) = calibrate(&[
        OsStr::new("--fake"),
        OsStr::new("--model"),
        release.path().as_os_str(),
        OsStr::new("--cache"),
        cache.path().as_os_str(),
        OsStr::new("--calibration-audio"),
        audio.path().as_os_str(),
    ])
    .await;
    assert!(!status.success(), "{log}");
    assert!(log.contains("lacks 1 of its 1 files"), "{log}");
    assert!(scales_files(cache.path()).is_empty());
    let package = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(package.path()).unwrap();
    let (status, log) = calibrate(&[
        OsStr::new("--fake"),
        OsStr::new("--model"),
        package.path().as_os_str(),
        OsStr::new("--cache"),
        cache.path().as_os_str(),
    ])
    .await;
    assert!(!status.success(), "{log}");
    assert!(
        log.contains("a package") && log.contains("release"),
        "{log}"
    );
}
