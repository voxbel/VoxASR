//! The engine in this process gives where its endpointer decided. The
//! server's `speech_final` for the same audio, sent in real time, comes no
//! sooner than the audio there was sent, and a tick or two after it.

use std::time::Duration;

use voxasr_engine::engine::{Config, Event};
use voxasr_loadgen::fires::{RATE, Stream, fires, run};
use voxasr_loadgen::wer::listen;
use voxasr_model::Package;
use voxasr_server::{Device, FakeDevice, Floors, Holds, Options, Server, Source};

const LOOKAHEAD_MS: u32 = 160;
const STOP_MS: u32 = 640;
/// The client sends 20 ms of audio every 20 ms.
const CHUNK_MS: f64 = 20.0;

async fn server(dir: &std::path::Path) -> Server {
    Server::start(Options {
        model: Source::Dir(dir.to_owned()),
        cache: dir.join("cache"),
        lookaheads: vec![],
        max_streams: Some(4),
        tick_rule: true,
        cores: 8,
        spare_rows: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        grpc: None,
        precision: None,
        tls: None,
        api_keys: vec![],
        device: Device::Fake(FakeDevice {
            warm_up: Duration::ZERO,
            fp8: true,
            ..Default::default()
        }),
        tick: Duration::from_millis(20),
        idle_timeout: Duration::from_secs(10),
        lame_duck: Duration::ZERO,
        drain_timeout: Duration::from_secs(1),
        segment: Duration::from_secs(60),
        min_endpointing: Some(Floors::Every(Duration::ZERO)),
        word_hold: Holds::Every(0),
        cache_lock_timeout: Duration::from_secs(60),
        max_step_runs: 4,
        max_step_rows: Some(256),
        calibration_audio: None,
        max_file_bytes: 25 << 20,
        language: None,
        isolator: Default::default(),
        turns: Default::default(),
    })
    .await
    .unwrap()
}

/// A second of tone, 1.2 s of silence, a second of tone: the fake emits a
/// token on every frame with sound.
fn speech() -> Vec<f32> {
    let tone = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
            .collect()
    };
    [tone(16_000), vec![0.0; 19_200], tone(16_000)].concat()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_speech_final_sent_in_real_time_arrives_at_its_fire_position() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let package = Package::open(dir.path()).unwrap();
    let x = speech();

    let at = dir.path().to_owned();
    let got = run(
        move || {
            let mut package = Package::open(&at).map_err(|e| e.to_string())?;
            let names = voxasr_server::fake::files(&package, &[LOOKAHEAD_MS]);
            package
                .check(names.iter().map(String::as_str))
                .map_err(|e| e.to_string())?;
            let mut config = Config::new(
                package.features(),
                package.filterbank.clone(),
                package.text(),
            );
            config.max_streams = 1;
            let backend = voxasr_server::fake::backend(&package, 4, 3, &[LOOKAHEAD_MS])
                .map_err(|e| e.to_string())?;
            Ok((config, backend))
        },
        LOOKAHEAD_MS,
        vec![Stream {
            id: "a".into(),
            audio: Box::new({
                let x = x.clone();
                move || Ok(x)
            }),
            endpointing_ms: STOP_MS,
        }],
        1,
    )
    .await
    .unwrap();
    assert_eq!(got.len(), 1);
    let framing = package.framing(package.lookahead(LOOKAHEAD_MS).unwrap());
    let features = package.features();
    let fired: Vec<f64> = fires(&got[0].1, framing, features.hop_length, features.win_length)
        .iter()
        .map(|&s| s as f64 * 1000.0 / RATE as f64)
        .collect();
    let texts: Vec<&str> = got[0]
        .1
        .iter()
        .filter_map(|e| match e {
            Event::Final { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(fired.len(), 1, "one endpoint, in the silence: {texts:?}");

    let server = server(dir.path()).await;
    let linear16: Vec<u8> = x
        .iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect();
    let results = listen(
        server.addr(),
        &format!(
            "encoding=linear16&sample_rate=16000&model=voxasr-{LOOKAHEAD_MS}&interim_results=false&endpointing={STOP_MS}"
        ),
        &linear16,
        640,
        Duration::from_secs_f64(CHUNK_MS / 1000.0),
    )
    .await
    .unwrap();
    let ends: Vec<_> = results
        .iter()
        .filter(|r| r["speech_final"] == true)
        .collect();
    assert_eq!(ends.len(), fired.len(), "{results:?}");
    let wire: Vec<&str> = results
        .iter()
        .map(|r| {
            r["channel"]["alternatives"][0]["transcript"]
                .as_str()
                .unwrap()
        })
        .collect();
    assert_eq!(
        wire, texts,
        "the same utterances in this process as on the wire"
    );
    for (r, fire) in ends.iter().zip(&fired) {
        let arrived = r["arrived_s"].as_f64().expect("arrived_s") * 1000.0;
        // By `arrived` the client had sent the audio up to `arrived` plus a chunk.
        assert!(
            arrived + CHUNK_MS >= *fire,
            "the speech_final came at {arrived:.0} ms, before the audio at its fire position, {fire:.0} ms, was sent"
        );
        assert!(
            arrived <= fire + 400.0,
            "the speech_final came at {arrived:.0} ms, long after its fire position, {fire:.0} ms"
        );
        let end = (r["start"].as_f64().unwrap() + r["duration"].as_f64().unwrap()) * 1000.0;
        assert!(
            end + f64::from(STOP_MS) <= *fire,
            "the Results end at the last word, {end:.0} ms, a stop before the fire position, {fire:.0} ms"
        );
    }
    server.drain().await;
}

/// A closed stream's slot comes back only at the end of the engine's tick,
/// so a stream that opens as another closes can find every slot taken. Here
/// every stream past the first does: two at a time on one slot. Each waits
/// for the slot rather than failing the run.
#[tokio::test(flavor = "multi_thread")]
async fn a_stream_that_finds_every_slot_taken_waits_for_one() {
    let dir = tempfile::tempdir().unwrap();
    voxasr_server::fake::write_package(dir.path()).unwrap();
    let at = dir.path().to_owned();
    let short = speech()[..8_000].to_vec();
    let streams = (0..6)
        .map(|n| Stream {
            id: format!("s{n}"),
            audio: Box::new({
                let x = short.clone();
                move || Ok(x)
            }),
            endpointing_ms: STOP_MS,
        })
        .collect();
    let got = run(
        move || {
            let mut package = Package::open(&at).map_err(|e| e.to_string())?;
            let names = voxasr_server::fake::files(&package, &[LOOKAHEAD_MS]);
            package
                .check(names.iter().map(String::as_str))
                .map_err(|e| e.to_string())?;
            let mut config = Config::new(
                package.features(),
                package.filterbank.clone(),
                package.text(),
            );
            config.max_streams = 1;
            let backend = voxasr_server::fake::backend(&package, 4, 3, &[LOOKAHEAD_MS])
                .map_err(|e| e.to_string())?;
            Ok((config, backend))
        },
        LOOKAHEAD_MS,
        streams,
        2,
    )
    .await;
    assert_eq!(got.map(|g| g.len()), Ok(6));
}
