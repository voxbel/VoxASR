//! The released model, `smart-turn-v3.2-gpu.onnx` (pipecat-ai/smart-turn-v3 at f766f81d), named by
//! VOXASR_SMART_TURN, against Smart Turn's own path (`tests/fixtures/reference.json`). Behind the `gpu`
//! feature and run with `cargo nextest run --profile gpu --features gpu -p voxasr-turn`; the default
//! nextest profile filters this binary out, so CI builds it and never runs it. The tests that read against
//! ONNX Runtime are behind the `ort` feature as well and need ORT_DYLIB_PATH; the rest need no ONNX Runtime.
#![cfg(feature = "gpu")]

use std::path::{Path, PathBuf};
#[cfg(feature = "ort")]
use std::sync::Once;

#[cfg(feature = "ort")]
use serde_json::Value;
#[cfg(feature = "ort")]
use voxasr_engine::scorer::{Ask, Scorer};
#[cfg(feature = "ort")]
use voxasr_turn::{Device, Silero, SmartTurn};

/// The turn kernels' CUDA headers, from VOXASR_CUDA_INCLUDE or `$CUDA_HOME/include`, and their cubin cache, from
/// VOXASR_CUBIN_CACHE or a directory under the system's temporary one.
fn kernels() -> voxasr_turn::cuda::Kernels {
    voxasr_turn::cuda::Kernels {
        include: std::env::var_os("VOXASR_CUDA_INCLUDE").map_or_else(
            || {
                PathBuf::from(std::env::var("CUDA_HOME").expect("VOXASR_CUDA_INCLUDE or CUDA_HOME"))
                    .join("include")
            },
            PathBuf::from,
        ),
        cache: std::env::var_os("VOXASR_CUBIN_CACHE")
            .map_or_else(|| std::env::temp_dir().join("voxasr-cubins"), PathBuf::from),
    }
}

#[path = "gpu/eot_items.rs"]
mod eot_items;
#[cfg(feature = "ort")]
#[path = "gpu/ort_cuda.rs"]
mod ort_cuda;
#[path = "gpu/silero_kernel.rs"]
mod silero_kernel;
#[path = "gpu/smart_turn_kernel.rs"]
mod smart_turn_kernel;

#[cfg(feature = "ort")]
fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let path = std::env::var("ORT_DYLIB_PATH")
            .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library these tests run on");
        ort::init_from(path).expect("ONNX Runtime").commit();
    });
}

#[cfg(feature = "ort")]
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[cfg(feature = "ort")]
fn reference() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("reference.json")).unwrap()).unwrap()
}

/// A reference window's audio: its clip's samples `from..to`, at 16 kHz.
#[cfg(feature = "ort")]
fn audio(w: &Value) -> Vec<f32> {
    let clip = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../backend-ort/tests/fixtures/librispeech")
        .join(format!("{}.s16", w["clip"].as_str().unwrap()));
    let bytes = std::fs::read(clip).unwrap();
    let (from, to) = (
        w["from"].as_u64().unwrap() as usize,
        w["to"].as_u64().unwrap() as usize,
    );
    bytes[2 * from..2 * to]
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
        .collect()
}

#[cfg(feature = "ort")]
fn ask(audio: Vec<f32>) -> Ask {
    Ask {
        stream: 1,
        pause_ms: 160,
        audio,
    }
}

/// The scorer with the released model, `smart-turn-v3.2-gpu.onnx` (pipecat-ai/smart-turn-v3 at
/// f766f81d), named by VOXASR_SMART_TURN: the authors' probabilities, in one batch and one at a time.
#[cfg(feature = "ort")]
#[test]
fn the_released_model_scores_as_its_authors_run_it() {
    init();
    let model = std::env::var("VOXASR_SMART_TURN")
        .expect("VOXASR_SMART_TURN names smart-turn-v3.2-gpu.onnx");
    let r = reference();
    let windows = r["windows"].as_array().unwrap();
    let turns: Vec<Vec<f32>> = windows.iter().map(audio).collect();
    let mut scorer = SmartTurn::open(Path::new(&model), Device::Cpu { threads: 4 }).unwrap();
    let batch = scorer.score(&turns.iter().cloned().map(ask).collect::<Vec<_>>());
    for (i, w) in windows.iter().enumerate() {
        let want = w["probability"].as_f64().unwrap() as f32;
        let alone = scorer.score(&[ask(turns[i].clone())])[0];
        eprintln!(
            "window {i}: {want} authors, {} batched, {alone} alone",
            batch[i]
        );
        assert!(
            (batch[i] - want).abs() < 1e-4,
            "window {i}: {} against {want}",
            batch[i]
        );
        assert!(
            (alone - batch[i]).abs() < 1e-5,
            "window {i}: {alone} alone, {} batched",
            batch[i]
        );
    }
}

/// Windows of every LibriSpeech fixture clip, from 0.5 s to 12 s long.
fn windows() -> Vec<Vec<f32>> {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../backend-ort/tests/fixtures/librispeech");
    let mut clips: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "s16"))
        .collect();
    clips.sort();
    let mut out = Vec::new();
    for clip in clips {
        let bytes = std::fs::read(clip).unwrap();
        let x: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
            .collect();
        for (start, len) in [
            (0, 8_000),
            (4_000, 24_000),
            (16_000, 64_000),
            (8_000, 128_000),
            (0, 192_000),
        ] {
            let end = (start + len).min(x.len());
            out.push(x[start..end].to_vec());
        }
    }
    out
}

/// The scorer's CUDA provider, on card VOXASR_CUDA_DEVICE (0 by default): the CPU provider's
/// probability for every window, within 1e-4, in one batch and one at a time.
#[cfg(feature = "ort")]
#[test]
fn the_cuda_provider_scores_as_the_cpu_one() {
    init();
    let model = std::env::var("VOXASR_SMART_TURN")
        .expect("VOXASR_SMART_TURN names smart-turn-v3.2-gpu.onnx");
    let turns = windows();
    let asked: Vec<Ask> = turns.iter().cloned().map(ask).collect();
    let mut cpu = SmartTurn::open(Path::new(&model), Device::Cpu { threads: 8 }).unwrap();
    let want = cpu.score(&asked);
    let gpu = ort_cuda::run("smart_windows", Value::Null);
    let batch = smart_turn_kernel::floats(&gpu["batch"]);
    let alone = smart_turn_kernel::floats(&gpu["alone"]);
    assert_eq!((batch.len(), alone.len()), (turns.len(), turns.len()));
    let mut worst = 0.0f32;
    for (i, &alone) in alone.iter().enumerate() {
        let d = (batch[i] - want[i]).abs();
        worst = worst.max(d);
        assert!(
            d < 1e-4,
            "window {i}: {} on CUDA, {} on the CPU",
            batch[i],
            want[i]
        );
        assert!(
            (alone - batch[i]).abs() < 1e-5,
            "window {i}: {alone} alone, {} batched",
            batch[i]
        );
    }
    eprintln!(
        "{} windows, probabilities {:?}, largest difference {worst:e}",
        turns.len(),
        (
            want.iter().cloned().fold(f32::INFINITY, f32::min),
            want.iter().cloned().fold(0.0f32, f32::max)
        )
    );
}

/// The voice detector as released, Silero VAD v6.2.3's `silero_vad.onnx`, named by
/// VOXASR_SILERO_VAD: the offline harness's probabilities (`tests/fixtures/vad_reference.json`), on the
/// CPU and on the card named by VOXASR_CUDA_DEVICE (0 if unset), the streams' frames interleaved in calls
/// of one to three frames a stream as ticks hand them over.
#[cfg(feature = "ort")]
#[test]
fn the_released_detector_hears_as_the_offline_harness_does() {
    init();
    let model =
        std::env::var("VOXASR_SILERO_VAD").expect("VOXASR_SILERO_VAD names silero_vad.onnx");
    let streams = reference_streams();
    let cpu = Device::Cpu { threads: 4 };
    let mut heard = vec![(
        format!("{cpu:?}"),
        hear_reference(&mut Silero::open(Path::new(&model), cpu).unwrap(), &streams),
    )];
    let cuda = ort_cuda::run("silero_reference", Value::Null);
    heard.push((
        "the CUDA provider".to_owned(),
        (
            cuda["got"]
                .as_array()
                .unwrap()
                .iter()
                .map(smart_turn_kernel::floats)
                .collect(),
            cuda["calls"].as_u64().unwrap() as usize,
        ),
    ));
    for (device, (got, calls)) in &heard {
        let mut worst = 0.0f32;
        for (k, ((_, want), got)) in streams.iter().zip(got).enumerate() {
            assert_eq!(got.len(), want.len(), "{device} stream {k}");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                worst = worst.max((g - w).abs());
                assert!(
                    (g - w).abs() < 1e-4,
                    "{device} stream {k} frame {i}: {g} against {w}"
                );
            }
        }
        eprintln!("{device}: worst difference {worst:e} over {calls} calls");
    }
}

/// The offline harness's streams (`tests/fixtures/vad_reference.json`): each one's audio and probabilities.
#[cfg(feature = "ort")]
fn reference_streams() -> Vec<(Vec<f32>, Vec<f32>)> {
    let r: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("vad_reference.json")).unwrap())
            .unwrap();
    r["streams"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let audio: Vec<f32> = s["parts"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|p| {
                    let p = p.as_array().unwrap();
                    if p[0].is_null() {
                        vec![0.0; p[1].as_u64().unwrap() as usize]
                    } else {
                        audio(&serde_json::json!({"clip": p[0], "from": p[1], "to": p[2]}))
                    }
                })
                .collect();
            let probs = s["probabilities"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            (audio, probs)
        })
        .collect()
}

/// `streams` heard on `vad`, their frames interleaved in calls of one to three frames a stream as ticks hand them
/// over: each stream's probabilities, and the count of calls.
#[cfg(feature = "ort")]
fn hear_reference(vad: &mut Silero, streams: &[(Vec<f32>, Vec<f32>)]) -> (Vec<Vec<f32>>, usize) {
    use voxasr_engine::voice::{FRAME, Frame, Vad};
    let mut next = vec![0usize; streams.len()];
    let mut got: Vec<Vec<f32>> = vec![Vec::new(); streams.len()];
    let mut call = 0;
    while streams
        .iter()
        .zip(&next)
        .any(|((a, _), &n)| n < a.len() / FRAME)
    {
        let mut frames = Vec::new();
        for (k, (a, _)) in streams.iter().enumerate() {
            for _ in 0..1 + (call + k) % 3 {
                if next[k] < a.len() / FRAME {
                    frames.push(Frame {
                        stream: k as u64,
                        audio: a[next[k] * FRAME..(next[k] + 1) * FRAME].to_vec(),
                    });
                    next[k] += 1;
                }
            }
        }
        for (f, p) in frames.iter().zip(vad.speech(&frames)) {
            got[f.stream as usize].push(p);
        }
        call += 1;
    }
    (got, call)
}

/// Each turn model's kernels compile with the headers it is given into the cubin cache it is given, and none
/// elsewhere: an empty cache directory of the test's own holds cubins once each has opened and warmed.
#[test]
fn the_turn_models_keep_their_kernels_in_the_cache_they_are_given() {
    use voxasr_engine::scorer::Scorer as _;
    use voxasr_engine::voice::Vad as _;
    let card = std::env::var("VOXASR_CUDA_DEVICE").map_or(0, |d| d.parse().unwrap());
    for model in ["smart-turn", "silero"] {
        let cache =
            std::env::temp_dir().join(format!("voxasr-turn-cubins-{model}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        std::fs::create_dir_all(&cache).unwrap();
        let k = voxasr_turn::cuda::Kernels {
            cache: cache.clone(),
            ..kernels()
        };
        let ctx = cudarc::driver::CudaContext::new(card).unwrap();
        if model == "smart-turn" {
            let path = std::env::var("VOXASR_SMART_TURN").expect("VOXASR_SMART_TURN");
            let mut st = voxasr_turn::cuda::SmartTurn::open(Path::new(&path), ctx, &k).unwrap();
            st.warm(&[1]).unwrap();
        } else {
            let path = std::env::var("VOXASR_SILERO_VAD").expect("VOXASR_SILERO_VAD");
            let mut vad = voxasr_turn::cuda::Silero::open(Path::new(&path), ctx, &k).unwrap();
            vad.warm(&[1]).unwrap();
        }
        let held = std::fs::read_dir(&cache).unwrap().count();
        std::fs::remove_dir_all(&cache).unwrap();
        assert!(held > 0, "{model}: nothing in the cache it was given");
    }
}
