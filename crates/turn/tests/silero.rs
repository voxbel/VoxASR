//! The voice detector's frame loop on ONNX Runtime's CPU provider, through `tiny_vad.onnx`
//! (`tools/fixtures/tiny_vad.py`), a graph with Silero's inputs and outputs whose output is a row's mean
//! plus the frames its stream has had, plus (sr - 16000), plus 1000 for each other row of the run. The
//! released model is `tests/gpu.rs`'s. Needs ORT_DYLIB_PATH: the ONNX Runtime 1.31 library.

#![cfg(feature = "ort")]

use std::path::Path;
use std::sync::Once;

use voxasr_engine::voice::{FRAME, Frame, Vad};
use voxasr_turn::Device;
use voxasr_turn::silero::{CONTEXT, Silero};

fn init() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let path = std::env::var("ORT_DYLIB_PATH")
            .expect("ORT_DYLIB_PATH names the ONNX Runtime 1.31 library these tests run on");
        ort::init_from(path).expect("ONNX Runtime").commit();
    });
}

fn tiny() -> Silero {
    init();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny_vad.onnx");
    Silero::open(&path, Device::Cpu { threads: 1 }).unwrap()
}

/// A frame rising from `base` by 1/512 a sample, so its last samples differ from its first.
fn frame(stream: u64, base: f32) -> Frame {
    Frame {
        stream,
        audio: (0..FRAME).map(|i| base + i as f32 / FRAME as f32).collect(),
    }
}

/// Silero's `OnnxWrapper` at 16 kHz: the frame with `before`'s last 64 samples in front (zeros for a
/// stream's first), the tiny graph's mean of that, plus the frames the stream had before, in a run of
/// `rows` frames.
fn want(before: Option<&Frame>, f: &Frame, had: usize, rows: usize) -> f32 {
    let context: f32 = before.map_or(0.0, |b| b.audio[FRAME - CONTEXT..].iter().sum());
    (context + f.audio.iter().sum::<f32>()) / (CONTEXT + FRAME) as f32
        + had as f32
        + 1000.0 * (rows - 1) as f32
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{got:?} against {want:?}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-4, "frame {i}: {got:?} against {want:?}");
    }
}

/// Each frame is heard after its stream's last 64 samples, with its stream's state carried, at 16 kHz;
/// a stream's frames in one call in its order, every stream's answered in the call's order, and the
/// r-th frame of every stream in the call in one run.
#[test]
fn each_frame_follows_its_own_streams_last_frame() {
    let mut vad = tiny();
    let (a0, b0, b1) = (frame(1, 0.1), frame(2, 0.2), frame(2, 0.3));
    let got = vad.speech(&[b0.clone(), a0.clone(), b1.clone()]);
    close(
        &got,
        &[
            want(None, &b0, 0, 2),
            want(None, &a0, 0, 2),
            want(Some(&b0), &b1, 1, 1),
        ],
    );
    let (a1, b2, a2) = (frame(1, 0.4), frame(2, 0.5), frame(1, 0.6));
    let got = vad.speech(&[a1.clone(), b2.clone(), a2.clone()]);
    close(
        &got,
        &[
            want(Some(&a0), &a1, 1, 2),
            want(Some(&b1), &b2, 2, 2),
            want(Some(&a1), &a2, 2, 1),
        ],
    );
}

/// A forgotten stream starts afresh; the others go on.
#[test]
fn a_forgotten_stream_starts_afresh() {
    let mut vad = tiny();
    let (a0, b0) = (frame(1, 0.1), frame(2, 0.2));
    vad.speech(&[a0, b0.clone()]);
    vad.forget(&[1]);
    let (a1, b1) = (frame(1, 0.4), frame(2, 0.5));
    let got = vad.speech(&[a1.clone(), b1.clone()]);
    close(&got, &[want(None, &a1, 0, 2), want(Some(&b0), &b1, 1, 2)]);
}

/// A frame of the wrong length fails the run, which the engine hears as silence.
#[test]
fn a_frame_of_the_wrong_length_is_heard_as_silence() {
    let mut vad = tiny();
    let short = Frame {
        stream: 1,
        audio: vec![0.5; FRAME - 1],
    };
    assert!(vad.probabilities(&[frame(2, 0.2), short.clone()]).is_err());
    assert_eq!(vad.speech(&[frame(2, 0.2), short]), [0.0, 0.0]);
}

/// A server runs the detector at the batch sizes it will see before it is ready:
/// the runs touch no stream, so a stream's first frame is answered as if the detector were new.
#[test]
fn warming_runs_each_size_and_touches_no_stream() {
    let mut fresh = tiny();
    assert_eq!(
        fresh.batch_sizes(),
        [0usize; 0],
        "a model fresh from open has run"
    );
    let want = fresh.speech(&[frame(1, 0.25)]);
    assert_eq!(fresh.batch_sizes(), [1]);
    let mut warmed = tiny();
    warmed.warm(&[1, 2, 5]).unwrap();
    assert_eq!(warmed.batch_sizes(), [1, 2, 5]);
    assert_eq!(warmed.speech(&[frame(1, 0.25)]), want);
    assert_eq!(
        warmed.speech(&[frame(0, 0.25)]),
        want,
        "a warm run left a stream behind"
    );
}
