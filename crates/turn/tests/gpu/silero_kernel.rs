//! Silero VAD on our own kernel (`voxasr_turn::cuda::Silero`), the released `silero_vad.onnx` named by
//! VOXASR_SILERO_VAD, on card VOXASR_CUDA_DEVICE (0 if unset): each stage against a float64 reading of
//! it, the whole model against ONNX Runtime's CPU provider, a stream's probabilities the same alone and
//! among others, and the time a call takes against ONNX Runtime's CUDA provider. Needs the CUDA headers
//! (VOXASR_CUDA_INCLUDE or CUDA_HOME).

use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "ort")]
use std::time::Instant;

use cudarc::driver::CudaContext;
use serde_json::Value;
use voxasr_engine::voice::{FRAME, Frame, Vad};
#[cfg(feature = "ort")]
use voxasr_turn::Device;

#[cfg(feature = "ort")]
use super::init;
use super::kernels;
use voxasr_turn::cuda::silero::{Silero, Stage, Weights};

/// The engine's speech cuts (crates/engine/src/voice.rs `SPEECH` and `QUIET`): speech from a frame at
/// or over the first until a frame under the second.
const SPEECH: f32 = 0.5;
#[cfg(feature = "ort")]
const QUIET: f32 = 0.35;
/// The whole model's bar against ONNX Runtime's CPU provider, the one its CUDA provider meets.
#[cfg(feature = "ort")]
const BAR: f32 = 1e-4;
const CONTEXT: usize = 64;
/// fp32's unit roundoff.
const U: f64 = 1.0 / (1u64 << 24) as f64;

fn model() -> PathBuf {
    PathBuf::from(
        std::env::var("VOXASR_SILERO_VAD").expect("VOXASR_SILERO_VAD names silero_vad.onnx"),
    )
}

fn card() -> usize {
    std::env::var("VOXASR_CUDA_DEVICE").map_or(0, |d| d.parse().unwrap())
}

fn context() -> Arc<CudaContext> {
    CudaContext::new(card()).unwrap()
}

fn ours(slots: usize) -> Silero {
    let mut vad = Silero::open(&model(), context(), &kernels()).unwrap();
    vad.warm(&[slots]).unwrap();
    vad
}

#[cfg(feature = "ort")]
fn ort(device: Device) -> voxasr_turn::Silero {
    init();
    voxasr_turn::Silero::open(&model(), device).unwrap()
}

/// `tests/fixtures/vad_reference.json`'s streams' audio, clips and silences.
fn streams() -> Vec<Vec<f32>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vad_reference.json");
    let r: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    r["streams"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            s["parts"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|p| {
                    let p = p.as_array().unwrap();
                    if p[0].is_null() {
                        vec![0.0; p[1].as_u64().unwrap() as usize]
                    } else {
                        clip(
                            p[0].as_str().unwrap(),
                            p[1].as_u64().unwrap() as usize,
                            p[2].as_u64().unwrap() as usize,
                        )
                    }
                })
                .collect()
        })
        .collect()
}

/// A LibriSpeech fixture clip's samples `from..to`, at 16 kHz.
fn clip(name: &str, from: usize, to: usize) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../backend-ort/tests/fixtures/librispeech")
        .join(format!("{name}.s16"));
    let bytes = std::fs::read(path).unwrap();
    bytes[2 * from..2 * to]
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
        .collect()
}

fn frames_of(audio: &[f32]) -> Vec<Vec<f32>> {
    audio.chunks_exact(FRAME).map(<[f32]>::to_vec).collect()
}

/// The streams' frames handed over as ticks hand them: each call one to three frames of each stream, by
/// call and stream, until every stream is done. A call's frames go round by round, each stream's r-th
/// before any stream's (r + 1)-th, so streams interleave and each stream's frames keep their order.
fn calls(streams: &[Vec<Vec<f32>>], base: u64) -> Vec<Vec<Frame>> {
    let mut next = vec![0usize; streams.len()];
    let mut out = Vec::new();
    let mut call = 0;
    while streams.iter().zip(&next).any(|(s, &n)| n < s.len()) {
        let mut frames = Vec::new();
        for r in 0..3 {
            for (k, s) in streams.iter().enumerate() {
                if r < 1 + (call + k) % 3 && next[k] < s.len() {
                    frames.push(Frame {
                        stream: base + k as u64,
                        audio: s[next[k]].clone(),
                    });
                    next[k] += 1;
                }
            }
        }
        out.push(frames);
        call += 1;
    }
    out
}

/// The fixture streams' probabilities on `vad`, their frames handed over as `calls` hands them.
#[cfg(feature = "ort")]
pub(super) fn hear_fixture(vad: &mut dyn Vad) -> Vec<Vec<f32>> {
    let streams: Vec<Vec<Vec<f32>>> = streams().iter().map(|s| frames_of(s)).collect();
    hear(vad, &calls(&streams, 0), 0, streams.len())
}

/// Each stream's probabilities over `calls`, by stream id less `base`.
fn hear(vad: &mut dyn Vad, calls: &[Vec<Frame>], base: u64, n: usize) -> Vec<Vec<f32>> {
    let mut got = vec![Vec::new(); n];
    for frames in calls {
        for (f, p) in frames.iter().zip(vad.speech(frames)) {
            got[(f.stream - base) as usize].push(p);
        }
    }
    got
}

/// A value in float64 and the bound on the kernel's fp32 reading of it.
#[derive(Clone, Copy, Debug)]
struct Bounded {
    v: f64,
    e: f64,
}

/// A sum of `terms`, each a product or a bias: the kernel's fp32 sum lies within K u sum|terms| of it.
fn sum(terms: impl Iterator<Item = f64>) -> Bounded {
    let (mut v, mut abs, mut k) = (0.0, 0.0, 0usize);
    for t in terms {
        v += t;
        abs += t.abs();
        k += 1;
    }
    Bounded {
        v,
        e: k as f64 * U * abs,
    }
}

/// An ulp of `x` as fp32.
fn ulp(x: f64) -> f64 {
    let f = (x as f32).abs();
    f64::from(f32::from_bits(f.to_bits() + 1) - f)
}

/// A nonlinearity `f`, whose slope is at most `slope`, of a bounded value: the error carried through,
/// plus 2 ulps of its own.
fn through(x: Bounded, f: impl Fn(f64) -> f64, slope: f64) -> Bounded {
    let v = f(x.v);
    Bounded {
        v,
        e: slope * x.e + 2.0 * ulp(v),
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The model's stages in float64 from the file's own tensors, each output with its bound.
struct Reference {
    w: Weights,
}

impl Reference {
    /// The padding and STFT: [258][4].
    fn stft(&self, x: &[f64]) -> Vec<Bounded> {
        let mut p = x.to_vec();
        p.extend((0..CONTEXT).map(|i| x[x.len() - 2 - i]));
        let basis = self.w.get("stft.forward_basis_buffer");
        let mut out = Vec::new();
        for c in 0..258 {
            for t in 0..4 {
                out.push(sum(
                    (0..256).map(|k| f64::from(basis[c * 256 + k]) * p[t * 128 + k])
                ));
            }
        }
        out
    }

    /// [129][4] from [258][4]: the two squares a sum of two, then its square root, which carries the
    /// sum's error as e / (2 sqrt(s)).
    fn magnitude(&self, s: &[f64]) -> Vec<Bounded> {
        (0..129 * 4)
            .map(|j| {
                let (re, im) = (s[j], s[129 * 4 + j]);
                let q = sum([re * re, im * im].into_iter());
                let v = q.v.sqrt();
                let carried = if v > 0.0 { q.e / (2.0 * v) } else { q.e.sqrt() };
                Bounded {
                    v,
                    e: carried + 2.0 * ulp(v),
                }
            })
            .collect()
    }

    /// Encoder convolution `k`: width 3, padding 1, its bias, a ReLU.
    fn conv(
        &self,
        k: usize,
        x: &[f64],
        cin: usize,
        len: usize,
        cout: usize,
        stride: usize,
    ) -> Vec<Bounded> {
        let w = self.w.get(&format!("encoder.{k}.reparam_conv.weight"));
        let b = self.w.get(&format!("encoder.{k}.reparam_conv.bias"));
        let olen = (len - 1) / stride + 1;
        let mut out = Vec::new();
        for o in 0..cout {
            for t in 0..olen {
                let terms = (0..cin).flat_map(|i| {
                    (0..3).filter_map(move |j| {
                        let p = (t * stride + j) as isize - 1;
                        (0..len as isize)
                            .contains(&p)
                            .then(|| f64::from(w[(o * cin + i) * 3 + j]) * x[i * len + p as usize])
                    })
                });
                let z = sum(std::iter::once(f64::from(b[o])).chain(terms));
                out.push(Bounded {
                    v: z.v.max(0.0),
                    e: z.e,
                });
            }
        }
        out
    }

    /// The LSTM cell on x, h and c: h' then c'.
    fn cell(&self, x: &[f64], h: &[f64], c: &[f64]) -> Vec<Bounded> {
        let (wi, wh) = (
            self.w.get("decoder.rnn.weight_ih"),
            self.w.get("decoder.rnn.weight_hh"),
        );
        let (bi, bh) = (
            self.w.get("decoder.rnn.bias_ih"),
            self.w.get("decoder.rnn.bias_hh"),
        );
        let gate = |g: usize| {
            sum([f64::from(bi[g]), f64::from(bh[g])]
                .into_iter()
                .chain((0..128).map(|k| f64::from(wi[g * 128 + k]) * x[k]))
                .chain((0..128).map(|k| f64::from(wh[g * 128 + k]) * h[k])))
        };
        let (mut hs, mut cs) = (Vec::new(), Vec::new());
        for (u, &cu) in c.iter().enumerate() {
            let i = through(gate(u), sigmoid, 0.25);
            let f = through(gate(128 + u), sigmoid, 0.25);
            let g = through(gate(256 + u), f64::tanh, 1.0);
            let o = through(gate(384 + u), sigmoid, 0.25);
            let cv = f.v * cu + i.v * g.v;
            let ce = cu.abs() * f.e
                + g.v.abs() * i.e
                + i.v.abs() * g.e
                + 2.0 * U * (f.v * cu).abs()
                + 2.0 * U * (i.v * g.v).abs();
            let t = through(Bounded { v: cv, e: ce }, f64::tanh, 1.0);
            let hv = o.v * t.v;
            hs.push(Bounded {
                v: hv,
                e: t.v.abs() * o.e + o.v.abs() * t.e + U * hv.abs(),
            });
            cs.push(Bounded { v: cv, e: ce });
        }
        hs.extend(cs);
        hs
    }

    /// The decoder on h: the probability.
    fn decoder(&self, h: &[f64]) -> Vec<Bounded> {
        let w = self.w.get("decoder.decoder.2.weight");
        let b = self.w.get("decoder.decoder.2.bias");
        let z = sum(std::iter::once(f64::from(b[0]))
            .chain((0..128).map(|k| f64::from(w[k]) * h[k].max(0.0))));
        vec![through(z, sigmoid, 0.25)]
    }

    fn stage(&self, stage: Stage, x: &[f64]) -> Vec<Bounded> {
        match stage {
            Stage::Stft => self.stft(x),
            Stage::Magnitude => self.magnitude(x),
            Stage::Conv0 => self.conv(0, x, 129, 4, 128, 1),
            Stage::Conv1 => self.conv(1, x, 128, 4, 64, 2),
            Stage::Conv2 => self.conv(2, x, 64, 2, 64, 2),
            Stage::Conv3 => self.conv(3, x, 64, 1, 128, 1),
            Stage::Cell => self.cell(&x[..128], &x[128..256], &x[256..]),
            Stage::Decoder => self.decoder(x),
        }
    }
}

/// Each stage's inputs over a stream's frames, from the float64 model run frame by frame with its state
/// carried, each input rounded to fp32 as the kernel takes it.
fn stage_inputs(r: &Reference, audio: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
    let mut inputs = vec![Vec::new(); Stage::ALL.len()];
    let (mut ctx, mut h, mut c) = (vec![0.0f64; CONTEXT], vec![0.0f64; 128], vec![0.0f64; 128]);
    let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let vals = |v: Vec<Bounded>| v.into_iter().map(|b| b.v).collect::<Vec<f64>>();
    for frame in audio {
        let x: Vec<f64> = ctx
            .iter()
            .copied()
            .chain(frame.iter().map(|&s| f64::from(s)))
            .collect();
        let mut push = |s: Stage, v: &[f64]| inputs[s as usize].push(f32s(v));
        push(Stage::Stft, &x);
        let s = vals(r.stft(&x));
        push(Stage::Magnitude, &s);
        let m = vals(r.magnitude(&s));
        push(Stage::Conv0, &m);
        let c0 = vals(r.conv(0, &m, 129, 4, 128, 1));
        push(Stage::Conv1, &c0);
        let c1 = vals(r.conv(1, &c0, 128, 4, 64, 2));
        push(Stage::Conv2, &c1);
        let c2 = vals(r.conv(2, &c1, 64, 2, 64, 2));
        push(Stage::Conv3, &c2);
        let c3 = vals(r.conv(3, &c2, 64, 1, 128, 1));
        let cell_in: Vec<f64> = c3.iter().chain(&h).chain(&c).copied().collect();
        push(Stage::Cell, &cell_in);
        let hc = vals(r.cell(&c3, &h, &c));
        h = hc[..128].to_vec();
        c = hc[128..].to_vec();
        push(Stage::Decoder, &h);
        ctx = x[x.len() - CONTEXT..].to_vec();
    }
    inputs
}

/// Each stage on the fixture streams' frames, from fp32 inputs, lands within fp32 rounding of the float64
/// reading of the same inputs: K u sum|terms| for a sum of K terms, carried through each nonlinearity
/// by its slope, plus 2 ulps of the nonlinearity's own.
#[test]
fn each_stage_lands_within_fp32_rounding_of_float64() {
    let r = Reference {
        w: Weights::read(&std::fs::read(model()).unwrap()).unwrap(),
    };
    let mut vad = ours(1);
    for (k, s) in streams().iter().enumerate() {
        let inputs = stage_inputs(&r, &frames_of(s));
        for stage in Stage::ALL {
            let (wi, wo) = stage.widths();
            let flat: Vec<f32> = inputs[stage as usize].concat();
            let got = vad.stage(stage, &flat).unwrap();
            let mut worst = 0.0f64;
            for (n, x) in flat.chunks_exact(wi).enumerate() {
                let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
                let want = r.stage(stage, &x64);
                assert_eq!(want.len(), wo);
                for (j, (g, w)) in got[n * wo..(n + 1) * wo].iter().zip(&want).enumerate() {
                    let d = (f64::from(*g) - w.v).abs();
                    let bar = w.e.max(f64::MIN_POSITIVE);
                    worst = worst.max(d / bar);
                    assert!(
                        d <= bar,
                        "stream {k} frame {n} {stage:?} output {j}: {g} against {} (bar {bar:e})",
                        w.v
                    );
                }
            }
            eprintln!("stream {k} {stage:?}: worst difference {worst:.3} of the bar");
        }
    }
}

/// The fixture streams interleaved as ticks hand them over: every frame within 1e-4 of ONNX Runtime's
/// CPU provider, our worst difference printed beside its CUDA provider's.
#[test]
#[cfg(feature = "ort")]
fn the_whole_model_hears_as_onnx_runtimes_cpu_provider_does() {
    let streams: Vec<Vec<Vec<f32>>> = streams().iter().map(|s| frames_of(s)).collect();
    let calls = calls(&streams, 0);
    let n = streams.len();
    let reference = hear(&mut ort(Device::Cpu { threads: 4 }), &calls, 0, n);
    let theirs: Vec<Vec<f32>> = super::ort_cuda::run("silero_fixture", Value::Null)
        .as_array()
        .unwrap()
        .iter()
        .map(super::smart_turn_kernel::floats)
        .collect();
    let mine = hear(&mut ours(n), &calls, 0, n);
    let worst = |got: &[Vec<f32>]| {
        got.iter()
            .zip(&reference)
            .flat_map(|(g, w)| g.iter().zip(w).map(|(a, b)| (a - b).abs()))
            .fold(0.0f32, f32::max)
    };
    for (k, (g, w)) in mine.iter().zip(&reference).enumerate() {
        assert_eq!(g.len(), w.len(), "stream {k}");
        for (i, (a, b)) in g.iter().zip(w).enumerate() {
            assert!((a - b).abs() < BAR, "stream {k} frame {i}: {a} against {b}");
        }
    }
    eprintln!(
        "worst difference from the CPU provider over {} calls: ours {:e}, the CUDA provider's {:e}",
        calls.len(),
        worst(&mine),
        worst(&theirs)
    );
}

/// Speech from a frame at or over SPEECH until one under QUIET, each frame's state.
#[cfg(feature = "ort")]
fn cuts(probs: &[f32]) -> Vec<bool> {
    let mut on = false;
    probs
        .iter()
        .map(|&p| {
            on = if on { p >= QUIET } else { p >= SPEECH };
            on
        })
        .collect()
}

/// Ten minutes of the fixture clips and silence as one stream, its frames in calls of one to three:
/// every frame within the bar of ONNX Runtime's CPU provider, and every speech cut the same but where the
/// reference is within the bar of the cut's threshold.
#[test]
#[cfg(feature = "ort")]
fn a_ten_minute_stream_keeps_to_the_bar_and_the_cuts() {
    let pieces = streams();
    let mut audio = Vec::new();
    let mut k = 0;
    while audio.len() < 600 * 16_000 {
        audio.extend(&pieces[k % pieces.len()]);
        audio.extend(std::iter::repeat_n(0.0, 16_000 * (1 + k % 4)));
        k += 1;
    }
    audio.truncate(600 * 16_000);
    let frames = frames_of(&audio);
    let calls = calls(std::slice::from_ref(&frames), 0);
    let reference = hear(&mut ort(Device::Cpu { threads: 4 }), &calls, 0, 1).remove(0);
    let mine = hear(&mut ours(1), &calls, 0, 1).remove(0);
    let mut worst = 0.0f32;
    for (i, (a, b)) in mine.iter().zip(&reference).enumerate() {
        worst = worst.max((a - b).abs());
        assert!((a - b).abs() < BAR, "frame {i}: {a} against {b}");
    }
    let (ours_cuts, their_cuts) = (cuts(&mine), cuts(&reference));
    let mut differ = 0;
    for (i, (a, b)) in ours_cuts.iter().zip(&their_cuts).enumerate() {
        if a != b {
            differ += 1;
            let p = reference[i];
            assert!(
                (p - SPEECH).abs() < BAR || (p - QUIET).abs() < BAR,
                "frame {i}: speech {a} against {b} at {p}, not within the bar of a cut"
            );
        }
    }
    eprintln!(
        "{} frames: worst difference {worst:e}, {} speech frames, {differ} frames cut otherwise",
        frames.len(),
        their_cuts.iter().filter(|&&s| s).count()
    );
}

/// One stream's probabilities, alone and at each of 256 places among 255 others, are the same bits.
#[test]
fn a_streams_probabilities_are_the_same_bits_alone_and_among_255_others() {
    let pieces = streams();
    let one = frames_of(&pieces[0])[..40].to_vec();
    let other = |j: usize| -> Vec<Vec<f32>> {
        let s = &pieces[j % pieces.len()];
        let at = (j * 4_099) % (s.len() - 40 * FRAME);
        frames_of(&s[at..at + 40 * FRAME])
    };
    let mut vad = ours(256);
    let alone = hear(&mut vad, &calls(std::slice::from_ref(&one), 0), 0, 1).remove(0);
    vad.forget(&[0]);
    let mut base = 1_000;
    for place in 0..256 {
        let mut all: Vec<Vec<Vec<f32>>> = (0..255).map(other).collect();
        all.insert(place, one.clone());
        let got = hear(&mut vad, &calls(&all, base), base, 256);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(bits(&got[place]), bits(&alone), "at place {place}");
        vad.forget(&(base..base + 256).collect::<Vec<u64>>());
        base += 1_000;
    }
}

/// A stream forgotten and seen again starts afresh: its probabilities are its first run's.
#[test]
fn a_forgotten_stream_starts_afresh() {
    let frames = frames_of(&streams()[1])[..30].to_vec();
    let calls = calls(std::slice::from_ref(&frames), 5);
    let mut vad = ours(1);
    let first = hear(&mut vad, &calls, 5, 1).remove(0);
    vad.forget(&[5]);
    let again = hear(&mut vad, &calls, 5, 1).remove(0);
    assert_eq!(first, again);
    assert!(first.iter().any(|&p| p > SPEECH), "the clip has speech");
}

/// The sizes the server warms the detector at: 1, each power of two below the limit, the limit.
#[cfg(feature = "ort")]
pub(super) fn sizes(limit: usize) -> Vec<usize> {
    let mut out: Vec<usize> = std::iter::successors(Some(1usize), |b| b.checked_mul(2))
        .take_while(|&b| b < limit)
        .collect();
    out.push(limit);
    out
}

/// Each call's median time on `vad`, at each of `sizes` streams, one frame a stream and three: the median of 20
/// calls after 3, each its frames up, the run and its probabilities down. Each size and frames a stream, the time
/// in ms.
#[cfg(feature = "ort")]
pub(super) fn call_times(vad: &mut dyn Vad, sizes: &[usize]) -> Vec<(usize, usize, f64)> {
    let audio: Vec<f32> = streams().concat();
    let frame = |j: usize| -> Vec<f32> {
        let at = (j * 521) % (audio.len() - FRAME);
        audio[at..at + FRAME].to_vec()
    };
    let mut base = 0u64;
    let mut out = Vec::new();
    for &b in sizes {
        for per in [1, 3] {
            let call: Vec<Frame> = (0..b)
                .flat_map(|j| (0..per).map(move |r| (j, r)))
                .map(|(j, r)| Frame {
                    stream: base + j as u64,
                    audio: frame(j * 3 + r),
                })
                .collect();
            let mut t = Vec::new();
            for i in 0..23 {
                let t0 = Instant::now();
                let p = vad.speech(&call);
                if i >= 3 {
                    t.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                assert_eq!(p.len(), call.len());
            }
            t.sort_by(f64::total_cmp);
            out.push((b, per, t[t.len() / 2]));
            let ended: Vec<u64> = (base..base + b as u64).collect();
            vad.forget(&ended);
            base += b as u64;
        }
    }
    out
}

/// The time a call takes, ours against ONNX Runtime's CUDA provider (in `ort_cuda`'s child), at each size the
/// server warms up to VOXASR_VAD_LIMIT streams (7168 if unset), at one frame a stream and at three
/// (`call_times`). Printed, not asserted: the record is the run's log.
#[test]
#[cfg(feature = "ort")]
fn the_time_a_call_takes_against_onnx_runtimes_cuda_provider() {
    let limit: usize = std::env::var("VOXASR_VAD_LIMIT").map_or(7_168, |v| v.parse().unwrap());
    let sizes = sizes(limit);
    let theirs = super::ort_cuda::run("silero_times", serde_json::json!({ "limit": limit }));
    let mut mine = Silero::open(&model(), context(), &kernels()).unwrap();
    mine.warm(&sizes).unwrap();
    let ours = call_times(&mut mine, &sizes);
    let theirs = theirs.as_array().unwrap();
    assert_eq!(theirs.len(), ours.len(), "the child's rows");
    eprintln!("streams,frames a stream,ours ms,onnx runtime cuda ms");
    for ((b, per, a), z) in ours.into_iter().zip(theirs) {
        assert_eq!(
            (z[0].as_u64(), z[1].as_u64()),
            (Some(b as u64), Some(per as u64))
        );
        eprintln!("{b},{per},{a:.3},{:.3}", z[2].as_f64().unwrap());
    }
}
