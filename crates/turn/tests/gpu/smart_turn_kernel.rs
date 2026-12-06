//! Smart Turn on our own kernels (`voxasr_turn::cuda::SmartTurn`), the released
//! `smart-turn-v3.2-gpu.onnx` named by VOXASR_SMART_TURN, on card VOXASR_CUDA_DEVICE (0 if unset): each
//! stage against a float64 reading of it, the whole model against ONNX Runtime's CPU provider, a window
//! the same alone and anywhere in a full batch, and the time and memory a batch takes against ONNX
//! Runtime's CUDA provider. Needs the CUDA headers (VOXASR_CUDA_INCLUDE or CUDA_HOME).

use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "ort")]
use std::time::Instant;

use cudarc::driver::CudaContext;
use rayon::prelude::*;
#[cfg(feature = "ort")]
use serde_json::Value;
use voxasr_engine::scorer::{Ask, Scorer};
#[cfg(feature = "ort")]
use voxasr_turn::Device;
use voxasr_turn::cuda::smart_turn::{
    D, FF, HEAD, HEADS, POOL, SmartTurn, Stage, T, Weights, layer_matmuls,
};
use voxasr_turn::features::{FRAMES, N_MELS, Whisper};
use voxasr_turn::smart_turn::{BATCH, window};

#[cfg(feature = "ort")]
use super::init;
use super::{kernels, windows};

/// fp32's unit roundoff.
const U: f64 = 1.0 / (1u64 << 24) as f64;
/// 64^-0.25 as the graph holds it in fp32.
const SCALE: f64 = 0.353_553_38_f32 as f64;
/// The whole model's bar against ONNX Runtime's CPU provider, the one its CUDA provider meets.
#[cfg(feature = "ort")]
const BAR: f32 = 1e-4;

fn model() -> PathBuf {
    PathBuf::from(
        std::env::var("VOXASR_SMART_TURN")
            .expect("VOXASR_SMART_TURN names smart-turn-v3.2-gpu.onnx"),
    )
}

fn card() -> usize {
    std::env::var("VOXASR_CUDA_DEVICE").map_or(0, |d| d.parse().unwrap())
}

fn context() -> Arc<CudaContext> {
    CudaContext::new(card()).unwrap()
}

fn ours() -> SmartTurn {
    SmartTurn::open(&model(), context(), &kernels()).unwrap()
}

#[cfg(feature = "ort")]
fn ort(device: Device) -> voxasr_turn::SmartTurn {
    init();
    voxasr_turn::SmartTurn::open(&model(), device).unwrap()
}

fn ask(audio: Vec<f32>) -> Ask {
    Ask {
        stream: 1,
        pause_ms: 160,
        audio,
    }
}

/// A value in float64 and the bound on the kernels' fp32 reading of it.
#[derive(Clone, Copy, Debug, Default)]
struct B {
    v: f64,
    e: f64,
}

/// A sum of `terms` (products or biases), each with an error carried in: the fp32 sum, in any order, lies
/// within K u sum|terms| of the exact one, plus the carried errors.
fn sum(terms: impl Iterator<Item = (f64, f64)>) -> B {
    let (mut v, mut abs, mut carried, mut k) = (0.0, 0.0, 0.0, 0usize);
    for (t, e) in terms {
        v += t;
        abs += t.abs();
        carried += e;
        k += 1;
    }
    B {
        v,
        e: k as f64 * U * abs + carried,
    }
}

/// An ulp of `x` as fp32.
fn ulp(x: f64) -> f64 {
    let f = (x as f32).abs();
    f64::from(f32::from_bits(f.to_bits() + 1) - f)
}

/// GELU's exact erf form: its slope is under 1.13, and its roundings (the division, erf's 2 ulps, the
/// add and the products) come to 4 ulps of its input.
fn gelu(x: B) -> B {
    let v = x.v * 0.5 * (1.0 + libm_erf(x.v / std::f64::consts::SQRT_2));
    B {
        v,
        e: 1.13 * x.e + 4.0 * ulp(x.v),
    }
}

/// erf in float64: its Maclaurin series under 3, past it erfc's continued fraction; both well under
/// 1e-12 of it, far inside any fp32 bar.
fn libm_erf(x: f64) -> f64 {
    let t = x.abs();
    let r = if t < 3.0 {
        let (mut s, mut term, mut n) = (0.0f64, t, 0.0f64);
        loop {
            let add = term / (2.0 * n + 1.0);
            s += add;
            if add.abs() < 1e-17 * s.abs() {
                break;
            }
            n += 1.0;
            term *= -t * t / n;
        }
        2.0 / std::f64::consts::PI.sqrt() * s
    } else {
        let mut f = 0.0;
        for k in (1..=80).rev() {
            f = (k as f64 / 2.0) / (t + f);
        }
        1.0 - (-t * t).exp() / std::f64::consts::PI.sqrt() / (t + f)
    };
    r.copysign(x)
}

fn tanh(x: B) -> B {
    let v = x.v.tanh();
    B {
        v,
        e: x.e + 2.0 * ulp(v),
    }
}

fn sigmoid(x: B) -> B {
    let v = 1.0 / (1.0 + (-x.v).exp());
    B {
        v,
        e: 0.25 * x.e + 2.0 * ulp(v),
    }
}

/// Layer norm over a row with epsilon 1e-5: mean, then the mean square of the deviations, each step's
/// rounding and the input's errors carried through.
fn norm(x: &[B], w: &[f32], b: &[f32]) -> Vec<B> {
    let n = x.len() as f64;
    let mu = sum(x.iter().map(|v| (v.v, v.e)));
    let mean = mu.v / n;
    let e_mean = mu.e / n + U * mean.abs();
    let dev: Vec<(f64, f64)> = x
        .iter()
        .map(|v| {
            let d = v.v - mean;
            (d, v.e + e_mean + U * d.abs())
        })
        .collect();
    let var_s = sum(dev.iter().map(|&(d, e)| (d * d, 2.0 * d.abs() * e + e * e)));
    let var = var_s.v / n;
    let e_var = var_s.e / n + U * var;
    let s = var + f64::from(1e-5f32);
    let inv = 1.0 / s.sqrt();
    let e_inv = inv * (e_var / (2.0 * s) + 3.0 * U);
    dev.iter()
        .zip(w.iter().zip(b))
        .map(|(&(d, e), (&w, &b))| {
            let w = f64::from(w);
            let v = d * inv * w + f64::from(b);
            B {
                v,
                e: w.abs() * (e * inv + d.abs() * e_inv + U * (d * inv).abs())
                    + U * v.abs()
                    + U * (d * inv * w).abs(),
            }
        })
        .collect()
}

fn exact(x: &[f32]) -> Vec<B> {
    x.iter()
        .map(|&v| B {
            v: f64::from(v),
            e: 0.0,
        })
        .collect()
}

/// `x` ([rows][k], each with its error) times `w` stored [k][m] (`kmajor`) or [m][k], plus `bias`.
fn linear(
    x: &[B],
    rows: usize,
    k: usize,
    w: &[f32],
    m: usize,
    kmajor: bool,
    bias: Option<&[f32]>,
) -> Vec<B> {
    (0..rows * m)
        .into_par_iter()
        .map(|i| {
            let (r, o) = (i / m, i % m);
            let terms = (0..k).map(|j| {
                let wv = f64::from(if kmajor { w[j * m + o] } else { w[o * k + j] });
                let xv = x[r * k + j];
                (wv * xv.v, wv.abs() * xv.e)
            });
            match bias {
                Some(b) => sum(std::iter::once((f64::from(b[o]), 0.0)).chain(terms)),
                None => sum(terms),
            }
        })
        .collect()
}

/// The model's stages in float64 from the file's own tensors, each output with its bound.
struct Reference {
    w: Weights,
}

impl Reference {
    fn get(&self, name: &str) -> &[f32] {
        self.w.get(name)
    }

    fn layer(&self, l: usize, part: &str) -> &[f32] {
        self.w.get(&format!("inner.encoder.layers.{l}.{part}"))
    }

    /// A width-3 convolution with padding 1 and its bias, then GELU: `x` [cin][len] (`chan_major`) or
    /// [len][cin], out [olen][384].
    fn conv(
        &self,
        k: usize,
        x: &[B],
        cin: usize,
        len: usize,
        stride: usize,
        chan_major: bool,
    ) -> Vec<B> {
        let w = self.get(&format!("inner.encoder.conv{k}.weight"));
        let b = self.get(&format!("inner.encoder.conv{k}.bias"));
        let olen = (len - 1) / stride + 1;
        (0..olen * D)
            .into_par_iter()
            .map(|i| {
                let (t, o) = (i / D, i % D);
                let terms = (0..cin).flat_map(|c| {
                    (0..3).filter_map(move |j| {
                        let p = (t * stride + j) as isize - 1;
                        (0..len as isize).contains(&p).then(|| {
                            let xv = if chan_major {
                                x[c * len + p as usize]
                            } else {
                                x[p as usize * cin + c]
                            };
                            let wv = f64::from(w[(o * cin + c) * 3 + j]);
                            (wv * xv.v, wv.abs() * xv.e)
                        })
                    })
                });
                gelu(sum(std::iter::once((f64::from(b[o]), 0.0)).chain(terms)))
            })
            .collect()
    }

    fn positions(&self, x: &[B]) -> Vec<B> {
        let pos = self.get("inner.encoder.embed_positions.weight");
        x.iter()
            .zip(pos)
            .map(|(v, &p)| sum([(v.v, v.e), (f64::from(p), 0.0)].into_iter()))
            .collect()
    }

    fn norm_rows(&self, x: &[B], w: &[f32], b: &[f32]) -> Vec<B> {
        x.par_chunks(D).flat_map(|r| norm(r, w, b)).collect()
    }

    fn qkv(&self, l: usize, x: &[B]) -> Vec<B> {
        let [q, k, v, ..] = layer_matmuls(l);
        let q = linear(
            x,
            T,
            D,
            self.get(q),
            D,
            true,
            Some(self.layer(l, "self_attn.q_proj.bias")),
        );
        let k = linear(x, T, D, self.get(k), D, true, None);
        let v = linear(
            x,
            T,
            D,
            self.get(v),
            D,
            true,
            Some(self.layer(l, "self_attn.v_proj.bias")),
        );
        (0..T)
            .flat_map(|r| {
                q[r * D..(r + 1) * D]
                    .iter()
                    .chain(&k[r * D..(r + 1) * D])
                    .chain(&v[r * D..(r + 1) * D])
                    .copied()
                    .collect::<Vec<B>>()
            })
            .collect()
    }

    /// Scaled dot-product attention from [T][q | k | v]: scores of the scaled query and key, a softmax
    /// over the keys, the weighted values. Each score's error carries through the softmax into the
    /// weights as a relative error, and the weighted sum adds 2T + 8 roundings of its terms.
    fn attention(&self, x: &[B]) -> Vec<B> {
        let at = |r: usize, part: usize, h: usize, i: usize| x[r * 3 * D + part * D + h * HEAD + i];
        let heads: Vec<Vec<B>> = (0..T * HEADS)
            .into_par_iter()
            .map(|qh| {
                let (q, h) = (qh / HEADS, qh % HEADS);
                let scores: Vec<B> = (0..T)
                    .map(|j| {
                        sum((0..HEAD).map(|a| {
                            let (qa, ka) = (at(q, 0, h, a), at(j, 1, h, a));
                            let (qs, ks) = (qa.v * SCALE, ka.v * SCALE);
                            (
                                qs * ks,
                                (qa.e * ks.abs() + ka.e * qs.abs()) * SCALE
                                    + 2.0 * U * (qs * ks).abs(),
                            )
                        }))
                    })
                    .collect();
                let top = scores.iter().map(|s| s.v).fold(f64::NEG_INFINITY, f64::max);
                let worst = scores.iter().map(|s| s.e).fold(0.0, f64::max);
                let p: Vec<f64> = scores.iter().map(|s| (s.v - top).exp()).collect();
                let l: f64 = p.iter().sum();
                (0..HEAD)
                    .map(|i| {
                        let (mut v, mut e) = (0.0, 0.0);
                        for (j, pj) in p.iter().enumerate() {
                            let vj = at(j, 2, h, i);
                            v += pj / l * vj.v;
                            e += pj / l
                                * (vj.v.abs() * (2.0 * worst + (2 * T + 8) as f64 * U) + vj.e);
                        }
                        B { v, e: e + ulp(v) }
                    })
                    .collect()
            })
            .collect();
        (0..T * D)
            .map(|idx| {
                let (q, c) = (idx / D, idx % D);
                heads[q * HEADS + c / HEAD][c % HEAD]
            })
            .collect()
    }

    /// The residual plus a projection and its bias: h + (b + sum x w).
    fn residual(&self, h: &[B], x: &[B], k: usize, w: &[f32], b: &[f32]) -> Vec<B> {
        let y = linear(x, T, k, w, D, true, Some(b));
        h.iter()
            .zip(&y)
            .map(|(a, c)| sum([(a.v, a.e), (c.v, c.e)].into_iter()))
            .collect()
    }

    fn pool(&self, x: &[B]) -> Vec<B> {
        let p = linear(
            x,
            T,
            D,
            self.get("val_311"),
            POOL,
            true,
            Some(self.get("inner.pool_attention.0.bias")),
        );
        let w2 = self.get("val_313");
        let b2 = f64::from(self.get("inner.pool_attention.2.bias")[0]);
        let scores: Vec<B> = p
            .chunks(POOL)
            .map(|r| {
                let s = sum(r.iter().zip(w2).map(|(v, &w)| {
                    let t = tanh(*v);
                    (t.v * f64::from(w), t.e * f64::from(w).abs())
                }));
                sum([(s.v, s.e), (b2, 0.0)].into_iter())
            })
            .collect();
        let top = scores.iter().map(|s| s.v).fold(f64::NEG_INFINITY, f64::max);
        let worst = scores.iter().map(|s| s.e).fold(0.0, f64::max);
        let ex: Vec<f64> = scores.iter().map(|s| (s.v - top).exp()).collect();
        let total: f64 = ex.iter().sum();
        (0..D)
            .map(|c| {
                let (mut v, mut e) = (0.0, 0.0);
                for (f, x_f) in x.chunks(D).enumerate() {
                    let sm = ex[f] / total;
                    let xv = x_f[c];
                    v += xv.v * sm;
                    e += sm * (xv.v.abs() * (scores[f].e + worst + (T + 6) as f64 * U) + xv.e)
                        + T as f64 * U * (xv.v * sm).abs();
                }
                B { v, e }
            })
            .collect()
    }

    fn classify(&self, x: &[B]) -> Vec<B> {
        let z = linear(
            x,
            1,
            D,
            self.get("inner.classifier.0.weight"),
            256,
            false,
            Some(self.get("inner.classifier.0.bias")),
        );
        let g: Vec<B> = norm(
            &z,
            self.get("inner.classifier.1.weight"),
            self.get("inner.classifier.1.bias"),
        )
        .into_iter()
        .map(gelu)
        .collect();
        let g2: Vec<B> = linear(
            &g,
            1,
            256,
            self.get("inner.classifier.4.weight"),
            64,
            false,
            Some(self.get("inner.classifier.4.bias")),
        )
        .into_iter()
        .map(gelu)
        .collect();
        let z3 = linear(
            &g2,
            1,
            64,
            self.get("inner.classifier.6.weight"),
            1,
            false,
            Some(self.get("inner.classifier.6.bias")),
        );
        vec![sigmoid(z3[0])]
    }

    /// `stage` on one window's input, its outputs each with its bound.
    fn stage(&self, stage: Stage, x: &[B]) -> Vec<B> {
        match stage {
            Stage::Conv1 => self.conv(1, x, N_MELS, FRAMES, 1, true),
            Stage::Conv2 => self.conv(2, x, D, FRAMES, 2, false),
            Stage::Positions => self.positions(x),
            Stage::Norm1(l) => self.norm_rows(
                x,
                self.layer(l, "self_attn_layer_norm.weight"),
                self.layer(l, "self_attn_layer_norm.bias"),
            ),
            Stage::Norm2(l) => self.norm_rows(
                x,
                self.layer(l, "final_layer_norm.weight"),
                self.layer(l, "final_layer_norm.bias"),
            ),
            Stage::FinalNorm => self.norm_rows(
                x,
                self.get("inner.encoder.layer_norm.weight"),
                self.get("inner.encoder.layer_norm.bias"),
            ),
            Stage::Qkv(l) => self.qkv(l, x),
            Stage::Attention(_) => self.attention(x),
            Stage::Out(l) => {
                let (a, h) = x.split_at(T * D);
                self.residual(
                    h,
                    a,
                    D,
                    self.get(layer_matmuls(l)[3]),
                    self.layer(l, "self_attn.out_proj.bias"),
                )
            }
            Stage::Fc1(l) => linear(
                x,
                T,
                D,
                self.get(layer_matmuls(l)[4]),
                FF,
                true,
                Some(self.layer(l, "fc1.bias")),
            )
            .into_par_iter()
            .map(gelu)
            .collect(),
            Stage::Fc2(l) => {
                let (f, h) = x.split_at(T * FF);
                self.residual(
                    h,
                    f,
                    FF,
                    self.get(layer_matmuls(l)[5]),
                    self.layer(l, "fc2.bias"),
                )
            }
            Stage::Pool => self.pool(x),
            Stage::Classifier => self.classify(x),
        }
    }
}

/// Each stage's input for one window, from the float64 model run on its features, rounded to fp32.
fn stage_inputs(r: &Reference, feat: &[f32]) -> Vec<(Stage, Vec<f32>)> {
    let f32s = |v: &[B]| v.iter().map(|b| b.v as f32).collect::<Vec<f32>>();
    let mut out = Vec::new();
    let mut x = exact(feat);
    let mut h = Vec::new();
    for stage in Stage::all() {
        let input: Vec<f32> = match stage {
            Stage::Out(_) | Stage::Fc2(_) => [f32s(&x), f32s(&h)].concat(),
            Stage::Norm1(_) | Stage::Norm2(_) | Stage::FinalNorm => f32s(&h),
            _ => f32s(&x),
        };
        let y = r.stage(stage, &exact(&input));
        out.push((stage, input));
        match stage {
            Stage::Conv2 | Stage::Positions | Stage::Out(_) | Stage::Fc2(_) => {
                h = y.clone();
                x = y;
            }
            _ => x = y,
        }
    }
    out
}

/// `x`'s first row replaced by one whose variance is far under epsilon, so a norm's epsilon shows.
fn quiet_row(x: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    for (c, v) in y[..D].iter_mut().enumerate() {
        *v = 0.5 + 1e-4 * ((c * 37 % 11) as f32 - 5.0);
    }
    y
}

/// Each stage, from fp32 inputs off the float64 model's run of windows from three fixture clips, lands
/// within fp32 rounding of the float64 reading of the same inputs: K u sum|terms| for each sum of K
/// terms, each nonlinearity's own roundings (GELU 4 ulps of its input, tanh, sigmoid and the square root
/// 2 ulps of their output) and the inputs' errors carried through. Each norm also has a row of variance
/// far under epsilon among its inputs.
#[test]
fn each_stage_lands_within_fp32_rounding_of_float64() {
    let r = Reference {
        w: Weights::read(&std::fs::read(model()).unwrap()).unwrap(),
    };
    let whisper = Whisper::new();
    let all = windows();
    let picked = [&all[2], &all[7], &all[13]];
    let feats: Vec<Vec<f32>> = picked.iter().map(|a| whisper.log_mel(&window(a))).collect();
    let mut st = ours();
    let per_window: Vec<Vec<(Stage, Vec<f32>)>> =
        feats.iter().map(|f| stage_inputs(&r, f)).collect();
    for (s, stage) in Stage::all().into_iter().enumerate() {
        let mut inputs: Vec<Vec<f32>> = per_window.iter().map(|w| w[s].1.clone()).collect();
        if matches!(stage, Stage::Norm1(_) | Stage::Norm2(_) | Stage::FinalNorm) {
            inputs.push(quiet_row(&inputs[0]));
        }
        let wo = stage.output_width();
        let got = st.stage(stage, &inputs.concat()).unwrap();
        let mut worst = 0.0f64;
        for (n, x) in inputs.iter().enumerate() {
            let want = r.stage(stage, &exact(x));
            assert_eq!(want.len(), wo, "{stage:?}");
            for (j, (g, w)) in got[n * wo..(n + 1) * wo].iter().zip(&want).enumerate() {
                let d = (f64::from(*g) - w.v).abs();
                let bar = w.e.max(f64::MIN_POSITIVE);
                worst = worst.max(d / bar);
                assert!(
                    d <= bar,
                    "window {n} {stage:?} output {j}: {g} against {} (bar {bar:e})",
                    w.v
                );
            }
        }
        eprintln!("{stage:?}: worst difference {worst:.3} of the bar");
    }
}

/// Every window `the_cuda_provider_scores_as_the_cpu_one` scores: within 1e-4 of ONNX Runtime's CPU
/// provider, our worst difference printed beside its CUDA provider's.
#[test]
#[cfg(feature = "ort")]
fn the_whole_model_scores_as_onnx_runtimes_cpu_provider_does() {
    let asked: Vec<Ask> = windows().into_iter().map(ask).collect();
    let want = ort(Device::Cpu { threads: 8 }).score(&asked);
    let theirs = floats(&super::ort_cuda::run("smart_windows", Value::Null)["batch"]);
    let mine = ours().score(&asked);
    let worst = |got: &[f32]| {
        got.iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    };
    for (i, (a, b)) in mine.iter().zip(&want).enumerate() {
        assert!((a - b).abs() < BAR, "window {i}: {a} against {b}");
    }
    eprintln!(
        "{} windows: worst difference from the CPU provider, ours {:e}, the CUDA provider's {:e}",
        asked.len(),
        worst(&mine),
        worst(&theirs)
    );
}

/// Every fixture window within 1e-5 of itself alone at every place of a full batch of 256: batch r
/// holds window (j + r) mod the count at place j, so the batches over every r put each window at
/// each place, and every output of each batch is checked.
#[test]
fn a_window_scores_within_1e_5_of_itself_alone_anywhere_in_a_full_batch() {
    let all: Vec<Ask> = windows().into_iter().map(ask).collect();
    let mut st = ours();
    let alone: Vec<f32> = all
        .iter()
        .map(|a| st.score(std::slice::from_ref(a))[0])
        .collect();
    let mut worst = 0.0f32;
    for r in 0..all.len() {
        let batch: Vec<Ask> = (0..BATCH)
            .map(|j| all[(j + r) % all.len()].clone())
            .collect();
        let got = st.score(&batch);
        assert_eq!(got.len(), BATCH);
        for (place, g) in got.iter().enumerate() {
            let k = (place + r) % all.len();
            worst = worst.max((g - alone[k]).abs());
            assert!(
                (g - alone[k]).abs() < 1e-5,
                "window {k} at {place}: {g} against {} alone",
                alone[k]
            );
        }
    }
    eprintln!(
        "worst difference from alone over {} windows at each of {BATCH} places: {worst:e}",
        all.len()
    );
}

/// A run on features that are not whole windows, or on more than a batch of them, is refused, not run.
#[test]
fn a_run_on_features_not_whole_windows_or_past_the_batch_is_refused() {
    let per = N_MELS * FRAMES;
    let mut st = ours();
    for len in [per - 1, per + 1, (BATCH + 1) * per] {
        let e = st.features_run(&vec![0.0; len]).unwrap_err();
        eprintln!("{len} features: {e}");
    }
    #[cfg(feature = "ort")]
    let mut theirs = ort(Device::Cpu { threads: 2 });
    #[cfg(feature = "ort")]
    for len in [per - 1, per + 1] {
        let e = theirs.features_run(vec![0.0; len]).unwrap_err();
        eprintln!("{len} features, onnx runtime: {e}");
    }
}

/// A call of 300 asks, past the batch, gives each ask its own score in its place.
#[test]
fn a_call_past_the_batch_scores_each_ask_in_its_place() {
    let all: Vec<Ask> = windows().into_iter().map(ask).collect();
    let asked: Vec<Ask> = (0..300).map(|j| all[(j * 7) % all.len()].clone()).collect();
    let mut st = ours();
    let got = st.score(&asked);
    assert_eq!(got.len(), 300);
    for (i, a) in asked.iter().enumerate() {
        let alone = st.score(std::slice::from_ref(a))[0];
        assert!(
            (got[i] - alone).abs() < 1e-5,
            "ask {i}: {} against {alone} alone",
            got[i]
        );
    }
}

/// The card's free memory, in bytes.
#[cfg(feature = "ort")]
pub(super) fn free() -> usize {
    cudarc::driver::result::mem_get_info().unwrap().0
}

/// The sizes the server warms the scorer at: 1, each power of two below the batch, the batch.
#[cfg(feature = "ort")]
pub(super) fn sizes() -> Vec<usize> {
    let mut out: Vec<usize> = std::iter::successors(Some(1usize), |b| b.checked_mul(2))
        .take_while(|&b| b < BATCH)
        .collect();
    out.push(BATCH);
    out
}

/// A JSON array of numbers as f32s.
#[cfg(feature = "ort")]
pub(super) fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

/// The median of 10 timed calls of `f` after 2, in ms.
#[cfg(feature = "ort")]
pub(super) fn median_ms(f: &mut dyn FnMut()) -> f64 {
    let mut t = Vec::new();
    for i in 0..12 {
        let t0 = Instant::now();
        f();
        if i >= 2 {
            t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

/// A batch's features, made on the CPU, the same code on both sides.
#[cfg(feature = "ort")]
pub(super) fn features(batch: &[Ask]) -> Vec<f32> {
    let whisper = Whisper::new();
    let turns: Vec<&[f32]> = batch.iter().map(|a| a.audio.as_slice()).collect();
    voxasr_turn::smart_turn::features(&whisper, &turns)
}

/// The time a batch takes, ours against ONNX Runtime's CUDA provider (in `ort_cuda`'s child), at each size the
/// server warms, and the device memory each holds after warming: the median of 10 calls after 2. Each call timed
/// whole (its features made on the CPU, copied up, run and its probabilities down), and in two parts: the features
/// alone, the same code on both sides, and the model's run on ready features. Printed, not asserted: the record is
/// the run's log.
#[test]
#[cfg(feature = "ort")]
fn the_time_and_memory_a_batch_takes_against_onnx_runtimes_cuda_provider() {
    let theirs = super::ort_cuda::run("smart_times", Value::Null);
    let all: Vec<Ask> = windows().into_iter().map(ask).collect();
    let sizes = sizes();
    let ctx = context();
    ctx.bind_to_thread().unwrap();
    let before = free();
    let mut mine = SmartTurn::open(&model(), ctx.clone(), &kernels()).unwrap();
    mine.warm(&sizes).unwrap();
    ctx.bind_to_thread().unwrap();
    let ours_held = before - free();
    eprintln!(
        "device memory after warming: ours {:.1} MiB ({:.1} MiB by count), onnx runtime cuda {:.1} MiB",
        ours_held as f64 / 1048576.0,
        mine.device_bytes() as f64 / 1048576.0,
        theirs["held"].as_f64().unwrap() / 1048576.0
    );
    let per = N_MELS * FRAMES;
    eprintln!(
        "windows,ours ms,onnx runtime cuda ms,features ms,ours run ms,onnx runtime cuda run ms"
    );
    let rows = theirs["rows"].as_array().unwrap();
    assert_eq!(rows.len(), sizes.len(), "the child's rows");
    for (&b, row) in sizes.iter().zip(rows) {
        assert_eq!(row[0].as_u64(), Some(b as u64));
        let (z, zr) = (row[1].as_f64().unwrap(), row[2].as_f64().unwrap());
        let batch: Vec<Ask> = (0..b).map(|j| all[j % all.len()].clone()).collect();
        let a = median_ms(&mut || assert_eq!(mine.score(&batch).len(), b));
        let f = median_ms(&mut || assert_eq!(features(&batch).len(), b * per));
        let input = features(&batch);
        let ar = median_ms(&mut || assert_eq!(mine.features_run(&input).unwrap().len(), b));
        eprintln!("{b},{a:.2},{z:.2},{f:.2},{ar:.2},{zr:.2}");
    }
}

/// eot-bench's English rows as `tools/eot/fetch.py --out` leaves them, in the directory VOXASR_EOT_BENCH names:
/// the directory and each row's id.
#[cfg(feature = "ort")]
pub(super) fn eot_rows() -> (PathBuf, Vec<String>) {
    let dir = PathBuf::from(std::env::var("VOXASR_EOT_BENCH").expect("VOXASR_EOT_BENCH"));
    let ids = std::fs::read_to_string(dir.join("rows.jsonl"))
        .unwrap()
        .lines()
        .map(|l| {
            serde_json::from_str::<Value>(l).unwrap()["id"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    (dir, ids)
}

/// Row `id`'s windows ending at every 320 ms step, in batches of up to BATCH, each window with its end in samples.
/// A batch's windows are made when the batch is taken, so only one batch is held.
#[cfg(feature = "ort")]
pub(super) fn eot_batches(
    dir: &std::path::Path,
    id: &str,
) -> impl Iterator<Item = Vec<(usize, Ask)>> {
    const STEP: usize = 16_000 * 320 / 1000;
    let pcm = std::fs::read(dir.join("audio").join(format!("{id}.s16"))).unwrap();
    let audio: Vec<f32> = pcm
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect();
    let ends: Vec<usize> = (1..=audio.len() / STEP).map(|k| k * STEP).collect();
    (0..ends.len()).step_by(BATCH).map(move |at| {
        ends[at..(at + BATCH).min(ends.len())]
            .iter()
            .map(|&e| (e, ask(window(&audio[..e]))))
            .collect()
    })
}

/// eot-bench's rows (`eot_rows`): each row's audio scored at every 320 ms step, the window ending there, by ours
/// and by ONNX Runtime's CUDA provider (in `ort_cuda`'s child). The worst difference and the windows on the other
/// side of 0.5, 0.7 or 0.9 are printed; each such window lies within 1e-4 of that threshold.
#[test]
#[cfg(feature = "ort")]
#[ignore = "needs eot-bench's rows in VOXASR_EOT_BENCH"]
fn eot_benchs_windows_either_side_of_a_threshold_lie_within_1e_4_of_it() {
    const THRESHOLDS: [f32; 3] = [0.5, 0.7, 0.9];
    let (dir, ids) = eot_rows();
    assert!(!ids.is_empty(), "no rows in {}", dir.display());
    let theirs = super::ort_cuda::run("eot_scores", Value::Null);
    let theirs: Vec<Vec<f32>> = theirs.as_array().unwrap().iter().map(floats).collect();
    assert_eq!(theirs.len(), ids.len(), "the child's rows");
    let mut mine = ours();
    let (mut windows, mut worst) = (0usize, (0.0f32, String::new()));
    let mut crossed = Vec::new();
    for (id, theirs) in ids.iter().zip(&theirs) {
        let mut theirs = theirs.iter();
        for batch in eot_batches(&dir, id) {
            let asked: Vec<Ask> = batch.iter().map(|(_, a)| a.clone()).collect();
            for ((&(e, _), a), z) in batch.iter().zip(mine.score(&asked)).zip(theirs.by_ref()) {
                let z = *z;
                let at = format!("{id} at {} ms", e * 1000 / 16_000);
                if (a - z).abs() > worst.0 {
                    worst = ((a - z).abs(), at.clone());
                }
                for t in THRESHOLDS {
                    if (a >= t) != (z >= t) {
                        crossed.push((t, at.clone(), a, z));
                    }
                }
            }
            windows += batch.len();
        }
        assert!(
            theirs.next().is_none(),
            "{id}: the child scored more windows"
        );
    }
    eprintln!(
        "{} rows, {windows} windows: worst difference {:e} ({})",
        ids.len(),
        worst.0,
        worst.1
    );
    for (t, at, a, z) in &crossed {
        eprintln!("across {t}: {at}, ours {a}, the cuda provider's {z}");
    }
    for (t, at, a, z) in &crossed {
        assert!(
            (a - t).abs() < BAR && (z - t).abs() < BAR,
            "{at} across {t}: ours {a}, the cuda provider's {z}"
        );
    }
}
