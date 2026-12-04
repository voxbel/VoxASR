//! A release's weights as the arrays of the runtime file: the release's names
//! mapped to the package's (`mapped`), then the roundings the package's
//! files were made with.
//! - The fp16 file, and every array the FP8 file shares with it: runtime.py's
//!   `half` of the float32 tensor.
//! - An FP8 product's weight: ModelOpt's fp16 rounding of the float32 weight,
//!   over its channel's scale, clipped and rounded to E4M3, as runtime.py's
//!   `fp8` takes it.
//! - An FP8 product's channel scale: ORT's symmetric INT8 scale, to fp16 by
//!   ModelOpt's rule, then ModelOpt's INT8-to-FP8 conversion in fp16.
//! - The decoder's and the joint's: float32 as they are, the LSTMs in ONNX's
//!   gate order.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

use super::{Release, ReleaseError, WEIGHTS, header, tensor};
use crate::Precision;
use crate::runtime::Dtype;

/// One array of a runtime file: its dtype, shape and little-endian bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Array {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// FP8 activation scales by their names in the runtime file
/// (`r<R>.layers.<N>.<role>`, `r<R>.pos`, `r<R>.pre_out`), each fp16.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ActivationScales(pub BTreeMap<String, u16>);

/// The package's activation scales, by `model.safetensors`' SHA-256, for the
/// releases they were calibrated on. Empty: no scales are published.
const KNOWN: &[(&str, &[(&str, u16)])] = &[];

/// The activation scales known for the release whose `model.safetensors` has
/// SHA-256 `sha256` (lowercase hex).
pub fn known_scales(sha256: &str) -> Option<ActivationScales> {
    KNOWN
        .iter()
        .find(|(h, _)| *h == sha256)
        .map(|(_, s)| ActivationScales(s.iter().map(|&(k, v)| (k.to_owned(), v)).collect()))
}

/// IEEE fp16 of `x`, to nearest even, overflowing to infinity.
fn rne16(x: f32) -> u16 {
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs() as f64;
    if x.is_nan() {
        return sign | 0x7e00;
    }
    if a == 0.0 {
        return sign;
    }
    let e = a.log2().floor() as i32;
    // log2 can land a binade off at its edges; the mantissa test settles it.
    let e = if a < 2f64.powi(e) {
        e - 1
    } else if a >= 2f64.powi(e + 1) {
        e + 1
    } else {
        e
    };
    if e < -14 {
        // Subnormal, in units of 2^-24; 1024 of them is the smallest normal.
        return sign | (a * 2f64.powi(24)).round_ties_even() as u16;
    }
    let mut m = ((a / 2f64.powi(e) - 1.0) * 1024.0).round_ties_even() as u32;
    let mut e = e;
    if m == 1024 {
        m = 0;
        e += 1;
    }
    if e > 15 {
        return sign | 0x7c00;
    }
    sign | (((e + 15) as u16) << 10) | m as u16
}

/// runtime.py's `half`: to nearest even, but a nonzero value below fp16's
/// smallest subnormal is the smallest subnormal of its sign.
pub fn half(x: f32) -> u16 {
    let h = rne16(x);
    match h & 0x7fff == 0 && x != 0.0 {
        true => (h & 0x8000) | 1,
        false => h,
    }
}

/// ModelOpt 0.47.0's fp16 rounding of an initializer (`_convert_initializer_data`):
/// clipped to fp16's largest finite value, and a nonzero value below its
/// smallest subnormal replaced by the positive smallest subnormal.
pub fn modelopt_half(x: f32) -> u16 {
    let x = x.clamp(-65504.0, 65504.0);
    match x != 0.0 && x.abs() < 2f32.powi(-24) {
        true => 1,
        false => rne16(x),
    }
}

/// fp16 bits as their float32 value.
pub fn f16_value(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    sign * match e {
        0 => m * 2f32.powi(-24),
        0x1f if m == 0.0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// E4M3 (ml_dtypes' `float8_e4m3fn`) of `q`, |q| <= 448, to nearest even.
pub fn e4m3(q: f32) -> u8 {
    let sign = if q.is_sign_negative() { 0x80 } else { 0 };
    let a = q.abs() as f64;
    assert!(a <= 448.0, "{q} past E4M3's range");
    if a == 0.0 {
        return sign;
    }
    let e = a.log2().floor() as i32;
    let e = if a < 2f64.powi(e) {
        e - 1
    } else if a >= 2f64.powi(e + 1) {
        e + 1
    } else {
        e
    };
    if e < -6 {
        // Subnormal, in units of 2^-9; 8 of them is the smallest normal.
        return sign | (a * 2f64.powi(9)).round_ties_even() as u8;
    }
    let mut m = ((a / 2f64.powi(e) - 1.0) * 8.0).round_ties_even() as u8;
    let mut e = e;
    if m == 8 {
        m = 0;
        e += 1;
    }
    sign | (((e + 7) as u8) << 3) | m
}

/// runtime.py's `fp8`: the weight over its channel's scale in float32,
/// clipped to +-448, as E4M3.
pub fn fp8(w: f32, scale: u16) -> u8 {
    e4m3((w / f16_value(scale)).clamp(-448.0, 448.0))
}

/// numpy's fp16 arithmetic: through float32, rounded once to fp16.
fn f16_op(a: u16, b: f32, op: fn(f32, f32) -> f32) -> u16 {
    rne16(op(f16_value(a), b))
}

/// An FP8 product's channel scale from the channel's largest magnitude:
/// ORT 1.24.4's symmetric INT8 scale (`compute_scale_zp`, -127 to 127),
/// to fp16 by ModelOpt's rule, then `_int8_scale_to_fp8_scale` (x 448,
/// / 127) in fp16.
pub fn channel_scale(absmax: f32) -> u16 {
    let int8 = (absmax + absmax) as f64 / 254.0;
    let int8 = match int8 < f32::MIN_POSITIVE as f64 {
        true => 1.0,
        false => int8 as f32,
    };
    let times = f16_op(modelopt_half(int8), 448.0, |a, b| a * b);
    f16_op(times, 127.0, |a, b| a / b)
}

/// The shapes of the model, from config.json, that the arrays take.
pub(crate) struct Dims {
    pub(crate) layers: usize,
    pub(crate) d: usize,
    pub(crate) heads: usize,
    pub(crate) dk: usize,
    pub(crate) ff: usize,
    pub(crate) kernel: usize,
    pub(crate) channels: usize,
    /// The feature bins left after the subsampling's convolutions.
    pub(crate) freq: usize,
    pub(crate) hid: usize,
    pub(crate) vocab: usize,
    pub(crate) lstm: usize,
    /// The language prompts and the projector's width, where the release
    /// has them.
    pub(crate) prompt: Option<(usize, usize)>,
}

impl Dims {
    fn of(r: &Release) -> Self {
        let (c, e) = (&r.config, &r.config.encoder_config);
        let s = e.subsampling_conv_stride;
        let mut freq = e.num_mel_bins;
        let mut f = 1;
        while f < e.subsampling_factor {
            // Padded k - 1 before and s - 1 after (pre.rs's conv_len).
            freq = (freq + s - 2) / s + 1;
            f *= s;
        }
        Self {
            layers: e.num_hidden_layers,
            d: e.hidden_size,
            heads: e.num_attention_heads,
            dk: e.hidden_size / e.num_attention_heads,
            ff: e.intermediate_size,
            kernel: e.conv_kernel_size,
            channels: e.subsampling_conv_channels,
            freq,
            hid: c.decoder_hidden_size,
            vocab: c.vocab_size,
            lstm: c.num_decoder_layers,
            prompt: r.model.prompt.as_ref().map(|p| (p.count, p.intermediate)),
        }
    }
}

/// How a release tensor becomes its array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// runtime.py's `half`, reshaped.
    Half,
    /// A product: `half` in fp16, its E4M3 weight and channel scale in FP8.
    Product,
    /// Float32 as it is.
    F32,
}

/// One array from one release tensor: its name, the release's, the
/// release's shape, the array's shape and how.
struct Mapped {
    to: String,
    from: String,
    shape: Vec<usize>,
    out: Vec<usize>,
    kind: Kind,
}

/// Section 4's map, every array that comes from one release tensor.
fn mapped(m: &Dims) -> Vec<Mapped> {
    let mut v = Vec::new();
    let mut add = |to: String, from: String, shape: &[usize], out: &[usize], kind| {
        v.push(Mapped {
            to,
            from,
            shape: shape.to_vec(),
            out: out.to_vec(),
            kind,
        })
    };
    let (d, c, k) = (m.d, m.channels, m.kernel);
    for (to, from, depthwise) in [
        ("pre_encode.conv.0", "encoder.subsampling.conv_in", true),
        (
            "pre_encode.conv.2",
            "encoder.subsampling.layers.0.depthwise_conv",
            true,
        ),
        (
            "pre_encode.conv.3",
            "encoder.subsampling.layers.0.pointwise_conv",
            false,
        ),
        (
            "pre_encode.conv.5",
            "encoder.subsampling.layers.1.depthwise_conv",
            true,
        ),
        (
            "pre_encode.conv.6",
            "encoder.subsampling.layers.1.pointwise_conv",
            false,
        ),
    ] {
        let shape = match depthwise {
            true => [c, 1, 3, 3],
            false => [c, c, 1, 1],
        };
        add(
            format!("{to}.weight"),
            format!("{from}.weight"),
            &shape,
            &shape,
            Kind::Half,
        );
        add(
            format!("{to}.bias"),
            format!("{from}.bias"),
            &[c],
            &[c],
            Kind::Half,
        );
    }
    let pre_in = c * m.freq;
    add(
        "pre_encode.out.weight".into(),
        "encoder.subsampling.linear.weight".into(),
        &[d, pre_in],
        &[d, pre_in],
        Kind::Half,
    );
    add(
        "pre_encode.out.bias".into(),
        "encoder.subsampling.linear.bias".into(),
        &[d],
        &[d],
        Kind::Half,
    );
    for l in 0..m.layers {
        let (to, from) = (format!("layers.{l}."), format!("encoder.layers.{l}."));
        let mut one = |t: &str, f: &str, shape: &[usize], out: &[usize], kind| {
            add(format!("{to}{t}"), format!("{from}{f}"), shape, out, kind)
        };
        for (t, f) in [
            ("self_attn.linear_q", "self_attn.q_proj"),
            ("self_attn.linear_k", "self_attn.k_proj"),
            ("self_attn.linear_v", "self_attn.v_proj"),
            ("self_attn.linear_out", "self_attn.o_proj"),
            ("self_attn.linear_pos", "self_attn.relative_k_proj"),
        ] {
            one(
                &format!("{t}.weight"),
                &format!("{f}.weight"),
                &[d, d],
                &[d, d],
                Kind::Product,
            );
        }
        for (t, f) in [
            ("self_attn.pos_bias_u", "self_attn.bias_u"),
            ("self_attn.pos_bias_v", "self_attn.bias_v"),
        ] {
            one(t, f, &[m.heads, m.dk], &[m.heads, m.dk], Kind::Half);
        }
        for ff in ["feed_forward1", "feed_forward2"] {
            one(
                &format!("{ff}.linear1.weight"),
                &format!("{ff}.linear1.weight"),
                &[m.ff, d],
                &[m.ff, d],
                Kind::Product,
            );
            one(
                &format!("{ff}.linear2.weight"),
                &format!("{ff}.linear2.weight"),
                &[d, m.ff],
                &[d, m.ff],
                Kind::Product,
            );
        }
        one(
            "conv.pointwise_conv1.weight",
            "conv.pointwise_conv1.weight",
            &[2 * d, d, 1],
            &[2 * d, d],
            Kind::Product,
        );
        one(
            "conv.pointwise_conv2.weight",
            "conv.pointwise_conv2.weight",
            &[d, d, 1],
            &[d, d],
            Kind::Product,
        );
        one(
            "conv.depthwise_conv.weight",
            "conv.depthwise_conv.weight",
            &[d, 1, k],
            &[d, k],
            Kind::Half,
        );
        for (t, f) in [
            ("conv.batch_norm", "conv.norm"),
            ("norm_conv", "norm_conv"),
            ("norm_feed_forward1", "norm_feed_forward1"),
            ("norm_feed_forward2", "norm_feed_forward2"),
            ("norm_out", "norm_out"),
            ("norm_self_att", "norm_self_att"),
        ] {
            one(
                &format!("{t}.weight"),
                &format!("{f}.weight"),
                &[d],
                &[d],
                Kind::Half,
            );
            one(
                &format!("{t}.bias"),
                &format!("{f}.bias"),
                &[d],
                &[d],
                Kind::Half,
            );
        }
    }
    let (h, vocab) = (m.hid, m.vocab);
    for (to, from, shape) in [
        (
            "decoder.embed.weight",
            "decoder.embedding.weight",
            [vocab, h],
        ),
        ("joint.enc.weight", "encoder_projector.weight", [h, d]),
        (
            "joint.pred.weight",
            "decoder.decoder_projector.weight",
            [h, h],
        ),
        ("joint.out.weight", "joint.head.weight", [vocab, h]),
    ] {
        add(to.into(), from.into(), &shape, &shape, Kind::F32);
    }
    for (to, from, n) in [
        ("joint.enc.bias", "encoder_projector.bias", h),
        ("joint.pred.bias", "decoder.decoder_projector.bias", h),
        ("joint.out.bias", "joint.head.bias", vocab),
    ] {
        add(to.into(), from.into(), &[n], &[n], Kind::F32);
    }
    if let Some((count, i)) = m.prompt {
        let shapes = [vec![i, d + count], vec![i], vec![d, i], vec![d]];
        for (&(from, to), shape) in crate::release::PROMPT_TENSORS.iter().zip(shapes) {
            add(to.into(), from.into(), &shape, &shape, Kind::F32);
        }
    }
    v
}

/// The LSTMs' release tensors: per layer its input and recurrent weights and
/// their biases.
fn lstm_names(l: usize) -> [String; 4] {
    ["weight_ih", "weight_hh", "bias_ih", "bias_hh"].map(|k| format!("decoder.lstm.{k}_l{l}"))
}

/// PyTorch's gate blocks (i, f, g, o) in ONNX's order (i, o, f, c).
fn onnx_gates(v: &[f32]) -> Vec<f32> {
    let n = v.len() / 4;
    [0, 3, 1, 2]
        .iter()
        .flat_map(|&g| v[g * n..(g + 1) * n].iter().copied())
        .collect()
}

fn f32_array(shape: &[usize], v: &[f32]) -> Array {
    Array {
        dtype: Dtype::F32,
        shape: shape.to_vec(),
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn f16_array(shape: &[usize], v: impl IntoIterator<Item = u16>) -> Array {
    Array {
        dtype: Dtype::F16,
        shape: shape.to_vec(),
        bytes: v.into_iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

/// `v` as runtime.py's `half` gives it, refused where a finite value passes
/// fp16's range.
fn halved(name: &str, shape: &[usize], v: &[f32]) -> Result<Array, ReleaseError> {
    let h: Vec<u16> = v.iter().map(|&x| half(x)).collect();
    if let Some(i) = (0..v.len()).find(|&i| v[i].is_finite() && h[i] & 0x7c00 == 0x7c00) {
        return Err(ReleaseError::Weights(format!(
            "{name}: {} at element {i} is past fp16's range",
            v[i]
        )));
    }
    Ok(f16_array(shape, h))
}

/// A product's `[out][in]` float32 weight as its E4M3 bytes and fp16 channel
/// scales.
fn product(w: &[f32], rows: usize) -> (Vec<u8>, Vec<u16>) {
    let cols = w.len() / rows;
    let mut bytes = Vec::with_capacity(w.len());
    let mut scales = Vec::with_capacity(rows);
    for row in w.chunks_exact(cols) {
        let absmax = row.iter().fold(0f32, |m, &x| m.max(x.abs()));
        let s = channel_scale(absmax);
        bytes.extend(row.iter().map(|&x| fp8(f16_value(modelopt_half(x)), s)));
        scales.push(s);
    }
    (bytes, scales)
}

/// Every array the cuda backend reads from `runtime.<precision>.safetensors`,
/// built from the release in `dir` that `release` read. FP8 takes the
/// release's activation scales, `scales`, and is refused without them.
pub fn arrays(
    dir: &Path,
    release: &Release,
    precision: Precision,
    scales: Option<&ActivationScales>,
) -> Result<BTreeMap<String, Array>, ReleaseError> {
    let fp8 = match (precision, scales) {
        (Precision::Fp8, None) => return Err(ReleaseError::NoScales),
        (Precision::Fp8, Some(s)) => Some(s),
        (Precision::Fp16, _) => None,
    };
    let path = dir.join(WEIGHTS);
    let mut file = File::open(&path).map_err(|source| ReleaseError::Io {
        path: path.clone(),
        source,
    })?;
    let h = header(&mut file)?;
    let dims = Dims::of(release);
    let map = mapped(&dims);
    let mut named: BTreeSet<String> = map.iter().map(|m| m.from.clone()).collect();
    for l in 0..dims.lstm {
        named.extend(lstm_names(l));
    }
    if let Some(stray) = h.tensors.keys().find(|k| !named.contains(*k)) {
        return Err(ReleaseError::Weights(format!(
            "{stray}: a tensor the name map does not name"
        )));
    }
    let mut out = BTreeMap::new();
    for m in &map {
        let v = tensor(&mut file, &h, &m.from, &m.shape)?;
        let array = match (m.kind, fp8) {
            (Kind::F32, _) => f32_array(&m.out, &v),
            (Kind::Half, _) | (Kind::Product, None) => halved(&m.from, &m.out, &v)?,
            (Kind::Product, Some(_)) => {
                let (bytes, s) = product(&v, m.out[0]);
                let scale = m.to.replace(".weight", ".scale");
                out.insert(scale, f16_array(&[m.out[0]], s));
                Array {
                    dtype: Dtype::F8E4M3,
                    shape: m.out.clone(),
                    bytes,
                }
            }
        };
        out.insert(m.to.clone(), array);
    }
    let hid = dims.hid;
    for l in 0..dims.lstm {
        let [w, r, b_ih, b_hh] = lstm_names(l);
        // The first layer takes the embedding, as wide as the hidden state.
        let input = hid;
        let w = tensor(&mut file, &h, &w, &[4 * hid, input])?;
        let r = tensor(&mut file, &h, &r, &[4 * hid, hid])?;
        let mut b = onnx_gates(&tensor(&mut file, &h, &b_ih, &[4 * hid])?);
        b.extend(onnx_gates(&tensor(&mut file, &h, &b_hh, &[4 * hid])?));
        let gates = |v: &[f32], cols: usize| -> Vec<f32> {
            let rows: Vec<&[f32]> = v.chunks_exact(cols).collect();
            let n = rows.len() / 4;
            [0, 3, 1, 2]
                .iter()
                .flat_map(|&g| {
                    rows[g * n..(g + 1) * n]
                        .iter()
                        .flat_map(|r| r.iter().copied())
                })
                .collect()
        };
        out.insert(
            format!("decoder.lstm.{l}.w"),
            f32_array(&[4 * hid, input], &gates(&w, input)),
        );
        out.insert(
            format!("decoder.lstm.{l}.r"),
            f32_array(&[4 * hid, hid], &gates(&r, hid)),
        );
        out.insert(format!("decoder.lstm.{l}.b"), f32_array(&[8 * hid], &b));
    }
    let scalar = |x: f32| f16_array(&[], [half(x)]);
    for l in 0..dims.layers {
        let p = format!("layers.{l}.");
        out.insert(format!("{p}self_attn.div"), scalar((dims.dk as f32).sqrt()));
        out.insert(format!("{p}self_attn.fill"), scalar(-10000.0));
        out.insert(format!("{p}self_attn.fill_after"), scalar(0.0));
        out.insert(format!("{p}conv.fill"), scalar(0.0));
        for ff in ["feed_forward1", "feed_forward2"] {
            out.insert(format!("{p}{ff}.half"), scalar(0.5));
        }
        for norm in [
            "conv.batch_norm",
            "norm_conv",
            "norm_feed_forward1",
            "norm_feed_forward2",
            "norm_out",
            "norm_self_att",
        ] {
            out.insert(format!("{p}{norm}.eps"), f32_array(&[], &[1e-5]));
        }
    }
    let rows = release.positions.len() / dims.d;
    out.insert(
        "pos_enc.pe".into(),
        halved("the position table", &[rows, dims.d], &release.positions)?,
    );
    if let Some(s) = fp8 {
        for (name, &bits) in &s.0 {
            out.insert(name.clone(), f16_array(&[], [bits]));
        }
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests;
