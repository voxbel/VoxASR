//! The realtime checkpoint, `denoiser_realtime.safetensors` from `inworld/voice-isolator` at
//! 9b0285b3fe8403aa8e2f1dbb2165a80a4294c970: read from a path, its sha256 and its metadata config checked against
//! `Expected::realtime`'s values, every tensor's name, dtype and shape checked, and anything else refused by name.
//! The products' weights go to bf16 once; everything a kernel reads in fp32 stays fp32.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{BANDS, BLOCKS, CONV, DT_RANK, FFN, INNER, STATE, WIDTH, band_edges, is_attention};

/// The published sha256 of the realtime checkpoint (the package's registry, `voice-isolator-v1-realtime`).
pub const SHA256: &str = "76598f05523c0669e76562a8b2f31c9d395fca316e80c907ee11775e7497ae0f";
pub const FORMAT: &str = "inworld-voice-isolation";

#[derive(Debug, thiserror::Error)]
pub enum WeightsError {
    #[error("{path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("the checkpoint's sha256 is {got}, not {want}")]
    Sha256 { got: String, want: String },
    #[error("the checkpoint's header: {0}")]
    Header(String),
    #[error("the checkpoint's config field {field} is {got}, not {want}")]
    Config {
        field: String,
        got: String,
        want: String,
    },
    #[error("the checkpoint's tensor {name}: {problem}")]
    Tensor { name: String, problem: String },
}

/// What a checkpoint must be: its digest, its metadata's format and config, and every tensor's name and shape.
#[derive(Clone, Debug)]
pub struct Expected {
    pub sha256: String,
    pub format: String,
    pub config: Value,
    /// The metadata's other entries, every one: name and value.
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, Vec<usize>>,
}

impl Expected {
    /// The realtime checkpoint, as its metadata gives it.
    pub fn realtime() -> Self {
        Self {
            sha256: SHA256.into(),
            format: FORMAT.into(),
            config: config(),
            metadata: [("num_params", "58178056"), ("voice_policy", "foreground")]
                .into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
            tensors: tensors(),
        }
    }
}

/// The metadata's config, every field: the architecture src/isolator.rs holds, and the package's streaming position.
pub fn config() -> Value {
    json!({
        "attention_window_frames": 1200,
        "band_plan": [[100, 1000], [250, 4000], [500, 8000], [1000, 16000], [2000, 24000]],
        "block_types": ["transformer", "mamba", "transformer", "mamba", "transformer", "mamba", "transformer"],
        "causal": true,
        "chunk_seconds": 30.0,
        "correction_bound": 0.5,
        "dual_mode": false,
        "exclusive_axes": "time",
        "exclusive_self_attention": true,
        "hop_length": 480,
        "lookahead_frames": 2,
        "lookahead_frames_choices": [0, 2, 4],
        "mamba_conv": 4,
        "mamba_expand": 2,
        "mamba_state": 16,
        "mode_film": false,
        "n_fft": 2048,
        "num_heads": 8,
        "overlap_seconds": 2.0,
        "sample_rate": 48000,
        "width": 512,
    })
}

/// Every tensor of the realtime network, by the package's module names (`model.VoiceIsolatorNetwork`).
pub fn tensors() -> BTreeMap<String, Vec<usize>> {
    let mut t = BTreeMap::new();
    let mut put = |name: String, shape: &[usize]| {
        t.insert(name, shape.to_vec());
    };
    put("band_embedding".into(), &[BANDS, WIDTH]);
    put("lookahead_embedding.weight".into(), &[3, WIDTH]);
    put("denoise_decoder.condition.weight".into(), &[2 * WIDTH, 2]);
    put("denoise_decoder.condition.bias".into(), &[2 * WIDTH]);
    for (b, (s, e)) in band_edges().into_iter().enumerate() {
        let w = e - s;
        put(format!("encoders.{b}.0.weight"), &[2 * w]);
        put(format!("encoders.{b}.0.bias"), &[2 * w]);
        put(format!("encoders.{b}.1.weight"), &[WIDTH, 2 * w]);
        put(format!("encoders.{b}.1.bias"), &[WIDTH]);
        let h = format!("denoise_decoder.heads.{b}");
        put(format!("{h}.0.weight"), &[WIDTH]);
        put(format!("{h}.0.bias"), &[WIDTH]);
        put(format!("{h}.1.weight"), &[WIDTH, WIDTH]);
        put(format!("{h}.1.bias"), &[WIDTH]);
        put(format!("{h}.3.weight"), &[4 * w, WIDTH]);
        put(format!("{h}.3.bias"), &[4 * w]);
    }
    let linear = |put: &mut dyn FnMut(String, &[usize]), at: &str, out: usize, inp: usize| {
        put(format!("{at}.weight"), &[out, inp]);
        put(format!("{at}.bias"), &[out]);
    };
    let norm = |put: &mut dyn FnMut(String, &[usize]), at: &str| {
        put(format!("{at}.weight"), &[WIDTH]);
        put(format!("{at}.bias"), &[WIDTH]);
    };
    let mamba = |put: &mut dyn FnMut(String, &[usize]), at: &str| {
        put(format!("{at}.A_log"), &[INNER, STATE]);
        put(format!("{at}.D"), &[INNER]);
        put(format!("{at}.conv1d.weight"), &[INNER, 1, CONV]);
        put(format!("{at}.conv1d.bias"), &[INNER]);
        put(format!("{at}.dt_proj.weight"), &[INNER, DT_RANK]);
        put(format!("{at}.dt_proj.bias"), &[INNER]);
        put(format!("{at}.in_proj.weight"), &[2 * INNER, WIDTH]);
        put(format!("{at}.out_proj.weight"), &[WIDTH, INNER]);
        put(format!("{at}.x_proj.weight"), &[DT_RANK + 2 * STATE, INNER]);
    };
    for i in 0..BLOCKS {
        let at = format!("blocks.{i}");
        if is_attention(i) {
            let tt = format!("{at}.time_transformer");
            linear(&mut put, &format!("{tt}.attn.qkv"), 3 * WIDTH, WIDTH);
            linear(&mut put, &format!("{tt}.attn.proj"), WIDTH, WIDTH);
            linear(&mut put, &format!("{tt}.ffn.0"), FFN, WIDTH);
            linear(&mut put, &format!("{tt}.ffn.3"), WIDTH, FFN);
            norm(&mut put, &format!("{tt}.norm1"));
            norm(&mut put, &format!("{tt}.norm2"));
            let bt = format!("{at}.band_transformer");
            put(
                format!("{bt}.self_attn.in_proj_weight"),
                &[3 * WIDTH, WIDTH],
            );
            put(format!("{bt}.self_attn.in_proj_bias"), &[3 * WIDTH]);
            linear(&mut put, &format!("{bt}.self_attn.out_proj"), WIDTH, WIDTH);
            linear(&mut put, &format!("{bt}.linear1"), FFN, WIDTH);
            linear(&mut put, &format!("{bt}.linear2"), WIDTH, FFN);
            norm(&mut put, &format!("{bt}.norm1"));
            norm(&mut put, &format!("{bt}.norm2"));
        } else {
            mamba(&mut put, &format!("{at}.time_mamba.forward_blocks"));
            linear(
                &mut put,
                &format!("{at}.time_mamba.output_proj"),
                WIDTH,
                WIDTH,
            );
            norm(&mut put, &format!("{at}.time_mamba.norm"));
            mamba(&mut put, &format!("{at}.freq_mamba.forward_blocks"));
            mamba(&mut put, &format!("{at}.freq_mamba.backward_blocks"));
            linear(
                &mut put,
                &format!("{at}.freq_mamba.output_proj"),
                WIDTH,
                2 * WIDTH,
            );
            norm(&mut put, &format!("{at}.freq_mamba.norm"));
        }
    }
    t
}

/// A tensor as the checkpoint holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// A checked checkpoint's tensors, by name.
#[derive(Debug)]
pub struct Checkpoint {
    pub tensors: BTreeMap<String, Tensor>,
}

impl Checkpoint {
    /// The realtime checkpoint at `path`.
    pub fn open(path: &Path) -> Result<Self, WeightsError> {
        Self::open_as(path, &Expected::realtime())
    }

    /// The file at `path`, refused unless it is exactly `expected`.
    pub fn open_as(path: &Path, expected: &Expected) -> Result<Self, WeightsError> {
        let bytes = std::fs::read(path).map_err(|source| WeightsError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let got = hex(&Sha256::digest(&bytes));
        if got != expected.sha256 {
            return Err(WeightsError::Sha256 {
                got,
                want: expected.sha256.clone(),
            });
        }
        Self::parse(&bytes, expected)
    }

    /// A checkpoint's bytes, its digest already checked.
    pub fn parse(bytes: &[u8], expected: &Expected) -> Result<Self, WeightsError> {
        let header = |m: &str| WeightsError::Header(m.into());
        let n = u64::from_le_bytes(
            bytes
                .get(..8)
                .ok_or_else(|| header("shorter than its length"))?
                .try_into()
                .unwrap(),
        );
        let end = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_add(8))
            .ok_or_else(|| header("its length overflows"))?;
        let json = bytes
            .get(8..end)
            .ok_or_else(|| header("shorter than its header"))?;
        let mut top: BTreeMap<String, Value> = serde_json::from_slice(json)
            .map_err(|e| WeightsError::Header(format!("not JSON: {e}")))?;
        let data = &bytes[end..];
        let meta = top
            .remove("__metadata__")
            .ok_or_else(|| header("no __metadata__"))?;
        check_metadata(&meta, expected)?;
        let mut tensors = BTreeMap::new();
        let mut ends = Vec::new();
        for (name, entry) in &top {
            let bad = |problem: &str| WeightsError::Tensor {
                name: name.clone(),
                problem: problem.into(),
            };
            let Some(want) = expected.tensors.get(name) else {
                return Err(bad("not one of the network's"));
            };
            if entry.get("dtype").and_then(Value::as_str) != Some("F32") {
                return Err(bad(&format!(
                    "dtype {}, not F32",
                    entry.get("dtype").unwrap_or(&Value::Null)
                )));
            }
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(Value::as_array)
                .and_then(|a| a.iter().map(|d| d.as_u64().map(|d| d as usize)).collect())
                .ok_or_else(|| bad("no shape"))?;
            if &shape != want {
                return Err(bad(&format!("shape {shape:?}, not {want:?}")));
            }
            let span: Vec<usize> = entry
                .get("data_offsets")
                .and_then(Value::as_array)
                .and_then(|a| a.iter().map(|d| d.as_u64().map(|d| d as usize)).collect())
                .ok_or_else(|| bad("no data_offsets"))?;
            let [start, end] = span[..] else {
                return Err(bad("data_offsets not a pair"));
            };
            let count: usize = shape.iter().product();
            if end < start || end - start != 4 * count || end > data.len() {
                return Err(bad(&format!(
                    "data_offsets {start}..{end} for {count} f32s in {} bytes",
                    data.len()
                )));
            }
            ends.push((start, end, name.clone()));
            let values = data[start..end]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            tensors.insert(
                name.clone(),
                Tensor {
                    shape,
                    data: values,
                },
            );
        }
        if let Some(missing) = expected.tensors.keys().find(|k| !tensors.contains_key(*k)) {
            return Err(WeightsError::Tensor {
                name: missing.clone(),
                problem: "missing".into(),
            });
        }
        ends.sort();
        for pair in ends.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(WeightsError::Tensor {
                    name: pair[1].2.clone(),
                    problem: format!("overlaps {}", pair[0].2),
                });
            }
        }
        Ok(Self { tensors })
    }

    pub fn get(&self, name: &str) -> &Tensor {
        &self.tensors[name]
    }
}

fn check_metadata(meta: &Value, expected: &Expected) -> Result<(), WeightsError> {
    let field = |field: &str, got: &Value, want: &Value| WeightsError::Config {
        field: field.into(),
        got: got.to_string(),
        want: want.to_string(),
    };
    let format = meta.get("format").cloned().unwrap_or(Value::Null);
    if format != Value::String(expected.format.clone()) {
        return Err(field(
            "format",
            &format,
            &Value::String(expected.format.clone()),
        ));
    }
    let raw = meta
        .get("config")
        .and_then(Value::as_str)
        .ok_or_else(|| WeightsError::Header("no metadata config".into()))?;
    let got: BTreeMap<String, Value> = serde_json::from_str(raw)
        .map_err(|e| WeightsError::Header(format!("metadata config not JSON: {e}")))?;
    let want = expected
        .config
        .as_object()
        .expect("the expected config is an object");
    for (k, w) in want {
        match got.get(k) {
            None => return Err(field(k, &Value::Null, w)),
            Some(g) if !same(g, w) => return Err(field(k, g, w)),
            Some(_) => {}
        }
    }
    if let Some(k) = got.keys().find(|k| !want.contains_key(*k)) {
        return Err(field(k, &got[k], &Value::Null));
    }
    let entries = meta
        .as_object()
        .ok_or_else(|| WeightsError::Header("__metadata__ not an object".into()))?;
    for (k, w) in &expected.metadata {
        let g = entries.get(k).cloned().unwrap_or(Value::Null);
        if g.as_str() != Some(w.as_str()) {
            return Err(field(k, &g, &Value::String(w.clone())));
        }
    }
    if let Some(k) = entries.keys().find(|k| {
        !["format", "config"].contains(&k.as_str()) && !expected.metadata.contains_key(*k)
    }) {
        return Err(field(k, &entries[k], &Value::Null));
    }
    Ok(())
}

/// JSON values equal, numbers by value (30 and 30.0 are one config value).
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q))
        }
        _ => a == b,
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// An f32 as bfloat16 bits, rounded to nearest even; a NaN stays a quiet NaN of its sign.
pub fn bf16(v: f32) -> u16 {
    let x = v.to_bits();
    if v.is_nan() {
        return ((x >> 16) as u16) | 0x0040;
    }
    let rest = x & 0xffff;
    let kept = x >> 16;
    let up = rest > 0x8000 || (rest == 0x8000 && kept & 1 == 1);
    (kept + u32::from(up)) as u16
}

/// A bfloat16's value.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Which precision a tensor is kept in: the products' weights in bf16, the rest as the kernels read them, in fp32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kept {
    Bf16,
    F32,
}

/// The products' operands are every linear layer's weight, the 2-D `weight`s and `in_proj_weight`s but the
/// embeddings and the decoder's condition, which is computed at load. Biases, norms, convolution taps, `A_log`,
/// `D` and the embeddings are read by kernels in fp32.
pub fn kept(name: &str, shape: &[usize]) -> Kept {
    let weight = name.ends_with(".weight") || name.ends_with("in_proj_weight");
    let not_a_product = [
        "lookahead_embedding.weight",
        "denoise_decoder.condition.weight",
    ]
    .contains(&name);
    if weight && shape.len() == 2 && !not_a_product {
        Kept::Bf16
    } else {
        Kept::F32
    }
}

/// The weights as the runtime holds them.
#[derive(Debug)]
pub struct Weights {
    pub bf16: BTreeMap<String, (Vec<usize>, Vec<u16>)>,
    pub f32: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    /// The decoder's fixed scale and shift: its condition layer at the controls [1, 0], the first and second halves.
    pub decoder_scale: Vec<f32>,
    pub decoder_shift: Vec<f32>,
}

impl Weights {
    pub fn of(c: &Checkpoint) -> Self {
        let mut bf = BTreeMap::new();
        let mut f = BTreeMap::new();
        for (name, t) in &c.tensors {
            match kept(name, &t.shape) {
                Kept::Bf16 => {
                    bf.insert(
                        name.clone(),
                        (t.shape.clone(), t.data.iter().map(|&v| bf16(v)).collect()),
                    );
                }
                Kept::F32 => {
                    f.insert(name.clone(), (t.shape.clone(), t.data.clone()));
                }
            }
        }
        let (scale, shift) = condition(
            c.get("denoise_decoder.condition.weight"),
            c.get("denoise_decoder.condition.bias"),
        );
        Self {
            bf16: bf,
            f32: f,
            decoder_scale: scale,
            decoder_shift: shift,
        }
    }
}

/// The decoder's `condition(controls)` at its fixed controls [1, 0]: each output is its weight's first column plus
/// its bias, in float64, as the module's own value; the first half is the scale, the second the shift.
pub fn condition(weight: &Tensor, bias: &Tensor) -> (Vec<f32>, Vec<f32>) {
    let out = bias.data.len();
    let v: Vec<f32> = (0..out)
        .map(|j| {
            (f64::from(weight.data[2 * j]) * 1.0
                + f64::from(weight.data[2 * j + 1]) * 0.0
                + f64::from(bias.data[j])) as f32
        })
        .collect();
    (v[..out / 2].to_vec(), v[out / 2..].to_vec())
}

#[cfg(test)]
mod tests;
