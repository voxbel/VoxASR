//! Where a layer's and greedy search's parameters come from, under the keys
//! the kernel trial's host reads them by: the trial's own directories
//! (tools/cuda/layer_weights.py, greedy_weights.py), or the package's
//! runtime file (tools/export/runtime.py) through voxasr-model's reader.
//! The runtime file keeps fp16 parameters as fp16; they widen to f32 here,
//! exactly.

use voxasr_model::runtime::Runtime;

use crate::{Blob, Res, half_to_f32};

pub trait Params {
    fn attr(&self, path: &[&str]) -> Res<f64>;
    fn attr_keys(&self, path: &[&str]) -> Res<Vec<String>>;
    fn f32s(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)>;
    fn u8s(&self, key: &str) -> Res<(Vec<u8>, Vec<usize>)>;
}

impl<P: Params + ?Sized> Params for &P {
    fn attr(&self, path: &[&str]) -> Res<f64> {
        (**self).attr(path)
    }
    fn attr_keys(&self, path: &[&str]) -> Res<Vec<String>> {
        (**self).attr_keys(path)
    }
    fn f32s(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        (**self).f32s(key)
    }
    fn u8s(&self, key: &str) -> Res<(Vec<u8>, Vec<usize>)> {
        (**self).u8s(key)
    }
}

impl Params for Blob {
    fn attr(&self, path: &[&str]) -> Res<f64> {
        Blob::attr(self, path)
    }
    fn attr_keys(&self, path: &[&str]) -> Res<Vec<String>> {
        Blob::attr_keys(self, path)
    }
    fn f32s(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        Blob::f32s(self, key)
    }
    fn u8s(&self, key: &str) -> Res<(Vec<u8>, Vec<usize>)> {
        Blob::u8s(self, key)
    }
}

/// The trial's product keys, each one module or (kv) two whose rows join.
const PRODUCTS: &[(&str, &[&str])] = &[
    ("q", &["self_attn.linear_q"]),
    ("kv", &["self_attn.linear_k", "self_attn.linear_v"]),
    ("out", &["self_attn.linear_out"]),
    ("pos", &["self_attn.linear_pos"]),
    ("ff1a", &["feed_forward1.linear1"]),
    ("ff1b", &["feed_forward1.linear2"]),
    ("pw1", &["conv.pointwise_conv1"]),
    ("pw2", &["conv.pointwise_conv2"]),
    ("ff2a", &["feed_forward2.linear1"]),
    ("ff2b", &["feed_forward2.linear2"]),
];

/// The trial's activation roles that are the runtime file's role of the same name.
const SAME: &[&str] = &[
    "p", "q_u", "q_v", "k", "v", "ac", "prob", "ctx", "ff1_in", "ff1_act", "ff1_half", "res1",
    "att_out", "res2", "pw1_in", "pw2_in", "res3", "ff2_in", "ff2_act", "ff2_half",
];

fn halves(rt: &Runtime, name: &str) -> Res<(Vec<f32>, Vec<usize>)> {
    let v = rt.f16(name)?;
    Ok((
        v.data.iter().map(|&b| half_to_f32(b)).collect(),
        v.shape.to_vec(),
    ))
}

/// Layer `layer` at lookahead `right` from a runtime file.
pub struct Layer<'a> {
    pub rt: &'a Runtime,
    pub layer: usize,
    pub right: usize,
}

impl Layer<'_> {
    fn at(&self, s: &str) -> String {
        format!("layers.{}.{s}", self.layer)
    }

    /// The runtime file's name for a trial role, or None for a role this
    /// layer's graph does not quantise.
    fn role(&self, role: &str) -> Option<String> {
        let name = match role {
            "x_in" if self.layer == 0 => "pre_out".to_owned(),
            "x_in" => format!("layers.{}.out", self.layer - 1),
            "x" => self.at("att_in"),
            "concat" => self.at("kv_in"),
            "pos_in" => "pos".to_owned(),
            "out" => self.at("out"),
            r if SAME.contains(&r) => self.at(r),
            _ => return None,
        };
        let name = format!("r{}.{name}", self.right);
        self.rt.f16(&name).is_ok().then_some(name)
    }
}

impl Params for Layer<'_> {
    fn attr(&self, path: &[&str]) -> Res<f64> {
        let scalar = |name: String| -> Res<f64> { Ok(f64::from(halves(self.rt, &name)?.0[0])) };
        match path {
            ["scales", role] => {
                let name = self
                    .role(role)
                    .ok_or_else(|| format!("layer {}: no scale for {role}", self.layer))?;
                scalar(name)
            }
            ["eps", norm] => Ok(f64::from(
                self.rt
                    .f32(&self.at(&format!("{}.eps", norm.replace("conv_", "conv."))))?
                    .data[0],
            )),
            [name] => {
                let at = match *name {
                    "div" => "self_attn.div",
                    "fill" => "self_attn.fill",
                    "fill_after" => "self_attn.fill_after",
                    "conv_fill" => "conv.fill",
                    "half_ff1" => "feed_forward1.half",
                    "half_ff2" => "feed_forward2.half",
                    "layer" => return Ok(self.layer as f64),
                    other => return Err(format!("no attribute {other}").into()),
                };
                scalar(self.at(at))
            }
            _ => Err(format!("no attribute {path:?}").into()),
        }
    }

    fn attr_keys(&self, path: &[&str]) -> Res<Vec<String>> {
        if path != ["scales"] {
            return Err(format!("no attribute keys under {path:?}").into());
        }
        Ok(["x_in", "x", "concat", "pos_in", "out"]
            .iter()
            .chain(SAME)
            .filter(|r| self.role(r).is_some())
            .map(|r| r.to_string())
            .collect())
    }

    fn f32s(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        if let Some((_, parts)) = key
            .strip_prefix('s')
            .and_then(|k| PRODUCTS.iter().find(|(p, _)| *p == k))
        {
            let mut all = Vec::new();
            for p in *parts {
                all.extend(halves(self.rt, &self.at(&format!("{p}.scale")))?.0);
            }
            let n = all.len();
            return Ok((all, vec![n]));
        }
        let name = match key {
            "wdw" => self.at("conv.depthwise_conv.weight"),
            "bias_u" => self.at("self_attn.pos_bias_u"),
            "bias_v" => self.at("self_attn.pos_bias_v"),
            k if k.starts_with("g_") => {
                self.at(&format!("{}.weight", k[2..].replace("conv_", "conv.")))
            }
            k if k.starts_with("b_") => {
                self.at(&format!("{}.bias", k[2..].replace("conv_", "conv.")))
            }
            other => return Err(format!("no array {other}").into()),
        };
        halves(self.rt, &name)
    }

    fn u8s(&self, key: &str) -> Res<(Vec<u8>, Vec<usize>)> {
        let (_, parts) = key
            .strip_prefix('w')
            .and_then(|k| PRODUCTS.iter().find(|(p, _)| *p == k))
            .ok_or_else(|| format!("no array {key}"))?;
        let (mut all, mut rows, mut cols) = (Vec::new(), 0, 0);
        for p in *parts {
            let v = self.rt.fp8(&self.at(&format!("{p}.weight")))?;
            all.extend_from_slice(v.data);
            rows += v.shape[0];
            cols = v.shape[1];
        }
        Ok((all, vec![rows, cols]))
    }
}

/// Greedy search from a runtime file, its blank, symbols and frames from
/// the package's meta.json.
pub struct Greedy<'a> {
    pub rt: &'a Runtime,
    pub blank: i32,
    pub symbols: usize,
    pub frames: usize,
}

impl Params for Greedy<'_> {
    fn attr(&self, path: &[&str]) -> Res<f64> {
        match path {
            ["blank"] => Ok(f64::from(self.blank)),
            ["symbols"] => Ok(self.symbols as f64),
            ["frames"] => Ok(self.frames as f64),
            ["hidden"] => Ok(self.rt.f32("joint.pred.bias")?.shape[0] as f64),
            ["vocab"] => Ok(self.rt.f32("joint.out.bias")?.shape[0] as f64),
            // The language prompts and the projector's width; 0 for a runtime file without them.
            ["prompts"] | ["prompt_width"] => {
                if self.rt.array("prompt.linear_1.weight").is_none() {
                    return Ok(0.0);
                }
                let w = self.rt.f32("prompt.linear_1.weight")?;
                let enc = self.rt.f32("joint.enc.weight")?.shape[1];
                Ok(match path {
                    ["prompts"] => w.shape[1].saturating_sub(enc),
                    _ => w.shape[0],
                } as f64)
            }
            _ => Err(format!("no attribute {path:?}").into()),
        }
    }

    fn attr_keys(&self, path: &[&str]) -> Res<Vec<String>> {
        Err(format!("no attribute keys under {path:?}").into())
    }

    fn f32s(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        let name = match key {
            "enc_w" => "joint.enc.weight",
            "enc_b" => "joint.enc.bias",
            "pred_w" => "joint.pred.weight",
            "pred_b" => "joint.pred.bias",
            "out_w" => "joint.out.weight",
            "out_b" => "joint.out.bias",
            "embed" => "decoder.embed.weight",
            "prompt1_b" => "prompt.linear_1.bias",
            "prompt2_w" => "prompt.linear_2.weight",
            "prompt2_b" => "prompt.linear_2.bias",
            "prompt1_x" | "prompt1_p" => {
                // linear_1 [I][ENC + prompts]: the encoder's columns for the product, the
                // prompts' as [I][prompts] for the kernel that adds one of them.
                let w = self.rt.f32("prompt.linear_1.weight")?;
                let enc = self.rt.f32("joint.enc.weight")?.shape[1];
                let (rows, cols) = (w.shape[0], w.shape[1]);
                let (from, to) = if key == "prompt1_x" {
                    (0, enc)
                } else {
                    (enc, cols)
                };
                let v: Vec<f32> = w
                    .data
                    .chunks_exact(cols)
                    .flat_map(|row| row[from..to].iter().copied())
                    .collect();
                return Ok((v, vec![rows, to - from]));
            }
            "lstm1_w" => "decoder.lstm.0.w",
            "lstm1_r" => "decoder.lstm.0.r",
            "lstm2_w" => "decoder.lstm.1.w",
            "lstm2_r" => "decoder.lstm.1.r",
            "lstm1_b" | "lstm2_b" => {
                // The kernel takes W's and R's biases summed, as ONNX's LSTM adds them.
                let b = self.rt.f32(if key == "lstm1_b" {
                    "decoder.lstm.0.b"
                } else {
                    "decoder.lstm.1.b"
                })?;
                let (w, r) = b.data.split_at(b.data.len() / 2);
                let summed: Vec<f32> = w.iter().zip(r).map(|(a, c)| a + c).collect();
                let n = summed.len();
                return Ok((summed, vec![n]));
            }
            other => return Err(format!("no array {other}").into()),
        };
        let v = self.rt.f32(name)?;
        Ok((v.data.to_vec(), v.shape.to_vec()))
    }

    fn u8s(&self, key: &str) -> Res<(Vec<u8>, Vec<usize>)> {
        Err(format!("no array {key}").into())
    }
}

/// Layer `layer` from the fp16 runtime file: its
/// products' fp16 weights [out][in] as bits, its fp16 parameters widened to
/// f32 exactly, and its norms' epsilons. The fp16 path has no quantisers and
/// no channel factors.
pub struct Layer16<'a> {
    pub rt: &'a Runtime,
    pub layer: usize,
}

impl Layer16<'_> {
    fn at(&self, s: &str) -> String {
        format!("layers.{}.{s}", self.layer)
    }

    /// A product's weights [m][k] as fp16 bits, by the trial's key.
    pub fn weight(&self, key: &str) -> Res<(Vec<u16>, usize, usize)> {
        let (_, parts) = PRODUCTS
            .iter()
            .find(|(p, _)| *p == key)
            .ok_or_else(|| format!("no product {key}"))?;
        let (mut all, mut m, mut k) = (Vec::new(), 0, 0);
        for p in *parts {
            let v = self.rt.f16(&self.at(&format!("{p}.weight")))?;
            if v.shape.len() != 2 || (k != 0 && v.shape[1] != k) {
                return Err(format!("{p}.weight is {:?}, not [out][{k}]", v.shape).into());
            }
            all.extend_from_slice(v.data);
            m += v.shape[0];
            k = v.shape[1];
        }
        Ok((all, m, k))
    }

    /// An fp16 parameter widened: wdw, bias_u, bias_v, g_<norm>, b_<norm>.
    pub fn f32s(&self, key: &str) -> Res<(Vec<f32>, Vec<usize>)> {
        let name = match key {
            "wdw" => self.at("conv.depthwise_conv.weight"),
            "bias_u" => self.at("self_attn.pos_bias_u"),
            "bias_v" => self.at("self_attn.pos_bias_v"),
            k if k.starts_with("g_") => {
                self.at(&format!("{}.weight", k[2..].replace("conv_", "conv.")))
            }
            k if k.starts_with("b_") => {
                self.at(&format!("{}.bias", k[2..].replace("conv_", "conv.")))
            }
            other => return Err(format!("no array {other}").into()),
        };
        halves(self.rt, &name)
    }

    /// A norm's epsilon, by the trial's norm name.
    pub fn eps(&self, norm: &str) -> Res<f32> {
        Ok(self
            .rt
            .f32(&self.at(&format!("{}.eps", norm.replace("conv_", "conv."))))?
            .data[0])
    }

    /// One of the layer's scalar constants: div, fill, fill_after, conv_fill, half_ff1, half_ff2.
    pub fn constant(&self, name: &str) -> Res<f32> {
        let at = match name {
            "div" => "self_attn.div",
            "fill" => "self_attn.fill",
            "fill_after" => "self_attn.fill_after",
            "conv_fill" => "conv.fill",
            "half_ff1" => "feed_forward1.half",
            "half_ff2" => "feed_forward2.half",
            other => return Err(format!("no constant {other}").into()),
        };
        Ok(halves(self.rt, &self.at(at))?.0[0])
    }
}
