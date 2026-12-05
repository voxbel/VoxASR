//! Smart Turn v3.2 on our own kernels and cuBLASLt's fp32 products: Whisper
//! Tiny's encoder, attention pooling and the classifier, as the released
//! graph runs them, on a CUDA stream of its own.

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};
use voxasr_model::onnx::{self, Tensor, Values};

/// The released file's SHA-256, as the Dockerfile pins it: the kernels
/// implement this graph alone, whose MatMul weights carry exporter-made names.
pub const SHA256: &str = "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be";

/// Width of the encoder.
pub const D: usize = 384;
pub const HEADS: usize = 6;
pub const HEAD: usize = 64;
pub const FF: usize = 1536;
pub const LAYERS: usize = 4;
/// The encoder's frames after the second convolution.
pub const T: usize = 400;
pub const POOL: usize = 256;

/// Each layer's MatMul weights, stored [in][out] by the graph: query, key,
/// value, output projection, fc1, fc2.
const LAYER_MATMULS: [[&str; 6]; LAYERS] = [
    ["val_17", "val_25", "val_32", "val_75", "val_79", "val_88"],
    [
        "val_92", "val_100", "val_107", "val_148", "val_152", "val_161",
    ],
    [
        "val_165", "val_173", "val_180", "val_221", "val_225", "val_234",
    ],
    [
        "val_238", "val_246", "val_253", "val_294", "val_298", "val_307",
    ],
];

/// A layer's six MatMul weights, as [`LAYER_MATMULS`] orders them.
pub fn layer_matmuls(layer: usize) -> [&'static str; 6] {
    LAYER_MATMULS[layer]
}

/// The initializers the kernels read, by name, with their shapes.
pub fn tensors() -> Vec<(String, Vec<usize>)> {
    let mut t: Vec<(String, Vec<usize>)> = vec![
        ("inner.encoder.conv1.weight".into(), vec![D, 80, 3]),
        ("inner.encoder.conv1.bias".into(), vec![D]),
        ("inner.encoder.conv2.weight".into(), vec![D, D, 3]),
        ("inner.encoder.conv2.bias".into(), vec![D]),
        ("inner.encoder.embed_positions.weight".into(), vec![T, D]),
    ];
    for (l, names) in LAYER_MATMULS.iter().enumerate() {
        let p = format!("inner.encoder.layers.{l}");
        for (name, shape) in names
            .iter()
            .zip([[D, D], [D, D], [D, D], [D, D], [D, FF], [FF, D]])
        {
            t.push(((*name).into(), shape.to_vec()));
        }
        for (part, n) in [
            ("self_attn.q_proj.bias", D),
            ("self_attn.v_proj.bias", D),
            ("self_attn.out_proj.bias", D),
            ("self_attn_layer_norm.weight", D),
            ("self_attn_layer_norm.bias", D),
            ("fc1.bias", FF),
            ("fc2.bias", D),
            ("final_layer_norm.weight", D),
            ("final_layer_norm.bias", D),
        ] {
            t.push((format!("{p}.{part}"), vec![n]));
        }
    }
    t.extend([
        ("inner.encoder.layer_norm.weight".into(), vec![D]),
        ("inner.encoder.layer_norm.bias".into(), vec![D]),
        ("val_311".into(), vec![D, POOL]),
        ("inner.pool_attention.0.bias".into(), vec![POOL]),
        ("val_313".into(), vec![POOL, 1]),
        ("inner.pool_attention.2.bias".into(), vec![1]),
        ("inner.classifier.0.weight".into(), vec![256, D]),
        ("inner.classifier.0.bias".into(), vec![256]),
        ("inner.classifier.1.weight".into(), vec![256]),
        ("inner.classifier.1.bias".into(), vec![256]),
        ("inner.classifier.4.weight".into(), vec![64, 256]),
        ("inner.classifier.4.bias".into(), vec![64]),
        ("inner.classifier.6.weight".into(), vec![1, 64]),
        ("inner.classifier.6.bias".into(), vec![1]),
    ]);
    t
}

/// The graph's initializers the kernels read, by name, as the file holds them.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights(pub BTreeMap<String, Vec<f32>>);

impl Weights {
    /// The weights of the released file whose bytes are `file`: its hash
    /// first, then each initializer by name, shape and type.
    pub fn read(file: &[u8]) -> Result<Self, String> {
        let got: String = Sha256::digest(file)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if got != SHA256 {
            return Err(format!(
                "SHA-256 {got}, not {SHA256}: the kernels run Smart Turn v3.2's released file alone"
            ));
        }
        Self::from_tensors(&onnx::tensors(file).map_err(|e| e.to_string())?)
    }

    /// The weights out of a file's tensors, each checked against [`tensors`].
    pub fn from_tensors(held: &BTreeMap<String, Tensor>) -> Result<Self, String> {
        tensors()
            .into_iter()
            .map(|(name, dims)| {
                let t = held
                    .get(&name)
                    .ok_or_else(|| format!("no initializer {name}"))?;
                if t.dims != dims {
                    return Err(format!("initializer {name} is {:?}, not {dims:?}", t.dims));
                }
                match &t.values {
                    Values::F32(v) => Ok((name, v.clone())),
                    _ => Err(format!(
                        "initializer {name} is of ONNX type {}, not float",
                        t.data_type()
                    )),
                }
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }

    /// Tensor `name` of [`tensors`].
    pub fn get(&self, name: &str) -> &[f32] {
        self.0
            .get(name)
            .unwrap_or_else(|| panic!("{name} is not one of Smart Turn's tensors"))
    }
}

#[cfg(test)]
mod tests;
