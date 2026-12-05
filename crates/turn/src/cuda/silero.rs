//! Silero VAD v6.2.3's 16 kHz branch as one kernel: each stream's frames in
//! its order, its state in a slot on the card.

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};
use voxasr_model::onnx::{self, Tensor, Values};

/// The released file's SHA-256, as the Dockerfile pins it: the kernel
/// implements this graph alone.
pub const SHA256: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";

/// What the 16 kHz branch (the If on `sr == 16000`, its `then_branch`)
/// prefixes its Constants' outputs with.
const BRANCH: &str = "If_0_then_branch__Inline_0__";

/// The branch's weights the kernel reads, by the names the graph gives
/// them inside the branch, with their shapes.
pub const TENSORS: [(&str, &[usize]); 15] = [
    ("stft.forward_basis_buffer", &[258, 1, 256]),
    ("encoder.0.reparam_conv.weight", &[128, 129, 3]),
    ("encoder.0.reparam_conv.bias", &[128]),
    ("encoder.1.reparam_conv.weight", &[64, 128, 3]),
    ("encoder.1.reparam_conv.bias", &[64]),
    ("encoder.2.reparam_conv.weight", &[64, 64, 3]),
    ("encoder.2.reparam_conv.bias", &[64]),
    ("encoder.3.reparam_conv.weight", &[128, 64, 3]),
    ("encoder.3.reparam_conv.bias", &[128]),
    ("decoder.rnn.weight_ih", &[512, 128]),
    ("decoder.rnn.weight_hh", &[512, 128]),
    ("decoder.rnn.bias_ih", &[512]),
    ("decoder.rnn.bias_hh", &[512]),
    ("decoder.decoder.2.weight", &[1, 128, 1]),
    ("decoder.decoder.2.bias", &[1]),
];

/// The branch's weights, each in [`TENSORS`]'s order as the file holds it.
#[derive(Debug, Clone, PartialEq)]
pub struct Weights(pub Vec<Vec<f32>>);

impl Weights {
    /// The weights of the released file whose bytes are `file`: its hash
    /// first, then each tensor by name, shape and type.
    pub fn read(file: &[u8]) -> Result<Self, String> {
        let got: String = Sha256::digest(file)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if got != SHA256 {
            return Err(format!(
                "SHA-256 {got}, not {SHA256}: the kernel runs Silero VAD v6.2.3's released file alone"
            ));
        }
        Self::from_tensors(&onnx::tensors(file).map_err(|e| e.to_string())?)
    }

    /// The weights out of a file's tensors, each checked against [`TENSORS`].
    pub fn from_tensors(tensors: &BTreeMap<String, Tensor>) -> Result<Self, String> {
        TENSORS
            .iter()
            .map(|(name, dims)| {
                let t = tensors
                    .get(&format!("{BRANCH}{name}"))
                    .ok_or_else(|| format!("no tensor {name} in the 16 kHz branch"))?;
                if t.dims != *dims {
                    return Err(format!("tensor {name} is {:?}, not {dims:?}", t.dims));
                }
                match &t.values {
                    Values::F32(v) => Ok(v.clone()),
                    _ => Err(format!(
                        "tensor {name} is of ONNX type {}, not float",
                        t.data_type()
                    )),
                }
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }

    /// Tensor `name` of [`TENSORS`].
    pub fn get(&self, name: &str) -> &[f32] {
        let i = TENSORS
            .iter()
            .position(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("{name} is not one of Silero's tensors"));
        &self.0[i]
    }
}

#[cfg(test)]
mod tests;
