//! The weights' roundings against the code that made the package's runtime files
//! (tools/fixtures/rounding.py), and the name map (`mapped`) on a synthetic release
//! that holds every tensor the map names, its shapes scaled down.

use std::path::Path;

use serde_json::{Value, json};

use super::*;
use crate::synthetic::{BUILT, dims, release_tensors, values, write_release_with};

fn rounding() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rounding.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn cases(name: &str) -> Vec<Vec<u64>> {
    rounding()[name]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            c.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn half_is_runtime_pys() {
    for c in cases("half") {
        let x = f32::from_bits(c[0] as u32);
        assert_eq!(half(x), c[1] as u16, "{x:e} ({:#010x})", c[0]);
    }
}

#[test]
fn modelopt_half_is_modelopts() {
    for c in cases("modelopt_half") {
        let x = f32::from_bits(c[0] as u32);
        assert_eq!(modelopt_half(x), c[1] as u16, "{x:e} ({:#010x})", c[0]);
    }
}

#[test]
fn fp8_is_runtime_pys() {
    for c in cases("fp8") {
        let (w, s) = (f32::from_bits(c[0] as u32), c[1] as u16);
        assert_eq!(fp8(w, s), c[2] as u8, "{w:e} over the scale {s:#06x}");
    }
}

#[test]
fn channel_scale_is_ort_and_modelopts() {
    for c in cases("scale") {
        let a = f32::from_bits(c[0] as u32);
        assert_eq!(channel_scale(a), c[1] as u16, "largest magnitude {a:e}");
    }
}

/// E4M3's definition: each of its finite values rounds to itself.
#[test]
fn every_finite_e4m3_value_rounds_to_itself() {
    for b in 0u8..=0xff {
        let (e, m) = (((b >> 3) & 0xf) as i32, (b & 7) as f32);
        if e == 15 && m == 7.0 {
            continue;
        }
        let v = match e {
            0 => m * 2f32.powi(-9),
            _ => (1.0 + m / 8.0) * 2f32.powi(e - 7),
        };
        let v = if b & 0x80 != 0 { -v } else { v };
        assert_eq!(e4m3(v), b, "{b:#04x} is {v:e}");
    }
}

/// fp16's definition: each of its finite values rounds to itself.
#[test]
fn every_finite_fp16_value_rounds_to_itself() {
    for h in 0u16..=0xffff {
        if h & 0x7c00 == 0x7c00 {
            continue;
        }
        assert_eq!(rne16(f16_value(h)), h, "{h:#06x}");
    }
}

/// The synthetic release with every tensor the map names, its header as
/// `edit` leaves it, `poke` then setting any values.
pub(crate) fn full_release(
    edit: impl FnOnce(&mut serde_json::Map<String, Value>),
    poke: impl FnOnce(&mut BTreeMap<String, Vec<f32>>),
) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_release_with(dir.path(), edit, poke);
    dir
}

fn built(
    dir: &tempfile::TempDir,
    p: Precision,
    s: Option<&ActivationScales>,
) -> Result<BTreeMap<String, Array>, String> {
    let r = Release::open(dir.path(), &BUILT).map_err(|e| e.to_string())?;
    arrays(dir.path(), &r, p, s).map_err(|e| e.to_string())
}

fn f16s(a: &Array) -> Vec<u16> {
    assert_eq!(a.dtype, Dtype::F16);
    a.bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn f32s(a: &Array) -> Vec<f32> {
    assert_eq!(a.dtype, Dtype::F32);
    a.bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Section 4's table, written from the runtime file's side: each array's
/// release tensor, as the release names it.
fn source(array: &str) -> Option<String> {
    let layer = |rest: &str| -> Option<String> {
        let (l, rest) = rest.split_once('.')?;
        let rest = rest
            .replace("self_attn.linear_q.", "self_attn.q_proj.")
            .replace("self_attn.linear_k.", "self_attn.k_proj.")
            .replace("self_attn.linear_v.", "self_attn.v_proj.")
            .replace("self_attn.linear_out.", "self_attn.o_proj.")
            .replace("self_attn.linear_pos.", "self_attn.relative_k_proj.")
            .replace("self_attn.pos_bias_u", "self_attn.bias_u")
            .replace("self_attn.pos_bias_v", "self_attn.bias_v")
            .replace("conv.batch_norm.", "conv.norm.");
        Some(format!("encoder.layers.{l}.{rest}"))
    };
    // The constants are the model's, not the release's.
    if [".eps", ".div", ".fill", ".fill_after", ".half"]
        .iter()
        .any(|c| array.ends_with(c))
    {
        return None;
    }
    if let Some(rest) = array.strip_prefix("layers.") {
        return layer(rest);
    }
    let (base, leaf) = array.rsplit_once('.')?;
    let base = match base {
        "pre_encode.conv.0" => "encoder.subsampling.conv_in",
        "pre_encode.conv.2" => "encoder.subsampling.layers.0.depthwise_conv",
        "pre_encode.conv.3" => "encoder.subsampling.layers.0.pointwise_conv",
        "pre_encode.conv.5" => "encoder.subsampling.layers.1.depthwise_conv",
        "pre_encode.conv.6" => "encoder.subsampling.layers.1.pointwise_conv",
        "pre_encode.out" => "encoder.subsampling.linear",
        "joint.enc" => "encoder_projector",
        "joint.pred" => "decoder.decoder_projector",
        "joint.out" => "joint.head",
        "decoder.embed" => "decoder.embedding",
        _ => return None,
    };
    Some(format!("{base}.{leaf}"))
}

/// The products, by their arrays' names past the layer.
const PRODUCTS: [&str; 11] = [
    "self_attn.linear_q.weight",
    "self_attn.linear_k.weight",
    "self_attn.linear_v.weight",
    "self_attn.linear_out.weight",
    "self_attn.linear_pos.weight",
    "feed_forward1.linear1.weight",
    "feed_forward1.linear2.weight",
    "feed_forward2.linear1.weight",
    "feed_forward2.linear2.weight",
    "conv.pointwise_conv1.weight",
    "conv.pointwise_conv2.weight",
];

fn is_product(name: &str) -> bool {
    name.starts_with("layers.") && PRODUCTS.iter().any(|p| name.ends_with(p))
}

/// Every array of the fp16 file from its release tensor: the encoder's
/// `half`'d and reshaped, the decoder's and the joint's as they are, the
/// LSTMs in ONNX's order, the constants and the position table.
#[test]
fn the_fp16_arrays_are_their_release_tensors_through_the_name_map() {
    let dir = full_release(|_| {}, |_| {});
    let a = built(&dir, Precision::Fp16, None).unwrap();
    let list = release_tensors(&dims());
    let tensors: BTreeMap<String, Vec<usize>> = list.iter().cloned().collect();
    let index: BTreeMap<String, usize> = list
        .iter()
        .enumerate()
        .map(|(t, (n, _))| (n.clone(), t))
        .collect();
    let mut seen = 0;
    for (name, array) in &a {
        let Some(src) = source(name) else { continue };
        let Some(&t) = index.get(src.as_str()) else {
            panic!("{name}: from {src}, which the release has not");
        };
        let want = values(t, tensors[&src].iter().product());
        match name.starts_with("decoder.") || name.starts_with("joint.") {
            true => assert_eq!(f32s(array), want, "{name}"),
            false => assert_eq!(
                f16s(array),
                want.iter().map(|&x| half(x)).collect::<Vec<_>>(),
                "{name}"
            ),
        }
        seen += 1;
    }
    let d = dims();
    // Every release tensor but the LSTMs' has its one array.
    assert_eq!(seen, tensors.len() - 4 * d.lstm);
    for (name, shape) in [
        ("layers.1.conv.depthwise_conv.weight", vec![8, 3]),
        ("layers.1.conv.pointwise_conv1.weight", vec![16, 8]),
        ("pre_encode.conv.0.weight", vec![4, 1, 3, 3]),
        ("pre_encode.out.weight", vec![8, 8]),
        ("pos_enc.pe", vec![11, 8]),
    ] {
        assert_eq!(a[name].shape, shape, "{name}");
    }
    for l in 0..d.lstm {
        let t = |k: &str| index[&format!("decoder.lstm.{k}_l{l}")];
        let (h, n) = (d.hid, 4 * d.hid * d.hid);
        // PyTorch's i, f, g, o rows as ONNX's i, o, f, c.
        let gates = |v: Vec<f32>, w: usize| -> Vec<f32> {
            [0, 3, 1, 2]
                .iter()
                .flat_map(|&g| v[g * h * w..(g + 1) * h * w].to_vec())
                .collect()
        };
        assert_eq!(
            f32s(&a[&format!("decoder.lstm.{l}.w")]),
            gates(values(t("weight_ih"), n), h)
        );
        assert_eq!(
            f32s(&a[&format!("decoder.lstm.{l}.r")]),
            gates(values(t("weight_hh"), n), h)
        );
        let mut b = gates(values(t("bias_ih"), 4 * h), 1);
        b.extend(gates(values(t("bias_hh"), 4 * h), 1));
        assert_eq!(f32s(&a[&format!("decoder.lstm.{l}.b")]), b);
    }
    let scalar = |n: &str| f16s(&a[n])[0];
    assert_eq!(
        scalar("layers.2.self_attn.div"),
        half(2.0),
        "sqrt of the head width"
    );
    assert_eq!(scalar("layers.0.self_attn.fill"), half(-10000.0));
    assert_eq!(scalar("layers.0.self_attn.fill_after"), 0);
    assert_eq!(scalar("layers.0.conv.fill"), 0);
    assert_eq!(scalar("layers.0.feed_forward2.half"), half(0.5));
    assert_eq!(f32s(&a["layers.1.norm_out.eps"]), [1e-5]);
    assert_eq!(a.keys().filter(|k| k.ends_with(".scale")).count(), 0);
}

/// A row whose largest magnitude rounds to another fp16 scale.
const ROW2: [f32; 8] = [0.5, -3.0009, 1.0, 0.75, -0.25, 2.5, 0.0, 1.5];

/// The FP8 file: each product as its E4M3 bytes and channel scales, every
/// other array the fp16 file's, and the activation scales given.
#[test]
fn the_fp8_arrays_quantise_the_products_per_channel_and_keep_the_rest() {
    let dir = full_release(
        |_| {},
        |v| {
            // A row of its own magnitude, with a tiny negative weight.
            let w = v
                .get_mut("encoder.layers.1.self_attn.q_proj.weight")
                .unwrap();
            w[8..16].copy_from_slice(&[-3.0, 1.0, 0.5, -2e-8, 0.25, 0.125, 2.0, 2.9]);
            w[16..24].copy_from_slice(&ROW2);
        },
    );
    let scales = ActivationScales(BTreeMap::from([(
        "r1.layers.0.ff1_in".into(),
        half(0.0625),
    )]));
    let a8 = built(&dir, Precision::Fp8, Some(&scales)).unwrap();
    let a16 = built(&dir, Precision::Fp16, None).unwrap();
    let products: Vec<&String> = a8.keys().filter(|k| is_product(k)).collect();
    assert_eq!(products.len(), PRODUCTS.len() * dims().layers);
    for (name, array) in &a16 {
        if is_product(name) {
            continue;
        }
        assert_eq!(&a8[name], array, "{name}: the same in both files");
    }
    let q = &a8["layers.1.self_attn.linear_q.weight"];
    assert_eq!((q.dtype, q.shape.clone()), (Dtype::F8E4M3, vec![8, 8]));
    let row = [-3.0f32, 1.0, 0.5, -2e-8, 0.25, 0.125, 2.0, 2.9];
    let s = f16s(&a8["layers.1.self_attn.linear_q.scale"])[1];
    assert_eq!(
        s,
        channel_scale(3.0),
        "row 1's scale, from its own largest magnitude"
    );
    let want: Vec<u8> = row
        .iter()
        .map(|&w| fp8(f16_value(modelopt_half(w)), s))
        .collect();
    assert_eq!(&q.bytes[8..16], &want[..]);
    // fp16 rounds 3.0009 to 3, which moves its scale: the scale comes from
    // the float32 magnitude.
    let s2 = f16s(&a8["layers.1.self_attn.linear_q.scale"])[2];
    assert_ne!(
        channel_scale(3.0009),
        channel_scale(f16_value(modelopt_half(3.0009)))
    );
    assert_eq!(
        s2,
        channel_scale(3.0009),
        "row 2's scale, from its float32 magnitude"
    );
    let want: Vec<u8> = ROW2
        .iter()
        .map(|&w| fp8(f16_value(modelopt_half(w)), s2))
        .collect();
    assert_eq!(&q.bytes[16..24], &want[..]);
    assert_eq!(
        q.bytes[11], 0,
        "a tiny negative weight is +2^-24 to ModelOpt, so +0"
    );
    assert_eq!(f16s(&a8["r1.layers.0.ff1_in"]), [half(0.0625)]);
    // Each product's scales, and the one activation scale given.
    assert_eq!(a8.len(), a16.len() + products.len() + 1);
}

#[test]
fn fp8_without_activation_scales_is_refused() {
    let dir = full_release(|_| {}, |_| {});
    let e = built(&dir, Precision::Fp8, None).unwrap_err();
    assert!(
        e.contains("no FP8 activation scales are known for this release"),
        "{e}"
    );
    assert_eq!(
        known_scales("bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473"),
        None,
        "no scales are published for NVIDIA's release"
    );
}

/// A release tensor the map does not name, and a mapped one missing, of
/// another shape or another dtype, are refused naming the tensor.
#[test]
fn a_tensor_not_as_the_map_names_it_is_refused_naming_it() {
    type Edit = fn(&mut serde_json::Map<String, Value>);
    let cases: [(Edit, &str); 4] = [
        (
            |h| {
                let e = h["joint.head.bias"].clone();
                h.insert("encoder.extra.weight".into(), e);
            },
            "encoder.extra.weight: a tensor the name map does not name",
        ),
        (
            |h| {
                h.remove("encoder.layers.1.self_attn.k_proj.weight");
            },
            "encoder.layers.1.self_attn.k_proj.weight: not in the file",
        ),
        (
            |h| h["encoder.layers.0.conv.pointwise_conv1.weight"]["shape"] = json!([16, 8]),
            "encoder.layers.0.conv.pointwise_conv1.weight: F32 [16, 8], where [16, 8, 1] float32 is read",
        ),
        (
            |h| h["decoder.embedding.weight"]["dtype"] = json!("F16"),
            "decoder.embedding.weight: F16 [13, 3]",
        ),
    ];
    for (edit, want) in cases {
        let e = built(&full_release(edit, |_| {}), Precision::Fp16, None).unwrap_err();
        assert!(e.contains(want), "{want}: {e}");
    }
    let e = built(
        &full_release(
            |_| {},
            |v| v.get_mut("encoder.layers.2.norm_out.bias").unwrap()[3] = 1e6,
        ),
        Precision::Fp16,
        None,
    )
    .unwrap_err();
    assert!(
        e.contains("encoder.layers.2.norm_out.bias: 1000000 at element 3 is past fp16's range"),
        "{e}"
    );
}

/// The prompted release's projector, its four tensors in float32 as they
/// are under `prompt.`; the English
/// release's file has none.
#[test]
fn the_prompt_projector_is_its_release_tensors_in_float32() {
    use crate::synthetic::{OTHER, dims_of, prompt_tensors, write_prompted};
    let dir = tempfile::tempdir().unwrap();
    write_prompted(dir.path());
    let r = Release::open(dir.path(), &BUILT).unwrap();
    let mut list = release_tensors(&dims_of(&OTHER));
    list.extend(prompt_tensors(8));
    for p in [Precision::Fp16, Precision::Fp8] {
        let scales = ActivationScales(BTreeMap::new());
        let a = arrays(dir.path(), &r, p, Some(&scales)).unwrap();
        for (to, from) in [
            ("prompt.linear_1.weight", "prompt_projector.linear_1.weight"),
            ("prompt.linear_1.bias", "prompt_projector.linear_1.bias"),
            ("prompt.linear_2.weight", "prompt_projector.linear_2.weight"),
            ("prompt.linear_2.bias", "prompt_projector.linear_2.bias"),
        ] {
            let t = list.iter().position(|(n, _)| n == from).unwrap();
            let shape = &list[t].1;
            assert_eq!(&a[to].shape, shape, "{p:?}: {to}");
            assert_eq!(
                f32s(&a[to]),
                values(t, shape.iter().product()),
                "{p:?}: {to}"
            );
        }
        assert_eq!(a.keys().filter(|k| k.starts_with("prompt.")).count(), 4);
    }
    let english = built(&full_release(|_| {}, |_| {}), Precision::Fp16, None).unwrap();
    assert!(!english.keys().any(|k| k.starts_with("prompt.")));
}
