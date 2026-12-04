use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::*;
use crate::isolator::{BANDS, BINS, band_edges};

/// The checkpoint's own header, its metadata and each tensor's dtype and shape (no weights).
fn header() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/isolator-realtime-header.json"
    ))
    .unwrap()
}

#[test]
fn the_band_edges_are_the_packages_46_bands_covering_every_bin_once() {
    let e = band_edges();
    assert_eq!(e.len(), BANDS);
    assert_eq!(e[0], (0, 4));
    assert_eq!(e.last().unwrap().1, BINS);
    for w in e.windows(2) {
        assert_eq!(w[0].1, w[1].0, "{w:?}");
    }
    // The band cuts the reference was measured at: 23 bands start under 4 kHz and 33 under 8 kHz.
    let hz = |bin: usize| bin as f64 * 48_000.0 / 2048.0;
    assert_eq!(e.iter().filter(|(s, _)| hz(*s) < 4000.0).count(), 23);
    assert_eq!(e.iter().filter(|(s, _)| hz(*s) < 8000.0).count(), 33);
}

#[test]
fn the_expected_tensors_are_the_checkpoints_header_exactly() {
    let h = header();
    let got: BTreeMap<String, Vec<usize>> = h["tensors"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            assert_eq!(v["dtype"], "F32", "{k}");
            (
                k.clone(),
                v["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect(),
            )
        })
        .collect();
    let want = tensors();
    assert_eq!(got.len(), 665);
    assert_eq!(want, got);
    let params: usize = want.values().map(|s| s.iter().product::<usize>()).sum();
    assert_eq!(
        params.to_string(),
        h["metadata"]["num_params"].as_str().unwrap()
    );
}

#[test]
fn the_expected_config_is_the_checkpoints_metadata_exactly() {
    let h = header();
    assert_eq!(config(), h["metadata"]["config"]);
    assert_eq!(FORMAT, h["metadata"]["format"]);
    let e = Expected::realtime();
    let rest: BTreeMap<String, String> = h["metadata"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| !["config", "format"].contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
        .collect();
    assert_eq!(e.metadata, rest);
}

/// A safetensors file of `tensors` (each value i * 0.25 + offset) with `config` in its metadata.
fn file(tensors: &[(&str, &[usize])], config: &Value, format: &str) -> Vec<u8> {
    file_with(tensors, config, format, &[("num_params", "28")])
}

/// `file` with the metadata's other entries `extra`.
fn file_with(
    tensors: &[(&str, &[usize])],
    config: &Value,
    format: &str,
    extra: &[(&str, &str)],
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut meta = json!({"format": format, "config": config.to_string()});
    for (k, v) in extra {
        meta[*k] = json!(v);
    }
    header.insert("__metadata__".into(), meta);
    let mut data = Vec::new();
    for (k, (name, shape)) in tensors.iter().enumerate() {
        let count: usize = shape.iter().product();
        let start = data.len();
        for i in 0..count {
            data.extend_from_slice(&(i as f32 * 0.25 + k as f32).to_le_bytes());
        }
        header.insert(
            name.to_string(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let json = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend(json);
    out.extend(data);
    out
}

fn small() -> (Expected, Vec<(&'static str, &'static [usize])>) {
    let tensors: Vec<(&str, &[usize])> = vec![("a.qkv.weight", &[6, 4]), ("a.norm1.bias", &[4])];
    let expected = Expected {
        sha256: String::new(),
        format: FORMAT.into(),
        config: json!({"width": 4, "num_heads": 2, "chunk_seconds": 30.0, "block_types": ["transformer"]}),
        metadata: [("num_params".to_string(), "28".to_string())].into(),
        tensors: tensors
            .iter()
            .map(|(n, s)| (n.to_string(), s.to_vec()))
            .collect(),
    };
    (expected, tensors)
}

fn opened(bytes: &[u8], expected: &Expected) -> Result<Checkpoint, WeightsError> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.safetensors");
    std::fs::write(&path, bytes).unwrap();
    let mut e = expected.clone();
    e.sha256 = hex(&Sha256::digest(bytes));
    Checkpoint::open_as(&path, &e)
}

#[test]
fn a_checkpoint_as_expected_opens_with_its_values() {
    let (e, t) = small();
    let c = opened(&file(&t, &e.config, FORMAT), &e).unwrap();
    assert_eq!(c.get("a.qkv.weight").shape, vec![6, 4]);
    assert_eq!(c.get("a.qkv.weight").data[3], 0.75);
    assert_eq!(c.get("a.norm1.bias").data, vec![1.0, 1.25, 1.5, 1.75]);
    // 30 and 30.0 are one value
    let mut config = e.config.clone();
    config["chunk_seconds"] = json!(30);
    assert!(opened(&file(&t, &config, FORMAT), &e).is_ok());
}

#[test]
fn a_checkpoint_of_another_digest_is_refused() {
    let (e, t) = small();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.safetensors");
    std::fs::write(&path, file(&t, &e.config, FORMAT)).unwrap();
    let mut e = e.clone();
    e.sha256 = SHA256.into();
    let err = Checkpoint::open_as(&path, &e).unwrap_err();
    assert!(
        matches!(err, WeightsError::Sha256 { ref want, .. } if want == SHA256),
        "{err}"
    );
}

fn config_refusal(config: Value) -> String {
    let (e, t) = small();
    match opened(&file(&t, &config, FORMAT), &e) {
        Err(WeightsError::Config { field, .. }) => field,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_config_field_off_its_value_missing_or_unknown_is_refused_by_name() {
    let (e, _) = small();
    let mut c = e.config.clone();
    c["num_heads"] = json!(4);
    assert_eq!(config_refusal(c), "num_heads");
    let mut c = e.config.clone();
    c["block_types"] = json!(["mamba"]);
    assert_eq!(config_refusal(c), "block_types");
    let mut c = e.config.clone();
    c.as_object_mut().unwrap().remove("width");
    assert_eq!(config_refusal(c), "width");
    let mut c = e.config.clone();
    c["offline_passes"] = json!(1);
    assert_eq!(config_refusal(c), "offline_passes");
}

#[test]
fn a_metadata_entry_off_its_value_missing_or_unknown_is_refused_by_name() {
    let (e, t) = small();
    for (extra, want) in [
        (vec![("num_params", "29")], "num_params"),
        (vec![], "num_params"),
        (
            vec![("num_params", "28"), ("voice_policy", "foreground")],
            "voice_policy",
        ),
    ] {
        match opened(&file_with(&t, &e.config, FORMAT, &extra), &e) {
            Err(WeightsError::Config { field, .. }) => assert_eq!(field, want, "{extra:?}"),
            other => panic!("{extra:?}: {other:?}"),
        }
    }
}

#[test]
fn another_format_is_refused_by_name() {
    let (e, t) = small();
    match opened(&file(&t, &e.config, "voxasr-runtime/1"), &e) {
        Err(WeightsError::Config { field, .. }) => assert_eq!(field, "format"),
        other => panic!("{other:?}"),
    }
}

fn tensor_refusal(tensors: &[(&str, &[usize])]) -> (String, String) {
    let (e, _) = small();
    match opened(&file(tensors, &e.config, FORMAT), &e) {
        Err(WeightsError::Tensor { name, problem }) => (name, problem),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_tensor_missing_extra_or_of_another_shape_is_refused_by_name() {
    assert_eq!(
        tensor_refusal(&[("a.qkv.weight", &[6, 4])]).0,
        "a.norm1.bias"
    );
    assert_eq!(
        tensor_refusal(&[
            ("a.qkv.weight", &[6, 4]),
            ("a.norm1.bias", &[4]),
            ("b.x", &[1])
        ])
        .0,
        "b.x"
    );
    let (name, problem) = tensor_refusal(&[("a.qkv.weight", &[4, 6]), ("a.norm1.bias", &[4])]);
    assert_eq!(
        (name.as_str(), problem.as_str()),
        ("a.qkv.weight", "shape [4, 6], not [6, 4]")
    );
}

#[test]
fn a_tensor_of_another_dtype_or_outside_the_data_is_refused_by_name() {
    let (e, t) = small();
    let bytes = file(&t, &e.config, FORMAT);
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut top: Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let rebuilt = |top: &Value| {
        let json = serde_json::to_vec(top).unwrap();
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend(json);
        out.extend(&bytes[8 + n..]);
        out
    };
    let mut f16 = top.clone();
    f16["a.norm1.bias"]["dtype"] = json!("F16");
    match opened(&rebuilt(&f16), &e) {
        Err(WeightsError::Tensor { name, .. }) => assert_eq!(name, "a.norm1.bias"),
        other => panic!("{other:?}"),
    }
    // A span not 4 bytes a value of its shape: 3 values for a shape of 4.
    let mut short = top.clone();
    let start = short["a.norm1.bias"]["data_offsets"][0].as_u64().unwrap();
    short["a.norm1.bias"]["data_offsets"] = json!([start, start + 12]);
    match opened(&rebuilt(&short), &e) {
        Err(WeightsError::Tensor { name, problem }) => {
            assert_eq!(name, "a.norm1.bias");
            assert!(problem.contains("for 4 f32s"), "{problem}");
        }
        other => panic!("{other:?}"),
    }
    top["a.norm1.bias"]["data_offsets"] = json!([0, 16]);
    match opened(&rebuilt(&top), &e) {
        Err(WeightsError::Tensor { name, problem }) => {
            assert_eq!(name, "a.qkv.weight");
            assert!(problem.starts_with("overlaps"), "{problem}");
        }
        other => panic!("{other:?}"),
    }
}

/// The bfloat16 nearest to `v` by the format's definition: the two bfloat16s around it by truncation, the nearer
/// in exact arithmetic, a tie to the even one. Past the largest finite one, infinity stands at 2^128, as IEEE 754
/// rounds as if the exponent were unbounded.
fn nearest(v: f32) -> u16 {
    let lo = (v.to_bits() >> 16) as u16;
    let hi = lo.wrapping_add(1);
    let value = |b: u16| {
        let f = f64::from(bf16_to_f32(b));
        if f.is_infinite() {
            f.signum() * 2f64.powi(128)
        } else {
            f
        }
    };
    let x = f64::from(v);
    let (da, db) = ((x - value(lo)).abs(), (value(hi) - x).abs());
    if da < db || (da == db && lo & 1 == 0) {
        lo
    } else {
        hi
    }
}

#[test]
fn bf16_rounds_to_nearest_even_by_the_formats_definition() {
    // Every exponent, the mantissas just under, at and over each tie, and a spread between.
    for exp in 0u32..255 {
        for low in [
            0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff, 0x1_7fff, 0x1_8000, 0x1_8001, 0x12_3456,
            0x7f_ffff,
        ] {
            for sign in [0u32, 1] {
                let v = f32::from_bits(sign << 31 | exp << 23 | low);
                assert_eq!(bf16(v), nearest(v), "{v:e} ({:#010x})", v.to_bits());
            }
        }
    }
    // The largest finite f32 rounds up to infinity; infinities and zeros stay; a NaN stays a NaN.
    assert_eq!(bf16(f32::MAX), 0x7f80);
    assert_eq!(bf16(f32::INFINITY), 0x7f80);
    assert_eq!(bf16(-0.0), 0x8000);
    assert!(bf16_to_f32(bf16(f32::NAN)).is_nan());
    assert!(bf16_to_f32(bf16(f32::from_bits(0x7f80_0001))).is_nan());
    assert_eq!(bf16_to_f32(bf16(1.0)), 1.0);
}

#[test]
fn the_products_weights_are_kept_in_bf16_and_the_kernels_inputs_in_fp32() {
    let all = tensors();
    let bf: Vec<&String> = all
        .iter()
        .filter(|(n, s)| kept(n, s) == Kept::Bf16)
        .map(|(n, _)| n)
        .collect();
    for want in [
        "blocks.0.time_transformer.attn.qkv.weight",
        "blocks.0.time_transformer.ffn.3.weight",
        "blocks.0.band_transformer.self_attn.in_proj_weight",
        "blocks.0.band_transformer.self_attn.out_proj.weight",
        "blocks.1.time_mamba.forward_blocks.dt_proj.weight",
        "blocks.1.freq_mamba.output_proj.weight",
        "encoders.3.1.weight",
        "denoise_decoder.heads.45.3.weight",
    ] {
        assert!(bf.contains(&&want.to_string()), "{want}");
    }
    for f in [
        "blocks.0.time_transformer.attn.qkv.bias",
        "blocks.0.band_transformer.norm1.weight",
        "blocks.1.time_mamba.forward_blocks.A_log",
        "blocks.1.time_mamba.forward_blocks.conv1d.weight",
        "blocks.1.time_mamba.forward_blocks.dt_proj.bias",
        "blocks.1.freq_mamba.backward_blocks.D",
        "band_embedding",
        "lookahead_embedding.weight",
        "denoise_decoder.condition.weight",
        "encoders.3.0.weight",
        "denoise_decoder.heads.45.0.weight",
    ] {
        assert_eq!(kept(f, &all[f]), Kept::F32, "{f}");
    }
    // Every linear layer: 4 attention blocks of 8 products, 3 Mamba blocks of 14, 46 encoders and 46 x 2 heads.
    assert_eq!(bf.len(), 4 * 8 + 3 * 14 + 46 + 2 * 46);
}

#[test]
fn the_runtime_weights_are_the_checkpoints_in_bf16_where_kept_so() {
    let (e, t) = small();
    let mut c = opened(&file(&t, &e.config, FORMAT), &e).unwrap();
    c.tensors.insert(
        "denoise_decoder.condition.weight".into(),
        Tensor {
            shape: vec![4, 2],
            data: vec![1.0, 9.0, 2.0, 9.0, -3.0, 9.0, 0.5, 9.0],
        },
    );
    c.tensors.insert(
        "denoise_decoder.condition.bias".into(),
        Tensor {
            shape: vec![4],
            data: vec![0.25, 0.5, 1.0, -2.0],
        },
    );
    let w = Weights::of(&c);
    let (shape, qkv) = &w.bf16["a.qkv.weight"];
    assert_eq!(shape, &vec![6, 4]);
    assert_eq!(
        qkv,
        &c.get("a.qkv.weight")
            .data
            .iter()
            .map(|&v| bf16(v))
            .collect::<Vec<_>>()
    );
    assert_eq!(w.f32["a.norm1.bias"].1, c.get("a.norm1.bias").data);
    assert!(!w.bf16.contains_key("a.norm1.bias") && !w.f32.contains_key("a.qkv.weight"));
    // condition([1, 0]): each output's first weight plus its bias; the second weights are multiplied by 0.
    assert_eq!(w.decoder_scale, vec![1.25, 2.5]);
    assert_eq!(w.decoder_shift, vec![-2.0, -1.5]);
}
