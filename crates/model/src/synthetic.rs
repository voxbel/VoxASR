//! The synthetic release: the real file
//! names, keys and tensor names, shapes scaled down, and a `Built` scaled
//! to match, for the tests here and the server's on its fake backend.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use crate::release::weights::Dims;
use crate::release::{Built, CONFIG, ENGLISH, PROCESSOR, PROMPTED, TOKENIZER, WEIGHTS};

/// A JSON object, as a safetensors header is one.
type Json = serde_json::Map<String, Value>;

pub const BUILT: Built = Built {
    architectures: &[ENGLISH, PROMPTED],
    heads: 2,
    head_width: 4,
    intermediate: 16,
    conv_kernel: 3,
    mels: 8,
    subsampling_factor: 8,
    subsampling_kernel: 3,
    subsampling_stride: 2,
    subsampling_channels: 4,
    decoder_hidden: 3,
    decoder_layers: 2,
    sampling_rate: 16000,
    hop_length: 160,
    fits: |_, _| Ok(()),
};

/// A synthetic release's sizes, which config.json gives and the kernels take
/// from it.
#[derive(Debug, Clone, Copy)]
pub struct Sizes {
    /// The vocabulary, the blank its last id.
    pub vocab: usize,
    /// Encoder frames of attention cache, `sliding_window - 1`.
    pub cache: usize,
    /// `supported_num_lookahead_tokens`, in the file's order.
    pub lookaheads: &'static [usize],
    /// `default_num_lookahead_tokens`.
    pub default: usize,
}

/// The synthetic release's sizes.
pub const SIZES: Sizes = Sizes {
    vocab: 13,
    cache: 4,
    lookaheads: &[13, 6, 1, 0],
    default: 13,
};

/// A release of other sizes: 560, 80 and 320 ms, its default 320 ms, neither
/// the first listed nor the smallest.
pub const OTHER: Sizes = Sizes {
    vocab: 21,
    cache: 6,
    lookaheads: &[6, 0, 3],
    default: 3,
};

/// The pieces by id, chosen to cover each of NeMo's exclusions from the
/// punctuation and two symbols that are not punctuation.
pub const PIECES: [&str; 12] = [
    "<unk>",
    "\u{2581},",
    "a.b",
    "[!]",
    "##?",
    "\"",
    "'",
    "^",
    "\u{a5}",
    "-",
    " ",
    "x",
];

/// Pieces past `PIECES`, for a vocabulary of up to 21.
const MORE: [&str; 8] = ["y", "z", "ab", "cd", "ef", "gh", "ij", "kl"];

/// The prompted release's language prompts: 3.5's 128, the projector's
/// width scaled down from its 2,048.
pub const PROMPTS: usize = 128;
pub const PROMPT_INTERMEDIATE: usize = 5;
/// `default_prompt_id`, `auto`'s.
pub const DEFAULT_PROMPT: u32 = 101;
/// `prompt_dictionary`, a few of 3.5's keys and their ids.
pub const DICTIONARY: [(&str, u32); 6] = [
    ("auto", 101),
    ("de", 9),
    ("de-DE", 9),
    ("ja-JP", 10),
    ("zh-CN", 4),
    ("zh-TW", 5),
];
/// The prompted release's tags: special added tokens at ids `model.vocab`
/// holds, as 3.5's are.
pub const TAGS: [(usize, &str); 3] = [(12, "<de-DE>"), (13, "<ja-JP>"), (14, "<fil-PH>")];
/// An added token of a tag's form not marked special, so no tag.
pub const NOT_SPECIAL: (usize, &str) = (15, "<en-US>");

/// The prompted release's config.json: `config_of(&OTHER)` as 3.5's
/// differs from the English release's.
pub fn prompted_config() -> Value {
    let mut c = config_of(&OTHER);
    let o = c.as_object_mut().unwrap();
    o.insert("architectures".into(), json!([PROMPTED]));
    o.insert("model_type".into(), json!("nemotron3_5_asr"));
    o.insert("durations".into(), json!([]));
    o.insert("num_prompts".into(), json!(PROMPTS));
    o.insert(
        "prompt_intermediate_size".into(),
        json!(PROMPT_INTERMEDIATE),
    );
    o.insert("default_prompt_id".into(), json!(DEFAULT_PROMPT));
    c
}

/// The prompted release's processor_config.json.
pub fn prompted_processor() -> Value {
    let mut p = processor_of(&OTHER);
    let o = p.as_object_mut().unwrap();
    o.insert("processor_class".into(), json!("Nemotron3_5AsrProcessor"));
    o.insert("num_prompts".into(), json!(PROMPTS));
    let dictionary: Json = DICTIONARY
        .iter()
        .map(|&(k, id)| (k.to_owned(), json!(id)))
        .collect();
    o.insert("prompt_dictionary".into(), Value::Object(dictionary));
    p
}

/// The prompted release's pieces by id: `by_id_of(&OTHER)` with the tags in
/// their places.
pub fn prompted_by_id() -> Vec<(&'static str, usize)> {
    let mut v = by_id_of(&OTHER);
    for (id, tag) in TAGS.into_iter().chain([NOT_SPECIAL]) {
        v[id].0 = tag;
    }
    v
}

/// The prompted release's tokenizer.json: the tags among its added tokens,
/// marked special.
pub fn prompted_tokenizer() -> Value {
    let mut t = tokenizer(&prompted_by_id());
    let added = t["added_tokens"].as_array_mut().unwrap();
    for (id, tag) in TAGS {
        added.push(json!({"id": id, "content": tag, "special": true}));
    }
    let (id, content) = NOT_SPECIAL;
    added.push(json!({"id": id, "content": content, "special": false}));
    t
}

/// The prompt projector's tensors, by name and shape, of a model `d` wide.
pub(crate) fn prompt_tensors(d: usize) -> Vec<(String, Vec<usize>)> {
    let i = PROMPT_INTERMEDIATE;
    vec![
        (
            "prompt_projector.linear_1.weight".into(),
            vec![i, d + PROMPTS],
        ),
        ("prompt_projector.linear_1.bias".into(), vec![i]),
        ("prompt_projector.linear_2.weight".into(), vec![d, i]),
        ("prompt_projector.linear_2.bias".into(), vec![d]),
    ]
}

/// config.json with every key NVIDIA's carries, shapes scaled down.
pub fn config() -> Value {
    config_of(&SIZES)
}

/// `config()` of `sizes`.
pub fn config_of(sizes: &Sizes) -> Value {
    json!({
        "architectures": ["NemotronAsrStreamingForRNNT"],
        "blank_token_id": sizes.vocab - 1,
        "decoder_hidden_size": 3,
        "dtype": "float32",
        "encoder_config": {
            "activation_dropout": 0.1,
            "attention_bias": false,
            "attention_dropout": 0.1,
            "conv_kernel_size": 3,
            "convolution_bias": false,
            "default_num_lookahead_tokens": sizes.default,
            "dropout": 0.1,
            "dropout_positions": 0.0,
            "hidden_act": "silu",
            "hidden_size": 8,
            "initializer_range": 0.02,
            "intermediate_size": 16,
            "layerdrop": 0.1,
            "max_position_embeddings": 6,
            "model_type": "nemotron_asr_streaming_encoder",
            "num_attention_heads": 2,
            "num_hidden_layers": 3,
            "num_key_value_heads": 2,
            "num_mel_bins": 8,
            "scale_input": false,
            "sliding_window": sizes.cache + 1,
            "subsampling_conv_channels": 4,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "subsampling_factor": 8,
            "supported_num_lookahead_tokens": sizes.lookaheads
        },
        "hidden_act": "relu",
        "initializer_range": 0.02,
        "is_encoder_decoder": true,
        "max_symbols_per_step": 10,
        "model_type": "nemotron_asr_streaming",
        "num_decoder_layers": 2,
        "pad_token_id": 0,
        "transformers_version": "5.13.0.dev0",
        "vocab_size": sizes.vocab
    })
}

/// processor_config.json with every key NVIDIA's carries, scaled to match.
pub fn processor() -> Value {
    processor_of(&SIZES)
}

/// `processor()` of `sizes`.
pub fn processor_of(sizes: &Sizes) -> Value {
    json!({
        "blank_token": "<blank>",
        "default_num_lookahead_tokens": sizes.default,
        "feature_extractor": {
            "feature_extractor_type": "NemotronAsrStreamingFeatureExtractor",
            "feature_size": 8,
            "hop_length": 160,
            "n_fft": 512,
            "padding_side": "right",
            "padding_value": 0.0,
            "preemphasis": 0.97,
            "return_attention_mask": true,
            "sampling_rate": 16000,
            "win_length": 400
        },
        "processor_class": "NemotronAsrStreamingProcessor",
        "supported_num_lookahead_tokens": sizes.lookaheads
    })
}

/// tokenizer.json of `pieces`, its added tokens placing the pad at the
/// blank's id and the blank past it, as NVIDIA's does.
pub fn tokenizer(pieces: &[(&str, usize)]) -> Value {
    let pad = pieces.len();
    let vocab: Json = pieces
        .iter()
        .map(|&(p, id)| (p.to_owned(), json!(id)))
        .collect();
    json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": pad, "content": "<pad>", "special": true},
            {"id": pad + 1, "content": "<blank>", "special": true}
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": []}
    })
}

pub fn by_id() -> Vec<(&'static str, usize)> {
    by_id_of(&SIZES)
}

/// `by_id()` of `sizes`: an id for each below the blank.
pub fn by_id_of(sizes: &Sizes) -> Vec<(&'static str, usize)> {
    let pieces: Vec<&str> = PIECES.iter().chain(&MORE).copied().collect();
    assert!(sizes.vocab - 1 <= pieces.len(), "a vocabulary of up to 21");
    pieces[..sizes.vocab - 1].iter().copied().zip(0..).collect()
}

pub fn write(dir: &Path, name: &str, value: &Value) {
    std::fs::write(dir.join(name), serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

/// Each release tensor of the synthetic release by name, with values of its
/// own: tensor `t`'s element `i` is `(t + 1) / 8 + i / 4096`, so no two
/// tensors share a value and a misplaced element tells.
pub(crate) fn release_tensors(d: &Dims) -> Vec<(String, Vec<usize>)> {
    let (dm, c, k) = (d.d, d.channels, d.kernel);
    let mut v: Vec<(String, Vec<usize>)> = vec![
        (
            "encoder.subsampling.conv_in.weight".into(),
            vec![c, 1, 3, 3],
        ),
        ("encoder.subsampling.conv_in.bias".into(), vec![c]),
    ];
    for (i, kind) in [
        (0, "depthwise_conv"),
        (0, "pointwise_conv"),
        (1, "depthwise_conv"),
        (1, "pointwise_conv"),
    ] {
        let shape = if kind == "depthwise_conv" {
            vec![c, 1, 3, 3]
        } else {
            vec![c, c, 1, 1]
        };
        v.push((
            format!("encoder.subsampling.layers.{i}.{kind}.weight"),
            shape,
        ));
        v.push((
            format!("encoder.subsampling.layers.{i}.{kind}.bias"),
            vec![c],
        ));
    }
    v.push((
        "encoder.subsampling.linear.weight".into(),
        vec![dm, c * d.freq],
    ));
    v.push(("encoder.subsampling.linear.bias".into(), vec![dm]));
    for l in 0..d.layers {
        let p = format!("encoder.layers.{l}.");
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"] {
            v.push((format!("{p}self_attn.{proj}.weight"), vec![dm, dm]));
        }
        v.push((format!("{p}self_attn.bias_u"), vec![d.heads, d.dk]));
        v.push((format!("{p}self_attn.bias_v"), vec![d.heads, d.dk]));
        for ff in ["feed_forward1", "feed_forward2"] {
            v.push((format!("{p}{ff}.linear1.weight"), vec![d.ff, dm]));
            v.push((format!("{p}{ff}.linear2.weight"), vec![dm, d.ff]));
        }
        v.push((
            format!("{p}conv.pointwise_conv1.weight"),
            vec![2 * dm, dm, 1],
        ));
        v.push((format!("{p}conv.pointwise_conv2.weight"), vec![dm, dm, 1]));
        v.push((format!("{p}conv.depthwise_conv.weight"), vec![dm, 1, k]));
        for norm in [
            "conv.norm",
            "norm_conv",
            "norm_feed_forward1",
            "norm_feed_forward2",
            "norm_out",
            "norm_self_att",
        ] {
            v.push((format!("{p}{norm}.weight"), vec![dm]));
            v.push((format!("{p}{norm}.bias"), vec![dm]));
        }
    }
    let (h, vocab) = (d.hid, d.vocab);
    v.push(("decoder.embedding.weight".into(), vec![vocab, h]));
    for l in 0..d.lstm {
        v.push((format!("decoder.lstm.weight_ih_l{l}"), vec![4 * h, h]));
        v.push((format!("decoder.lstm.weight_hh_l{l}"), vec![4 * h, h]));
        v.push((format!("decoder.lstm.bias_ih_l{l}"), vec![4 * h]));
        v.push((format!("decoder.lstm.bias_hh_l{l}"), vec![4 * h]));
    }
    v.push(("decoder.decoder_projector.weight".into(), vec![h, h]));
    v.push(("decoder.decoder_projector.bias".into(), vec![h]));
    v.push(("encoder_projector.weight".into(), vec![h, dm]));
    v.push(("encoder_projector.bias".into(), vec![h]));
    v.push(("joint.head.weight".into(), vec![vocab, h]));
    v.push(("joint.head.bias".into(), vec![vocab]));
    v
}

pub(crate) fn values(t: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (t + 1) as f32 / 8.0 + i as f32 / 4096.0)
        .collect()
}

/// The synthetic release's dims, as its config.json gives them.
#[cfg(test)]
pub(crate) fn dims() -> Dims {
    dims_of(&SIZES)
}

/// `dims()` of `sizes`.
pub(crate) fn dims_of(sizes: &Sizes) -> Dims {
    Dims {
        layers: 3,
        d: 8,
        heads: 2,
        dk: 4,
        ff: 16,
        kernel: 3,
        channels: 4,
        freq: 2,
        hid: 3,
        vocab: sizes.vocab,
        lstm: 2,
        prompt: None,
    }
}

/// The synthetic release in `dir`, with every tensor the map names.
pub fn write_release(dir: &Path) {
    write_release_with(dir, |_| {}, |_| {});
}

/// The synthetic release of `sizes` in `dir`, with every tensor the map names.
pub fn write_release_of(dir: &Path, sizes: &Sizes) {
    write_sized(dir, sizes, false, |_| {}, |_| {});
}

/// As `write_release`, its weights' header as `edit` leaves it, `poke`
/// then setting any values.
pub fn write_release_with(
    dir: &Path,
    edit: impl FnOnce(&mut serde_json::Map<String, Value>),
    poke: impl FnOnce(&mut BTreeMap<String, Vec<f32>>),
) {
    write_sized(dir, &SIZES, false, edit, poke);
}

/// The prompted release in `dir`: 3.5's files and tensors at `OTHER`'s
/// sizes, with the prompts and tags above.
pub fn write_prompted(dir: &Path) {
    write_prompted_with(dir, |_| {});
}

/// As `write_prompted`, its weights' header as `edit` leaves it.
pub fn write_prompted_with(dir: &Path, edit: impl FnOnce(&mut serde_json::Map<String, Value>)) {
    write_sized(dir, &OTHER, true, edit, |_| {});
    write(dir, CONFIG, &prompted_config());
    write(dir, PROCESSOR, &prompted_processor());
    write(dir, TOKENIZER, &prompted_tokenizer());
}

fn write_sized(
    dir: &Path,
    sizes: &Sizes,
    prompted: bool,
    edit: impl FnOnce(&mut serde_json::Map<String, Value>),
    poke: impl FnOnce(&mut BTreeMap<String, Vec<f32>>),
) {
    write(dir, CONFIG, &config_of(sizes));
    write(dir, PROCESSOR, &processor_of(sizes));
    write(dir, TOKENIZER, &tokenizer(&by_id_of(sizes)));
    let mut tensors = release_tensors(&dims_of(sizes));
    if prompted {
        tensors.extend(prompt_tensors(dims_of(sizes).d));
    }
    let mut data: BTreeMap<String, Vec<f32>> = tensors
        .iter()
        .enumerate()
        .map(|(t, (n, s))| (n.clone(), values(t, s.iter().product())))
        .collect();
    poke(&mut data);
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    for (name, shape) in &tensors {
        let begin = bytes.len();
        bytes.extend(data[name].iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, bytes.len()]}),
        );
    }
    edit(&mut header);
    let header = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(bytes);
    std::fs::write(dir.join(WEIGHTS), out).unwrap();
}
