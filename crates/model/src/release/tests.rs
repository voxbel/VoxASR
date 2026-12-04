//! The release reader on a synthetic release the tests write: the real file
//! names and keys, shapes scaled down, and a `Built` scaled to match.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::{Value, json};

use super::*;
pub(crate) use crate::synthetic::{
    BUILT, PIECES, by_id, config, processor, prompted_config, prompted_processor,
    prompted_tokenizer, tokenizer, write,
};

/// A JSON object, as a safetensors header is one.
type Json = serde_json::Map<String, Value>;

/// A change to a safetensors header.
type Edit = fn(&mut Json);

/// The decoder's tensors, by name, as the synthetic release holds them:
/// every embedding row but the blank's nonzero, and weights and biases that
/// give each gate its own value.
fn decoder() -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let h = 3;
    let mut out = Vec::new();
    let mut embedding = vec![0.0f32; 13 * h];
    for (i, v) in embedding.iter_mut().enumerate().take(12 * h) {
        *v = 0.1 + i as f32;
    }
    out.push(("decoder.embedding.weight".into(), vec![13, h], embedding));
    for l in 0..2 {
        let w: Vec<f32> = (0..4 * h * h)
            .map(|i| ((i % 7) as f32 - 3.0) / (4.0 + l as f32))
            .collect();
        out.push((format!("decoder.lstm.weight_ih_l{l}"), vec![4 * h, h], w));
        out.push((
            format!("decoder.lstm.weight_hh_l{l}"),
            vec![4 * h, h],
            vec![9.0; 4 * h * h],
        ));
        out.push((
            format!("decoder.lstm.bias_ih_l{l}"),
            vec![4 * h],
            gate_bias(l),
        ));
        out.push((
            format!("decoder.lstm.bias_hh_l{l}"),
            vec![4 * h],
            vec![0.25; 4 * h],
        ));
    }
    out
}

/// Gate biases, i then f then g then o, each gate its own value.
fn gate_bias(layer: usize) -> Vec<f32> {
    let base = [1.5, -7.0, 0.3, -0.6];
    base.iter()
        .flat_map(|&b| (0..3).map(move |k| b + 0.1 * k as f32 + 0.05 * layer as f32))
        .collect()
}

/// `tensors` as a safetensors file, and one more tensor named in its header
/// whose bytes lie past the file's end.
fn safetensors(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    safetensors_with(tensors, |_| {})
}

/// `safetensors`, its header as `edit` leaves it.
fn safetensors_with(
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    edit: impl FnOnce(&mut Json),
) -> Vec<u8> {
    let mut header = Json::new();
    header.insert("__metadata__".into(), json!({"format": "pt"}));
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let begin = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, data.len()]}),
        );
    }
    let end = data.len();
    header.insert(
        "encoder.layers.0.feed_forward1.linear1.weight".into(),
        json!({"dtype": "F32", "shape": [1 << 20, 1 << 10], "data_offsets": [end, end + (1usize << 32)]}),
    );
    edit(&mut header);
    let header = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    out
}

/// The synthetic release, each JSON file as `edit` leaves it.
fn release_with(edit: impl FnOnce(&mut Value, &mut Value, &mut Value)) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let (mut c, mut p, mut t) = (config(), processor(), tokenizer(&by_id()));
    edit(&mut c, &mut p, &mut t);
    write(dir.path(), CONFIG, &c);
    write(dir.path(), PROCESSOR, &p);
    write(dir.path(), TOKENIZER, &t);
    std::fs::write(dir.path().join(WEIGHTS), safetensors(&decoder())).unwrap();
    dir
}

fn release() -> tempfile::TempDir {
    release_with(|_, _, _| {})
}

fn opened(dir: &tempfile::TempDir) -> Result<Release, String> {
    Release::open(dir.path(), &BUILT).map_err(|e| e.to_string())
}

#[test]
fn a_release_opens_into_the_model_its_files_give() {
    let r = opened(&release()).unwrap();
    let m = &r.model;
    assert_eq!(
        m.features,
        Features {
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 8,
            preemph: 0.97,
            log_guard: (2.0f64).powi(-24) as f32,
        }
    );
    assert_eq!(m.features.log_guard.to_bits(), 0x3380_0000, "2^-24");
    assert_eq!(
        m.encoder,
        Encoder {
            cache_last_channel: [3, 4, 8],
            cache_last_time: [3, 8, 2],
        }
    );
    assert_eq!(
        m.decoder,
        Decoder {
            blank: 12,
            symbols: 10,
            pred_hidden: 3,
            pred_layers: 2,
            enc_dim: 8,
        }
    );
    let mut pieces: Vec<String> = PIECES.iter().map(|p| p.to_string()).collect();
    pieces.push("<blk>".into());
    assert_eq!(m.pieces, pieces);
    assert_eq!(m.punctuation, ["\"", "-", "."]);
    let framed = |ms, right, first, window, frames| Framed {
        lookahead_ms: ms,
        right,
        framing: FramingSpec {
            first,
            window,
            shift: first,
            frames,
        },
    };
    assert_eq!(
        m.lookaheads,
        [
            framed(80, 0, 8, 17, 1),
            framed(160, 1, 16, 25, 2),
            framed(560, 6, 56, 65, 7),
            framed(1120, 13, 112, 121, 14),
        ]
    );
    assert_eq!(m.filterbank, filterbank(16000, 512, 8));
    assert_eq!(r.positions, positions(8, 11));
    assert_eq!(m.init_state.len(), 3 * (1 + 2 * 2));
}

/// Each value the kernels are built for, changed alone, is refused, naming
/// the file, the field, the release's value and the kernels'.
#[test]
fn a_value_the_kernels_are_not_built_for_is_refused_naming_the_field_and_both_values() {
    type Edit = fn(&mut Value, &mut Value);
    let cases: [(&str, Edit, &str, &str); 15] = [
        (
            "architectures",
            |c, _| c["architectures"] = json!(["Other"]),
            "[\"Other\"]",
            "one of [\"NemotronAsrStreamingForRNNT\", \"Nemotron3_5AsrForRNNT\"]",
        ),
        (
            "architectures",
            |c, _| c["architectures"] = json!(["NemotronAsrStreamingForRNNT", "Other"]),
            "[\"NemotronAsrStreamingForRNNT\", \"Other\"]",
            "one of [\"NemotronAsrStreamingForRNNT\", \"Nemotron3_5AsrForRNNT\"]",
        ),
        (
            "encoder_config.num_attention_heads",
            |c, _| c["encoder_config"]["num_attention_heads"] = json!(4),
            "4",
            "2",
        ),
        (
            "encoder_config.num_key_value_heads",
            |c, _| c["encoder_config"]["num_key_value_heads"] = json!(1),
            "1",
            "2",
        ),
        (
            "encoder_config.hidden_size",
            |c, _| c["encoder_config"]["hidden_size"] = json!(16),
            "16",
            "8, 2 heads 4 wide",
        ),
        (
            "encoder_config.intermediate_size",
            |c, _| c["encoder_config"]["intermediate_size"] = json!(32),
            "32",
            "16",
        ),
        (
            "encoder_config.conv_kernel_size",
            |c, _| c["encoder_config"]["conv_kernel_size"] = json!(5),
            "5",
            "3",
        ),
        (
            "encoder_config.num_mel_bins",
            |c, _| c["encoder_config"]["num_mel_bins"] = json!(80),
            "80",
            "8",
        ),
        (
            "encoder_config.subsampling_factor",
            |c, _| c["encoder_config"]["subsampling_factor"] = json!(4),
            "4",
            "8",
        ),
        (
            "encoder_config.subsampling_conv_kernel_size",
            |c, _| c["encoder_config"]["subsampling_conv_kernel_size"] = json!(5),
            "5",
            "3",
        ),
        (
            "encoder_config.subsampling_conv_stride",
            |c, _| c["encoder_config"]["subsampling_conv_stride"] = json!(3),
            "3",
            "2",
        ),
        (
            "encoder_config.subsampling_conv_channels",
            |c, _| c["encoder_config"]["subsampling_conv_channels"] = json!(8),
            "8",
            "4",
        ),
        (
            "decoder_hidden_size",
            |c, _| c["decoder_hidden_size"] = json!(4),
            "4",
            "3",
        ),
        (
            "num_decoder_layers",
            |c, _| c["num_decoder_layers"] = json!(1),
            "1",
            "2",
        ),
        (
            "feature_extractor.feature_size",
            |_, p| p["feature_extractor"]["feature_size"] = json!(80),
            "80",
            "8",
        ),
    ];
    for (field, edit, got, want) in cases {
        let e = opened(&release_with(|c, p, _| edit(c, p))).unwrap_err();
        let file = if field.starts_with("feature_extractor") {
            "processor_config.json"
        } else {
            "config.json"
        };
        let msg = format!("{file}: {field} is {got}, and the kernels are built for {want}");
        assert_eq!(e, msg, "{field}");
    }
    for (key, value, want) in [("sampling_rate", 8000, 16000), ("hop_length", 80, 160)] {
        let e = opened(&release_with(|_, p, _| {
            p["feature_extractor"][key] = json!(value)
        }))
        .unwrap_err();
        assert_eq!(
            e,
            format!(
                "processor_config.json: feature_extractor.{key} is {value}, and the kernels are built for {want}"
            ),
        );
    }
    let e = opened(&release_with(|c, _, _| {
        c["encoder_config"]["supported_num_lookahead_tokens"] = json!([])
    }))
    .unwrap_err();
    assert!(e.contains("supported_num_lookahead_tokens is []"), "{e}");
}

/// `path`'s value in `v`, dotted as `FIELDS` names it.
fn at<'a>(v: &'a mut Value, path: &str) -> &'a mut Value {
    v.pointer_mut(&format!("/{}", path.replace('.', "/")))
        .unwrap_or_else(|| panic!("{path} is in the synthetic file"))
}

/// Each architecture's synthetic release, each JSON file as `edit` leaves
/// it.
fn release_of(
    architecture: &str,
    edit: impl FnOnce(&mut Value, &mut Value, &mut Value),
) -> tempfile::TempDir {
    if architecture == ENGLISH {
        return release_with(edit);
    }
    let dir = tempfile::tempdir().unwrap();
    crate::synthetic::write_prompted(dir.path());
    let (mut c, mut p, mut t) = (
        prompted_config(),
        prompted_processor(),
        prompted_tokenizer(),
    );
    edit(&mut c, &mut p, &mut t);
    write(dir.path(), CONFIG, &c);
    write(dir.path(), PROCESSOR, &p);
    write(dir.path(), TOKENIZER, &t);
    dir
}

/// `architecture`'s synthetic config.json and processor_config.json.
fn files_of(architecture: &str) -> [(&'static str, Value); 2] {
    if architecture == ENGLISH {
        [(CONFIG, config()), (PROCESSOR, processor())]
    } else {
        [
            (CONFIG, prompted_config()),
            (PROCESSOR, prompted_processor()),
        ]
    }
}

const ARCHITECTURES: [&str; 2] = [ENGLISH, PROMPTED];

/// `architecture`'s synthetic release with `path` of `file` as `edit`
/// leaves its parent object and the key.
fn release_editing(
    architecture: &str,
    file: &str,
    path: &str,
    edit: impl FnOnce(&mut Json, &str),
) -> tempfile::TempDir {
    release_of(architecture, |c, p, _| {
        let v = if file == CONFIG { c } else { p };
        let (parent, key) = path.rsplit_once('.').unwrap_or(("", path));
        let object = match parent {
            "" => v.as_object_mut().unwrap(),
            _ => at(v, parent).as_object_mut().unwrap(),
        };
        edit(object, key);
    })
}

/// A value of another JSON kind, or another string, from `want`.
fn other(want: &Value) -> Value {
    match want {
        Value::Bool(b) => json!(!b),
        Value::String(s) => json!(format!("{s}x")),
        _ => json!("other"),
    }
}

#[test]
fn every_key_of_the_synthetic_files_is_classified_and_every_field_is_in_them() {
    for architecture in ARCHITECTURES {
        let mut seen = BTreeSet::new();
        for (file, v) in files_of(architecture) {
            let mut stack = vec![(String::new(), v)];
            while let Some((prefix, v)) = stack.pop() {
                for (k, v) in v.as_object().unwrap() {
                    let path = match prefix.as_str() {
                        "" => k.clone(),
                        _ => format!("{prefix}.{k}"),
                    };
                    let r = rule(architecture, file, &path)
                        .unwrap_or_else(|| panic!("{architecture}: {file}: {path} unclassified"));
                    if r == Rule::Object {
                        stack.push((path.clone(), v.clone()));
                    }
                    seen.insert((file, path));
                }
            }
        }
        let all = fields(architecture);
        let named: BTreeSet<_> = all.iter().map(|&(f, p, _)| (f, p.to_owned())).collect();
        assert_eq!(
            seen, named,
            "{architecture}: the synthetic files carry every field, and no other"
        );
        assert_eq!(named.len(), all.len(), "{architecture}: each field once");
    }
}

/// Each assumed key of another value, or absent, is refused naming the
/// file, the key and both values.
#[test]
fn an_assumed_key_absent_or_of_another_value_is_refused_naming_it() {
    let shared = [
        (CONFIG, "dtype"),
        (CONFIG, "encoder_config.hidden_act"),
        (CONFIG, "encoder_config.model_type"),
        (CONFIG, "encoder_config.scale_input"),
        (CONFIG, "hidden_act"),
        (CONFIG, "model_type"),
        (PROCESSOR, "feature_extractor.feature_extractor_type"),
        (PROCESSOR, "processor_class"),
    ];
    for architecture in ARCHITECTURES {
        let assumed: Vec<_> = fields(architecture)
            .into_iter()
            .filter_map(|(f, p, r)| match r {
                Rule::Assumed(want) => Some((f, p, want)),
                _ => None,
            })
            .collect();
        let mut want_paths = shared.to_vec();
        if architecture == PROMPTED {
            want_paths.insert(1, (CONFIG, "durations"));
        }
        let paths: Vec<_> = assumed.iter().map(|&(f, p, _)| (f, p)).collect();
        assert_eq!(paths, want_paths, "{architecture}");
        for (file, path, want) in assumed {
            let got = other(&serde_json::from_str(want).unwrap());
            let e = opened(&release_editing(architecture, file, path, |o, k| {
                o.insert(k.into(), got.clone());
            }))
            .unwrap_err();
            assert_eq!(
                e,
                format!("{file}: {path} is {got}, and the kernels are built for {want}")
            );
            let e = opened(&release_editing(architecture, file, path, |o, k| {
                o.remove(k);
            }))
            .unwrap_err();
            assert_eq!(
                e,
                format!("{file}: {path} is absent, and the kernels are built for {want}")
            );
        }
    }
}

/// A key the reader does not know is refused naming it, the English
/// architecture's release with one of 3.5's prompt keys among them.
#[test]
fn a_key_the_reader_does_not_know_is_refused_naming_it() {
    let cases = [
        (ENGLISH, CONFIG, "rope_theta"),
        (ENGLISH, CONFIG, "encoder_config.rope_theta"),
        (ENGLISH, PROCESSOR, "chunk_length"),
        (ENGLISH, PROCESSOR, "feature_extractor.dither"),
        (ENGLISH, CONFIG, "num_prompts"),
        (ENGLISH, CONFIG, "prompt_intermediate_size"),
        (ENGLISH, CONFIG, "default_prompt_id"),
        (ENGLISH, CONFIG, "durations"),
        (ENGLISH, PROCESSOR, "num_prompts"),
        (ENGLISH, PROCESSOR, "prompt_dictionary"),
        (PROMPTED, CONFIG, "rope_theta"),
        (PROMPTED, PROCESSOR, "feature_extractor.dither"),
    ];
    for (architecture, file, path) in cases {
        let e = opened(&release_editing(architecture, file, path, |o, k| {
            o.insert(k.into(), json!(1));
        }))
        .unwrap_err();
        assert_eq!(
            e,
            format!(
                "{file}: {path} is a key this reader does not know, so the release may be another variant of the architecture"
            ),
            "{architecture}"
        );
    }
}

#[test]
fn an_object_key_that_is_not_an_object_is_refused() {
    for (file, path) in [(CONFIG, "encoder_config"), (PROCESSOR, "feature_extractor")] {
        let e = opened(&release_editing(ENGLISH, file, path, |o, k| {
            o.insert(k.into(), json!([]));
        }))
        .unwrap_err();
        assert_eq!(
            e,
            format!("{file}: {path} is [], and the kernels are built for an object")
        );
    }
}

/// Every read key is one the reader needs, and every ignored key may be
/// absent or hold anything.
#[test]
fn a_read_key_is_needed_and_an_ignored_one_is_not() {
    for architecture in ARCHITECTURES {
        for (file, path, r) in fields(architecture) {
            let leaf = path.rsplit('.').next().unwrap();
            let gone = opened(&release_editing(architecture, file, path, |o, k| {
                o.remove(k);
            }));
            let changed = opened(&release_editing(architecture, file, path, |o, k| {
                o.insert(k.into(), json!({"any": "thing"}));
            }));
            match r {
                Rule::Read => {
                    let e = gone.unwrap_err();
                    assert!(
                        e.starts_with(file) && e.contains(&format!("missing field `{leaf}`")),
                        "{architecture}: {path}: {e}"
                    );
                }
                Rule::Ignored(_) => {
                    gone.unwrap_or_else(|e| panic!("{architecture}: {path} absent: {e}"));
                    changed.unwrap_or_else(|e| panic!("{architecture}: {path} changed: {e}"));
                }
                Rule::Object | Rule::Assumed(_) => {}
            }
        }
    }
}

#[test]
fn a_missing_file_is_refused_naming_it() {
    for file in FILES {
        let dir = release();
        std::fs::remove_file(dir.path().join(file)).unwrap();
        let e = opened(&dir).unwrap_err();
        assert!(
            e.contains(&format!("no {file}, one of a release's files")),
            "{file}: {e}"
        );
    }
}

#[test]
fn a_blank_that_is_not_the_last_id_is_refused_naming_both() {
    let e = opened(&release_with(|c, _, _| c["blank_token_id"] = json!(11))).unwrap_err();
    assert_eq!(
        e,
        "config.json: blank_token_id is 11, and vocab_size 13's last id is 12: the blank must be the last id"
    );
}

/// The vocabulary holds each id below the blank once, and none at or past it.
#[test]
fn a_vocabulary_that_skips_repeats_or_passes_the_blank_is_refused() {
    let without = |skip: usize| {
        let pieces: Vec<(&str, usize)> =
            by_id().into_iter().filter(|&(_, id)| id != skip).collect();
        release_with(move |_, _, t| *t = tokenizer(&pieces))
    };
    let e = opened(&without(5)).unwrap_err();
    assert!(e.contains("has no piece at id 5"), "{e}");
    let mut twice = by_id();
    twice[5].1 = 4;
    let e = opened(&release_with(move |_, _, t| *t = tokenizer(&twice))).unwrap_err();
    assert!(e.contains("both at id 4"), "{e}");
    let mut past = by_id();
    past.push(("<pad>", 12));
    let e = opened(&release_with(move |_, _, t| *t = tokenizer(&past))).unwrap_err();
    assert!(
        e.contains("\"<pad>\" at id 12, at or past config.json's blank_token_id 12"),
        "{e}"
    );
}

/// NeMo 3.0.0's `extract_punctuation_from_vocab` less the apostrophe: a
/// piece's Unicode punctuation (each of P's seven categories here) unless the
/// piece is special.
#[test]
fn punctuation_is_nemos_less_the_apostrophe() {
    let pieces: Vec<String> = [
        "<a.b>",
        "[x,y]",
        "##!",
        "\u{2581}?",
        "  ",
        "a\u{201c}b",
        "c;",
        "a(b",
        "c)d",
        "e\u{201d}f",
        "_",
        "^",
        "\u{a5}",
        "+",
        "'",
        "e'f",
    ]
    .iter()
    .map(|p| p.to_string())
    .collect();
    assert_eq!(
        punctuation(&pieces),
        ["(", ")", ";", "_", "\u{201c}", "\u{201d}"]
    );
}

/// The framings, recorded from NeMo's `setup_streaming_params` at the
/// release's revision (tools/fixtures/reference.py).
#[test]
fn the_framing_formula_gives_the_framings_nemo_recorded() {
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../backend-ort/tests/fixtures/librispeech");
    for (right, ms) in [(0, 80), (1, 160), (6, 560), (13, 1120)] {
        let path = fixtures.join(format!("reference-{ms}ms.json"));
        let r: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let f = &r["framing"];
        let n = |k: &str| f[k].as_u64().unwrap() as usize;
        let got = framed(right, 8, 160, 16000).unwrap();
        assert_eq!(r["lookahead_ms"], ms);
        assert_eq!(
            got,
            Framed {
                lookahead_ms: ms,
                right,
                framing: FramingSpec {
                    first: n("first"),
                    window: n("window"),
                    shift: n("shift"),
                    frames: n("frames"),
                },
            },
            "{}",
            path.display()
        );
    }
}

/// NeMo 3.0.0's own filterbank at this release's settings
/// (tools/fixtures/features.py), bit for bit.
#[test]
fn the_filterbank_is_nemos_bit_for_bit() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/tests/fixtures/mel_fb.bin");
    let want: Vec<f32> = std::fs::read(&path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let got = filterbank(16000, 512, 128);
    assert_eq!(got.len(), want.len());
    let differ: Vec<(usize, f32, f32)> = got
        .iter()
        .zip(&want)
        .enumerate()
        .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
        .map(|(i, (a, b))| (i, *a, *b))
        .collect();
    assert!(
        differ.is_empty(),
        "{} of {} differ, first {:?}",
        differ.len(),
        want.len(),
        &differ[..differ.len().min(5)]
    );
}

/// The table on its definition's exact points: position 0 is sin 0 and
/// cos 0; the first frequency is 1, so columns 0 and 1 are sin p and cos p;
/// sine is odd and cosine even.
#[test]
fn the_position_table_holds_its_definitions_exact_points() {
    let (d, rows) = (16, 21);
    let pe = positions(d, rows);
    let row = |p: i64| &pe[(10 - p) as usize * d..(11 - p) as usize * d];
    for (k, &v) in row(0).iter().enumerate() {
        assert_eq!(v, (k % 2) as f32, "position 0, column {k}");
    }
    for p in -10..=10i64 {
        assert_eq!(row(p)[0], (p as f64).sin() as f32, "position {p}");
        assert_eq!(row(p)[1], (p as f64).cos() as f32, "position {p}");
        for k in 0..d {
            let (a, b) = (row(p)[k], row(-p)[k]);
            match k % 2 {
                0 => assert_eq!(a, -b, "position {p}, column {k}"),
                _ => assert_eq!(a, b, "position {p}, column {k}"),
            }
        }
    }
}

/// NeMo's own table, the one the model was trained on, takes float32
/// steps: the whole of it within its float32 roundings of the f64
/// sinusoid.
#[test]
fn the_position_table_is_the_sinusoid_within_its_float32_steps() {
    let (d, rows) = (1024, 9999);
    let pe = positions(d, rows);
    let half = (rows - 1) / 2;
    let mut worst = (0.0f64, 0usize, 0usize);
    for r in 0..rows {
        let p = half as f64 - r as f64;
        // The frequency's and the argument's float32 roundings move the
        // argument by at most |p| 2^-23, and the value's by 2^-24 more.
        let bound = p.abs() * 2f64.powi(-23) + 2f64.powi(-24);
        for k in 0..d / 2 {
            let arg = p * (-((2 * k) as f64) * 10000f64.ln() / d as f64).exp();
            for (c, want) in [(2 * k, arg.sin()), (2 * k + 1, arg.cos())] {
                let off = (pe[r * d + c] as f64 - want).abs();
                assert!(
                    off <= bound,
                    "position {p}, column {c}: {off:e} past {bound:e}"
                );
                if off / bound > worst.0 {
                    worst = (off / bound, r, c);
                }
            }
        }
    }
    assert!(
        worst.0 > 0.0,
        "the table is the f64 sinusoid exactly: the bound checks nothing"
    );
}

/// The initial state, in PyTorch's gate order: the first layer takes the
/// blank's embedding, zero where every other row is not, so its gates are
/// its biases alone; the second takes the first's h.
#[test]
fn the_initial_state_is_the_prediction_net_on_the_blank_from_zero() {
    let dir = release();
    let len = std::fs::metadata(dir.path().join(WEIGHTS)).unwrap().len();
    assert!(len < 1 << 32, "the encoder tensor lies past the file's end");
    let state = opened(&dir).unwrap().model.init_state;
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    let (mut hs, mut cs) = (Vec::new(), Vec::new());
    let mut x = [0.0f64; 3];
    let decoder = decoder();
    for l in 0..2 {
        let w = &decoder[1 + 4 * l].2;
        let b = gate_bias(l);
        let gate =
            |j: usize| (0..3).map(|i| w[j * 3 + i] as f64 * x[i]).sum::<f64>() + b[j] as f64 + 0.25;
        let c: [f64; 3] = std::array::from_fn(|k| sigmoid(gate(k)) * gate(6 + k).tanh());
        let h: [f64; 3] = std::array::from_fn(|k| sigmoid(gate(9 + k)) * c[k].tanh());
        cs.extend(c);
        hs.extend(h);
        x = h;
    }
    let want: Vec<f64> = x.iter().chain(&hs).chain(&cs).copied().collect();
    assert_eq!(state.len(), want.len());
    for (i, (&got, &want)) in state.iter().zip(&want).enumerate() {
        assert!(
            (got as f64 - want).abs() < 1e-6,
            "element {i}: {got} against {want}"
        );
    }
}

/// The release with its `model.safetensors` header as `edit` leaves it.
fn release_weights(edit: impl FnOnce(&mut Json)) -> tempfile::TempDir {
    let dir = release();
    std::fs::write(dir.path().join(WEIGHTS), safetensors_with(&decoder(), edit)).unwrap();
    dir
}

/// A decoder tensor the initial state reads is refused, naming it, where it
/// is missing, of another shape (the same count of elements), of another
/// dtype, or its byte range not its shape's.
#[test]
fn a_decoder_tensor_not_as_the_initial_state_reads_it_is_refused_naming_it() {
    let cases: [(Edit, &str); 4] = [
        (
            |h| {
                h.remove("decoder.lstm.bias_hh_l1");
            },
            "model.safetensors: decoder.lstm.bias_hh_l1: not in the file",
        ),
        (
            |h| h["decoder.lstm.bias_ih_l0"]["shape"] = json!([3, 4]),
            "model.safetensors: decoder.lstm.bias_ih_l0: F32 [3, 4], where [12] float32 is read",
        ),
        (
            |h| h["decoder.embedding.weight"]["dtype"] = json!("F16"),
            "model.safetensors: decoder.embedding.weight: F16 [13, 3], where [13, 3] float32 is read",
        ),
        (
            |h| {
                let end = h["decoder.lstm.weight_ih_l1"]["data_offsets"][1]
                    .as_u64()
                    .unwrap();
                h["decoder.lstm.weight_ih_l1"]["data_offsets"][1] = json!(end - 4);
            },
            "model.safetensors: decoder.lstm.weight_ih_l1: bytes 540 to 680, for 144",
        ),
    ];
    for (edit, want) in cases {
        assert_eq!(opened(&release_weights(edit)).unwrap_err(), want);
    }
}

/// A release of another vocabulary, cache and lookahead set is read at its
/// own sizes, not refused for differing from the English release's.
#[test]
fn a_release_of_other_sizes_is_read_at_its_own_vocabulary_cache_and_lookaheads() {
    let dir = tempfile::tempdir().unwrap();
    crate::synthetic::write_release_of(dir.path(), &crate::synthetic::OTHER);
    let r = Release::open(dir.path(), &BUILT).unwrap_or_else(|e| panic!("{e}"));
    let m = &r.model;
    assert_eq!(m.pieces.len(), 21, "the vocabulary");
    assert_eq!(m.decoder.blank, 20, "the blank, the last id");
    assert_eq!(m.encoder.cache_last_channel, [3, 6, 8], "a cache of 6");
    let ms: Vec<u32> = m.lookaheads.iter().map(|l| l.lookahead_ms).collect();
    assert_eq!(ms, [80, 320, 560], "the lookaheads, by length");
    assert_eq!(m.default_lookahead_ms, Some(320), "the release's default");
}

/// config.json's `default_num_lookahead_tokens` is read, and refused where
/// `supported_num_lookahead_tokens` does not list it.
#[test]
fn the_default_lookahead_is_read_and_one_the_list_lacks_is_refused_naming_it() {
    let r = opened(&release()).unwrap();
    assert_eq!(r.model.default_lookahead_ms, Some(1120));
    let e = opened(&release_with(|c, _, _| {
        c["encoder_config"]["default_num_lookahead_tokens"] = json!(5)
    }))
    .unwrap_err();
    assert_eq!(
        e,
        "config.json: encoder_config.default_num_lookahead_tokens is 5, which encoder_config.supported_num_lookahead_tokens [13, 6, 1, 0] does not list"
    );
}

/// Each listed lookahead goes to the kernels' check with the release's
/// cache, and the first refused ends the read, naming both fields and the
/// limit the check gives.
#[test]
fn a_lookahead_the_kernels_cannot_take_is_refused_naming_the_cache_the_lookahead_and_the_limit() {
    fn fits(cached: usize, t: usize) -> Result<(), String> {
        match cached + t <= 12 {
            true => Ok(()),
            false => Err(format!("a cache of {cached} and {t} frames, past 12")),
        }
    }
    let built = Built { fits, ..BUILT };
    let open = |edit: fn(&mut Value)| {
        let dir = release_with(|c, _, _| edit(c));
        Release::open(dir.path(), &built).map_err(|e| e.to_string())
    };
    assert_eq!(
        open(|_| {}).unwrap_err(),
        "config.json: encoder_config.sliding_window 5 and encoder_config.supported_num_lookahead_tokens 13: a cache of 4 and 14 frames, past 12"
    );
    let taken = open(|c| {
        c["encoder_config"]["supported_num_lookahead_tokens"] = json!([6, 1, 0]);
        c["encoder_config"]["default_num_lookahead_tokens"] = json!(6);
    })
    .unwrap();
    assert_eq!(taken.model.lookaheads.len(), 3);
    assert_eq!(
        open(|c| {
            c["encoder_config"]["supported_num_lookahead_tokens"] = json!([6, 1, 0]);
            c["encoder_config"]["default_num_lookahead_tokens"] = json!(6);
            c["encoder_config"]["sliding_window"] = json!(7);
        })
        .unwrap_err(),
        "config.json: encoder_config.sliding_window 7 and encoder_config.supported_num_lookahead_tokens 6: a cache of 6 and 7 frames, past 12"
    );
}

/// A sliding window of 0 holds not even the frame itself.
#[test]
fn a_sliding_window_of_nothing_is_refused() {
    let e = opened(&release_with(|c, _, _| {
        c["encoder_config"]["sliding_window"] = json!(0)
    }))
    .unwrap_err();
    assert_eq!(
        e,
        "config.json: encoder_config.sliding_window is 0, and the kernels are built for at least 1, the frame itself"
    );
}

// The prompted release, 3.5's architecture: its language prompt and tags.

fn prompted() -> tempfile::TempDir {
    release_of(PROMPTED, |_, _, _| {})
}

#[test]
fn a_prompted_release_reads_its_prompts_and_tags() {
    let r = opened(&prompted()).unwrap();
    let m = &r.model;
    let dictionary: Vec<(String, u32)> = crate::synthetic::DICTIONARY
        .iter()
        .map(|&(k, id)| (k.to_owned(), id))
        .collect();
    assert_eq!(
        m.prompt,
        Some(voxasr_engine::prompts::Prompts {
            count: 128,
            intermediate: 5,
            default: 101,
            dictionary,
        })
    );
    assert_eq!(
        m.tags,
        [
            (12, "de-DE".to_owned()),
            (13, "ja-JP".to_owned()),
            (14, "fil-PH".to_owned())
        ],
        "the special added tokens of a tag's form: not <unk>, <pad>, <blank> or <en-US>, which is not special"
    );
    assert_eq!(m.pieces[12], "<de-DE>", "a tag keeps its piece");
    let text = m.text();
    assert_eq!(text.language(&[11, 13, 10]), Some("ja-JP"));
    assert_eq!(text.segment(&[11, 12]), "x", "a tag is in no text");
    assert_eq!(m.default_lookahead_ms, Some(320));
}

#[test]
fn the_english_release_has_no_prompt_and_no_tags() {
    let r = opened(&release()).unwrap();
    assert_eq!(r.model.prompt, None);
    assert!(r.model.tags.is_empty());
}

/// `is_tag`'s form: `<`, two or three lowercase letters, `-`, two
/// uppercase letters, `>`.
#[test]
fn a_tag_is_a_locale_of_its_form_and_nothing_near_it() {
    for tag in ["<de-DE>", "<fil-PH>"] {
        assert!(is_tag(tag), "{tag} is a tag");
    }
    for not in [
        "<DE-DE>",
        "<de-de>",
        "<de-DEU>",
        "<de-D>",
        "<d-DE>",
        "<deut-DE>",
        "<de_DE>",
        "de-DE",
        "<de-DE",
        "de-DE>",
        "<dE-DE>",
        "<de-dE>",
    ] {
        assert!(!is_tag(not), "{not} is not a tag");
    }
}

/// A special added token of a tag's form at an id `model.vocab` does not
/// give that piece is refused, naming both.
#[test]
fn a_tag_whose_piece_is_another_is_refused_naming_both() {
    let e = opened(&release_of(PROMPTED, |_, _, t| {
        t["added_tokens"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id": 3, "content": "<fr-FR>", "special": true}));
    }))
    .unwrap_err();
    assert_eq!(
        e,
        "tokenizer.json: added token \"<fr-FR>\" at id 3, where model.vocab has \"[!]\""
    );
}

/// A prompt id at or past `num_prompts`, a default the dictionary does not
/// hold, or the two files' `num_prompts` apart, is refused naming the key.
#[test]
fn a_prompt_id_the_prompts_do_not_hold_is_refused_naming_the_key() {
    let e = opened(&release_of(PROMPTED, |_, p, _| {
        p["prompt_dictionary"]["de-DE"] = json!(128)
    }))
    .unwrap_err();
    assert_eq!(
        e,
        "processor_config.json: prompt_dictionary.de-DE is 128, at or past num_prompts 128"
    );
    let e = opened(&release_of(PROMPTED, |c, _, _| {
        c["default_prompt_id"] = json!(0)
    }))
    .unwrap_err();
    assert_eq!(
        e,
        "config.json: default_prompt_id is 0, which processor_config.json's prompt_dictionary does not hold"
    );
    let e = opened(&release_of(PROMPTED, |_, p, _| {
        p["num_prompts"] = json!(127)
    }))
    .unwrap_err();
    assert_eq!(
        e,
        "processor_config.json: num_prompts is 127, and config.json's is 128"
    );
}

/// Each of the prompt projector's tensors, missing or of another shape, is
/// refused at open, naming it.
#[test]
fn a_prompt_tensor_missing_or_of_another_shape_is_refused_naming_it() {
    for (name, shape) in crate::synthetic::prompt_tensors(8) {
        let dir = tempfile::tempdir().unwrap();
        crate::synthetic::write_prompted_with(dir.path(), |h| {
            h.remove(&name);
        });
        assert_eq!(
            opened(&dir).unwrap_err(),
            format!("model.safetensors: {name}: not in the file"),
        );
        let dir = tempfile::tempdir().unwrap();
        let mut wrong = shape.clone();
        wrong.push(1);
        crate::synthetic::write_prompted_with(dir.path(), |h| {
            h[&name]["shape"] = json!(wrong);
        });
        assert_eq!(
            opened(&dir).unwrap_err(),
            format!("model.safetensors: {name}: F32 {wrong:?}, where {shape:?} float32 is read"),
        );
    }
}

/// Auto's precision is the architecture's: FP8 for the English release, fp16
/// for 3.5's (`auto_runs_fp8`'s rule).
#[test]
fn auto_runs_the_english_architecture_in_fp8_and_the_prompted_in_fp16() {
    let english = opened(&release()).unwrap();
    assert_eq!(english.architecture, ENGLISH);
    assert!(super::auto_runs_fp8(english.architecture));
    let prompted = opened(&prompted()).unwrap();
    assert_eq!(prompted.architecture, PROMPTED);
    assert!(!super::auto_runs_fp8(prompted.architecture));
}
