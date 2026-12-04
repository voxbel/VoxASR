//! A model maker's release: the transformers
//! layout's four files read into the model a package gives. The
//! vocabulary, punctuation, framings, filterbank, position table and initial
//! state are built here; the weights' names and transforms are
//! release/weights.rs's.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use voxasr_engine::framing::{Framing, FramingError};
use voxasr_engine::prompts::Prompts;
use voxasr_engine::text::{PunctuationError, Text};

use crate::{Decoder, Encoder, Features, Framed, FramingSpec, Model};

pub mod cache;
pub mod weights;

pub const CONFIG: &str = "config.json";
pub const PROCESSOR: &str = "processor_config.json";
pub const TOKENIZER: &str = "tokenizer.json";
pub const WEIGHTS: &str = "model.safetensors";
/// The files a release holds.
pub const FILES: [&str; 4] = [CONFIG, PROCESSOR, TOKENIZER, WEIGHTS];

/// NeMo's `log_zero_guard_value`, 2^-24, which the release does not carry.
pub const LOG_GUARD: f32 = f32::from_bits(0x3380_0000);

/// The blank's piece, as the package's tokens.txt names it.
pub const BLANK_PIECE: &str = "<blk>";

/// The English release's architecture.
pub const ENGLISH: &str = "NemotronAsrStreamingForRNNT";
/// 3.5's: the English encoder and decoder, a language prompt between them.
pub const PROMPTED: &str = "Nemotron3_5AsrForRNNT";

/// Whether `--precision auto` runs `architecture` in FP8: where its FP8
/// meets the FP8 rule: within 0.3 points of fp16 in every word error rate cell, each set and
/// encoding at each lookahead. `ENGLISH`'s does; `PROMPTED`'s misses it, so it runs fp16 unless
/// FP8 is asked for.
pub fn auto_runs_fp8(architecture: &str) -> bool {
    architecture == ENGLISH
}

/// The prompt projector's tensors in the release, and the runtime file's
/// names for them.
pub(crate) const PROMPT_TENSORS: [(&str, &str); 4] = [
    ("prompt_projector.linear_1.weight", "prompt.linear_1.weight"),
    ("prompt_projector.linear_1.bias", "prompt.linear_1.bias"),
    ("prompt_projector.linear_2.weight", "prompt.linear_2.weight"),
    ("prompt_projector.linear_2.bias", "prompt.linear_2.bias"),
];

/// What the cuda backend's kernels are built for; a release whose files say
/// otherwise is refused at start.
#[derive(Debug, Clone)]
pub struct Built {
    /// The `architectures` of config.json the kernels run, `ENGLISH` and
    /// `PROMPTED` among them.
    pub architectures: &'static [&'static str],
    /// Attention heads, and key and value heads.
    pub heads: usize,
    /// The model width over the heads.
    pub head_width: usize,
    pub intermediate: usize,
    pub conv_kernel: usize,
    /// Mel bins, in the encoder and the feature extractor.
    pub mels: usize,
    pub subsampling_factor: usize,
    pub subsampling_kernel: usize,
    pub subsampling_stride: usize,
    pub subsampling_channels: usize,
    pub decoder_hidden: usize,
    pub decoder_layers: usize,
    pub sampling_rate: usize,
    pub hop_length: usize,
    /// Whether the kernels take a lookahead of `t` encoder frames a chunk
    /// behind `cached` frames of attention cache, and the limit it passes
    /// where they do not.
    pub fits: fn(cached: usize, t: usize) -> Result<(), String>,
}

/// config.json, the parts read here.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Config {
    pub architectures: Vec<String>,
    pub blank_token_id: usize,
    pub decoder_hidden_size: usize,
    pub encoder_config: EncoderConfig,
    pub max_symbols_per_step: usize,
    pub num_decoder_layers: usize,
    pub vocab_size: usize,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EncoderConfig {
    pub conv_kernel_size: usize,
    pub default_num_lookahead_tokens: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub num_mel_bins: usize,
    pub sliding_window: usize,
    pub subsampling_conv_channels: usize,
    pub subsampling_conv_kernel_size: usize,
    pub subsampling_conv_stride: usize,
    pub subsampling_factor: usize,
    pub supported_num_lookahead_tokens: Vec<usize>,
}

/// processor_config.json, the parts read here.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Processor {
    pub feature_extractor: FeatureExtractor,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FeatureExtractor {
    pub feature_size: usize,
    pub hop_length: usize,
    pub n_fft: usize,
    pub preemphasis: f32,
    pub sampling_rate: usize,
    pub win_length: usize,
}

/// What the reader does with a key of config.json or processor_config.json:
/// read, refused unless it holds the value assumed, or ignored for a reason.
/// A key that `FIELDS` does not hold is refused: a variant of the
/// architecture shows up as a key or value not seen before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// An object, its keys classified in turn.
    Object,
    /// Read into the model, and checked against `Built` where the kernels fix it.
    Read,
    /// Refused unless present with this JSON value, which the kernels or
    /// the reader assume.
    Assumed(&'static str),
    /// Not read, for the reason given.
    Ignored(&'static str),
}

const TRAINING: Rule = Rule::Ignored("training only: inference drops nothing");
const BATCHING: Rule =
    Rule::Ignored("pads a batch of clips to one length; the server frames each stream itself");

/// A key's file, its dotted path and its rule.
pub type Field = (&'static str, &'static str, Rule);

/// Every key both architectures' config.json and processor_config.json
/// carry, by file and dotted path.
pub const FIELDS: &[Field] = &[
    (CONFIG, "architectures", Rule::Read),
    (CONFIG, "blank_token_id", Rule::Read),
    (CONFIG, "decoder_hidden_size", Rule::Read),
    (CONFIG, "dtype", Rule::Assumed("\"float32\"")),
    (CONFIG, "encoder_config", Rule::Object),
    (CONFIG, "encoder_config.activation_dropout", TRAINING),
    (
        CONFIG,
        "encoder_config.attention_bias",
        Rule::Ignored(
            "model.safetensors decides: a bias the kernels lack is a tensor the name map does not name, refused",
        ),
    ),
    (CONFIG, "encoder_config.attention_dropout", TRAINING),
    (CONFIG, "encoder_config.conv_kernel_size", Rule::Read),
    (
        CONFIG,
        "encoder_config.convolution_bias",
        Rule::Ignored(
            "model.safetensors decides: a bias the kernels lack is a tensor the name map does not name, refused",
        ),
    ),
    (
        CONFIG,
        "encoder_config.default_num_lookahead_tokens",
        Rule::Read,
    ),
    (CONFIG, "encoder_config.dropout", TRAINING),
    (CONFIG, "encoder_config.dropout_positions", TRAINING),
    (
        CONFIG,
        "encoder_config.hidden_act",
        Rule::Assumed("\"silu\""),
    ),
    (CONFIG, "encoder_config.hidden_size", Rule::Read),
    (
        CONFIG,
        "encoder_config.initializer_range",
        Rule::Ignored("training's initial weights"),
    ),
    (CONFIG, "encoder_config.intermediate_size", Rule::Read),
    (
        CONFIG,
        "encoder_config.layerdrop",
        Rule::Ignored("training only: inference runs every layer"),
    ),
    (CONFIG, "encoder_config.max_position_embeddings", Rule::Read),
    (
        CONFIG,
        "encoder_config.model_type",
        Rule::Assumed("\"nemotron_asr_streaming_encoder\""),
    ),
    (CONFIG, "encoder_config.num_attention_heads", Rule::Read),
    (CONFIG, "encoder_config.num_hidden_layers", Rule::Read),
    (CONFIG, "encoder_config.num_key_value_heads", Rule::Read),
    (CONFIG, "encoder_config.num_mel_bins", Rule::Read),
    (CONFIG, "encoder_config.scale_input", Rule::Assumed("false")),
    (CONFIG, "encoder_config.sliding_window", Rule::Read),
    (
        CONFIG,
        "encoder_config.subsampling_conv_channels",
        Rule::Read,
    ),
    (
        CONFIG,
        "encoder_config.subsampling_conv_kernel_size",
        Rule::Read,
    ),
    (CONFIG, "encoder_config.subsampling_conv_stride", Rule::Read),
    (CONFIG, "encoder_config.subsampling_factor", Rule::Read),
    (
        CONFIG,
        "encoder_config.supported_num_lookahead_tokens",
        Rule::Read,
    ),
    (CONFIG, "hidden_act", Rule::Assumed("\"relu\"")),
    (
        CONFIG,
        "initializer_range",
        Rule::Ignored("training's initial weights"),
    ),
    (
        CONFIG,
        "is_encoder_decoder",
        Rule::Ignored("transformers' generation flag; the decode loop is the server's own"),
    ),
    (CONFIG, "max_symbols_per_step", Rule::Read),
    (CONFIG, "num_decoder_layers", Rule::Read),
    (
        CONFIG,
        "pad_token_id",
        Rule::Ignored("pads batched training labels; nothing decoded is padded"),
    ),
    (
        CONFIG,
        "transformers_version",
        Rule::Ignored("the transformers version that wrote the file"),
    ),
    (CONFIG, "vocab_size", Rule::Read),
    (
        PROCESSOR,
        "blank_token",
        Rule::Ignored("config.json's blank_token_id places the blank"),
    ),
    (
        PROCESSOR,
        "default_num_lookahead_tokens",
        Rule::Ignored("config.json's encoder_config.default_num_lookahead_tokens is the one read"),
    ),
    (PROCESSOR, "feature_extractor", Rule::Object),
    (
        PROCESSOR,
        "feature_extractor.feature_extractor_type",
        Rule::Assumed("\"NemotronAsrStreamingFeatureExtractor\""),
    ),
    (PROCESSOR, "feature_extractor.feature_size", Rule::Read),
    (PROCESSOR, "feature_extractor.hop_length", Rule::Read),
    (PROCESSOR, "feature_extractor.n_fft", Rule::Read),
    (PROCESSOR, "feature_extractor.padding_side", BATCHING),
    (PROCESSOR, "feature_extractor.padding_value", BATCHING),
    (PROCESSOR, "feature_extractor.preemphasis", Rule::Read),
    (
        PROCESSOR,
        "feature_extractor.return_attention_mask",
        BATCHING,
    ),
    (PROCESSOR, "feature_extractor.sampling_rate", Rule::Read),
    (PROCESSOR, "feature_extractor.win_length", Rule::Read),
    (
        PROCESSOR,
        "supported_num_lookahead_tokens",
        Rule::Ignored(
            "config.json's encoder_config.supported_num_lookahead_tokens is the one read",
        ),
    ),
];

/// Each architecture's own keys, beside `FIELDS`.
const OWN: [(&str, &[Field]); 2] = [
    (
        ENGLISH,
        &[
            (
                CONFIG,
                "model_type",
                Rule::Assumed("\"nemotron_asr_streaming\""),
            ),
            (
                PROCESSOR,
                "processor_class",
                Rule::Assumed("\"NemotronAsrStreamingProcessor\""),
            ),
        ],
    ),
    (
        PROMPTED,
        &[
            (CONFIG, "default_prompt_id", Rule::Read),
            (CONFIG, "durations", Rule::Assumed("[]")),
            (CONFIG, "model_type", Rule::Assumed("\"nemotron3_5_asr\"")),
            (CONFIG, "num_prompts", Rule::Read),
            (CONFIG, "prompt_intermediate_size", Rule::Read),
            (PROCESSOR, "num_prompts", Rule::Read),
            (
                PROCESSOR,
                "processor_class",
                Rule::Assumed("\"Nemotron3_5AsrProcessor\""),
            ),
            (PROCESSOR, "prompt_dictionary", Rule::Read),
        ],
    ),
];

/// Every key `architecture`'s files carry, `FIELDS` and its own, by file
/// and path.
pub fn fields(architecture: &str) -> Vec<Field> {
    let own = OWN
        .iter()
        .filter(|(a, _)| *a == architecture)
        .flat_map(|(_, f)| f.iter().copied());
    let mut all: Vec<_> = FIELDS.iter().copied().chain(own).collect();
    all.sort_by_key(|&(f, p, _)| (f, p));
    all
}

/// Key `path` of `file`'s rule in `architecture`'s files, if it has one.
pub fn rule(architecture: &str, file: &str, path: &str) -> Option<Rule> {
    fields(architecture)
        .into_iter()
        .find(|&(f, p, _)| f == file && p == path)
        .map(|(_, _, r)| r)
}

/// Every key of `value`, `file`'s JSON, against `architecture`'s fields:
/// the first unknown, or the first assumed one absent or of another value.
fn classify(
    architecture: &str,
    file: &'static str,
    value: &serde_json::Value,
) -> Result<(), ReleaseError> {
    fn walk(
        architecture: &str,
        file: &'static str,
        prefix: &str,
        object: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), ReleaseError> {
        for (key, v) in object {
            let path = match prefix {
                "" => key.clone(),
                _ => format!("{prefix}.{key}"),
            };
            let refuse = |want: &str| ReleaseError::Built {
                file,
                field: path.clone(),
                got: v.to_string(),
                want: want.to_owned(),
            };
            match rule(architecture, file, &path) {
                None => return Err(ReleaseError::Unknown { file, field: path }),
                Some(Rule::Object) => match v.as_object() {
                    Some(inner) => walk(architecture, file, &path, inner)?,
                    None => return Err(refuse("an object")),
                },
                Some(Rule::Assumed(want)) => {
                    if *v != serde_json::from_str::<serde_json::Value>(want).expect("JSON") {
                        return Err(refuse(want));
                    }
                }
                Some(Rule::Read | Rule::Ignored(_)) => {}
            }
        }
        Ok(())
    }
    let Some(object) = value.as_object() else {
        return Ok(());
    };
    walk(architecture, file, "", object)?;
    for (f, path, r) in fields(architecture) {
        if let (true, Rule::Assumed(want)) = (f == file, r) {
            let pointer = format!("/{}", path.replace('.', "/"));
            if value.pointer(&pointer).is_none() {
                return Err(ReleaseError::Built {
                    file,
                    field: path.to_owned(),
                    got: "absent".into(),
                    want: want.to_owned(),
                });
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Tokenizer {
    #[serde(default)]
    added_tokens: Vec<Added>,
    model: TokenizerModel,
}

#[derive(Deserialize)]
struct Added {
    id: usize,
    content: String,
    #[serde(default)]
    special: bool,
}

/// config.json's prompt keys, which `PROMPTED` carries.
#[derive(Deserialize)]
struct PromptConfig {
    num_prompts: usize,
    prompt_intermediate_size: usize,
    default_prompt_id: u32,
}

/// processor_config.json's prompt keys, which `PROMPTED` carries.
#[derive(Deserialize)]
struct PromptProcessor {
    num_prompts: usize,
    prompt_dictionary: BTreeMap<String, u32>,
}

#[derive(Deserialize)]
struct TokenizerModel {
    vocab: BTreeMap<String, usize>,
}

#[derive(Debug, thiserror::Error)]
pub enum ReleaseError {
    #[error("{dir}: no {file}, one of a release's files ({FILES:?})", dir = .dir.display())]
    Missing { dir: PathBuf, file: &'static str },
    #[error("{path}: {source}", path = .path.display())]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{file}: {source}")]
    Json {
        file: &'static str,
        source: serde_json::Error,
    },
    #[error("{file}: {field} is {got}, and the kernels are built for {want}")]
    Built {
        file: &'static str,
        field: String,
        got: String,
        want: String,
    },
    #[error(
        "{file}: {field} is a key this reader does not know, so the release may be another variant of the architecture"
    )]
    Unknown { file: &'static str, field: String },
    #[error(
        "config.json: blank_token_id is {blank}, and vocab_size {vocab}'s last id is {last}: the blank must be the last id"
    )]
    Blank {
        blank: usize,
        vocab: usize,
        last: usize,
    },
    #[error(
        "config.json: encoder_config.sliding_window {window} and encoder_config.supported_num_lookahead_tokens {right}: {limit}"
    )]
    Fits {
        window: usize,
        right: usize,
        limit: String,
    },
    #[error(
        "config.json: encoder_config.default_num_lookahead_tokens is {default}, which encoder_config.supported_num_lookahead_tokens {supported:?} does not list"
    )]
    Default {
        default: usize,
        supported: Vec<usize>,
    },
    #[error("tokenizer.json: model.vocab {0}")]
    Vocab(String),
    #[error("tokenizer.json: added token {content:?} at id {id}, where model.vocab has {piece:?}")]
    Tag {
        content: String,
        id: usize,
        piece: String,
    },
    #[error("{0}")]
    Prompt(String),
    #[error("model.safetensors: {0}")]
    Weights(String),
    #[error("no FP8 activation scales are known for this release, so it runs in fp16")]
    NoScales,
    #[error("the {lookahead_ms} ms framing: {source}")]
    Framing {
        lookahead_ms: u32,
        source: FramingError,
    },
    #[error(transparent)]
    Punctuation(#[from] PunctuationError),
}

/// A release read for the cuda backend.
#[derive(Debug, Clone)]
pub struct Release {
    /// config.json's architecture, `ENGLISH` or `PROMPTED`.
    pub architecture: &'static str,
    pub config: Config,
    pub model: Model,
    /// NeMo's relative position table, `[2 max_position_embeddings - 1,
    /// hidden_size]`, the row of position `max_position_embeddings - 1`
    /// first.
    pub positions: Vec<f32>,
}

impl Release {
    /// The release in `dir`, refused where `built` does not run it.
    pub fn open(dir: impl AsRef<Path>, built: &Built) -> Result<Self, ReleaseError> {
        let dir = dir.as_ref();
        for file in FILES {
            if !dir.join(file).is_file() {
                return Err(ReleaseError::Missing {
                    dir: dir.to_path_buf(),
                    file,
                });
            }
        }
        let config_json: serde_json::Value = json(dir, CONFIG)?;
        let architecture = architecture(&config_json, built)?;
        let processor_json: serde_json::Value = json(dir, PROCESSOR)?;
        classify(architecture, CONFIG, &config_json)?;
        classify(architecture, PROCESSOR, &processor_json)?;
        let config: Config = read(CONFIG, &config_json)?;
        let processor: Processor = read(PROCESSOR, &processor_json)?;
        check_built(&config, &processor, built)?;
        let prompt = match architecture {
            PROMPTED => Some(prompts(&config_json, &processor_json)?),
            _ => None,
        };
        let e = &config.encoder_config;
        let f = &processor.feature_extractor;
        let features = Features {
            n_fft: f.n_fft,
            win_length: f.win_length,
            hop_length: f.hop_length,
            n_mels: f.feature_size,
            preemph: f.preemphasis,
            log_guard: LOG_GUARD,
        };
        let encoder = Encoder {
            cache_last_channel: [e.num_hidden_layers, e.sliding_window - 1, e.hidden_size],
            cache_last_time: [e.num_hidden_layers, e.hidden_size, e.conv_kernel_size - 1],
        };
        let decoder = Decoder {
            blank: i32::try_from(config.blank_token_id).map_err(|_| {
                ReleaseError::Vocab(format!("blank {} past i32", config.blank_token_id))
            })?,
            symbols: config.max_symbols_per_step,
            pred_hidden: config.decoder_hidden_size,
            pred_layers: config.num_decoder_layers,
            enc_dim: e.hidden_size,
        };
        let (pieces, added) = pieces(dir, config.blank_token_id)?;
        let tags = match prompt {
            Some(_) => tags(&pieces, &added)?,
            None => Vec::new(),
        };
        let punctuation = punctuation(&pieces[..pieces.len() - 1]);
        Text::new(pieces.clone(), &punctuation)?;
        let mut tokens = e.supported_num_lookahead_tokens.clone();
        tokens.sort_unstable();
        let lookaheads = tokens
            .iter()
            .map(|&right| framed(right, e.subsampling_factor, f.hop_length, f.sampling_rate))
            .collect::<Result<Vec<_>, _>>()?;
        let default_lookahead_ms = framed(
            e.default_num_lookahead_tokens,
            e.subsampling_factor,
            f.hop_length,
            f.sampling_rate,
        )?
        .lookahead_ms;
        let filterbank = filterbank(f.sampling_rate, f.n_fft, f.feature_size);
        let positions = positions(e.hidden_size, 2 * e.max_position_embeddings - 1);
        let init_state = init_state(&dir.join(WEIGHTS), &config)?;
        if let Some(p) = &prompt {
            prompt_tensors(&dir.join(WEIGHTS), e.hidden_size, p)?;
        }
        Ok(Self {
            model: Model {
                features,
                encoder,
                decoder,
                punctuation,
                lookaheads,
                default_lookahead_ms: Some(default_lookahead_ms),
                pieces,
                filterbank,
                init_state,
                prompt,
                tags,
            },
            architecture,
            config,
            positions,
        })
    }
}

/// `file`'s JSON, its keys classified, as `T`.
fn read<T: serde::de::DeserializeOwned>(
    file: &'static str,
    value: &serde_json::Value,
) -> Result<T, ReleaseError> {
    T::deserialize(value).map_err(|source| ReleaseError::Json { file, source })
}

/// config.json's architecture, refused where `built` does not run it.
fn architecture(config: &serde_json::Value, built: &Built) -> Result<&'static str, ReleaseError> {
    #[derive(Deserialize)]
    struct Architectures {
        architectures: Vec<String>,
    }
    let a: Architectures = read(CONFIG, config)?;
    match &a.architectures[..] {
        [one] => built.architectures.iter().find(|&&b| b == one),
        _ => None,
    }
    .copied()
    .ok_or_else(|| ReleaseError::Built {
        file: CONFIG,
        field: "architectures".into(),
        got: format!("{:?}", a.architectures),
        want: format!("one of {:?}", built.architectures),
    })
}

/// `PROMPTED`'s prompts: its keys, each id below `num_prompts` and the
/// default one of them.
fn prompts(
    config: &serde_json::Value,
    processor: &serde_json::Value,
) -> Result<Prompts, ReleaseError> {
    let c: PromptConfig = read(CONFIG, config)?;
    let p: PromptProcessor = read(PROCESSOR, processor)?;
    if p.num_prompts != c.num_prompts {
        return Err(ReleaseError::Prompt(format!(
            "{PROCESSOR}: num_prompts is {}, and {CONFIG}'s is {}",
            p.num_prompts, c.num_prompts
        )));
    }
    if let Some((key, id)) = p
        .prompt_dictionary
        .iter()
        .find(|&(_, &id)| id as usize >= c.num_prompts)
    {
        return Err(ReleaseError::Prompt(format!(
            "{PROCESSOR}: prompt_dictionary.{key} is {id}, at or past num_prompts {}",
            c.num_prompts
        )));
    }
    if !p
        .prompt_dictionary
        .values()
        .any(|&id| id == c.default_prompt_id)
    {
        return Err(ReleaseError::Prompt(format!(
            "{CONFIG}: default_prompt_id is {}, which {PROCESSOR}'s prompt_dictionary does not hold",
            c.default_prompt_id
        )));
    }
    Ok(Prompts {
        count: c.num_prompts,
        intermediate: c.prompt_intermediate_size,
        default: c.default_prompt_id,
        dictionary: p.prompt_dictionary.into_iter().collect(),
    })
}

/// Whether `content` is a language tag's: `<`, two or three lowercase
/// letters, `-`, two uppercase letters, `>`.
fn is_tag(content: &str) -> bool {
    let Some(inner) = content.strip_prefix('<').and_then(|c| c.strip_suffix('>')) else {
        return false;
    };
    let Some((language, region)) = inner.split_once('-') else {
        return false;
    };
    (2..=3).contains(&language.len())
        && language.bytes().all(|b| b.is_ascii_lowercase())
        && region.len() == 2
        && region.bytes().all(|b| b.is_ascii_uppercase())
}

/// The special added tokens of a tag's form, by id with their locales,
/// each at an id whose piece is its content.
fn tags(pieces: &[String], added: &[Added]) -> Result<Vec<(usize, String)>, ReleaseError> {
    let mut tags: Vec<(usize, String)> = added
        .iter()
        .filter(|a| a.special && is_tag(&a.content))
        .map(|a| {
            let piece = pieces[..pieces.len() - 1].get(a.id);
            match piece {
                Some(p) if *p == a.content => {
                    Ok((a.id, a.content[1..a.content.len() - 1].to_owned()))
                }
                _ => Err(ReleaseError::Tag {
                    content: a.content.clone(),
                    id: a.id,
                    piece: piece.cloned().unwrap_or_else(|| "no piece".into()),
                }),
            }
        })
        .collect::<Result<_, _>>()?;
    tags.sort();
    Ok(tags)
}

/// The prompt projector's tensors in `path`, each where its shape is
/// `prompts`' of a model `d` wide.
fn prompt_tensors(path: &Path, d: usize, prompts: &Prompts) -> Result<(), ReleaseError> {
    let mut file = File::open(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let h = header(&mut file)?;
    let i = prompts.intermediate;
    let shapes = [vec![i, d + prompts.count], vec![i], vec![d, i], vec![d]];
    for ((name, _), shape) in PROMPT_TENSORS.iter().zip(shapes) {
        tensor(&mut file, &h, name, &shape)?;
    }
    Ok(())
}

fn json<T: serde::de::DeserializeOwned>(dir: &Path, file: &'static str) -> Result<T, ReleaseError> {
    let path = dir.join(file);
    let bytes = std::fs::read(&path).map_err(|source| ReleaseError::Io { path, source })?;
    serde_json::from_slice(&bytes).map_err(|source| ReleaseError::Json { file, source })
}

/// Each value of `config` and `processor` the kernels take as built, against
/// `built`: the first that differs, by field.
fn check_built(config: &Config, processor: &Processor, built: &Built) -> Result<(), ReleaseError> {
    let e = &config.encoder_config;
    let f = &processor.feature_extractor;
    let refuse = |file, field: &str, got: String, want: String| ReleaseError::Built {
        file,
        field: field.to_owned(),
        got,
        want,
    };
    let eq = |file, field: &str, got: usize, want: usize| match got == want {
        true => Ok(()),
        false => Err(refuse(file, field, got.to_string(), want.to_string())),
    };
    eq(
        CONFIG,
        "encoder_config.num_attention_heads",
        e.num_attention_heads,
        built.heads,
    )?;
    eq(
        CONFIG,
        "encoder_config.num_key_value_heads",
        e.num_key_value_heads,
        built.heads,
    )?;
    let width = built.heads * built.head_width;
    if e.hidden_size != width {
        return Err(refuse(
            CONFIG,
            "encoder_config.hidden_size",
            e.hidden_size.to_string(),
            format!("{width}, {} heads {} wide", built.heads, built.head_width),
        ));
    }
    eq(
        CONFIG,
        "encoder_config.intermediate_size",
        e.intermediate_size,
        built.intermediate,
    )?;
    eq(
        CONFIG,
        "encoder_config.conv_kernel_size",
        e.conv_kernel_size,
        built.conv_kernel,
    )?;
    if e.sliding_window == 0 {
        return Err(refuse(
            CONFIG,
            "encoder_config.sliding_window",
            "0".into(),
            "at least 1, the frame itself".into(),
        ));
    }
    eq(
        CONFIG,
        "encoder_config.num_mel_bins",
        e.num_mel_bins,
        built.mels,
    )?;
    eq(
        CONFIG,
        "encoder_config.subsampling_factor",
        e.subsampling_factor,
        built.subsampling_factor,
    )?;
    eq(
        CONFIG,
        "encoder_config.subsampling_conv_kernel_size",
        e.subsampling_conv_kernel_size,
        built.subsampling_kernel,
    )?;
    eq(
        CONFIG,
        "encoder_config.subsampling_conv_stride",
        e.subsampling_conv_stride,
        built.subsampling_stride,
    )?;
    eq(
        CONFIG,
        "encoder_config.subsampling_conv_channels",
        e.subsampling_conv_channels,
        built.subsampling_channels,
    )?;
    if e.supported_num_lookahead_tokens.is_empty() {
        return Err(refuse(
            CONFIG,
            "encoder_config.supported_num_lookahead_tokens",
            "[]".into(),
            "at least one lookahead".into(),
        ));
    }
    for &right in &e.supported_num_lookahead_tokens {
        (built.fits)(e.sliding_window - 1, right + 1).map_err(|limit| ReleaseError::Fits {
            window: e.sliding_window,
            right,
            limit,
        })?;
    }
    if !e
        .supported_num_lookahead_tokens
        .contains(&e.default_num_lookahead_tokens)
    {
        return Err(ReleaseError::Default {
            default: e.default_num_lookahead_tokens,
            supported: e.supported_num_lookahead_tokens.clone(),
        });
    }
    eq(
        CONFIG,
        "decoder_hidden_size",
        config.decoder_hidden_size,
        built.decoder_hidden,
    )?;
    eq(
        CONFIG,
        "num_decoder_layers",
        config.num_decoder_layers,
        built.decoder_layers,
    )?;
    if config.blank_token_id + 1 != config.vocab_size {
        return Err(ReleaseError::Blank {
            blank: config.blank_token_id,
            vocab: config.vocab_size,
            last: config.vocab_size.saturating_sub(1),
        });
    }
    eq(
        PROCESSOR,
        "feature_extractor.feature_size",
        f.feature_size,
        built.mels,
    )?;
    eq(
        PROCESSOR,
        "feature_extractor.sampling_rate",
        f.sampling_rate,
        built.sampling_rate,
    )?;
    eq(
        PROCESSOR,
        "feature_extractor.hop_length",
        f.hop_length,
        built.hop_length,
    )?;
    Ok(())
}

/// `tokenizer.json`'s `model.vocab` as pieces by id, ids 0 to `blank - 1`,
/// then the blank's piece: config.json places the blank, where the
/// tokenizer's added tokens put it elsewhere.
fn pieces(dir: &Path, blank: usize) -> Result<(Vec<String>, Vec<Added>), ReleaseError> {
    let t: Tokenizer = json(dir, TOKENIZER)?;
    let mut by_id: Vec<Option<String>> = vec![None; blank];
    for (piece, &id) in &t.model.vocab {
        let slot = by_id.get_mut(id).ok_or_else(|| {
            ReleaseError::Vocab(format!(
                "has {piece:?} at id {id}, at or past config.json's blank_token_id {blank}"
            ))
        })?;
        if let Some(other) = slot.replace(piece.clone()) {
            return Err(ReleaseError::Vocab(format!(
                "has {other:?} and {piece:?} both at id {id}"
            )));
        }
    }
    let mut pieces = Vec::with_capacity(blank + 1);
    for (id, piece) in by_id.into_iter().enumerate() {
        pieces.push(piece.ok_or_else(|| {
            ReleaseError::Vocab(format!(
                "has no piece at id {id}, below config.json's blank_token_id {blank}"
            ))
        })?);
    }
    pieces.push(BLANK_PIECE.to_owned());
    Ok((pieces, t.added_tokens))
}

/// package.py's punctuation: NeMo 3.0.0's `extract_punctuation_from_vocab`
/// (each character of Unicode category P in a piece that is not special:
/// `[..]`, `<..>`, `##..`, `▁..` or blank) less the apostrophe, sorted.
pub fn punctuation(pieces: &[String]) -> Vec<String> {
    use unicode_general_category::{GeneralCategory as G, get_general_category};
    let special = |p: &str| {
        (p.starts_with('[') && p.ends_with(']'))
            || (p.starts_with('<') && p.ends_with('>'))
            || p.starts_with("##")
            || p.starts_with('\u{2581}')
            || p.trim().is_empty()
    };
    let mut set: Vec<char> = pieces
        .iter()
        .filter(|p| !special(p))
        .flat_map(|p| p.chars())
        .filter(|&c| {
            c != '\''
                && matches!(
                    get_general_category(c),
                    G::ConnectorPunctuation
                        | G::DashPunctuation
                        | G::OpenPunctuation
                        | G::ClosePunctuation
                        | G::InitialPunctuation
                        | G::FinalPunctuation
                        | G::OtherPunctuation
                )
        })
        .collect();
    set.sort_unstable();
    set.dedup();
    set.into_iter().map(String::from).collect()
}

/// The lookahead of `right` encoder frames of right context, framed as
/// NeMo's `setup_streaming_params` frames it for a `ConvSubsampling` of
/// `factor` (its sampling frames `[1, factor]`, pre-encode cache
/// `[0, factor + 1]`): `factor (right + 1)` new feature frames behind
/// `factor + 1` pre-encode frames, `right + 1` encoder frames out.
pub fn framed(
    right: usize,
    factor: usize,
    hop_length: usize,
    sampling_rate: usize,
) -> Result<Framed, ReleaseError> {
    let shift = factor * (right + 1);
    let lookahead_ms = ((right + 1) * factor * hop_length * 1000 / sampling_rate) as u32;
    let framing = FramingSpec {
        first: shift,
        window: shift + factor + 1,
        shift,
        frames: right + 1,
    };
    Framing::new(framing.first, framing.window, framing.shift, framing.frames).map_err(
        |source| ReleaseError::Framing {
            lookahead_ms,
            source,
        },
    )?;
    Ok(Framed {
        lookahead_ms,
        right,
        framing,
    })
}

/// NeMo's mel filterbank, `[n_mels, n_fft / 2 + 1]`: librosa's
/// `filters.mel(sr, n_fft, n_mels, fmin=0, fmax=sr / 2, norm="slaney")`,
/// its float64 steps as numpy takes them, each weight rounded to float32
/// before the Slaney normalisation and again after it.
pub fn filterbank(sampling_rate: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    // numpy's rfftfreq(n_fft, d=1/sr).
    let val = 1.0 / (n_fft as f64 * (1.0 / sampling_rate as f64));
    let fft: Vec<f64> = (0..bins).map(|k| k as f64 * val).collect();
    // librosa's Slaney mel scale.
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    let to_mel = |hz: f64| match hz >= min_log_hz {
        true => min_log_mel + (hz / min_log_hz).ln() / logstep,
        false => hz / f_sp,
    };
    let to_hz = |mel: f64| match mel >= min_log_mel {
        true => min_log_hz * (logstep * (mel - min_log_mel)).exp(),
        false => f_sp * mel,
    };
    // numpy's linspace(min_mel, max_mel, n_mels + 2).
    let (lo, hi) = (to_mel(0.0), to_mel(sampling_rate as f64 / 2.0));
    let n = n_mels + 2;
    let step = (hi - lo) / (n - 1) as f64;
    let mel_f: Vec<f64> = (0..n)
        .map(|i| match i == n - 1 {
            true => to_hz(hi),
            false => to_hz(i as f64 * step + lo),
        })
        .collect();
    let mut w = vec![0f32; n_mels * bins];
    for i in 0..n_mels {
        let (lower_d, upper_d) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
        let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for (k, &f) in fft.iter().enumerate() {
            let lower = -(mel_f[i] - f) / lower_d;
            let upper = (mel_f[i + 2] - f) / upper_d;
            let m = lower.min(upper);
            // np.maximum(0, m) is x86's maxpd, which returns m where both are
            // zero: the first row's first weight is -0 in NeMo's filterbank.
            let weight = (if m < 0.0 { 0.0 } else { m }) as f32;
            w[i * bins + k] = (weight as f64 * enorm) as f32;
        }
    }
    w
}

/// NeMo's `RelPositionalEncoding` table, `[rows, d_model]` for positions
/// `(rows - 1) / 2` down to `-(rows - 1) / 2`: torch's float32 steps, each
/// rounded from float64. Even columns are `sin(p w_k)` and odd ones
/// `cos(p w_k)`, `w_k = exp(2k * -(ln 10000 / d_model))`.
pub fn positions(d_model: usize, rows: usize) -> Vec<f32> {
    let half = (rows - 1) / 2;
    let scale = -(10000f64.ln() / d_model as f64) as f32;
    let w: Vec<f32> = (0..d_model / 2)
        .map(|k| (((2 * k) as f32 * scale) as f64).exp() as f32)
        .collect();
    let mut pe = vec![0f32; rows * d_model];
    for r in 0..rows {
        let p = half as f64 - r as f64;
        let row = &mut pe[r * d_model..(r + 1) * d_model];
        for (k, &wk) in w.iter().enumerate() {
            let arg = (p * wk as f64) as f32 as f64;
            row[2 * k] = arg.sin() as f32;
            row[2 * k + 1] = arg.cos() as f32;
        }
    }
    pe
}

/// A safetensors file's header: each tensor's dtype, shape and byte range
/// past the header.
struct Header {
    data: u64,
    tensors: BTreeMap<String, Raw>,
}

#[derive(Deserialize)]
struct Raw {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// The header of the safetensors file `file`, read without its tensors.
fn header(file: &mut File) -> Result<Header, ReleaseError> {
    let bad = |why: String| ReleaseError::Weights(why);
    let mut len = [0u8; 8];
    file.read_exact(&mut len).map_err(|e| bad(e.to_string()))?;
    let len = u64::from_le_bytes(len);
    if len > 100 << 20 {
        return Err(bad(format!("a header of {len} bytes")));
    }
    let mut json = vec![0u8; len as usize];
    file.read_exact(&mut json).map_err(|e| bad(e.to_string()))?;
    let mut all: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&json).map_err(|e| bad(e.to_string()))?;
    all.remove("__metadata__");
    let tensors = all
        .into_iter()
        .map(|(name, v)| {
            serde_json::from_value::<Raw>(v)
                .map(|raw| (name.clone(), raw))
                .map_err(|e| bad(format!("{name}: {e}")))
        })
        .collect::<Result<_, _>>()?;
    Ok(Header {
        data: 8 + len,
        tensors,
    })
}

/// Tensor `name` of `shape` in float32 from the safetensors file at
/// `path`, read from its own byte range alone.
pub fn read_tensor(path: &Path, name: &str, shape: &[usize]) -> Result<Vec<f32>, ReleaseError> {
    let mut file = File::open(path).map_err(|source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let h = header(&mut file)?;
    tensor(&mut file, &h, name, shape)
}

/// Tensor `name` of `shape` in float32, read from its own byte range alone.
fn tensor(
    file: &mut File,
    h: &Header,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, ReleaseError> {
    let bad = |why: String| ReleaseError::Weights(format!("{name}: {why}"));
    let raw = h
        .tensors
        .get(name)
        .ok_or_else(|| bad("not in the file".into()))?;
    if raw.dtype != "F32" || raw.shape != shape {
        return Err(bad(format!(
            "{} {:?}, where {shape:?} float32 is read",
            raw.dtype, raw.shape
        )));
    }
    let [begin, end] = raw.data_offsets;
    let want = shape.iter().product::<usize>() as u64 * 4;
    if end.checked_sub(begin) != Some(want) {
        return Err(bad(format!("bytes {begin} to {end}, for {want}")));
    }
    file.seek(SeekFrom::Start(h.data + begin))
        .map_err(|e| bad(e.to_string()))?;
    let mut bytes = vec![0u8; want as usize];
    file.read_exact(&mut bytes)
        .map_err(|e| bad(e.to_string()))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// A new stream's prediction network state, as package.py's `init_state`
/// takes it from NeMo: the network on the blank from a zero state, g then h
/// then c. The LSTMs are PyTorch's (gates i, f, g, o); with no state before,
/// each layer's recurrent product is zero, so its recurrent weight is not
/// read. Products accumulate in float64; every step torch takes in float32
/// is rounded to it.
fn init_state(path: &Path, config: &Config) -> Result<Vec<f32>, ReleaseError> {
    let io = |source| ReleaseError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut file = File::open(path).map_err(io)?;
    let h = header(&mut file)?;
    let (hid, layers, blank) = (
        config.decoder_hidden_size,
        config.num_decoder_layers,
        config.blank_token_id,
    );
    let embedding = tensor(
        &mut file,
        &h,
        "decoder.embedding.weight",
        &[config.vocab_size, hid],
    )?;
    let mut x: Vec<f32> = embedding[blank * hid..(blank + 1) * hid].to_vec();
    let sigmoid = |v: f32| (1.0 / (1.0 + (-(v as f64)).exp())) as f32;
    let tanh = |v: f32| (v as f64).tanh() as f32;
    let (mut hs, mut cs) = (
        Vec::with_capacity(layers * hid),
        Vec::with_capacity(layers * hid),
    );
    for l in 0..layers {
        let w = tensor(
            &mut file,
            &h,
            &format!("decoder.lstm.weight_ih_l{l}"),
            &[4 * hid, x.len()],
        )?;
        let b_ih = tensor(
            &mut file,
            &h,
            &format!("decoder.lstm.bias_ih_l{l}"),
            &[4 * hid],
        )?;
        let b_hh = tensor(
            &mut file,
            &h,
            &format!("decoder.lstm.bias_hh_l{l}"),
            &[4 * hid],
        )?;
        let gates: Vec<f32> = (0..4 * hid)
            .map(|j| {
                let row = &w[j * x.len()..(j + 1) * x.len()];
                let dot = row
                    .iter()
                    .zip(&x)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>() as f32;
                (dot + b_ih[j]) + b_hh[j]
            })
            .collect();
        let (mut hl, mut cl) = (vec![0f32; hid], vec![0f32; hid]);
        for k in 0..hid {
            let (i, g, o) = (
                sigmoid(gates[k]),
                tanh(gates[2 * hid + k]),
                sigmoid(gates[3 * hid + k]),
            );
            cl[k] = i * g;
            hl[k] = o * tanh(cl[k]);
        }
        hs.extend_from_slice(&hl);
        cs.extend_from_slice(&cl);
        x = hl;
    }
    let mut out = x;
    out.extend(hs);
    out.extend(cs);
    Ok(out)
}

#[cfg(test)]
mod tests;
