//! The model package: a directory with a manifest of every file's
//! size and SHA-256, the model's metadata, tokens, filterbank, starting
//! state, graphs and, where it has one, the runtime file. Opening a package
//! checks the files it reads itself before reading them, and every file the
//! metadata names must be listed. A backend's own files are checked when its
//! start names them (`Package::check`), and a file's path is given only once
//! it is checked, so a backend that opens a file it did not name fails.

pub mod calibration;
pub mod onnx;
pub mod release;
pub mod runtime;
#[cfg(any(test, feature = "fake"))]
pub mod synthetic;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Deserialize;
use voxasr_engine::features;
use voxasr_engine::framing::{Framing, FramingError};
use voxasr_engine::text::{PunctuationError, Text};

/// The package format this loader reads.
pub const FORMAT: u32 = 1;

pub const MANIFEST: &str = "manifest.json";
pub const META: &str = "meta.json";
pub const TOKENS: &str = "tokens.txt";
pub const FILTERBANK: &str = "mel_fb.bin";
pub const INIT_STATE: &str = "init_state.bin";

/// The files opening a package reads, and so checks.
pub const READ_AT_OPEN: [&str; 4] = [META, TOKENS, FILTERBANK, INIT_STATE];

/// An encoder precision a package is exported for: FP8 from its calibrated FP8 graphs, fp16 from its
/// fp32 ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    Fp8,
    Fp16,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Fp16 => "fp16",
        }
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: u32,
    /// The model the package was built from, as `owner/name@revision`.
    pub model: String,
    pub licence: String,
    /// The precision the package runs under `--precision auto`,
    /// where its manifest names one.
    #[serde(default)]
    pub precision: Option<Precision>,
    /// Where files not built from `model` came from, by path.
    #[serde(default)]
    pub sources: BTreeMap<String, String>,
    /// Every file but the manifest, by its path in the package.
    pub files: BTreeMap<String, Entry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub bytes: u64,
    /// Lowercase hex.
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Meta {
    pub features: Features,
    pub encoder: Encoder,
    pub decoder: Decoder,
    /// The tokenizer's punctuation less the apostrophe, one character each.
    pub punctuation: Vec<String>,
    pub lookaheads: Vec<Lookahead>,
    /// Every parameter our own runtime reads, a file a precision, where the
    /// package has them (`runtime`'s rule).
    #[serde(default, deserialize_with = "runtime_files")]
    pub runtime: BTreeMap<Precision, String>,
}

impl Meta {
    /// Each lookahead's framing, in the package's order.
    pub fn framed(&self) -> Vec<Framed> {
        self.lookaheads
            .iter()
            .map(|l| Framed {
                lookahead_ms: l.lookahead_ms,
                right: l.right,
                framing: l.framing,
            })
            .collect()
    }
}

/// meta.json's `runtime`: a file a precision, or one name, which packages
/// exported before the fp16 file give their FP8 file.
fn runtime_files<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<Precision, String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Files {
        One(String),
        ByPrecision(BTreeMap<Precision, String>),
    }
    Ok(match Files::deserialize(d)? {
        Files::One(name) => BTreeMap::from([(Precision::Fp8, name)]),
        Files::ByPrecision(files) => files,
    })
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Features {
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub preemph: f32,
    pub log_guard: f32,
}

/// The shapes of one stream's encoder caches, the same at every lookahead.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Encoder {
    /// Layers, left context frames, model width.
    pub cache_last_channel: [usize; 3],
    /// Layers, model width, convolution cache frames.
    pub cache_last_time: [usize; 3],
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decoder {
    pub blank: i32,
    /// The most tokens greedy decoding emits per encoder frame.
    pub symbols: usize,
    pub pred_hidden: usize,
    pub pred_layers: usize,
    /// The encoder's output width.
    pub enc_dim: usize,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lookahead {
    pub lookahead_ms: u32,
    /// The encoder's right attention context, in encoder frames.
    pub right: usize,
    pub framing: FramingSpec,
    pub encoder: String,
    /// The encoder quantised to FP8, where the package has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder_fp8: Option<String>,
    /// `encoder` with its state inputs and outputs in fp16, for the TensorRT
    /// path since removed, where the package has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder_s16: Option<String>,
    /// `encoder_fp8` with its state in fp16, where the package has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoder_fp8_s16: Option<String>,
    /// Greedy decoding unrolled over this lookahead's encoder frames per window.
    pub greedy: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FramingSpec {
    pub first: usize,
    pub window: usize,
    pub shift: usize,
    pub frames: usize,
}

/// What the engine and the cuda backend take from a model, from a package
/// or a model maker's release.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub features: Features,
    pub encoder: Encoder,
    pub decoder: Decoder,
    /// One character each, the apostrophe never among them.
    pub punctuation: Vec<String>,
    /// In the order a package lists them.
    pub lookaheads: Vec<Framed>,
    /// A release's `default_num_lookahead_tokens`, framed; None for a package.
    pub default_lookahead_ms: Option<u32>,
    /// Token id to piece, the blank last.
    pub pieces: Vec<String>,
    /// `[n_mels, n_fft / 2 + 1]`.
    pub filterbank: Vec<f32>,
    /// A new stream's prediction network state: g, then h, then c.
    pub init_state: Vec<f32>,
    /// A release's language prompts; None
    /// for a package and the English release.
    pub prompt: Option<voxasr_engine::prompts::Prompts>,
    /// The language tags, by token id with their locales (`release::is_tag`'s form).
    pub tags: Vec<(usize, String)>,
}

/// A lookahead's framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Framed {
    pub lookahead_ms: u32,
    /// The encoder's right attention context, in encoder frames.
    pub right: usize,
    pub framing: FramingSpec,
}

impl Framed {
    /// Checked when the package or release was read.
    pub fn framing(&self) -> Framing {
        let s = self.framing;
        Framing::new(s.first, s.window, s.shift, s.frames).expect("checked when read")
    }
}

impl Model {
    pub fn features(&self) -> features::Config {
        let f = &self.features;
        features::Config {
            n_fft: f.n_fft,
            win_length: f.win_length,
            hop_length: f.hop_length,
            n_mels: f.n_mels,
            preemph: f.preemph,
            log_guard: f.log_guard,
        }
    }

    pub fn text(&self) -> Text {
        Text::new(self.pieces.clone(), &self.punctuation)
            .expect("checked when read")
            .with_tags(&self.tags)
    }

    pub fn lookahead(&self, lookahead_ms: u32) -> Option<&Framed> {
        self.lookaheads
            .iter()
            .find(|l| l.lookahead_ms == lookahead_ms)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PackageError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{file}: {source}")]
    Json {
        file: &'static str,
        source: serde_json::Error,
    },
    #[error("package format {got}, and this loader reads {FORMAT}")]
    Format { got: u32 },
    #[error("{0} is named but not in the manifest")]
    Unlisted(String),
    #[error("{0} is not a path inside the package")]
    Outside(String),
    #[error("{0} is in the package directory but not in the manifest")]
    Unknown(String),
    #[error("{file} has {got} bytes, the manifest says {want}")]
    Size { file: String, got: u64, want: u64 },
    #[error("{file} does not match its SHA-256 in the manifest")]
    Hash { file: String },
    #[error("{0} is opened but was not checked at start")]
    Unchecked(String),
    #[error("tokens.txt line {line}: {why}")]
    Tokens { line: usize, why: String },
    #[error("{file} has {got} floats, {want} expected")]
    Floats {
        file: &'static str,
        got: usize,
        want: usize,
    },
    #[error("the blank, {blank}, is not the last of {tokens} tokens")]
    Blank { blank: i32, tokens: usize },
    #[error("{0} ms is listed twice")]
    Twice(u32),
    #[error("no lookahead is listed")]
    NoLookahead,
    #[error("the {lookahead_ms} ms framing: {source}")]
    Framing {
        lookahead_ms: u32,
        source: FramingError,
    },
    #[error(transparent)]
    Punctuation(#[from] PunctuationError),
    #[error(transparent)]
    Runtime(#[from] runtime::RuntimeError),
}

/// An opened, checked package.
#[derive(Debug, Clone)]
pub struct Package {
    dir: PathBuf,
    pub manifest: Manifest,
    pub meta: Meta,
    /// Token id to SentencePiece piece, the blank last.
    pub pieces: Vec<String>,
    /// `[n_mels, n_fft / 2 + 1]`.
    pub filterbank: Vec<f32>,
    /// A new stream's prediction network state: g, then h, then c.
    pub init_state: Vec<f32>,
    /// The listed files checked since open, READ_AT_OPEN's among them.
    checked: BTreeSet<String>,
}

impl Package {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PackageError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest: Manifest = json(&dir, MANIFEST)?;
        if manifest.format != FORMAT {
            return Err(PackageError::Format {
                got: manifest.format,
            });
        }
        unknown(&dir, Path::new(""), &manifest)?;
        for name in manifest.files.keys() {
            inside(name).ok_or_else(|| PackageError::Outside(name.clone()))?;
        }
        let checked = check_files(&dir, &manifest, READ_AT_OPEN)?;
        let listed = |name: &str| -> Result<(), PackageError> {
            if manifest.files.contains_key(name) {
                Ok(())
            } else {
                Err(PackageError::Unlisted(name.to_owned()))
            }
        };
        listed(META)?;
        let meta: Meta = json(&dir, META)?;
        for name in [TOKENS, FILTERBANK, INIT_STATE]
            .into_iter()
            .chain(meta.runtime.values().map(String::as_str))
        {
            listed(name)?;
        }
        for l in &meta.lookaheads {
            listed(&l.encoder)?;
            listed(&l.greedy)?;
            for graph in [&l.encoder_fp8, &l.encoder_s16, &l.encoder_fp8_s16]
                .into_iter()
                .flatten()
            {
                listed(graph)?;
            }
        }
        validate(&meta)?;
        let pieces = tokens(&read(&dir, TOKENS)?)?;
        let tokens = pieces.len();
        if usize::try_from(meta.decoder.blank).ok() != tokens.checked_sub(1) {
            return Err(PackageError::Blank {
                blank: meta.decoder.blank,
                tokens,
            });
        }
        let f = &meta.features;
        let filterbank = floats(
            &read(&dir, FILTERBANK)?,
            FILTERBANK,
            f.n_mels * (f.n_fft / 2 + 1),
        )?;
        let d = &meta.decoder;
        let init_state = floats(
            &read(&dir, INIT_STATE)?,
            INIT_STATE,
            d.pred_hidden * (1 + 2 * d.pred_layers),
        )?;
        Text::new(pieces.clone(), &meta.punctuation)?;
        Ok(Self {
            dir,
            manifest,
            meta,
            pieces,
            filterbank,
            init_state,
            checked,
        })
    }

    /// The model this package gives.
    pub fn model(&self) -> Model {
        let m = &self.meta;
        Model {
            features: m.features.clone(),
            encoder: m.encoder.clone(),
            decoder: m.decoder.clone(),
            punctuation: m.punctuation.clone(),
            lookaheads: m.framed(),
            default_lookahead_ms: None,
            pieces: self.pieces.clone(),
            filterbank: self.filterbank.clone(),
            init_state: self.init_state.clone(),
            prompt: None,
            tags: Vec::new(),
        }
    }

    /// `precision`'s runtime file, where the package has one.
    pub fn runtime_file(&self, precision: Precision) -> Option<&str> {
        self.meta.runtime.get(&precision).map(String::as_str)
    }

    /// `precision`'s runtime file, mapped, where the package has one.
    pub fn runtime(&self, precision: Precision) -> Result<Option<runtime::Runtime>, PackageError> {
        Ok(match self.runtime_file(precision) {
            Some(name) => Some(runtime::Runtime::open(self.path(name)?)?),
            None => None,
        })
    }

    /// Checks the listed files `names` against the manifest's sizes and
    /// hashes, several at once; their paths are given from then on. Of
    /// several failures, the first by name. A start checks the files it
    /// will read, and only those: nothing it does depends on a file it does
    /// not read.
    pub fn check<'a>(
        &mut self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), PackageError> {
        let checked = check_files(&self.dir, &self.manifest, names)?;
        self.checked.extend(checked);
        Ok(())
    }

    /// A file's path: the manifest's, or a listed file checked since open.
    pub fn path(&self, name: &str) -> Result<PathBuf, PackageError> {
        if name == MANIFEST || self.checked.contains(name) {
            Ok(self.dir.join(name))
        } else {
            Err(PackageError::Unchecked(name.to_owned()))
        }
    }

    pub fn features(&self) -> features::Config {
        let f = &self.meta.features;
        features::Config {
            n_fft: f.n_fft,
            win_length: f.win_length,
            hop_length: f.hop_length,
            n_mels: f.n_mels,
            preemph: f.preemph,
            log_guard: f.log_guard,
        }
    }

    pub fn text(&self) -> Text {
        Text::new(self.pieces.clone(), &self.meta.punctuation).expect("checked at open")
    }

    pub fn framing(&self, l: &Lookahead) -> Framing {
        let s = l.framing;
        Framing::new(s.first, s.window, s.shift, s.frames).expect("checked at open")
    }

    pub fn lookahead(&self, lookahead_ms: u32) -> Option<&Lookahead> {
        self.meta
            .lookaheads
            .iter()
            .find(|l| l.lookahead_ms == lookahead_ms)
    }
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, PackageError> {
    let path = dir.join(name);
    std::fs::read(&path).map_err(|source| PackageError::Io { path, source })
}

fn json<T: serde::de::DeserializeOwned>(dir: &Path, file: &'static str) -> Result<T, PackageError> {
    serde_json::from_slice(&read(dir, file)?).map_err(|source| PackageError::Json { file, source })
}

/// Every file under `dir` is the manifest itself or listed in it. A graph
/// opens its external weights by a path inside the package, so a file nobody
/// hashed must not be there to be opened.
fn unknown(dir: &Path, sub: &Path, manifest: &Manifest) -> Result<(), PackageError> {
    let at = dir.join(sub);
    let io = |source| PackageError::Io {
        path: at.clone(),
        source,
    };
    let mut entries = std::fs::read_dir(&at)
        .map_err(io)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(io)?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let relative = sub.join(e.file_name());
        let kind = e.file_type().map_err(io)?;
        if kind.is_dir() {
            unknown(dir, &relative, manifest)?;
            continue;
        }
        let name = relative
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        if name != MANIFEST && !manifest.files.contains_key(&name) {
            return Err(PackageError::Unknown(name));
        }
    }
    Ok(())
}

/// A listed name as a path inside the package, or `None` for one that is
/// absolute or steps out through `..`.
pub fn inside(name: &str) -> Option<&Path> {
    let relative = Path::new(name);
    let normal = relative
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)));
    (normal && !name.is_empty() && !relative.is_absolute()).then_some(relative)
}

/// Checks the listed files `names`, a thread a file up to the CPUs; the
/// names checked, or the first failure by name.
fn check_files<'a>(
    dir: &Path,
    manifest: &Manifest,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<BTreeSet<String>, PackageError> {
    let names: BTreeSet<&str> = names.into_iter().collect();
    let mut jobs = Vec::with_capacity(names.len());
    for &name in &names {
        let entry = manifest
            .files
            .get(name)
            .ok_or_else(|| PackageError::Unlisted(name.to_owned()))?;
        jobs.push((name, entry));
    }
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(jobs.len());
    let next = AtomicUsize::new(0);
    let mut results: Vec<Option<Result<(), PackageError>>> =
        (0..jobs.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(name, entry)) = jobs.get(i) else {
                            break;
                        };
                        done.push((i, check(dir, name, entry)));
                    }
                    done
                })
            })
            .collect();
        for w in workers {
            for (i, r) in w.join().expect("a check thread panicked") {
                results[i] = Some(r);
            }
        }
    });
    for r in results {
        r.expect("every file checked")?;
    }
    Ok(names.into_iter().map(str::to_owned).collect())
}

/// The file is where the manifest says, of its size and hash.
fn check(dir: &Path, name: &str, entry: &Entry) -> Result<(), PackageError> {
    let relative = inside(name).ok_or_else(|| PackageError::Outside(name.to_owned()))?;
    let path = dir.join(relative);
    let io = |source| PackageError::Io {
        path: path.clone(),
        source,
    };
    let mut file = File::open(&path).map_err(io)?;
    let got = file.metadata().map_err(io)?.len();
    if got != entry.bytes {
        return Err(PackageError::Size {
            file: name.to_owned(),
            got,
            want: entry.bytes,
        });
    }
    let mut hasher = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(io)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest: String = hasher
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if digest != entry.sha256 {
        return Err(PackageError::Hash {
            file: name.to_owned(),
        });
    }
    Ok(())
}

fn validate(meta: &Meta) -> Result<(), PackageError> {
    if meta.lookaheads.is_empty() {
        return Err(PackageError::NoLookahead);
    }
    for (i, l) in meta.lookaheads.iter().enumerate() {
        if meta.lookaheads[..i]
            .iter()
            .any(|o| o.lookahead_ms == l.lookahead_ms)
        {
            return Err(PackageError::Twice(l.lookahead_ms));
        }
        let s = l.framing;
        Framing::new(s.first, s.window, s.shift, s.frames).map_err(|source| {
            PackageError::Framing {
                lookahead_ms: l.lookahead_ms,
                source,
            }
        })?;
    }
    Ok(())
}

/// `tokens.txt`: one `piece id` a line, ids from 0 in order. A piece may
/// hold spaces; the id is after the last.
fn tokens(bytes: &[u8]) -> Result<Vec<String>, PackageError> {
    let text = std::str::from_utf8(bytes).map_err(|e| PackageError::Tokens {
        line: 0,
        why: e.to_string(),
    })?;
    let mut pieces = Vec::new();
    for (k, line) in text.lines().enumerate() {
        let bad = |why: &str| PackageError::Tokens {
            line: k + 1,
            why: why.to_owned(),
        };
        let (piece, id) = line.rsplit_once(' ').ok_or_else(|| bad("no id"))?;
        let id: usize = id.parse().map_err(|_| bad("the id is not a number"))?;
        if id != pieces.len() {
            return Err(bad("ids out of order"));
        }
        pieces.push(piece.to_owned());
    }
    Ok(pieces)
}

fn floats(bytes: &[u8], file: &'static str, want: usize) -> Result<Vec<f32>, PackageError> {
    if bytes.len() != want * 4 {
        return Err(PackageError::Floats {
            file,
            got: bytes.len() / 4,
            want,
        });
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[cfg(test)]
mod tests;
