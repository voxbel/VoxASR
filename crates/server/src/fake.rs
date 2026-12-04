//! A package and backend for running the server without a model: the
//! engine's scripted backend emits one token per encoder frame with sound,
//! cycling through "hello world.", and nothing on silence.

use std::collections::BTreeMap;
use std::path::Path;

use sha2::{Digest, Sha256};
use voxasr_engine::backend::{BackendSpec, GroupSpec};
use voxasr_engine::fake::{Fake, Script};
use voxasr_model::{Package, PackageError};

/// The last before the blank is the piece the fake emits after an
/// utterance's audio, as the model emits end punctuation a few frames after
/// the audio it ends.
const PIECES: [&str; 5] = ["\u{2581}hello", "\u{2581}world", ".", "?", "<blk>"];
/// `write_splitting_package`'s: the fake cycles through them as through
/// `PIECES`, and "lo" continues the "hello" before it.
const SPLITTING: [&str; 5] = ["\u{2581}hello", "lo", "\u{2581}world", ".", "<blk>"];
/// `write_punctuation_first_package`'s: the fake's cycle opens with ".".
const PUNCTUATION_FIRST: [&str; 5] = [".", "\u{2581}hello", "\u{2581}world", "?", "<blk>"];
const N_MELS: usize = 16;
const N_FFT: usize = 512;
/// Lookahead, first, window, shift and encoder frames: NeMo's padded first
/// chunk at each lookahead, the prototype's export at 160 ms.
const LOOKAHEADS: [(u32, usize, usize, usize, usize); 4] = [
    (80, 8, 17, 8, 1),
    (160, 25, 25, 16, 2),
    (560, 56, 65, 56, 7),
    (1120, 112, 121, 112, 14),
];
const NOT_A_GRAPH: &[u8] = b"not a graph: the fake backend reads no model";

/// The fake backend's calibration audio: crates/audio's stepped tone
/// fixture as one utterance, `<dir>/synthetic/steps.flac`.
pub fn calibration_audio() -> Vec<crate::datasets::Wanted> {
    vec![crate::datasets::Wanted {
        set: "synthetic".into(),
        file: "steps.flac".into(),
        sha256: "c9587890f14d9445c700cb627e538c7ec528fcf0115646600649c6b34573c019".into(),
    }]
}

/// The fake backend's calibration windows at every lookahead: the stepped
/// tone's second window as linear16 and its first through G.711.
pub(crate) fn calibration_windows() -> Vec<voxasr_model::calibration::Window> {
    use voxasr_model::calibration::{Audio, Window};
    [(Audio::Linear16, 1), (Audio::Mulaw, 0)]
        .map(|(audio, window)| Window {
            id: "steps".into(),
            set: "synthetic".into(),
            audio,
            window,
        })
        .to_vec()
}

/// Writes the package into `dir`, which must exist.
pub fn write_package(dir: &Path) -> std::io::Result<()> {
    write_pieces(dir, &PIECES)
}

/// Writes into `dir`, which must exist, a package whose second piece
/// continues the first's word: at 80 ms, where the fake's first window of a
/// sound holds one token and blanks, an endpoint after that token ends an
/// utterance inside a word.
pub fn write_splitting_package(dir: &Path) -> std::io::Result<()> {
    write_pieces(dir, &SPLITTING)
}

/// Writes into `dir`, which must exist, a package whose fake opens each
/// stream, and so each file, with ".", which opens no utterance
/// (the engine's `Text::has_letter`).
pub fn write_punctuation_first_package(dir: &Path) -> std::io::Result<()> {
    write_pieces(dir, &PUNCTUATION_FIRST)
}

fn write_pieces(dir: &Path, pieces: &[&str]) -> std::io::Result<()> {
    let bins = N_FFT / 2 + 1;
    // Every mel band the mean of the power spectrum: sound is anything well
    // above digital silence.
    let filterbank: Vec<u8> = std::iter::repeat_n(1.0f32 / bins as f32, N_MELS * bins)
        .flat_map(f32::to_le_bytes)
        .collect();
    let lookaheads: Vec<_> = LOOKAHEADS
        .iter()
        .map(|&(ms, first, window, shift, frames)| {
            serde_json::json!({
                "lookahead_ms": ms, "right": frames - 1,
                "framing": {"first": first, "window": window, "shift": shift, "frames": frames},
                "encoder": format!("fake-encoder-{ms}.onnx"), "greedy": format!("fake-greedy-{ms}.onnx")
            })
        })
        .collect();
    let meta = serde_json::json!({
        "features": {"n_fft": N_FFT, "win_length": 400, "hop_length": 160, "n_mels": N_MELS,
                     "preemph": 0.97, "log_guard": 5.960_464_5e-8},
        "encoder": {"cache_last_channel": [1, 1, 1], "cache_last_time": [1, 1, 1]},
        "decoder": {"blank": pieces.len() - 1, "symbols": 1, "pred_hidden": 1, "pred_layers": 1, "enc_dim": 1},
        "punctuation": [".", "?"],
        "lookaheads": lookaheads,
    });
    let tokens: String = pieces
        .iter()
        .enumerate()
        .map(|(i, p)| format!("{p} {i}\n"))
        .collect();
    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::from([
        ("meta.json".into(), serde_json::to_vec_pretty(&meta)?),
        ("tokens.txt".into(), tokens.into_bytes()),
        ("mel_fb.bin".into(), filterbank),
        (
            "init_state.bin".into(),
            [0.0f32; 3].iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
    ]);
    for (ms, ..) in LOOKAHEADS {
        for graph in ["encoder", "greedy"] {
            files.insert(format!("fake-{graph}-{ms}.onnx"), NOT_A_GRAPH.to_vec());
        }
    }
    for (name, bytes) in &files {
        std::fs::write(dir.join(name), bytes)?;
    }
    // It stands for a calibrated package, whose own precision is FP8.
    let manifest = serde_json::json!({"format": 1, "model": "voxasr-fake", "licence": "none", "precision": "fp8"});
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    seal(dir)
}

/// Lists every file in `dir`, a package, in its manifest with its size and
/// SHA-256, the manifest's other fields as they were.
pub fn seal(dir: &Path) -> std::io::Result<()> {
    let path = dir.join("manifest.json");
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let mut listed = serde_json::Map::new();
    let mut names: Vec<_> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_, _>>()?;
    names.sort();
    for name in names.into_iter().filter(|n| n != "manifest.json") {
        let bytes = std::fs::read(dir.join(&name))?;
        let sha256: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        listed.insert(
            name,
            serde_json::json!({"bytes": bytes.len(), "sha256": sha256}),
        );
    }
    manifest["files"] = listed.into();
    std::fs::write(path, serde_json::to_vec_pretty(&manifest)?)
}

/// The package files the fake opens for `lookaheads` (every one when none):
/// each one's graphs, as a backend opens its own.
pub fn files(package: &Package, lookaheads: &[u32]) -> Vec<String> {
    package
        .meta
        .lookaheads
        .iter()
        .filter(|l| lookaheads.is_empty() || lookaheads.contains(&l.lookahead_ms))
        .flat_map(|l| [l.encoder.clone(), l.greedy.clone()])
        .collect()
}

/// The scripted backend for `package`'s chosen lookaheads.
pub fn backend(
    package: &Package,
    rows: usize,
    max_span: usize,
    lookaheads: &[u32],
) -> Result<Fake, PackageError> {
    // It reads its graphs, as a backend does, through the paths its start checked.
    for name in files(package, lookaheads) {
        let path = package.path(&name)?;
        std::fs::read(&path).map_err(|source| PackageError::Io { path, source })?;
    }
    Ok(scripted(&package.model(), rows, max_span, lookaheads))
}

/// The scripted backend for a start's model: a package's as `backend`
/// gives it, a release's once its runtime file maps, as the cuda backend's.
pub(crate) fn served(
    loaded: &crate::Loaded,
    rows: usize,
    max_span: usize,
    lookaheads: &[u32],
) -> Result<Fake, PackageError> {
    match &loaded.from {
        crate::Origin::Package(package) => backend(package, rows, max_span, lookaheads),
        crate::Origin::Release(file) => {
            voxasr_model::runtime::Runtime::open(file).map_err(|e| PackageError::Io {
                path: file.clone(),
                source: std::io::Error::other(e.to_string()),
            })?;
            Ok(scripted(&loaded.model, rows, max_span, lookaheads))
        }
    }
}

pub(crate) fn scripted(
    model: &voxasr_model::Model,
    rows: usize,
    max_span: usize,
    lookaheads: &[u32],
) -> Fake {
    let d = &model.decoder;
    let spec = BackendSpec {
        rows,
        max_span,
        by_index: false,
        n_mels: model.features.n_mels,
        blank: d.blank,
        symbols: d.symbols,
        prompts: model.prompt.as_ref().map_or(0, |p| p.count),
        groups: model
            .lookaheads
            .iter()
            .filter(|l| lookaheads.is_empty() || lookaheads.contains(&l.lookahead_ms))
            .map(|l| GroupSpec {
                lookahead_ms: l.lookahead_ms,
                framing: l.framing(),
                max_step_rows: None,
            })
            .collect(),
    };
    let script = match prompt_tokens(model) {
        Some(t) => Script::PromptedAs(t),
        // The fake package's last piece before the blank trails each sound.
        None => Script::Trailing {
            tokens: (0..d.blank - 1).collect(),
            trail: d.blank - 1,
            after: 2,
        },
    };
    Fake::new(spec, script)
}

/// For a release with language prompts, the token the scripted backend
/// emits at each prompt: a piece with a letter, not a tag, that the prompt
/// picks, so a stream's text shows its prompt.
fn prompt_tokens(model: &voxasr_model::Model) -> Option<Vec<i32>> {
    let p = model.prompt.as_ref()?;
    let letters: Vec<i32> = (0..model.decoder.blank)
        .filter(|&t| {
            !model.tags.iter().any(|(id, _)| *id == t as usize)
                && model.pieces[t as usize].chars().any(char::is_alphanumeric)
        })
        .collect();
    Some((0..p.count).map(|i| letters[i % letters.len()]).collect())
}

/// The piece the scripted backend emits for a stream at `prompt` on
/// `model`, a release with language prompts.
pub fn prompted_piece(model: &voxasr_model::Model, prompt: u32) -> String {
    let t = prompt_tokens(model).expect("the model has no language prompts");
    model.pieces[t[prompt as usize] as usize].clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fake_package_opens() {
        let dir = tempfile::tempdir().unwrap();
        write_package(dir.path()).unwrap();
        let p = Package::open(dir.path()).unwrap();
        assert_eq!(p.pieces, PIECES);
        assert_eq!(p.text().segment(&[0, 1, 2, 0]), "hello world. hello");
        let ms: Vec<u32> = p.meta.lookaheads.iter().map(|l| l.lookahead_ms).collect();
        assert_eq!(ms, [80, 160, 560, 1120]);
    }
}

/// The turn models' warm-up as the server runs it, recorded: each call's model and batch sizes, in order. A held
/// one waits in its first call until released, so a test can look at the server while it warms; a failing one
/// fails its model's call.
#[derive(Clone, Default)]
pub struct Warming(std::sync::Arc<WarmingState>);

#[derive(Default)]
struct WarmingState {
    calls: std::sync::Mutex<Vec<(&'static str, Vec<usize>)>>,
    /// Held, started, released.
    gate: std::sync::Mutex<(bool, bool, bool)>,
    moved: std::sync::Condvar,
    failing: Option<&'static str>,
}

impl Warming {
    pub fn held() -> Self {
        let w = Self::default();
        w.0.gate.lock().unwrap().0 = true;
        w
    }

    /// `model`'s warm-up fails: "scorer" or "detector".
    pub fn failing(model: &'static str) -> Self {
        Self(std::sync::Arc::new(WarmingState {
            failing: Some(model),
            ..WarmingState::default()
        }))
    }

    /// Whether a warm-up call has begun, waiting up to `timeout`.
    pub fn started(&self, timeout: std::time::Duration) -> bool {
        let gate = self.0.gate.lock().unwrap();
        let (gate, _) = self
            .0
            .moved
            .wait_timeout_while(gate, timeout, |g| !g.1)
            .unwrap();
        gate.1
    }

    pub fn release(&self) {
        self.0.gate.lock().unwrap().2 = true;
        self.0.moved.notify_all();
    }

    pub fn calls(&self) -> Vec<(&'static str, Vec<usize>)> {
        self.0.calls.lock().unwrap().clone()
    }

    pub fn record(&self, what: &'static str, sizes: &[usize]) {
        self.0.calls.lock().unwrap().push((what, sizes.to_vec()));
    }

    fn warm(&self, model: &'static str, sizes: &[usize]) -> Result<(), String> {
        let mut gate = self.0.gate.lock().unwrap();
        gate.1 = true;
        self.0.moved.notify_all();
        if gate.0 {
            let timeout = std::time::Duration::from_secs(30);
            gate = self
                .0
                .moved
                .wait_timeout_while(gate, timeout, |g| !g.2)
                .unwrap()
                .0;
        }
        drop(gate);
        self.record(model, sizes);
        match self.0.failing {
            Some(m) if m == model => Err(format!("the scripted {model} failed")),
            _ => Ok(()),
        }
    }
}

impl PartialEq for Warming {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Warming {}

impl std::fmt::Debug for Warming {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Warming").field(&self.calls()).finish()
    }
}

/// No turn is over; its warm-up recorded.
pub struct ScriptedScorer(pub Warming);

impl voxasr_engine::scorer::Scorer for ScriptedScorer {
    fn score(&mut self, asked: &[voxasr_engine::scorer::Ask]) -> Vec<f32> {
        vec![0.0; asked.len()]
    }

    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        self.0.warm("scorer", sizes)
    }
}

/// Hears no speech; its warm-up recorded.
pub struct ScriptedVad(pub Warming);

impl voxasr_engine::voice::Vad for ScriptedVad {
    fn speech(&mut self, frames: &[voxasr_engine::voice::Frame]) -> Vec<f32> {
        vec![0.0; frames.len()]
    }

    fn forget(&mut self, _: &[u64]) {}

    fn warm(&mut self, sizes: &[usize]) -> Result<(), String> {
        self.0.warm("detector", sizes)
    }
}
