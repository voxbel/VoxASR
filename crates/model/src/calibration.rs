//! FP8 activation calibration at a release's first start: the windows the package's scales were
//! calibrated on, and the scales file a calibration writes to the cache.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use std::io::Write;

use serde::{Deserialize, Serialize};

use crate::release::weights::{ActivationScales, channel_scale};

/// The package's calibration.json, as tools/export/calibrate.py drew it with
/// seed 0: per lookahead, each sample's LibriSpeech utterance, set, encoding
/// and window. Nothing of the audio or the model.
const WINDOWS: &str = include_str!("calibration/windows.json");

/// tools/export/calibrate.py's FLEURS draw with seed 0, for a release with the
/// language prompt: per lookahead, each sample's FLEURS dev recording,
/// configuration, encoding and window.
const WINDOWS_FLEURS: &str = include_str!("calibration/windows-fleurs.json");

/// Which windows a release calibrates on: LibriSpeech dev's, or, for a
/// release with the language prompt, FLEURS dev's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    LibriSpeech,
    Fleurs,
}

impl Kind {
    /// A release's windows, by whether it has the language prompt.
    pub fn of(prompted: bool) -> Self {
        if prompted {
            Self::Fleurs
        } else {
            Self::LibriSpeech
        }
    }

    fn text(self) -> &'static str {
        match self {
            Self::LibriSpeech => WINDOWS,
            Self::Fleurs => WINDOWS_FLEURS,
        }
    }
}

/// One calibration sample: window `window` of a recording's stream.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    /// LibriSpeech's `<speaker>-<chapter>-<utterance>`, or FLEURS's file
    /// name (`10271331673746997728.wav`), which names one recording where a
    /// sentence id names up to three.
    pub id: String,
    /// LibriSpeech's set, or FLEURS's configuration.
    pub set: String,
    pub audio: Audio,
    pub window: usize,
}

/// How a sample's audio reaches the encoder: as recorded, or through 8 kHz
/// G.711 mu-law and the server's decode, as a telephone call would.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Audio {
    Linear16,
    Mulaw,
}

/// The provenance fields are held by the tests; the start reads the windows alone.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
struct List {
    sets: Vec<String>,
    encodings: Vec<String>,
    samples: usize,
    seed: u64,
    lookaheads: BTreeMap<String, Vec<Window>>,
}

fn list(kind: Kind) -> &'static List {
    static LISTS: [OnceLock<List>; 2] = [OnceLock::new(), OnceLock::new()];
    LISTS[kind as usize]
        .get_or_init(|| serde_json::from_str(kind.text()).expect("the windows list parses"))
}

/// `kind`'s samples at `lookahead_ms`, in the order they were drawn.
pub fn windows(kind: Kind, lookahead_ms: u32) -> Option<&'static [Window]> {
    list(kind)
        .lookaheads
        .get(&lookahead_ms.to_string())
        .map(Vec::as_slice)
}

/// Every recording some lookahead's samples of `kind` name, as (set, id).
pub fn utterances(kind: Kind) -> BTreeSet<(&'static str, &'static str)> {
    list(kind)
        .lookaheads
        .values()
        .flatten()
        .map(|w| (w.set.as_str(), w.id.as_str()))
        .collect()
}

/// The roles of a layer ModelOpt 0.47.0's concat elimination gives one
/// scale (graph_utils.get_concat_eliminated_tensors): the attention's input,
/// which Q reads, with its cache's concatenation with it, which K and V read.
pub const GROUPS: &[&[&str]] = &[&["att_in", "kv_in"]];

/// The attention core's roles, which a lookahead with no right context
/// leaves in fp16.
const CORE: [&str; 7] = ["q_u", "q_v", "k", "v", "p", "ac", "prob"];

/// Every layer's other roles; `out` but on the last layer.
const LAYER: [&str; 15] = [
    "ff1_in", "ff1_act", "ff1_half", "res1", "att_in", "kv_in", "ctx", "att_out", "res2", "pw1_in",
    "pw2_in", "res3", "ff2_in", "ff2_act", "ff2_half",
];

/// The activation scales the FP8 runtime file holds at the lookahead of
/// right context `right`, for an encoder of `layers` layers, as the package's.
pub fn roles(right: usize, layers: usize) -> BTreeSet<String> {
    let mut out: BTreeSet<String> = ["pre_out", "pos"]
        .iter()
        .map(|r| format!("r{right}.{r}"))
        .collect();
    for l in 0..layers {
        let core = if right > 0 { &CORE[..] } else { &[] };
        let last = if l + 1 < layers { &["out"][..] } else { &[] };
        for r in LAYER.iter().chain(core).chain(last) {
            out.insert(format!("r{right}.layers.{l}.{r}"));
        }
    }
    out
}

/// `maxima` at the lookahead of right context `right` as the FP8 file
/// takes them: its roles alone, refused where one is missing.
pub fn of_roles(
    mut maxima: BTreeMap<String, f32>,
    right: usize,
    layers: usize,
) -> Result<BTreeMap<String, f32>, String> {
    let want = roles(right, layers);
    maxima.retain(|k, _| want.contains(k));
    match want.iter().find(|r| !maxima.contains_key(*r)) {
        Some(r) => Err(format!("no maximum read for {r}")),
        None => Ok(maxima),
    }
}

/// The larger of two readings, a NaN in either kept, as the instrument's
/// kernels keep one: `f32::max` drops it, and `scales` must see it to refuse it.
pub fn larger(m: f32, a: f32) -> f32 {
    if m.is_nan() || a.is_nan() {
        f32::NAN
    } else {
        m.max(a)
    }
}

/// Each role's scale from its absolute maximum over a lookahead's samples,
/// under the same name, by ModelOpt 0.47.0's max calibration
/// (`--calibration_method max`, symmetric): ORT's symmetric INT8 scale of the
/// maximum, converted as ModelOpt converts an FP8 product's channel scale. A
/// role of one of `GROUPS` takes its group's largest maximum.
pub fn scales(maxima: &BTreeMap<String, f32>) -> Result<ActivationScales, String> {
    if let Some((role, m)) = maxima.iter().find(|(_, m)| !(m.is_finite() && **m >= 0.0)) {
        return Err(format!("{role}: a maximum of {m}"));
    }
    maxima
        .iter()
        .map(|(name, &m)| {
            let group = name.rsplit_once('.').and_then(|(layer, role)| {
                GROUPS
                    .iter()
                    .find(|g| g.contains(&role))
                    .map(|g| (layer, *g))
            });
            let m = match group {
                None => m,
                Some((layer, g)) => g.iter().try_fold(0.0f32, |top, member| {
                    let other = format!("{layer}.{member}");
                    maxima
                        .get(&other)
                        .map(|&o| top.max(o))
                        .ok_or_else(|| format!("{name}: no maximum for {other}, its group's"))
                })?,
            };
            Ok((name.clone(), channel_scale(m)))
        })
        .collect::<Result<_, String>>()
        .map(ActivationScales)
}

/// The rule `scales` follows, as a scales file names it.
pub const RULE: &str = "modelopt-0.47.0-max";

/// `<cache>/scales/<sha256>.json`, the scales of the release whose
/// `model.safetensors` has SHA-256 `sha256`.
pub fn scales_path(cache: &Path, sha256: &str) -> PathBuf {
    cache.join("scales").join(format!("{sha256}.json"))
}

/// A scales file's text: what it was calibrated from, then the scales.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    format: String,
    /// `model.safetensors`' SHA-256.
    model: String,
    /// The windows list's SHA-256.
    windows: String,
    rule: String,
    scales: BTreeMap<String, u16>,
}

const FORMAT: &str = "voxasr-scales/1";

fn windows_sha256(kind: Kind) -> String {
    ring::digest::digest(&ring::digest::SHA256, kind.text().as_bytes())
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The scales a calibration of `kind`'s windows list and this rule wrote for
/// the release `sha256` names, None with no file, or why a file is not taken.
pub fn read_scales(
    cache: &Path,
    sha256: &str,
    kind: Kind,
) -> Result<Option<ActivationScales>, String> {
    let path = scales_path(cache, sha256);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let not = |why: String| Err(format!("{}: {why}", path.display()));
    let f: File = match serde_json::from_slice(&bytes) {
        Ok(f) => f,
        Err(e) => return not(e.to_string()),
    };
    if f.format != FORMAT {
        return not(format!(
            "format {:?}, and this reader reads {FORMAT}",
            f.format
        ));
    }
    if f.model != sha256 {
        return not(format!("scales of another model, {}", f.model));
    }
    if f.windows != windows_sha256(kind) {
        return not(format!("calibrated on another windows list, {}", f.windows));
    }
    if f.rule != RULE {
        return not(format!(
            "calibrated by another rule, {}, not {RULE}",
            f.rule
        ));
    }
    if let Some(bad) = f.scales.keys().find(|k| !is_scale_name(k)) {
        return not(format!("{bad} is not a lookahead's scale"));
    }
    Ok(Some(ActivationScales(f.scales)))
}

/// `r<R>.<role>`.
fn is_scale_name(name: &str) -> bool {
    name.split_once('.').is_some_and(|(r, role)| {
        !role.is_empty()
            && r.len() > 1
            && r.starts_with('r')
            && r[1..].bytes().all(|b| b.is_ascii_digit())
    })
}

/// `scales` for the release `sha256` names, calibrated on `kind`'s windows,
/// written whole or not at all.
pub fn write_scales(
    cache: &Path,
    sha256: &str,
    kind: Kind,
    scales: &ActivationScales,
) -> std::io::Result<PathBuf> {
    let path = scales_path(cache, sha256);
    std::fs::create_dir_all(cache.join("scales"))?;
    let text = serde_json::to_vec_pretty(&File {
        format: FORMAT.to_owned(),
        model: sha256.to_owned(),
        windows: windows_sha256(kind),
        rule: RULE.to_owned(),
        scales: scales.0.clone(),
    })
    .expect("a map of numbers serialises");
    crate::release::cache::publish(&path, |f| f.write_all(&text))?;
    Ok(path)
}

#[cfg(test)]
mod tests;
