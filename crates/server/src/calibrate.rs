//! FP8 calibration at a release's first start:
//! the audio, the backend's maxima on it, the scales from them by the rule,
//! and the scales file a later start takes.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use voxasr_audio::Encoding;
use voxasr_engine::backend::{Backend, BackendError, BackendSpec, Instrumented, Readings};
use voxasr_engine::clock::{Clock, ManualClock};
use voxasr_engine::engine::{Config, Engine, Event, Input, StreamConfig};
use voxasr_engine::layout::Run;
use voxasr_model::Model;
use voxasr_model::calibration::{self, Window};
use voxasr_model::release::weights::ActivationScales;

use crate::datasets::{self, Archive, Wanted};
use crate::fetch::Fetcher;

/// Where a start's FP8 scales came from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Scales {
    /// The table in the code.
    Table,
    /// A scales file an earlier calibration wrote.
    Cache(PathBuf),
    /// This start's calibration, written to `file`.
    Calibrated { file: PathBuf, seconds: f64 },
}

impl Scales {
    /// As the start log gives it.
    pub(crate) fn shown(&self) -> String {
        match self {
            Self::Table => "the table in the code".into(),
            Self::Cache(file) => file.display().to_string(),
            Self::Calibrated { file, seconds } => {
                format!("calibrated in {seconds:.1} s, {}", file.display())
            }
        }
    }
}

/// The audio a backend calibrates on, and where it comes from when missing.
pub(crate) struct Audio {
    /// Whose windows: the scales file names the list it was calibrated on.
    pub(crate) kind: calibration::Kind,
    /// A directory that must hold every file (the image's), or None for
    /// `<cache>/datasets`, fetched into from `archives` where it lacks any.
    pub(crate) given: Option<PathBuf>,
    pub(crate) wanted: Vec<Wanted>,
    pub(crate) archives: Vec<Archive>,
}

impl Audio {
    /// The directory holding every wanted file, fetched into if need be.
    pub(crate) fn dir(&self, cache: &Path, stop: &AtomicBool) -> Result<PathBuf, String> {
        let dir = self.given.clone().unwrap_or_else(|| cache.join("datasets"));
        let lacking = |dir: &Path| {
            self.wanted
                .iter()
                .filter(|w| !datasets::present(dir, std::slice::from_ref(*w)))
                .count()
        };
        let lacks = lacking(&dir);
        if lacks == 0 {
            return Ok(dir);
        }
        if self.given.is_some() || self.archives.is_empty() {
            return Err(format!(
                "calibration audio: {} lacks {lacks} of its {} files",
                dir.display(),
                self.wanted.len()
            ));
        }
        let fetcher = Fetcher::native_with(datasets::TIMEOUTS).map_err(|e| e.to_string())?;
        datasets::fetch(&fetcher, &self.archives, &self.wanted, &dir, stop)
            .map_err(|e| e.to_string())?;
        Ok(dir)
    }
}

/// Each role's maximum over the windows, and over each encoding's alone.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Maxima {
    pub(crate) all: BTreeMap<String, f32>,
    pub(crate) by_audio: BTreeMap<&'static str, BTreeMap<String, f32>>,
}

fn fold_into(into: &mut BTreeMap<String, f32>, from: &BTreeMap<String, f32>) {
    for (role, &m) in from {
        let e = into.entry(role.clone()).or_insert(0.0);
        *e = calibration::larger(*e, m);
    }
}

impl Maxima {
    pub(crate) fn merge(&mut self, other: Maxima) {
        fold_into(&mut self.all, &other.all);
        for (audio, m) in other.by_audio {
            fold_into(self.by_audio.entry(audio).or_default(), &m);
        }
    }
}

/// An encoding as a maxima file names it.
fn audio_name(a: calibration::Audio) -> &'static str {
    match a {
        calibration::Audio::Linear16 => "linear16",
        calibration::Audio::Mulaw => "mulaw",
    }
}

/// Each role's maximum on the calibration audio in a directory, by a
/// backend; or why it could not.
pub(crate) type Reader<'a> = Box<dyn FnOnce(&Path, &AtomicBool) -> Result<Maxima, String> + 'a>;

/// The release `sha256` names' scales: a scales file's, else a calibration's
/// on `audio` by `maxima`, written to the cache. Err says why there are none.
pub(crate) fn scales(
    cache: &Path,
    sha256: &str,
    audio: &Audio,
    maxima: Reader<'_>,
    stop: &AtomicBool,
    keep: Option<&Path>,
) -> Result<(ActivationScales, Scales), String> {
    match calibration::read_scales(cache, sha256, audio.kind) {
        Ok(Some(s)) => {
            return Ok((s, Scales::Cache(calibration::scales_path(cache, sha256))));
        }
        Ok(None) => {}
        Err(why) => tracing::warn!(why, "cached FP8 scales not taken; calibrating again"),
    }
    let t0 = Instant::now();
    let dir = audio.dir(cache, stop)?;
    tracing::info!(audio = %dir.display(), files = audio.wanted.len(), "calibrating FP8 scales");
    let maxima = maxima(&dir, stop)?;
    if let Some(path) = keep {
        // Each role's maximum as its float32 bits, and each encoding's beside it
        // (<file>.<encoding>.json), for the path check on a GPU machine.
        let write = |path: &Path, m: &BTreeMap<String, f32>| {
            let bits: BTreeMap<&String, u32> = m.iter().map(|(k, v)| (k, v.to_bits())).collect();
            std::fs::write(
                path,
                serde_json::to_vec_pretty(&bits).expect("a map of numbers"),
            )
            .map_err(|e| format!("{}: {e}", path.display()))
        };
        write(path, &maxima.all)?;
        for (audio, m) in &maxima.by_audio {
            write(&path.with_extension(format!("{audio}.json")), m)?;
        }
    }
    let scales = calibration::scales(&maxima.all)?;
    let file = calibration::write_scales(cache, sha256, audio.kind, &scales)
        .map_err(|e| format!("{}: {e}", calibration::scales_path(cache, sha256).display()))?;
    let seconds = t0.elapsed().as_secs_f64();
    tracing::info!(file = %file.display(), seconds, roles = scales.0.len(), "FP8 scales calibrated");
    Ok((scales, Scales::Calibrated { file, seconds }))
}

/// `inner`, each step's readings kept for the driver.
struct Recording<B> {
    inner: B,
    steps: Arc<Mutex<Vec<Readings>>>,
}

impl<B: Instrumented> Backend for Recording<B> {
    fn spec(&self) -> &BackendSpec {
        self.inner.spec()
    }

    fn step(
        &mut self,
        group: usize,
        runs: &[Run],
        prompts: &[u32],
        features: &[f32],
        tokens: &mut [i32],
    ) -> Result<(), BackendError> {
        self.inner.step(group, runs, prompts, features, tokens)?;
        self.steps.lock().unwrap().push(self.inner.readings());
        Ok(())
    }
}

/// The 16 kHz samples the server takes for `w`'s recording in `dir`: its
/// FLAC, or its float WAV rounded to 16 bits, as linear16, or through 8 kHz G.711 mu-law by the downsampler and
/// the encoder, each through the server's own decode.
pub(crate) fn utterance(dir: &Path, w: &Window) -> Result<Vec<f32>, String> {
    let fleurs = w.id.ends_with(".wav");
    let path = match fleurs {
        true => dir.join(&w.set).join(&w.id),
        false => dir.join(&w.set).join(format!("{}.flac", w.id)),
    };
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pcm = match fleurs {
        // FLEURS's float samples as a client sends them: 16-bit, rounded to
        // nearest and clipped.
        true => voxasr_audio::file::float32(&bytes)
            .map(|x| {
                x.iter()
                    .map(|&v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
                    .collect::<Vec<i16>>()
            })
            .map_err(|e| e.to_string()),
        false => voxasr_audio::flac::decode(&bytes).map_err(|e| e.to_string()),
    }
    .map_err(|e| format!("{}: {e}", path.display()))?;
    let (encoding, rate, sent): (Encoding, u32, Vec<u8>) = match w.audio {
        calibration::Audio::Linear16 => (
            Encoding::Linear16,
            16_000,
            pcm.iter().flat_map(|s| s.to_le_bytes()).collect(),
        ),
        calibration::Audio::Mulaw => {
            let x: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32768.0).collect();
            let at_8k = voxasr_audio::down::to_8k(&x);
            let codes = at_8k
                .iter()
                .map(|&v| {
                    let s = (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
                    voxasr_audio::g711::encode_mulaw(s)
                })
                .collect();
            (Encoding::Mulaw, 8_000, codes)
        }
    };
    let mut input = voxasr_audio::Input::new(encoding, rate).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(pcm.len() + voxasr_audio::MAX_TAIL);
    input.push(&sent, &mut out);
    out.extend(input.tail());
    Ok(out)
}

/// Each role's maximum over `windows` at `lookahead_ms`, as `r<R>.<role>`:
/// each window's utterance streamed through the engine on `backend`, one at
/// a time as the server streams one, read at its window; a role that spans
/// the attention cache over the encoder frames the cache holds there.
pub(crate) fn lookahead_maxima<B: Instrumented + 'static>(
    model: &Model,
    lookahead_ms: u32,
    windows: &[Window],
    dir: &Path,
    backend: B,
    stop: &AtomicBool,
) -> Result<Maxima, String> {
    let l = model
        .lookaheads
        .iter()
        .find(|l| l.lookahead_ms == lookahead_ms)
        .ok_or_else(|| format!("no {lookahead_ms} ms lookahead in the model"))?;
    let framing = l.framing();
    let left = model.encoder.cache_last_channel[1];
    let features = model.features();
    // A window's features see the audio a STFT window past its last frame.
    let margin = 2 * features.n_fft;
    let steps = Arc::new(Mutex::new(Vec::new()));
    let mut config = Config::new(features.clone(), model.filterbank.clone(), model.text());
    config.prompt = model.prompt.as_ref().map(|p| p.default);
    config.max_streams = 1;
    let clock = Arc::new(ManualClock::new());
    let recording = Recording {
        inner: backend,
        steps: steps.clone(),
    };
    let (mut engine, handle) =
        Engine::new(config, recording, clock.clone()).map_err(|e| e.to_string())?;
    let mut out = Maxima::default();
    for w in windows {
        if stop.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("stopped: the server is shutting down".into());
        }
        let named = format!("{}/{} ({:?}, window {})", w.set, w.id, w.audio, w.window);
        let samples = utterance(dir, w)?;
        let need = (framing.end(w.window) * features.hop_length + margin).min(samples.len());
        steps.lock().unwrap().clear();
        let session = handle
            .open(StreamConfig {
                lookahead_ms,
                endpointing_ms: None,
                background: false,
                turn_audio: false,
                isolate: false,
                word_hold_windows: 0,
                prompt: None,
            })
            .map_err(|e| format!("{named}: {e:?}"))?;
        for input in [
            Input::Audio(samples[..need].to_vec()),
            Input::Close { tail: Vec::new() },
        ] {
            session
                .input
                .try_send((clock.now(), input))
                .map_err(|e| format!("{named}: {e}"))?;
        }
        let mut events = session.events;
        let mut closed = false;
        let bound = 4 * framing.windows_to_close(framing.cut(need, features.hop_length)) + 16;
        for _ in 0..bound {
            engine.tick();
            while let Ok(e) = events.try_recv() {
                match e {
                    Event::Closed => closed = true,
                    Event::Failed(why) => return Err(format!("{named}: {why}")),
                    _ => {}
                }
            }
            if closed {
                break;
            }
        }
        if !closed {
            return Err(format!(
                "{named}: the stream did not close in {bound} ticks"
            ));
        }
        let steps = std::mem::take(&mut *steps.lock().unwrap());
        let Some(_) = steps.get(w.window) else {
            return Err(format!(
                "{named}: the utterance runs {} windows, and its window is {}",
                steps.len(),
                w.window
            ));
        };
        let read = at_window(&steps, w.window, framing.frames(), left);
        let named: BTreeMap<String, f32> = read
            .into_iter()
            .map(|(role, m)| (format!("r{}.{role}", l.right), m))
            .collect();
        out.merge(Maxima {
            all: named.clone(),
            by_audio: BTreeMap::from([(audio_name(w.audio), named)]),
        });
    }
    Ok(out)
}

/// Each role's reading at step `window` of one stream's `steps`, which
/// step `frames` encoder frames each: a role that spans the attention cache
/// over the `left` frames before it as well, and counting a slot no frame
/// has filled while fewer than `left` have gone by.
pub(crate) fn at_window(
    steps: &[Readings],
    window: usize,
    frames: usize,
    left: usize,
) -> BTreeMap<String, f32> {
    let at = &steps[window];
    let mut history: BTreeMap<&str, std::collections::VecDeque<f32>> = BTreeMap::new();
    for s in &steps[..window] {
        for (role, fs) in &s.frames {
            let h = history.entry(role.as_str()).or_default();
            for &f in fs {
                h.push_back(f);
                if h.len() > left {
                    h.pop_front();
                }
            }
        }
    }
    let mut read: BTreeMap<String, f32> = at.maxima.clone();
    for (role, fs) in &at.frames {
        let past = history.get(role.as_str()).into_iter().flatten();
        let m = fs
            .iter()
            .chain(past)
            .copied()
            .fold(0f32, calibration::larger);
        let e = read.entry(role.clone()).or_insert(0.0);
        *e = calibration::larger(*e, m);
    }
    if window * frames < left {
        for (role, &u) in &at.unfilled {
            let e = read.entry(role.clone()).or_insert(0.0);
            *e = calibration::larger(*e, u);
        }
    }
    read
}

#[cfg(all(test, feature = "fake"))]
mod tests;
