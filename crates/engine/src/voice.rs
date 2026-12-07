//! The client's speech by a voice activity detector: where a `/v2` stream's pause can start.

/// The detector's frame: 32 ms at 16 kHz, as Silero takes it.
pub const FRAME: usize = 512;
const FRAME_MS: u64 = 32;
/// Silero's hysteresis and shortest speech, as tools/fixtures/vad.py reads its
/// probabilities offline: speech from a frame at or over `SPEECH` until a
/// frame under `QUIET`, and a run shorter than `MIN_SPEECH_MS` is none.
const SPEECH: f32 = 0.5;
const QUIET: f32 = 0.35;
const MIN_SPEECH_MS: u64 = 250;

/// The level gate: a frame more than
/// `margin_db` under the caller's level counts as silence. The caller's level
/// is the `percentile` of the levels of the frames counted as speech in the
/// last `window_ms`, frames the gate silenced apart, as tools/fixtures/gate.py
/// has it offline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateRule {
    pub margin_db: f32,
    pub percentile: f32,
    pub window_ms: u64,
}

/// Speech frames heard before the gate has a level.
const GATE_MIN_FRAMES: usize = 8;
/// A frame is judged on the mean power of its last this many frames (512
/// ms), so a gap between words keeps the caller's level.
const GATE_SMOOTH: usize = 16;
/// A silent frame's level, in dBov.
const FLOOR_DB: f64 = -130.0;

/// A frame's mean square, 1 at a full-scale square wave's.
fn frame_power(audio: &[f32]) -> f64 {
    audio
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / audio.len().max(1) as f64
}

/// A mean square in dBov.
fn dbov(power: f64) -> f32 {
    (10.0 * power.max(10f64.powf(FLOOR_DB / 10.0)).log10()) as f32
}

#[derive(Debug)]
struct Gate {
    rule: GateRule,
    /// The speech frames in the window, in order, and their levels sorted.
    heard: std::collections::VecDeque<(u64, f32)>,
    ordered: Vec<f32>,
}

impl Gate {
    fn new(rule: GateRule) -> Self {
        Self {
            rule,
            heard: std::collections::VecDeque::new(),
            ordered: Vec::new(),
        }
    }

    /// `p` as the speech state reads frame `f`: 0 when its level is more than
    /// the margin under the caller's.
    fn hear(&mut self, f: u64, level: f32, p: f32) -> f32 {
        let window = self.rule.window_ms / FRAME_MS;
        while let Some(&(g, l)) = self.heard.front() {
            if g + window > f {
                break;
            }
            self.heard.pop_front();
            let at = self.ordered.partition_point(|&x| x < l);
            self.ordered.remove(at);
        }
        if self.ordered.len() >= GATE_MIN_FRAMES
            && f64::from(level) < self.level() - f64::from(self.rule.margin_db)
        {
            0.0
        } else {
            p
        }
    }

    /// A frame the speech state counts as speech teaches the level.
    fn learn(&mut self, f: u64, level: f32) {
        self.heard.push_back((f, level));
        let at = self.ordered.partition_point(|&x| x < level);
        self.ordered.insert(at, level);
    }

    /// The `percentile` of the levels in the window, interpolated linearly
    /// between ranks, as numpy's default has it.
    fn level(&self) -> f64 {
        let n = self.ordered.len();
        let pos = (n - 1) as f64 * f64::from(self.rule.percentile) / 100.0;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let (a, b) = (f64::from(self.ordered[lo]), f64::from(self.ordered[hi]));
        a + (b - a) * (pos - lo as f64)
    }
}

/// One frame of a stream's audio, as the stream keeps it (16-bit).
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub stream: u64,
    pub audio: Vec<f32>,
}

pub trait Vad: Send {
    /// The probability of speech in each frame, in order. A stream's frames
    /// come in its order, each going on from its last.
    fn speech(&mut self, frames: &[Frame]) -> Vec<f32>;
    /// These streams have ended: no frame of theirs comes again.
    fn forget(&mut self, ended: &[u64]);

    /// Runs the model once at each batch size, touching no stream, before the server is ready: a model's
    /// first runs on a card take seconds, which the first streams would otherwise wait out.
    fn warm(&mut self, _sizes: &[usize]) -> Result<(), String> {
        Ok(())
    }
}

/// Hears no speech, so a pause is the token gap alone.
pub struct Deaf;

impl Vad for Deaf {
    fn speech(&mut self, frames: &[Frame]) -> Vec<f32> {
        vec![0.0; frames.len()]
    }

    fn forget(&mut self, _: &[u64]) {}
}

/// Speech in every frame that is not digital silence, for tests.
#[cfg(any(test, feature = "fake"))]
pub struct Level;

#[cfg(any(test, feature = "fake"))]
impl Vad for Level {
    fn speech(&mut self, frames: &[Frame]) -> Vec<f32> {
        frames
            .iter()
            .map(|f| {
                if f.audio.iter().any(|&x| x != 0.0) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect()
    }

    fn forget(&mut self, _: &[u64]) {}
}

/// A stream's detector state as one value: the samples the detector has
/// heard, and the sample the client's silence starts at, or `None` while it
/// speaks. The engine writes it once a tick after the detector's answers; a
/// session reads it whole, so the two never come from different answers.
#[derive(Debug)]
pub struct VoiceState(std::sync::Mutex<(u64, Option<u64>)>);

impl Default for VoiceState {
    fn default() -> Self {
        Self(std::sync::Mutex::new((0, Some(0))))
    }
}

impl VoiceState {
    pub fn read(&self) -> (u64, Option<u64>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn write(&self, heard: u64, silent_from: Option<u64>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = (heard, silent_from);
    }
}

/// A stream's speech so far, from the detector's answers.
#[derive(Debug)]
pub(crate) struct Listening {
    /// Samples short of a frame, as the stream keeps them.
    pending: Vec<i16>,
    /// Samples pushed.
    #[cfg(test)]
    pushed: u64,
    /// Frames handed to the detector.
    #[cfg(test)]
    given: u64,
    /// Frames answered.
    heard: u64,
    /// The frame the speech under way started at.
    run: Option<u64>,
    /// The frame the silence started at.
    silent_from: u64,
    /// Where the silence started as the last `Voice` event said it.
    told: Option<u64>,
    /// The level gate, the levels of the frames given out and not yet
    /// answered, and the powers of the last `GATE_SMOOTH` frames.
    gate: Option<Gate>,
    levels: std::collections::VecDeque<f32>,
    powers: std::collections::VecDeque<f64>,
}

impl Default for Listening {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            #[cfg(test)]
            pushed: 0,
            #[cfg(test)]
            given: 0,
            heard: 0,
            run: None,
            silent_from: 0,
            told: Some(0),
            gate: None,
            levels: std::collections::VecDeque::new(),
            powers: std::collections::VecDeque::new(),
        }
    }
}

impl Listening {
    pub(crate) fn new(gate: Option<GateRule>) -> Self {
        Self {
            gate: gate.map(Gate::new),
            ..Self::default()
        }
    }

    /// Samples as the stream keeps them.
    pub(crate) fn push(&mut self, samples: &[i16]) {
        self.pending.extend_from_slice(samples);
        #[cfg(test)]
        {
            self.pushed += samples.len() as u64;
        }
    }

    /// Samples pushed so far.
    #[cfg(test)]
    pub(crate) fn pushed(&self) -> u64 {
        self.pushed
    }

    /// Frames handed to the detector so far.
    #[cfg(test)]
    pub(crate) fn given(&self) -> u64 {
        self.given
    }

    /// The whole frames pushed since the last call.
    pub(crate) fn frames(&mut self, stream: u64) -> Vec<Frame> {
        let whole = self.pending.len() / FRAME * FRAME;
        let out: Vec<Frame> = self.pending[..whole]
            .chunks(FRAME)
            .map(|c| Frame {
                stream,
                audio: c.iter().map(|&x| f32::from(x) / 32_768.0).collect(),
            })
            .collect();
        self.pending.drain(..whole);
        #[cfg(test)]
        {
            self.given += out.len() as u64;
        }
        if self.gate.is_some() {
            for f in &out {
                self.powers.push_back(frame_power(&f.audio));
                if self.powers.len() > GATE_SMOOTH {
                    self.powers.pop_front();
                }
                let mean = self.powers.iter().sum::<f64>() / self.powers.len() as f64;
                self.levels.push_back(dbov(mean));
            }
        }
        out
    }

    /// The next frame's probability of speech.
    pub(crate) fn answer(&mut self, p: f32) {
        let f = self.heard;
        let level = self.levels.pop_front();
        let p = match (&mut self.gate, level) {
            (Some(g), Some(l)) => g.hear(f, l, p),
            _ => p,
        };
        match self.run {
            None if p >= SPEECH => self.run = Some(f),
            Some(start) if p < QUIET => {
                if (f - start) * FRAME_MS >= MIN_SPEECH_MS {
                    self.silent_from = f;
                }
                self.run = None;
            }
            _ => {}
        }
        if let (Some(g), Some(l), Some(_)) = (&mut self.gate, level, self.run) {
            g.learn(f, l);
        }
        self.heard += 1;
    }

    /// The report, and whether the silence changed since the last one
    /// told: a stream starts silent from its first sample.
    pub(crate) fn changed(&mut self) -> ((u64, Option<u64>), bool) {
        let now = self.report();
        let changed = now.1 != self.told;
        self.told = now.1;
        (now, changed)
    }

    /// The samples the detector has heard, and the sample the client's
    /// silence starts at, or `None` while it speaks.
    pub(crate) fn report(&self) -> (u64, Option<u64>) {
        let at = |f: u64| f * FRAME as u64;
        (
            at(self.heard),
            self.run.is_none().then(|| at(self.silent_from)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gate learns only from frames it passes, so a caller who drops
    /// 12 dB is silenced until the learnt frames leave the window, and is
    /// then heard again and relearnt.
    #[test]
    fn a_caller_who_drops_12_db_is_silenced_for_at_most_the_window_then_heard() {
        let rule = GateRule {
            margin_db: 10.0,
            percentile: 90.0,
            window_ms: 5_000,
        };
        let window = (rule.window_ms / FRAME_MS) as usize;
        let mut l = Listening::new(Some(rule));
        // -26 and -38 dBov.
        let (loud, dropped) = (1_642_i16, 412_i16);
        for _ in 0..60 {
            l.push(&[loud; FRAME]);
        }
        for _ in 0..2 * window {
            l.push(&[dropped; FRAME]);
        }
        let n = l.frames(1).len();
        let speaking: Vec<bool> = (0..n)
            .map(|_| {
                l.answer(0.9);
                l.report().1.is_none()
            })
            .collect();
        assert!(speaking[..60].iter().all(|&s| s));
        // Heard while the smoothed level falls, silenced once it is under the
        // margin, then heard again: one run of silence, no longer than the
        // window.
        let first = speaking[60..]
            .iter()
            .position(|&s| !s)
            .expect("never gated");
        let silenced = speaking[60 + first..].iter().take_while(|&&s| !s).count();
        assert!(silenced <= window, "silenced for {silenced} frames");
        assert!(
            speaking[60 + first + silenced..].iter().all(|&s| s),
            "silenced again"
        );
    }

    /// The gate against tools/fixtures/gate.py's rule, on sequences that script
    /// wrote (`gate.py fixture`): each frame's speech state, frame by frame.
    #[test]
    fn the_gate_decides_every_frame_as_the_offline_rule_does() {
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/gate.json"
        )))
        .unwrap();
        assert_eq!(cases.len(), 9);
        for (c, case) in cases.iter().enumerate() {
            let rule = GateRule {
                margin_db: case["rule"]["margin_db"].as_f64().unwrap() as f32,
                percentile: case["rule"]["percentile"].as_f64().unwrap() as f32,
                window_ms: case["rule"]["window_ms"].as_u64().unwrap(),
            };
            let amplitudes: Vec<i16> = case["amplitudes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|k| k.as_i64().unwrap() as i16)
                .collect();
            let mut l = Listening::new(Some(rule));
            for &k in &amplitudes {
                l.push(&[k; FRAME]);
            }
            assert_eq!(l.frames(1).len(), amplitudes.len());
            let want = case["speaking"].as_array().unwrap();
            for (f, p) in case["probs"].as_array().unwrap().iter().enumerate() {
                l.answer(p.as_f64().unwrap() as f32);
                assert_eq!(
                    l.report().1.is_none(),
                    want[f].as_bool().unwrap(),
                    "case {c}, {rule:?}: frame {f}"
                );
            }
        }
    }
}
