//! NeMo's log-mel features for this checkpoint, computed as audio arrives.
//!
//! The same arithmetic as NeMo's `FilterbankFeatures` in eval mode:
//! pre-emphasis over the whole signal (the first sample kept), an STFT
//! centred on each hop with zero padding before the first sample, a
//! non-periodic Hann window shorter than the FFT and centred in it, the
//! power spectrum, the preprocessor's own mel filterbank, and `log(x +
//! guard)`. No dither, no normalisation. A frame is produced once every
//! sample under its window has arrived.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

#[derive(Clone, Debug)]
pub struct Config {
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub preemph: f32,
    pub log_guard: f32,
}

/// What every stream shares: the window, the FFT plan and the filterbank.
pub struct Filterbank {
    pub cfg: Config,
    window: Vec<f32>,
    /// Per mel bin, the first FFT bin with a nonzero weight and the weights from there.
    mel: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl Filterbank {
    /// `fb` is the preprocessor's dense `[n_mels, n_fft / 2 + 1]` filterbank.
    pub fn new(cfg: Config, fb: &[f32]) -> Self {
        let bins = cfg.n_fft / 2 + 1;
        assert_eq!(
            fb.len(),
            cfg.n_mels * bins,
            "filterbank is not n_mels x (n_fft / 2 + 1)"
        );
        let mut window = vec![0.0f32; cfg.n_fft];
        let left = (cfg.n_fft - cfg.win_length) / 2;
        let denom = (cfg.win_length - 1) as f64;
        for n in 0..cfg.win_length {
            window[left + n] =
                (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / denom).cos()) as f32;
        }
        let mel = fb
            .chunks(bins)
            .map(|row| {
                let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&w| w != 0.0).map_or(first, |i| i + 1);
                (first, row[first..last].to_vec())
            })
            .collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(cfg.n_fft);
        Self {
            cfg,
            window,
            mel,
            fft,
        }
    }

    /// Samples needed past a frame's centre before the frame can be computed.
    fn half_window(&self) -> usize {
        self.cfg.win_length / 2
    }
}

/// Scratch buffers for one thread's FFTs.
pub struct Scratch {
    input: Vec<f32>,
    spectrum: Vec<Complex<f32>>,
    fft: Vec<Complex<f32>>,
    power: Vec<f32>,
}

impl Scratch {
    pub fn new(fb: &Filterbank) -> Self {
        Self {
            input: fb.fft.make_input_vec(),
            spectrum: fb.fft.make_output_vec(),
            fft: fb.fft.make_scratch_vec(),
            power: vec![0.0; fb.cfg.n_fft / 2 + 1],
        }
    }
}

/// One stream's features so far.
#[derive(Default, Clone)]
pub struct Stream {
    /// Samples accepted and not yet pre-emphasised: `compute` does it.
    raw: Vec<f32>,
    last_raw: Option<f32>,
    /// Pre-emphasised samples from absolute index `base`.
    samples: Vec<f32>,
    base: usize,
    total: usize,
    /// Frames from absolute index `frame_base`, `n_mels` floats each, after
    /// `dead` floats of frames dropped and not yet removed.
    frames: Vec<f32>,
    dead: usize,
    frame_base: usize,
    next_frame: usize,
    /// Floats of frames dropped, and floats moved to drop them.
    #[cfg(test)]
    pub(crate) dropped: usize,
    #[cfg(test)]
    pub(crate) moved: usize,
}

impl Stream {
    pub fn accept(&mut self, raw: &[f32]) {
        self.raw.extend_from_slice(raw);
        self.total += raw.len();
    }

    pub fn samples_received(&self) -> usize {
        self.total
    }

    pub fn frames_computed(&self) -> usize {
        self.next_frame
    }

    /// Compute every frame whose window has fully arrived.
    pub fn compute(&mut self, fb: &Filterbank, s: &mut Scratch) {
        let (hop, half, n_fft, n_mels) = (
            fb.cfg.hop_length,
            fb.half_window(),
            fb.cfg.n_fft,
            fb.cfg.n_mels,
        );
        let preemph = fb.cfg.preemph;
        self.samples.reserve(self.raw.len());
        for &x in &self.raw {
            let y = match self.last_raw {
                None => x,
                Some(prev) => x - preemph * prev,
            };
            self.samples.push(y);
            self.last_raw = Some(x);
        }
        self.raw.clear();
        while self.next_frame * hop + half <= self.total {
            let start = self.next_frame as isize * hop as isize - (n_fft / 2) as isize;
            for (j, v) in s.input.iter_mut().enumerate() {
                let idx = start + j as isize;
                let x = if idx < self.base as isize || idx >= self.total as isize {
                    0.0
                } else {
                    self.samples[idx as usize - self.base]
                };
                *v = x * fb.window[j];
            }
            fb.fft
                .process_with_scratch(&mut s.input, &mut s.spectrum, &mut s.fft)
                .expect("fft sizes come from the plan");
            for (p, c) in s.power.iter_mut().zip(&s.spectrum) {
                *p = c.re * c.re + c.im * c.im;
            }
            for (first, w) in &fb.mel {
                let e: f32 = w.iter().zip(&s.power[*first..]).map(|(a, b)| a * b).sum();
                self.frames.push((e + fb.cfg.log_guard).ln());
            }
            self.next_frame += 1;
        }
        // Keep only the samples a later frame can still reach.
        let keep_from = (self.next_frame * hop).saturating_sub(n_fft / 2);
        if keep_from > self.base {
            let drop = (keep_from - self.base).min(self.samples.len());
            self.samples.drain(..drop);
            self.base += drop;
        }
        debug_assert_eq!(
            self.frames.len() - self.dead,
            (self.next_frame - self.frame_base) * n_mels
        );
    }

    /// A computed frame by absolute index.
    pub fn frame(&self, i: usize, n_mels: usize) -> &[f32] {
        let k = self.dead + (i - self.frame_base) * n_mels;
        &self.frames[k..k + n_mels]
    }

    /// Forget frames before absolute index `i`.
    pub fn drop_frames_before(&mut self, i: usize, n_mels: usize) {
        if i > self.frame_base {
            let n = (i - self.frame_base).min(self.next_frame - self.frame_base);
            self.dead += n * n_mels;
            self.frame_base += n;
            #[cfg(test)]
            {
                self.dropped += n * n_mels;
            }
            // Removing dropped frames moves every frame kept behind them,
            // as many as a stream behind real time holds: only
            // once the dropped outnumber the kept, so a frame moves at most
            // once on average.
            if 2 * self.dead > self.frames.len() {
                #[cfg(test)]
                {
                    self.moved += self.frames.len() - self.dead;
                }
                self.frames.drain(..self.dead);
                self.dead = 0;
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn fixture(name: &str) -> Vec<f32> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/").to_owned() + name;
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    /// The preprocessor's own filterbank, written by tools/fixtures/features.py.
    pub(crate) fn nemo_fb() -> Vec<f32> {
        fixture("mel_fb.bin")
    }

    pub(crate) fn model_config() -> Config {
        Config {
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 128,
            preemph: 0.97,
            log_guard: 5.960_464_5e-8,
        }
    }

    fn stream_all(fb: &Filterbank, audio: &[f32], chunk: usize) -> Stream {
        let mut s = Stream::default();
        let mut scratch = Scratch::new(fb);
        for piece in audio.chunks(chunk) {
            s.accept(piece);
            s.compute(fb, &mut scratch);
        }
        s
    }

    #[test]
    fn frames_match_nemos_preprocessor() {
        let audio = fixture("audio_3s.f32");
        let want = fixture("nemo_features_3s.f32");
        let (n_mels, frames) = (128, want.len() / 128);
        let fb = Filterbank::new(model_config(), &nemo_fb());
        let s = stream_all(&fb, &audio, 2560);
        // Frames whose window lies inside the audio; NeMo pads the end too.
        let ready = (audio.len() - 200) / 160 + 1;
        assert_eq!(s.frames_computed(), ready);
        assert!(ready <= frames && ready > 290, "{ready} of {frames}");
        let (mut worst, mut sum) = (0.0f32, 0.0f64);
        for i in 0..ready {
            let got = s.frame(i, n_mels);
            for m in 0..n_mels {
                let d = (got[m] - want[m * frames + i]).abs();
                worst = worst.max(d);
                sum += d as f64;
            }
        }
        let mean = sum / (ready * n_mels) as f64;
        assert!(worst < 1e-3 && mean < 1e-5, "worst {worst}, mean {mean}");
    }

    #[test]
    fn frames_do_not_depend_on_how_the_audio_is_chunked() {
        let audio = fixture("audio_3s.f32");
        let fb = Filterbank::new(model_config(), &nemo_fb());
        let whole = stream_all(&fb, &audio, audio.len());
        for chunk in [1, 159, 2560, 4001] {
            let s = stream_all(&fb, &audio, chunk);
            assert_eq!(
                s.frames_computed(),
                whole.frames_computed(),
                "chunk {chunk}"
            );
            for i in 0..whole.frames_computed() {
                assert_eq!(
                    s.frame(i, 128),
                    whole.frame(i, 128),
                    "chunk {chunk}, frame {i}"
                );
            }
        }
    }

    /// FNV-1a over the bits of every computed frame, in order.
    fn frame_hash(s: &Stream, n_mels: usize) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for i in 0..s.frames_computed() {
            for v in s.frame(i, n_mels) {
                for b in v.to_bits().to_le_bytes() {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        h
    }

    /// The fixture audio accepted in chunks whose sizes `seed` draws, a
    /// compute after a drawn number of accepts (none at times), as a drain
    /// and the features pass meet a stream's messages; the samples received
    /// counted at every accept.
    fn stream_arriving(fb: &Filterbank, audio: &[f32], seed: u64) -> Stream {
        let mut s = Stream::default();
        let mut scratch = Scratch::new(fb);
        let mut x = seed.max(1);
        let mut draw = |n: u64| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d) % n
        };
        let (mut at, mut since) = (0, 0);
        while at < audio.len() {
            let n = (1 + draw(3000) as usize).min(audio.len() - at);
            s.accept(&audio[at..at + n]);
            at += n;
            assert_eq!(s.samples_received(), at, "seed {seed}");
            since += 1;
            if since > draw(4) as usize {
                s.compute(fb, &mut scratch);
                since = 0;
            }
        }
        s.compute(fb, &mut scratch);
        s
    }

    #[test]
    fn frames_do_not_depend_on_when_audio_arrives_or_is_computed() {
        let audio = fixture("audio_3s.f32");
        let fb = Filterbank::new(model_config(), &nemo_fb());
        let whole = stream_all(&fb, &audio, audio.len());
        for seed in 1..=20 {
            let s = stream_arriving(&fb, &audio, seed);
            assert_eq!(s.frames_computed(), whole.frames_computed(), "seed {seed}");
            assert_eq!(frame_hash(&s, 128), frame_hash(&whole, 128), "seed {seed}");
        }
    }

    /// The fixture's frames are the bytes they were when the pre-emphasis
    /// ran as audio arrived.
    #[test]
    fn frames_are_the_bytes_recorded_before_the_pre_emphasis_moved() {
        let audio = fixture("audio_3s.f32");
        let fb = Filterbank::new(model_config(), &nemo_fb());
        let s = stream_all(&fb, &audio, 320);
        assert_eq!(frame_hash(&s, 128), RECORDED, "{:#x}", frame_hash(&s, 128));
    }

    const RECORDED: u64 = 0xed8f_ef5d_8adf_0330;

    #[test]
    fn dropped_frames_leave_later_ones_addressable() {
        let audio = fixture("audio_3s.f32");
        let fb = Filterbank::new(model_config(), &nemo_fb());
        let mut s = stream_all(&fb, &audio, 2560);
        let keep = s.frame(100, 128).to_vec();
        s.drop_frames_before(90, 128);
        assert_eq!(s.frame(100, 128), &keep[..]);
    }
}
