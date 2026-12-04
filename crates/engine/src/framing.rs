//! How a lookahead's encoder windows cover a stream's feature frames, and
//! which encoder frames hold the audio a stream has received.
//!
//! Window `k` ends at feature frame `first + shift * k`, exclusive, and
//! reaches `window` frames back from there. Frames before 0 are zero, as
//! NeMo's `CacheAwareStreamingAudioBuffer` zero-fills the first chunk's
//! pre-encode cache. A window's last `shift` frames are new; the encoder
//! turns them into `frames` encoder frames of `shift / frames` feature
//! frames each. So encoder frame `j` stands for the feature frames from
//! `first - shift + j * shift / frames`: the pre-encode lag is
//! `first - shift` frames.

/// Encoder frames of zeros a close runs past its cut's windows
/// (`Framing::windows_to_close`).
pub const CLOSE_FRAMES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Framing {
    first: usize,
    window: usize,
    shift: usize,
    frames: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("no framing has {what}: first {first}, window {window}, shift {shift}, frames {frames}")]
pub struct FramingError {
    what: &'static str,
    first: usize,
    window: usize,
    shift: usize,
    frames: usize,
}

impl Framing {
    /// `first`: feature frames up to the end of a stream's first window.
    /// `window`: feature frames in a window, the pre-encode cache included.
    /// `shift`: new feature frames a window adds. `frames`: encoder frames
    /// out per window.
    pub fn new(
        first: usize,
        window: usize,
        shift: usize,
        frames: usize,
    ) -> Result<Self, FramingError> {
        let refuse = |what| {
            Err(FramingError {
                what,
                first,
                window,
                shift,
                frames,
            })
        };
        if frames == 0 || !shift.is_multiple_of(frames) {
            return refuse("encoder frames that do not divide the shift");
        }
        if shift > window {
            return refuse("a shift past the window");
        }
        if first > window || first == 0 {
            return refuse("a first window outside the window");
        }
        if first + shift / frames <= shift {
            return refuse("a first encoder frame made only of padding");
        }
        Ok(Self {
            first,
            window,
            shift,
            frames,
        })
    }

    pub fn window(&self) -> usize {
        self.window
    }

    /// Encoder frames per window.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Feature frames per encoder frame.
    pub fn subsampling(&self) -> usize {
        self.shift / self.frames
    }

    /// One past the last feature frame of window `k`.
    pub fn end(&self, k: usize) -> usize {
        self.first + self.shift * k
    }

    /// The first feature frame of window `k`; below 0 is zero padding.
    pub fn start(&self, k: usize) -> isize {
        self.end(k) as isize - self.window as isize
    }

    /// The first feature frame encoder frame `j` stands for; below 0 is padding.
    pub fn frame_start(&self, j: usize) -> isize {
        self.first as isize - self.shift as isize + (self.subsampling() * j) as isize
    }

    /// Encoder frames holding audio from the first `samples` samples, with a
    /// feature frame every `hop` samples: a finish's cut. Feature frame `i`
    /// stands for the hop centred on it, samples `hop * i - hop / 2` up to
    /// `hop * i + hop / 2`, as the centred STFT places it; an encoder frame
    /// holds audio when the first of its feature frames that is not padding
    /// starts before `samples`.
    pub fn cut(&self, samples: usize, hop: usize) -> usize {
        if samples == 0 {
            return 0;
        }
        // The last feature frame whose hop starts before `samples`.
        let last = ((samples + hop / 2 - 1) / hop) as isize;
        let lag = self.frame_start(0);
        if last < lag {
            0
        } else {
            (last - lag) as usize / self.subsampling() + 1
        }
    }

    /// Windows from the first that cover encoder frames below `cut`.
    pub fn windows_for(&self, cut: usize) -> usize {
        cut.div_ceil(self.frames)
    }

    /// Windows a close runs: those that cover the cut, then
    /// windows of zeros covering `CLOSE_FRAMES` more encoder frames, since
    /// the model often emits an utterance's last pieces after its audio
    /// ends. None for a stream with no audio.
    pub fn windows_to_close(&self, cut: usize) -> usize {
        match self.windows_for(cut) {
            0 => 0,
            w => w + CLOSE_FRAMES.div_ceil(self.frames),
        }
    }

    /// Samples after which window `k` can run: its last feature frame needs
    /// `win / 2` samples past its centre, `win` being the STFT window.
    pub fn samples_for(&self, k: usize, hop: usize, win: usize) -> usize {
        hop * (self.end(k) - 1) + win / 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOP: usize = 160;
    const WIN: usize = 400;

    /// The prototype's 160 ms export, NeMo's padded first chunk at each
    /// lookahead, and NeMo's short first chunk at 160 ms.
    fn framings() -> Vec<Framing> {
        let mut f = vec![
            Framing::new(25, 25, 16, 2).unwrap(),
            Framing::new(9, 25, 16, 2).unwrap(),
        ];
        for r in [0usize, 1, 6, 13] {
            let shift = 8 * (r + 1);
            f.push(Framing::new(shift, shift + 9, shift, r + 1).unwrap());
        }
        f
    }

    /// Whether encoder frame `j` holds any of the first `samples` samples, from
    /// the definition: one of its feature frames is not padding and its hop
    /// overlaps the audio.
    fn holds(f: &Framing, j: usize, samples: usize) -> bool {
        (0..f.subsampling()).any(|i| {
            let frame = f.frame_start(j) + i as isize;
            let from = frame * HOP as isize - (HOP / 2) as isize;
            let to = from + HOP as isize;
            frame >= 0 && from.max(0) < to.min(samples as isize)
        })
    }

    #[test]
    fn the_cut_counts_the_encoder_frames_holding_received_audio() {
        for f in framings() {
            let span = 4 * f.window() * HOP;
            for samples in 0..span {
                let want = (0..span).take_while(|&j| holds(&f, j, samples)).count();
                assert_eq!(f.cut(samples, HOP), want, "{f:?}, {samples} samples");
                assert!(
                    !holds(&f, want, samples),
                    "{f:?}, {samples} samples: frames past the cut hold audio"
                );
            }
        }
    }

    #[test]
    fn the_prototype_framing_lags_nine_feature_frames() {
        let f = Framing::new(25, 25, 16, 2).unwrap();
        assert_eq!(
            (f.start(0), f.end(0), f.start(1), f.end(1)),
            (0, 25, 16, 41)
        );
        assert_eq!(
            (f.frame_start(0), f.frame_start(1), f.frame_start(2)),
            (9, 17, 25)
        );
        // Frame 9's hop starts at sample 1360.
        assert_eq!((f.cut(1360, HOP), f.cut(1361, HOP)), (0, 1));
    }

    #[test]
    fn a_short_first_window_is_padded_in_front() {
        let f = Framing::new(9, 25, 16, 2).unwrap();
        assert_eq!(
            (f.start(0), f.end(0), f.start(1), f.end(1)),
            (-16, 9, 0, 25)
        );
        assert_eq!(
            f.frame_start(0),
            -7,
            "encoder frame 0 is feature frame 0 behind padding"
        );
        assert_eq!((f.cut(0, HOP), f.cut(1, HOP)), (0, 1));
    }

    #[test]
    fn the_windows_up_to_the_cut_are_ready_once_padded_and_no_more() {
        for f in framings() {
            for samples in 1..4 * f.window() * HOP {
                let windows = f.windows_for(f.cut(samples, HOP));
                let ready = |n: usize| {
                    (0..)
                        .take_while(|&k| f.samples_for(k, HOP, WIN) <= n)
                        .count()
                };
                assert!(
                    ready(samples) <= windows,
                    "{f:?}, {samples}: real audio readies more windows than the cut needs"
                );
                if windows > 0 {
                    let padded = f.samples_for(windows - 1, HOP, WIN).max(samples);
                    assert!(ready(padded) >= windows, "{f:?}, {samples}");
                    assert!(windows * f.frames() >= f.cut(samples, HOP));
                }
            }
        }
    }

    #[test]
    fn a_finish_runs_at_most_two_windows_past_what_its_audio_completed() {
        for f in framings() {
            for samples in 1..4 * f.window() * HOP {
                let ready = (0..)
                    .take_while(|&k| f.samples_for(k, HOP, WIN) <= samples)
                    .count();
                // The longest tail a session's resampler can owe.
                for tail in [0, 1, voxasr_audio::MAX_TAIL / 2, voxasr_audio::MAX_TAIL] {
                    let windows = f.windows_for(f.cut(samples + tail, HOP));
                    assert!(
                        windows <= ready + 2,
                        "{f:?}, {samples} + {tail}: {windows} windows, {ready} ready"
                    );
                }
            }
        }
    }

    #[test]
    fn a_close_runs_four_frames_of_zeros_past_its_cuts_windows() {
        for (r, extra) in [(0usize, 4), (1, 2), (3, 1), (6, 1), (13, 1)] {
            let shift = 8 * (r + 1);
            let f = Framing::new(shift, shift + 9, shift, r + 1).unwrap();
            assert_eq!(f.windows_to_close(0), 0, "R={r}: no audio, no windows");
            for cut in 1..200 {
                assert_eq!(
                    f.windows_to_close(cut),
                    f.windows_for(cut) + extra,
                    "R={r}, cut {cut}"
                );
                assert!(f.windows_to_close(cut) * f.frames() >= cut + CLOSE_FRAMES);
            }
        }
    }

    #[test]
    fn framings_that_cannot_be_stepped_are_refused() {
        assert!(Framing::new(25, 25, 16, 3).is_err(), "3 does not divide 16");
        assert!(Framing::new(25, 25, 16, 0).is_err());
        assert!(Framing::new(25, 20, 21, 1).is_err(), "shift past window");
        assert!(Framing::new(26, 25, 16, 2).is_err(), "first past window");
        assert!(Framing::new(0, 25, 16, 2).is_err());
        assert!(
            Framing::new(8, 25, 16, 2).is_err(),
            "encoder frame 0 all padding"
        );
    }
}
