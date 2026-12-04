//! Riva's end-of-utterance rule: an utterance starts once 20%
//! of the frames in the last 300 ms hold a token, and ends once 98% of the
//! frames in the last `stop_ms` are blank. Both windows count only the
//! frames since the last end, the stream's start or a clear, and are tested
//! only when full.

use std::collections::VecDeque;

/// The labels one step leaves: `length` frames, a token at
/// `frame % length` when one was emitted there, the later winning; a tag
/// labels no frame, being in no text (`Text::with_tags`).
pub fn labels(
    new: &[(i32, usize)],
    length: usize,
    blank: i32,
    is_tag: impl Fn(i32) -> bool,
) -> Vec<i32> {
    let mut out = vec![blank; length];
    for &(token, frame) in new.iter().filter(|&&(t, _)| !is_tag(t)) {
        out[frame % length] = token;
    }
    out
}

/// The start window.
const START_MS: i64 = 300;

fn frames(ms: i64, ms_per_frame: i64) -> usize {
    ((ms + ms_per_frame - 1) / ms_per_frame) as usize
}

pub struct Endpointer {
    /// Whether each frame since the last end held a token, the newest last;
    /// at most the longer window's frames are kept.
    voiced: VecDeque<bool>,
    /// Frames since the last end, kept or not.
    since: usize,
    started: bool,
    start: usize,
    /// The stop window in frames, 0 for off.
    stop: usize,
    blank: i32,
}

impl Endpointer {
    /// `stop_ms`: `None`, 0 or less for off.
    pub fn new(stop_ms: Option<i64>, ms_per_frame: i64, blank: i32) -> Self {
        let mut e = Self {
            voiced: VecDeque::new(),
            since: 0,
            started: false,
            start: frames(START_MS, ms_per_frame),
            stop: 0,
            blank,
        };
        e.set_stop(stop_ms, ms_per_frame);
        e
    }

    /// A new `stop_ms` from the next push on. Frames since the
    /// last end that a shorter window did not keep count as holding a token.
    pub fn set_stop(&mut self, stop_ms: Option<i64>, ms_per_frame: i64) {
        self.stop = match stop_ms {
            Some(ms) if ms > 0 => frames(ms, ms_per_frame),
            _ => 0,
        };
    }

    /// As a fresh stream's: no frame seen (a finish clears it).
    pub fn clear(&mut self) {
        self.restart();
    }

    /// Whether no frame has been seen since it was made, cleared or last ended.
    #[cfg(test)]
    pub(crate) fn is_clear(&self) -> bool {
        self.since == 0 && !self.started
    }

    fn restart(&mut self) {
        self.voiced.clear();
        self.since = 0;
        self.started = false;
    }

    /// One step's labels in; the indices into `labels` of the frames ends
    /// fell on, in order.
    pub fn push(&mut self, labels: &[i32]) -> Vec<usize> {
        let mut ends = Vec::new();
        for (i, &label) in labels.iter().enumerate() {
            if self.frame(label != self.blank) {
                ends.push(i);
            }
        }
        ends
    }

    /// One frame in; whether the utterance ends on it.
    fn frame(&mut self, voiced: bool) -> bool {
        self.voiced.push_back(voiced);
        self.since += 1;
        while self.voiced.len() > self.start.max(self.stop) {
            self.voiced.pop_front();
        }
        if !self.started && self.since >= self.start {
            let tokens = self
                .voiced
                .iter()
                .rev()
                .take(self.start)
                .filter(|&&v| v)
                .count();
            self.started = tokens * 5 >= self.start;
        }
        if !self.started || self.stop == 0 || self.since < self.stop {
            return false;
        }
        let blank = self
            .voiced
            .iter()
            .rev()
            .take(self.stop)
            .filter(|&&v| !v)
            .count();
        let ended = blank * 50 >= self.stop * 49;
        if ended {
            self.restart();
        }
        ended
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: i32 = 1024;
    const T: i32 = 7;
    const MS: i64 = 80;

    fn at(stop_ms: i64) -> Endpointer {
        Endpointer::new(Some(stop_ms), MS, B)
    }

    /// Each label pushed alone; the indices of those an end fell on.
    fn one_by_one(e: &mut Endpointer, labels: &[i32]) -> Vec<usize> {
        labels
            .iter()
            .enumerate()
            .filter(|&(_, &l)| !e.push(&[l]).is_empty())
            .map(|(i, _)| i)
            .collect()
    }

    fn blanks(n: usize) -> Vec<i32> {
        vec![B; n]
    }

    #[test]
    fn a_steps_labels_keep_the_last_token_per_frame() {
        let none = |_| false;
        assert_eq!(labels(&[], 2, B, none), [B, B]);
        assert_eq!(labels(&[(5, 10), (6, 10), (9, 11)], 2, B, none), [6, 9]);
        assert_eq!(labels(&[(5, 13)], 2, B, none), [B, 5]);
    }

    #[test]
    fn a_frames_label_is_its_last_token_that_is_not_a_tag() {
        let tag = |t| t == 7;
        assert_eq!(labels(&[(5, 10), (7, 10), (7, 11)], 2, B, tag), [5, B]);
    }

    #[test]
    fn an_end_comes_after_exactly_the_stop_of_blank_frames() {
        // 800 ms is 10 frames: the 10th blank after the token ends it.
        let mut e = at(800);
        let ends = one_by_one(&mut e, &[[T].as_slice(), &blanks(12)].concat());
        assert_eq!(ends, [10]);
        // 320 ms is 4 frames.
        let mut e = at(320);
        assert_eq!(
            one_by_one(&mut e, &[[T].as_slice(), &blanks(6)].concat()),
            [4]
        );
    }

    #[test]
    fn a_word_start_on_a_windows_last_frame_after_a_pause_ends_nothing() {
        let mut e = at(320);
        // The utterance ends four frames after its token; a long pause
        // follows, then a token on the last frame of a two-frame window.
        assert_eq!(e.push(&[T, B]), Vec::<usize>::new());
        assert_eq!(e.push(&[B, B]), Vec::<usize>::new());
        assert_eq!(e.push(&[B, B]), [0]);
        for _ in 0..10 {
            assert_eq!(
                e.push(&[B, B]),
                Vec::<usize>::new(),
                "no token since the end"
            );
        }
        assert_eq!(
            e.push(&[B, T]),
            Vec::<usize>::new(),
            "the token starts an utterance"
        );
    }

    #[test]
    fn nothing_ends_before_a_token_starts_the_utterance() {
        let mut e = at(320);
        assert_eq!(one_by_one(&mut e, &blanks(40)), Vec::<usize>::new());
        let ends = one_by_one(&mut e, &[[T].as_slice(), &blanks(4)].concat());
        assert_eq!(ends, [4]);
    }

    #[test]
    fn the_windows_count_from_the_last_end() {
        let mut e = at(320);
        assert_eq!(
            one_by_one(&mut e, &[[T].as_slice(), &blanks(4)].concat()),
            [4]
        );
        // A token right after the end, then the stop: one end, at the stop.
        assert_eq!(
            one_by_one(&mut e, &[[T].as_slice(), &blanks(3)].concat()),
            Vec::<usize>::new()
        );
        assert_eq!(e.push(&[B]), [0]);
    }

    #[test]
    fn the_windows_count_from_a_clear() {
        let mut e = at(320);
        assert!(e.is_clear());
        e.push(&[T, B, B]);
        assert!(!e.is_clear());
        e.clear();
        assert!(e.is_clear());
        assert_eq!(
            one_by_one(&mut e, &blanks(10)),
            Vec::<usize>::new(),
            "the token before the clear starts nothing after it"
        );
        assert_eq!(
            one_by_one(&mut e, &[[T].as_slice(), &blanks(4)].concat()),
            [4]
        );
    }

    #[test]
    fn a_shorter_stop_set_mid_stream_ends_at_once_on_blanks_it_has() {
        let mut e = at(800);
        assert_eq!(
            one_by_one(&mut e, &[[T].as_slice(), &blanks(5)].concat()),
            Vec::<usize>::new()
        );
        e.set_stop(Some(320), MS);
        assert_eq!(e.push(&[B]), [0], "six blanks, four needed");
    }

    #[test]
    fn a_longer_stop_set_mid_stream_waits_for_its_own_blanks() {
        let mut e = at(320);
        assert_eq!(
            one_by_one(&mut e, &[[T].as_slice(), &blanks(3)].concat()),
            Vec::<usize>::new()
        );
        e.set_stop(Some(800), MS);
        assert_eq!(
            one_by_one(&mut e, &blanks(8)),
            [6],
            "the 10th blank after the token"
        );
    }

    #[test]
    fn a_long_stop_lets_two_percent_of_its_frames_hold_a_token() {
        // 5 s is 63 frames: 62 blank of the last 63 are 98%.
        let mut e = at(5000);
        let labels = [[T].as_slice(), &blanks(30), &[T], &blanks(40)].concat();
        assert_eq!(
            one_by_one(&mut e, &labels),
            [63],
            "frames 1 to 63 hold one token"
        );
    }

    #[test]
    fn exactly_ninety_eight_percent_blank_ends() {
        // 4 s is 50 frames: 49 blank are 98%, 48 are not.
        let mut e = at(4000);
        let labels = [[T].as_slice(), &blanks(10), &[T], &blanks(40)].concat();
        assert_eq!(
            one_by_one(&mut e, &labels),
            [50],
            "frames 1 to 50 hold one token"
        );
        let mut e = at(4000);
        let labels = [[T].as_slice(), &blanks(10), &[T, T], &blanks(38)].concat();
        assert_eq!(one_by_one(&mut e, &labels), Vec::<usize>::new(), "48 blank");
    }

    #[test]
    fn a_long_stop_ends_once_its_window_is_full() {
        // 5 s is 63 frames: the token and 62 blanks fill it, 62 of 63 blank.
        let mut e = at(5000);
        let labels = [[T].as_slice(), &blanks(63)].concat();
        assert_eq!(one_by_one(&mut e, &labels), [62]);
    }

    #[test]
    fn a_stop_shorter_than_the_start_window_waits_for_it() {
        // 80 ms is one frame; the 300 ms start window is four, full on frame 3.
        let mut e = at(80);
        assert_eq!(one_by_one(&mut e, &[T, B, B, B, B]), [3]);
    }

    #[test]
    fn off_ends_nothing() {
        for ms in [None, Some(0), Some(-1)] {
            let mut e = Endpointer::new(ms, MS, B);
            let labels = [[T].as_slice(), &blanks(100)].concat();
            assert_eq!(one_by_one(&mut e, &labels), Vec::<usize>::new(), "{ms:?}");
        }
        let mut e = at(320);
        e.set_stop(Some(0), MS);
        assert_eq!(
            one_by_one(&mut e, &[[T].as_slice(), &blanks(10)].concat()),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn every_end_in_one_push_is_returned_in_order() {
        // 560 ms windows of 7 frames at a 400 ms stop, 5 frames: an end on the
        // second window's first frame, a token, then 5 blanks end again.
        let mut e = at(400);
        assert_eq!(e.push(&[B, B, T, B, B, B, B]), Vec::<usize>::new());
        assert_eq!(e.push(&[B, T, B, B, B, B, B]), [0, 6]);
    }
}
