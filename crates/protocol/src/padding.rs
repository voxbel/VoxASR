//! The padding finishes add to a stream's timeline: the times
//! the engine reports count it, the client's audio does not.

const RATE: f64 = 16_000.0;

/// Spans of padding in a stream, in order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Padding {
    /// Each span's start in stream seconds, and its length.
    spans: Vec<(f64, f64)>,
}

impl Padding {
    /// `samples` of padding after the stream's first `at` 16 kHz samples,
    /// earlier padding included (`Event::Padded`).
    pub fn add(&mut self, at: usize, samples: usize) {
        self.spans.push((at as f64 / RATE, samples as f64 / RATE));
    }

    /// A stream time as a time in the client's audio: the padding before it
    /// taken out, and a time inside a span at that span's start.
    pub fn client(&self, t: f64) -> f64 {
        let mut out = t;
        for &(start, len) in &self.spans {
            out -= (t - start).clamp(0.0, len);
        }
        out
    }

    /// Whether a stream time falls on a span of padding, past its start.
    pub fn holds(&self, t: f64) -> bool {
        self.spans
            .iter()
            .any(|&(start, len)| t > start && t <= start + len)
    }

    /// A time in the client's audio as a stream time: the padding before it
    /// added, a span that starts at it included.
    pub fn stream(&self, t: f64) -> f64 {
        let (mut out, mut before) = (t, 0.0);
        for &(start, len) in &self.spans {
            if start - before <= t {
                out += len;
                before += len;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1 s of audio, 0.5 s of padding, 1 s of audio, 0.25 s of padding.
    fn two() -> Padding {
        let mut p = Padding::default();
        p.add(16_000, 8_000);
        p.add(40_000, 4_000);
        p
    }

    #[test]
    fn a_time_loses_the_padding_before_it() {
        let p = two();
        assert_eq!(p.client(0.5), 0.5);
        assert_eq!(p.client(1.0), 1.0);
        assert_eq!(p.client(1.6), 1.1);
        assert_eq!(p.client(2.5), 2.0);
        assert_eq!(p.client(3.0), 2.25);
    }

    /// The model's last pieces of an utterance land on the padding: they
    /// are where the client's audio stopped.
    #[test]
    fn a_time_inside_a_padding_is_its_start() {
        let p = two();
        assert_eq!(p.client(1.2), 1.0);
        assert_eq!(p.client(1.5), 1.0);
        assert_eq!(p.client(2.6), 2.0);
    }

    #[test]
    fn a_time_past_a_paddings_start_and_up_to_its_end_is_on_it() {
        let p = two();
        for t in [1.2, 1.5, 2.6, 2.75] {
            assert!(p.holds(t), "{t}");
        }
        for t in [0.5, 1.0, 1.6, 2.5, 3.0] {
            assert!(!p.holds(t), "{t}");
        }
    }

    #[test]
    fn client_and_stream_times_round_trip_outside_the_padding() {
        let p = two();
        for t in [0.0, 0.5, 0.99, 1.1, 1.9, 2.1, 4.0] {
            assert!((p.client(p.stream(t)) - t).abs() < 1e-9, "{t}");
        }
        // The audio after a finish begins after its padding.
        assert_eq!(p.stream(1.0), 1.5);
        assert_eq!(p.stream(0.99), 0.99);
        assert_eq!(Padding::default().client(3.0), 3.0);
    }
}
