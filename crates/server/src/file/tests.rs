use axum::body::Bytes;
use voxasr_audio::{Encoding, RATE, RATES};
use voxasr_engine::engine::Input;

use super::Feed;

/// Every input a feed gives, to its close.
fn all(mut feed: Feed) -> Vec<Input> {
    let mut out = Vec::new();
    while !feed.closed {
        out.push(feed.next());
    }
    out
}

#[test]
fn a_file_sends_every_sample_its_audio_resamples_to_then_one_close() {
    for rate in RATES {
        for (encoding, width) in [(Encoding::Linear16, 2), (Encoding::Mulaw, 1)] {
            for n in [0usize, 1, 799, 4_410, 48_001] {
                let feed = Feed::new(encoding, rate, Bytes::from(vec![0x40; n * width])).unwrap();
                let inputs = all(feed);
                let ctx = format!("{n} samples of {encoding:?} at {rate} Hz");
                let mut samples = 0;
                for (i, input) in inputs.iter().enumerate() {
                    match input {
                        Input::Audio(s) => {
                            assert!(i + 1 < inputs.len(), "{ctx}: audio after the close");
                            assert!(
                                s.len() <= RATE as usize / 10 + 1,
                                "{ctx}: {} samples at once",
                                s.len()
                            );
                            samples += s.len();
                        }
                        Input::Close { tail } if i + 1 == inputs.len() => samples += tail.len(),
                        other => panic!("{ctx}: {other:?} at {i} of {}", inputs.len()),
                    }
                }
                let want = (n as u64 * u64::from(RATE)).div_ceil(u64::from(rate)) as usize;
                assert_eq!(samples, want, "{ctx}");
            }
        }
    }
}

#[test]
fn a_files_length_counts_its_samples_at_its_rate() {
    let seconds = |encoding, rate, bytes| {
        Feed::new(encoding, rate, Bytes::from(vec![0; bytes]))
            .unwrap()
            .seconds()
    };
    assert_eq!(seconds(Encoding::Linear16, 16_000, 64_000), 2.0);
    assert_eq!(seconds(Encoding::Linear16, 44_100, 44_101), 0.5);
    assert_eq!(seconds(Encoding::Alaw, 8_000, 4_000), 0.5);
}
