//! FLAC, as LibriSpeech stores its utterances: 16 kHz mono 16-bit, decoded
//! losslessly for calibration's windows.

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FlacError {
    #[error("FLAC: {0}")]
    Decode(String),
    #[error(
        "FLAC of {rate} Hz, {channels} channels, {bits} bits: calibration takes 16 kHz mono 16-bit"
    )]
    Shape { rate: u32, channels: u32, bits: u32 },
}

/// `file`'s samples, refused unless it is 16 kHz mono 16-bit.
pub fn decode(file: &[u8]) -> Result<Vec<i16>, FlacError> {
    let bad = |e: claxon::Error| FlacError::Decode(e.to_string());
    let mut reader = claxon::FlacReader::new(file).map_err(bad)?;
    let info = reader.streaminfo();
    if (info.sample_rate, info.channels, info.bits_per_sample) != (16_000, 1, 16) {
        return Err(FlacError::Shape {
            rate: info.sample_rate,
            channels: info.channels,
            bits: info.bits_per_sample,
        });
    }
    let samples = reader
        .samples()
        .map(|s| s.map(|v| v as i16))
        .collect::<Result<Vec<i16>, _>>()
        .map_err(bad)?;
    // A stream cut short decodes its whole frames alone.
    match info.samples {
        Some(n) if n != samples.len() as u64 => Err(FlacError::Decode(format!(
            "{} samples of the {n} its header gives",
            samples.len()
        ))),
        _ => Ok(samples),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/").to_owned() + name;
        std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// tools/fixtures/flac.sh: ffmpeg's lossless encoding of known samples.
    #[test]
    fn a_file_decodes_to_the_samples_ffmpeg_encoded() {
        let want: Vec<i16> = fixture("chirp.s16")
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(want.len(), 8000);
        assert_eq!(decode(&fixture("chirp.flac")).unwrap(), want);
    }

    #[test]
    fn what_is_not_flac_is_refused() {
        let e = decode(b"RIFF....WAVEfmt ").unwrap_err();
        assert!(matches!(e, FlacError::Decode(_)), "{e}");
        let mut cut = fixture("chirp.flac");
        cut.truncate(cut.len() / 2);
        assert!(decode(&cut).is_err(), "a file cut inside a frame");
        // Cut at its last frame's sync code: whole frames, fewer samples than its header gives.
        let mut whole = fixture("chirp.flac");
        let last = whole.windows(2).rposition(|w| w == [0xff, 0xf8]).unwrap();
        whole.truncate(last);
        let e = decode(&whole).unwrap_err();
        assert!(
            e.to_string().contains("of the 8000 its header gives"),
            "{e}"
        );
    }

    #[test]
    fn a_file_of_another_rate_is_refused_naming_it() {
        let e = decode(&fixture("chirp-8k.flac")).unwrap_err();
        assert_eq!(
            e,
            FlacError::Shape {
                rate: 8000,
                channels: 1,
                bits: 16
            }
        );
    }
}
