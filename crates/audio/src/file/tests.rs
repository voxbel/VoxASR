use super::*;

/// A WAV of `data` with this format code, channels, rate and bits, and any
/// chunks to put between `fmt ` and `data`.
fn wav(
    format: u16,
    channels: u16,
    rate: u32,
    bits: u16,
    between: &[(&[u8; 4], &[u8])],
    data: &[u8],
) -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend(format.to_le_bytes());
    fmt.extend(channels.to_le_bytes());
    fmt.extend(rate.to_le_bytes());
    fmt.extend((rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
    fmt.extend((channels * bits / 8).to_le_bytes());
    fmt.extend(bits.to_le_bytes());
    if format == EXTENSIBLE {
        fmt.extend(22u16.to_le_bytes());
        fmt.extend(bits.to_le_bytes());
        fmt.extend(4u32.to_le_bytes());
        fmt.extend(1u16.to_le_bytes());
        fmt.extend([0u8; 14]);
    }
    let mut chunks: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"fmt ", fmt)];
    chunks.extend(between.iter().map(|(id, body)| (*id, body.to_vec())));
    chunks.push((b"data", data.to_vec()));
    let mut body = b"WAVE".to_vec();
    for (id, c) in chunks {
        body.extend(id);
        body.extend((c.len() as u32).to_le_bytes());
        body.extend(&c);
        if c.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = b"RIFF".to_vec();
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    out
}

const PCM: u16 = 1;

#[test]
fn a_16_bit_mono_wav_gives_its_rate_and_samples() {
    let data = [1u8, 0, 2, 0, 3, 0];
    let f = wav(PCM, 1, 24_000, 16, &[], &data);
    let s = sound(&f, Some("audio/wav")).unwrap();
    assert_eq!(
        (s.encoding, s.rate, s.bytes),
        (Encoding::Linear16, 24_000, &data[..])
    );
}

#[test]
fn chunks_before_data_are_skipped_with_their_padding() {
    let data = [9u8, 0];
    let f = wav(
        PCM,
        1,
        16_000,
        16,
        &[(b"LIST", b"odd"), (b"fact", b"1234")],
        &data,
    );
    assert_eq!(sound(&f, None).unwrap().bytes, &data[..]);
}

#[test]
fn the_header_wins_over_the_parts_type() {
    let f = wav(PCM, 1, 16_000, 16, &[], &[0, 0]);
    for t in [
        None,
        Some("application/octet-stream"),
        Some("audio/pcm;rate=8000"),
        Some("audio/mpeg"),
    ] {
        let s = sound(&f, t).unwrap();
        assert_eq!((s.encoding, s.rate), (Encoding::Linear16, 16_000), "{t:?}");
    }
}

#[test]
fn extensible_pcm_and_g711_wavs_decode_as_they_say() {
    let f = wav(EXTENSIBLE, 1, 48_000, 16, &[], &[0, 0]);
    let s = sound(&f, None).unwrap();
    assert_eq!((s.encoding, s.rate), (Encoding::Linear16, 48_000));
    let f = wav(7, 1, 8_000, 8, &[], &[0xff]);
    let s = sound(&f, None).unwrap();
    assert_eq!((s.encoding, s.rate), (Encoding::Mulaw, 8_000));
    let f = wav(6, 1, 8_000, 8, &[], &[0xd5]);
    let s = sound(&f, None).unwrap();
    assert_eq!((s.encoding, s.rate), (Encoding::Alaw, 8_000));
}

#[test]
fn a_wav_it_cannot_decode_exactly_is_refused_saying_why() {
    for (f, why) in [
        (wav(PCM, 2, 16_000, 16, &[], &[0; 4]), "one channel"),
        (wav(PCM, 1, 16_000, 24, &[], &[0; 3]), "16-bit"),
        (wav(3, 1, 16_000, 32, &[], &[0; 4]), "16-bit"),
        (wav(PCM, 1, 12_345, 16, &[], &[0; 2]), "12345 Hz"),
    ] {
        let e = sound(&f, None).unwrap_err();
        assert!(e.0.contains(why), "{e} lacks {why:?}");
    }
    let mut not_wave = wav(PCM, 1, 16_000, 16, &[], &[0; 2]);
    not_wave[8..12].copy_from_slice(b"AVI ");
    assert!(sound(&not_wave, None).is_err());
    // RIFF, WAVE and the fmt chunk, but no data chunk.
    let truncated = &wav(PCM, 1, 16_000, 16, &[], &[0; 2])[..36];
    assert!(sound(truncated, None).unwrap_err().0.contains("data"));
}

#[test]
fn raw_pcm_is_taken_only_as_its_type_states_it() {
    // Longer than a RIFF header, so only the type can say what it is.
    let raw = [1u8; 64];
    for (t, want) in [
        ("audio/pcm;rate=16000", (Encoding::Linear16, 16_000)),
        (
            "audio/pcm; rate=48000; channels=1",
            (Encoding::Linear16, 48_000),
        ),
        ("Audio/PCM;Rate=24000", (Encoding::Linear16, 24_000)),
        ("audio/pcmu", (Encoding::Mulaw, 8_000)),
        ("audio/pcma", (Encoding::Alaw, 8_000)),
    ] {
        let s = sound(&raw, Some(t)).unwrap();
        assert_eq!((s.encoding, s.rate), want, "{t}");
        assert_eq!(s.bytes, &raw[..]);
    }
}

#[test]
fn audio_without_a_header_or_a_stated_format_is_refused() {
    let raw = [1u8, 2, 3, 4];
    for t in [
        None,
        Some("application/octet-stream"),
        Some("audio/mpeg"),
        Some("audio/pcm"),
        Some("audio/pcm;rate=12345"),
        Some("audio/pcm;rate=16000;channels=2"),
        Some("audio/L16;rate=16000"),
    ] {
        let e = sound(&raw, t).unwrap_err();
        assert!(
            e.0.contains("a WAV file") || e.0.contains("12345") || e.0.contains("one channel"),
            "{t:?}: {e}"
        );
    }
}

#[test]
fn a_chunk_after_data_stays_out_of_the_samples() {
    let mut f = wav(PCM, 1, 16_000, 16, &[], &[7, 0, 8, 0]);
    f.extend(b"LIST");
    f.extend(4u32.to_le_bytes());
    f.extend(b"tags");
    assert_eq!(sound(&f, None).unwrap().bytes, &[7, 0, 8, 0]);
}

#[test]
fn a_plain_format_chunk_with_extra_bytes_is_still_plain() {
    let mut f = wav(PCM, 1, 16_000, 16, &[], &[0, 0]);
    // fmt grows from 16 to 28 bytes, with junk where an extensible
    // header keeps its sub-format.
    let extra = [0u8, 0, 0xff, 0xff, 3, 0, 0, 0, 0, 0, 0, 0];
    f.splice(36..36, extra);
    f[16..20].copy_from_slice(&28u32.to_le_bytes());
    let riff = (f.len() - 8) as u32;
    f[4..8].copy_from_slice(&riff.to_le_bytes());
    let s = sound(&f, None).unwrap();
    assert_eq!((s.encoding, s.rate), (Encoding::Linear16, 16_000));
}

/// A WAV laid out as FLEURS's: an 18-byte format chunk of IEEE float (format
/// 3) at 32 bits, mono, 16 kHz, its size field 0, then a `fact` chunk.
fn fleurs_like(samples: &[f32]) -> Vec<u8> {
    let mut fmt = Vec::new();
    fmt.extend(3u16.to_le_bytes());
    fmt.extend(1u16.to_le_bytes());
    fmt.extend(16_000u32.to_le_bytes());
    fmt.extend(64_000u32.to_le_bytes());
    fmt.extend(4u16.to_le_bytes());
    fmt.extend(32u16.to_le_bytes());
    fmt.extend(0u16.to_le_bytes());
    let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut body = b"WAVE".to_vec();
    for (id, c) in [
        (b"fmt ", fmt),
        (b"fact", (samples.len() as u32).to_le_bytes().to_vec()),
        (b"data", data),
    ] {
        body.extend(id);
        body.extend((c.len() as u32).to_le_bytes());
        body.extend(&c);
    }
    let mut out = b"RIFF".to_vec();
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    out
}

/// Calibration's float WAV decode reads FLEURS's layout; anything else, and
/// a format 3 upload to the file endpoint, is refused.
#[test]
fn a_float_wav_laid_out_as_fleurs_gives_its_samples_and_only_calibration_takes_it() {
    let x = [0.0, 0.5, -0.25, 1.0, -1.0, 0.123_456_7];
    assert_eq!(float32(&fleurs_like(&x)), Ok(x.to_vec()));
    let pcm16 = wav(1, 1, 16_000, 16, &[], &[0, 0, 1, 0]);
    assert!(
        float32(&pcm16).unwrap_err().0.contains("format 1"),
        "16-bit PCM"
    );
    let at_8k = wav(3, 1, 8_000, 32, &[], &[0; 8]);
    assert!(float32(&at_8k).is_err(), "8 kHz");
    let stereo = wav(3, 2, 16_000, 32, &[], &[0; 8]);
    assert!(float32(&stereo).is_err(), "two channels");
    assert!(float32(b"RIFF\x04\0\0\0WAVE").is_err(), "no data");
    assert!(
        sound(&fleurs_like(&x), None).is_err(),
        "the file endpoint refuses format 3"
    );
}
