//! An uploaded file's audio: a WAV by its RIFF/WAVE header,
//! whatever the upload's type says, or raw audio only when the upload's
//! Content-Type states its format. Anything else is refused, never decoded
//! as a guess.

use crate::{AudioError, Encoding, RATES};

/// `WAVE_FORMAT_EXTENSIBLE`: the format code is in its sub-format GUID.
const EXTENSIBLE: u16 = 0xfffe;

const UNSUPPORTED: &str = "unsupported audio: a WAV file, or raw PCM labelled audio/pcm;rate=..., audio/pcmu or audio/pcma";

/// A file's samples as bytes in one encoding and rate.
#[derive(Debug, PartialEq, Eq)]
pub struct Sound<'a> {
    pub encoding: Encoding,
    pub rate: u32,
    pub bytes: &'a [u8],
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Unsupported(pub String);

/// The audio in `file`, an upload whose part says `content_type`.
pub fn sound<'a>(file: &'a [u8], content_type: Option<&str>) -> Result<Sound<'a>, Unsupported> {
    if file.len() >= 12 && &file[..4] == b"RIFF" {
        if &file[8..12] != b"WAVE" {
            return Err(Unsupported(format!(
                "a RIFF file that is not WAVE: {UNSUPPORTED}"
            )));
        }
        return wav(file);
    }
    raw(file, content_type)
}

fn wav(file: &[u8]) -> Result<Sound<'_>, Unsupported> {
    let (format, bytes) = riff(file)?;
    let (encoding, rate) = fmt(format)?;
    Ok(Sound {
        encoding,
        rate,
        bytes,
    })
}

/// A WAVE file's format chunk and its data, walking its chunks; a chunk
/// before `data` other than `fmt ` is skipped.
fn riff(file: &[u8]) -> Result<(Format, &[u8]), Unsupported> {
    let mut at = 12;
    let mut format = None;
    while at + 8 <= file.len() {
        let id = &file[at..at + 4];
        let size =
            u32::from_le_bytes(file[at + 4..at + 8].try_into().expect("four bytes")) as usize;
        let body = &file[at + 8..file.len().min(at + 8 + size)];
        match id {
            b"fmt " => format = Some(Format::read(body)?),
            b"data" => {
                let format = format.ok_or_else(|| {
                    Unsupported("a WAV whose data comes before its format".into())
                })?;
                return Ok((format, body));
            }
            _ => {}
        }
        // Chunks are padded to an even length.
        at += 8 + size + size % 2;
    }
    Err(Unsupported("a WAV without a data chunk".into()))
}

/// A format chunk's fields, an extensible one's code from its sub-format.
#[derive(Debug, Clone, Copy)]
struct Format {
    code: u16,
    channels: u16,
    rate: u32,
    bits: u16,
}

impl Format {
    fn read(body: &[u8]) -> Result<Self, Unsupported> {
        if body.len() < 16 {
            return Err(Unsupported("a WAV whose format chunk is short".into()));
        }
        let u16_at = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
        let mut code = u16_at(0);
        if code == EXTENSIBLE && body.len() >= 26 {
            code = u16_at(24);
        }
        Ok(Self {
            code,
            channels: u16_at(2),
            rate: u32::from_le_bytes(body[4..8].try_into().expect("four bytes")),
            bits: u16_at(14),
        })
    }
}

/// A WAV of IEEE float samples (format 3) at 32 bits, mono, 16 kHz, as
/// FLEURS's recordings are: calibration's audio, never an upload's.
pub fn float32(file: &[u8]) -> Result<Vec<f32>, Unsupported> {
    if file.len() < 12 || &file[..4] != b"RIFF" || &file[8..12] != b"WAVE" {
        return Err(Unsupported("not a RIFF/WAVE file".into()));
    }
    let (f, data) = riff(file)?;
    if (f.code, f.bits, f.channels, f.rate) != (3, 32, 1, 16_000) {
        return Err(Unsupported(format!(
            "a WAV of format {} at {} bits, {} channels and {} Hz: 32-bit float, mono, at 16 kHz",
            f.code, f.bits, f.channels, f.rate
        )));
    }
    Ok(data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect())
}

fn fmt(f: Format) -> Result<(Encoding, u32), Unsupported> {
    let Format {
        code: format,
        channels,
        rate,
        bits,
    } = f;
    if channels != 1 {
        return Err(Unsupported(format!(
            "a WAV of {channels} channels: one channel only"
        )));
    }
    let encoding = match (format, bits) {
        (1, 16) => Encoding::Linear16,
        (7, 8) => Encoding::Mulaw,
        (6, 8) => Encoding::Alaw,
        _ => {
            return Err(Unsupported(format!(
                "a WAV of format {format} at {bits} bits: 16-bit PCM, or 8-bit G.711 mu-law or A-law"
            )));
        }
    };
    if !RATES.contains(&rate) {
        return Err(Unsupported(AudioError::Rate(rate).to_string()));
    }
    Ok((encoding, rate))
}

fn raw<'a>(file: &'a [u8], content_type: Option<&str>) -> Result<Sound<'a>, Unsupported> {
    let mut parts = content_type.unwrap_or("").split(';').map(str::trim);
    let mime = parts.next().unwrap_or("").to_ascii_lowercase();
    let (mut rate, mut channels) = (None, None);
    for p in parts {
        if let Some((k, v)) = p.split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "rate" => rate = Some(v.trim()),
                "channels" => channels = Some(v.trim()),
                _ => {}
            }
        }
    }
    if channels.is_some_and(|c| c != "1") {
        return Err(Unsupported(format!(
            "audio of {} channels: one channel only",
            channels.unwrap_or_default()
        )));
    }
    let (encoding, rate) = match (mime.as_str(), rate) {
        ("audio/pcm", Some(r)) => {
            let rate = r
                .parse()
                .ok()
                .filter(|r| RATES.contains(r))
                .ok_or_else(|| {
                    Unsupported(format!(
                        "audio/pcm at rate {r}: {}",
                        AudioError::Rate(r.parse().unwrap_or(0))
                    ))
                })?;
            (Encoding::Linear16, rate)
        }
        ("audio/pcmu", _) => (Encoding::Mulaw, 8_000),
        ("audio/pcma", _) => (Encoding::Alaw, 8_000),
        _ => return Err(Unsupported(UNSUPPORTED.into())),
    };
    Ok(Sound {
        encoding,
        rate,
        bytes: file,
    })
}

#[cfg(test)]
mod tests;
