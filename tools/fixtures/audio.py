"""G.711 mu-law and the resampling the turn harness's audio goes through."""

import wave
from pathlib import Path

import numpy as np

BIAS = 0x84
CLIP = 32635


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """A mono WAV's samples, 16-bit PCM or 32-bit float, as float32 in [-1, 1), and its rate."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF WAVE")
    fmt = samples = None
    pos = 12
    while pos + 8 <= len(data):
        kind, size = data[pos: pos + 4], int.from_bytes(data[pos + 4: pos + 8], "little")
        body = data[pos + 8: pos + 8 + size]
        if kind == b"fmt ":
            fmt = (int.from_bytes(body[0:2], "little"), int.from_bytes(body[2:4], "little"),
                   int.from_bytes(body[4:8], "little"), int.from_bytes(body[14:16], "little"))
        elif kind == b"data":
            samples = body
        pos += 8 + size + (size & 1)
    if fmt is None or samples is None:
        raise ValueError("no fmt or data chunk")
    tag, channels, rate, bits = fmt
    if channels != 1:
        raise ValueError(f"{channels} channels, not mono")
    if (tag, bits) == (1, 16):
        return np.frombuffer(samples, dtype="<i2").astype(np.float32) / 32768.0, rate
    if (tag, bits) == (3, 32):
        return np.frombuffer(samples, dtype="<f4").astype(np.float32), rate
    raise ValueError(f"format {tag} at {bits} bits")


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Mono 16-bit PCM as float32 in [-1, 1), and its rate."""
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: {w.getnchannels()} channels of {w.getsampwidth()} bytes, not mono 16-bit")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return pcm.astype(np.float32) / 32768.0, w.getframerate()


def mulaw_encode(x: np.ndarray) -> bytes:
    """ITU-T G.711 mu-law of float samples in [-1, 1)."""
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype(np.int32)
    sign = np.where(pcm < 0, 0x80, 0)
    mag = np.minimum(np.abs(pcm), CLIP) + BIAS
    exponent = np.floor(np.log2(mag)).astype(np.int32) - 7
    mantissa = (mag >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8).tobytes()


def mulaw_decode(data: bytes) -> np.ndarray:
    """G.711 mu-law bytes as float32 in [-1, 1)."""
    u = ~np.frombuffer(data, dtype=np.uint8).astype(np.int32) & 0xFF
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    mag = (((mantissa << 3) + BIAS) << exponent) - BIAS
    return (np.where(u & 0x80, -mag, mag).astype(np.float32)) / 32768.0


def resample(x: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    if rate_in == rate_out:
        return x
    import soxr

    return soxr.resample(x, rate_in, rate_out, quality="VHQ").astype(np.float32)


def telephone(x: np.ndarray, rate: int) -> bytes:
    """Audio as a call carries it: 8 kHz G.711 mu-law."""
    return mulaw_encode(resample(x, rate, 8000))


def from_telephone(data: bytes, rate: int = 16000) -> np.ndarray:
    """A call's mu-law bytes at `rate`, as VoxASR upsamples them."""
    return resample(mulaw_decode(data), 8000, rate)
