"""NeMo's log-mel features on a synthetic signal, the fixture crates/engine/src/features.rs is held to.

The preprocessor is NeMo 3.0.0's own AudioToMelSpectrogramPreprocessor, built
with the settings in nvidia/nemotron-speech-streaming-en-0.6b's
model_config.yaml (Hugging Face revision ebe59e5a817142986528bbbee5dba8db7b38ed50)
and run in eval mode, which turns dither off. The signal is generated here
from a fixed seed, so the fixture carries no recorded audio.

    pip install "nemo_toolkit[asr]==3.0.0"
    python tools/fixtures/features.py crates/engine/tests/fixtures

Writes:
  audio_3s.f32            the signal, 16 kHz, float32 little-endian
  nemo_features_3s.f32    the preprocessor's [128, frames] output, float32
  nemo_features_3s.json   n_mels, frames, samples
  mel_fb.bin              the preprocessor's [128, 257] mel filterbank, float32
"""

import argparse
import json
from pathlib import Path

import numpy as np

RATE = 16000
SECONDS = 3.0
SEED = 20261101

# preprocessor: in model_config.yaml at the revision above.
PREPROCESSOR = {
    "sample_rate": 16000,
    "normalize": "NA",
    "window_size": 0.025,
    "window_stride": 0.01,
    "window": "hann",
    "features": 128,
    "n_fft": 512,
    "log": True,
    "frame_splicing": 1,
    "dither": 1.0e-05,
    "pad_to": 0,
    "pad_value": 0.0,
}


def span(t: np.ndarray, start: float, end: float) -> np.ndarray:
    return (t >= start) & (t < end)


def envelope(t: np.ndarray, start: float, end: float, ramp: float = 0.02) -> np.ndarray:
    """1 inside [start, end) with raised-cosine edges, 0 outside."""
    up = np.clip((t - start) / ramp, 0.0, 1.0)
    down = np.clip((end - t) / ramp, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down))) * span(t, start, end)


def signal() -> np.ndarray:
    """Three seconds covering what speech puts through the filterbank: broadband
    noise, a voiced harmonic series with formants, digital silence, a full-band
    chirp, steady and modulated tones, a wide gain ramp and clicks, at speech
    levels over a -46 dBFS noise floor (none in the silence).

    Keep the levels speech-like. A full-scale chirp over a -54 dBFS floor puts
    the lowest mel bands about 70 dB under the frame's loudest bin, where
    float32 FFT rounding differs between implementations by up to 2e-3 in the
    log, past what the Rust test allows."""
    rng = np.random.default_rng(SEED)
    n = int(RATE * SECONDS)
    t = np.arange(n) / RATE
    x = rng.normal(0.0, 5e-3, n)

    x += rng.normal(0.0, 0.05, n) * envelope(t, 0.0, 0.4)

    f0 = 110.0 + 80.0 * (t - 0.4) / 0.7
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    voiced = np.zeros(n)
    for k in range(1, 70):
        fk = k * f0
        formants = np.exp(-(((fk - 700.0) / 250.0) ** 2)) + 0.6 * np.exp(-(((fk - 1800.0) / 400.0) ** 2))
        voiced += np.where(fk < 7600.0, (0.2 / k + formants) * np.sin(k * phase), 0.0)
    x += 0.5 * voiced / np.max(np.abs(voiced * span(t, 0.4, 1.1))) * envelope(t, 0.4, 1.1, 0.05)

    silence = span(t, 1.1, 1.4)
    x[silence] = 0.0

    tc = t - 1.4
    x += 0.1 * np.sin(2 * np.pi * (60.0 * tc + 0.5 * (7900.0 - 60.0) / 0.7 * tc**2)) * envelope(t, 1.4, 2.1)

    am = 0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)
    x += 0.25 * am * (np.sin(2 * np.pi * 440.0 * t) + 0.5 * np.sin(2 * np.pi * 3000.0 * t)) * envelope(t, 2.1, 2.5)

    gain = 10.0 ** np.interp(t, [2.5, 3.0], [-3.0, np.log10(0.3)])
    x += rng.normal(0.0, 1.0, n) * gain * envelope(t, 2.5, 3.0, 0.005)
    clicks = span(t, 2.5, 3.0) & (np.arange(n) % (RATE // 20) == 0)
    x[clicks] += 0.8

    x[silence] = 0.0
    return np.clip(x, -0.95, 0.95).astype("float32")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    import torch
    from nemo.collections.asr.modules import AudioToMelSpectrogramPreprocessor

    pre = AudioToMelSpectrogramPreprocessor(**PREPROCESSOR).eval()
    audio = signal()
    with torch.inference_mode():
        feats, _ = pre(input_signal=torch.from_numpy(audio)[None], length=torch.tensor([len(audio)]))
    feats = feats[0].numpy()

    args.out.mkdir(parents=True, exist_ok=True)
    audio.astype("<f4").tofile(args.out / "audio_3s.f32")
    feats.astype("<f4").tofile(args.out / "nemo_features_3s.f32")
    (args.out / "nemo_features_3s.json").write_text(
        json.dumps({"n_mels": feats.shape[0], "frames": feats.shape[1], "samples": len(audio)}) + "\n"
    )
    pre.featurizer.fb[0].numpy().astype("<f4").tofile(args.out / "mel_fb.bin")
    print("features", feats.shape)


if __name__ == "__main__":
    main()
