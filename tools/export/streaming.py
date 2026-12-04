"""NeMo's own cache-aware streaming, the reference every lookahead is held
to: `CacheAwareStreamingAudioBuffer` with
`pad_and_drop_preencoded`, `cache_aware_stream_step`, and NeMo's greedy
search one encoder frame at a time, on a clip padded as the engine pads a
close (CLOSE_FRAMES).

The English release needs NeMo 3.0.0 or the commit
tools/fixtures/requirements-3.5.txt pins, the multilingual one that commit;
features are always computed on the CPU. Used by package.py, which holds the
exported graphs to it, and by tools/fixtures/reference.py and first_chunk.py.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seal import MODEL, sha256  # noqa: E402,F401

CHECKPOINT_SHA256 = "283638054c44f6794e74fe9af9048d78a6d9d6c058c12131856c7859a62ac9cd"
MODEL_3_5 = "nvidia/nemotron-3.5-asr-streaming-0.6b@ea30d66debe3740a08b573244286791d423d6b3e"
# nemotron-3.5-asr-streaming-0.6b.nemo at that revision, as Hugging Face's tree gives its LFS object.
CHECKPOINTS = {MODEL: CHECKPOINT_SHA256,
               MODEL_3_5: "210214ed94039bf6bfbb9a047c7fa289628db75b103e2bf6381fa78285436a74"}
# Encoder frames of zeros a close runs past its cut's windows.
CLOSE_FRAMES = 4
# Right attention context in encoder frames, and its lookahead, 80 ms an encoder
# frame times R + 1.
LOOKAHEADS = {0: 80, 1: 160, 6: 560, 13: 1120}



def load(checkpoint: Path):
    """The checkpoint MODEL names, refused if it is any other file."""
    return load_named(checkpoint, (MODEL,))[1]


def load_named(checkpoint: Path, models: tuple[str, ...]):
    """(name, model) for the checkpoint of one of `models`, refused if it is
    any other file."""
    import nemo.collections.asr as nemo_asr

    got = sha256(checkpoint)
    name = next((m for m in models if CHECKPOINTS[m] == got), None)
    if name is None:
        raise SystemExit(f"{checkpoint}: SHA-256 {got}, not that of " + ", ".join(models))
    model = nemo_asr.models.ASRModel.restore_from(str(checkpoint), map_location="cpu")
    model.eval()
    return name, model


def lookaheads(model) -> dict[int, int]:
    """Each right context the checkpoint streams at, and its lookahead in
    ms, 80 (R + 1), smallest first."""
    return {right: 80 * (right + 1) for right in sorted({r for _, r in model.encoder.att_context_size_all})}


def prompted(model) -> bool:
    """Whether the model takes a language prompt (NeMo's PromptStreamingMixin)."""
    return bool(getattr(model, "concat", False)) and hasattr(model, "set_inference_prompt")


def set_lookahead(model, right: int) -> dict:
    """Streams `model` at right context `right`, at the left context the
    checkpoint pairs with it; the window NeMo's buffer builds with
    pad_and_drop_preencoded, as meta.json frames it."""
    left = next(l for l, r in model.encoder.att_context_size_all if r == right)
    model.encoder.set_default_att_context_size([left, right])
    model.encoder.setup_streaming_params()
    cfg = model.encoder.streaming_cfg
    pre = cfg.pre_encode_cache_size[1]
    framing = {"first": cfg.chunk_size[1], "window": cfg.chunk_size[1] + pre, "shift": cfg.shift_size[1],
               "frames": cfg.valid_out_len}
    # The framing: 8(R+1) new frames behind 9 pre-encode frames, R+1 encoder frames out.
    shift = 8 * (right + 1)
    want = {"first": shift, "window": shift + 9, "shift": shift, "frames": right + 1}
    if framing != want:
        raise SystemExit(f"R={right}: NeMo frames windows as {framing}, VoxASR frames them as {want}")
    return framing


class Framing:
    """crates/engine/src/framing.rs, the parts a close needs."""

    def __init__(self, first, window, shift, frames):
        self.first, self.window, self.shift, self.frames = first, window, shift, frames
        self.sub = shift // frames

    def end(self, k):
        return self.first + self.shift * k

    def cut(self, samples, hop):
        if samples == 0:
            return 0
        last = (samples + hop // 2 - 1) // hop
        lag = self.first - self.shift
        return 0 if last < lag else (last - lag) // self.sub + 1

    def windows_for(self, cut):
        return -(-cut // self.frames)

    def windows_to_close(self, cut):
        w = self.windows_for(cut)
        return w + -(-CLOSE_FRAMES // self.frames) if w else 0

    def samples_for(self, k, hop, win):
        return hop * (self.end(k) - 1) + win // 2


def padded(audio: np.ndarray, framing: dict, hop: int, win: int) -> tuple[np.ndarray, int]:
    """The clip with the zeros a close adds, and the windows it runs: those
    that cover the cut, then windows of zeros covering CLOSE_FRAMES more
    encoder frames."""
    f = Framing(**framing)
    windows = f.windows_to_close(f.cut(len(audio), hop))
    n = max(len(audio), f.samples_for(windows - 1, hop, win)) if windows else len(audio)
    return np.concatenate([audio, np.zeros(n - len(audio), dtype="float32")]), windows


FIRST_PAD = 0.0


def buffer(model, pad_and_drop: bool):
    """NeMo's `CacheAwareStreamingAudioBuffer`, its first window's pre-encode
    frames at FIRST_PAD as NeMo 3.0.0 has them. Every buffer
    the tools build comes from here."""
    from nemo.collections.asr.parts.utils import streaming_utils

    # NeMo c02239ab (#16273) pads them with log-mel silence under
    # pad_and_drop_preencoded, read from this module global as it iterates.
    was = getattr(streaming_utils, "ZERO_LEVEL_SPEC_DB_VAL", None)
    if was != FIRST_PAD:
        print(f"first window's pre-encode pad: {FIRST_PAD} (ZERO_LEVEL_SPEC_DB_VAL was {was})", file=sys.stderr, flush=True)
        streaming_utils.ZERO_LEVEL_SPEC_DB_VAL = FIRST_PAD
    return streaming_utils.CacheAwareStreamingAudioBuffer(
        model, online_normalization=False, pad_and_drop_preencoded=pad_and_drop
    )


def windows(model, audio: np.ndarray, count: int, pad_and_drop: bool = True):
    """NeMo's buffer over `audio`: (features [1, mels, window], length) for
    its first `count` windows, every one full; all of them if `count` is None."""
    buf = buffer(model, pad_and_drop)
    buf.preprocessor = buf.preprocessor.to("cpu")
    buf.append_processed_signal(buf.preprocess_audio(audio, device="cpu")[0])
    out = []
    for chunk, length in buf:
        if count is not None and len(out) == count:
            break
        if count is not None and int(length[0]) != chunk.shape[-1]:
            raise SystemExit(f"window {len(out)} of {count} is short: {int(length[0])} of {chunk.shape[-1]} frames")
        out.append((chunk, length, buf.is_buffer_empty()))
    if count is not None and len(out) != count:
        raise SystemExit(f"NeMo's buffer gave {len(out)} windows, not {count}")
    return out


def projected(model, enc):
    """The language prompt over the encoder output (NeMo's
    PromptStreamingMixin._apply_prompt_to_encoded), in float32 with autocast
    off as NeMo's cache-aware streaming wrapper runs it: in fp16 the one-hot
    prompt is lost beside the encoder's activations. As it is without one."""
    if not prompted(model):
        return enc
    with torch.autocast(enc.device.type, enabled=False):
        return model._apply_prompt_to_encoded(enc.float()).to(enc.dtype)


def tokens(model, chunks, pad_and_drop: bool = True, encoded: list | None = None, device: str = "cpu",
           fp16: bool = False) -> list[list[int]]:
    """NeMo's tokens over `chunks`, one stream: [id, encoder frame] each,
    and each window's encoder output appended to `encoded` if given.
    Greedy search runs one encoder frame at a time so each token has its
    frame; the window's tokens must equal NeMo's search over the whole
    window. With `fp16`, under autocast as NeMo's streaming wrapper runs."""
    cache = model.encoder.get_initial_cache_state(batch_size=1, device=torch.device(device))
    drop = model.encoder.streaming_cfg.drop_extra_pre_encoded
    per_frame, per_window = None, None
    out = []
    frame = 0
    with torch.inference_mode(), torch.autocast(device, dtype=torch.float16, enabled=fp16):
        for step, (chunk, length, last) in enumerate(chunks):
            chunk, length = chunk.to(device), length.to(device)
            enc, enc_len, *cache = model.encoder.cache_aware_stream_step(
                processed_signal=chunk, processed_signal_length=length,
                cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                keep_all_outputs=last, drop_extra_pre_encoded=drop if pad_and_drop or step > 0 else 0)
            enc = projected(model, enc)
            if encoded is not None:
                encoded.append(enc.float().cpu().numpy())
            per_window = model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=enc, encoded_lengths=enc_len, return_hypotheses=True, partial_hypotheses=per_window)
            for t in range(int(enc_len[0])):
                before = len(ids(per_frame[0])) if per_frame else 0
                per_frame = model.decoding.rnnt_decoder_predictions_tensor(
                    encoder_output=enc[:, :, t:t + 1], encoded_lengths=torch.tensor([1], device=device),
                    return_hypotheses=True,
                    partial_hypotheses=per_frame)
                out.extend([i, frame] for i in ids(per_frame[0])[before:])
                frame += 1
            if [t[0] for t in out] != ids(per_window[0]):
                raise SystemExit(f"window {step}: NeMo's search frame by frame differs from its search over the window")
    return out


def ids(hyp) -> list[int]:
    y = hyp.y_sequence
    return [int(i) for i in (y.tolist() if hasattr(y, "tolist") else y)]


def clips(directory: Path) -> list[tuple[str, np.ndarray]]:
    import json

    index = json.loads((directory / "clips.json").read_text())
    return [(c["id"], np.fromfile(directory / f"{c['id']}.s16", dtype="<i2").astype("float32") / 32768.0)
            for c in index]


def reference(model, right: int, audio: np.ndarray, language: str | None = None, device: str = "cpu",
              fp16: bool = False) -> list[list[int]]:
    """NeMo's tokens for one clip at right context `right`, as the engine
    runs it: padded for its close, every window full, at the language prompt
    `language` where the model has one."""
    framing = set_lookahead(model, right)
    if prompted(model):
        model.set_inference_prompt(language)
    p = model.preprocessor.featurizer
    x, count = padded(audio, framing, p.hop_length, p.win_length)
    return tokens(model, windows(model, x, count), device=device, fp16=fp16) if count else []
