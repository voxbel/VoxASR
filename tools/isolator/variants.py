# Adapts inworld-voice-isolation 1.0.0's streaming._attend_lane: see crates/backend-cuda/src/isolator/NOTICE.
"""The FP8 history variant's store and its measure, as tools/isolator's captures and checks use them: the package's
attention with a store on each key and value it writes (`history`), the store itself (`fp8`), the realtime
checkpoint (`load`) and the signal-to-difference ratio (`sdr_db`). The package and checkpoint are installed apart."""

import contextlib
import math
from pathlib import Path

import numpy as np

E4M3_MAX = 448.0


def fp8(x):
    """x rounded to FP8 E4M3, one scale for each vector of its last axis (a head's key or value at one frame): the
    vector's largest magnitude over 448, kept in fp32. Back in x's own dtype."""
    import torch

    f = x.float()
    amax = f.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax / E4M3_MAX, torch.ones_like(amax))
    return ((f / scale).to(torch.float8_e4m3fn).float() * scale).to(x.dtype)


STORES = {"fp8": fp8}


@contextlib.contextmanager
def history(store, count: list | None = None):
    """streaming._attend_lane with `store` on each key and value it writes, and with `count` the bytes of keys and
    values each call reads added to count[0]. None and None: the package's own."""
    import torch
    from inworld.voice_isolation import model as modeling
    from inworld.voice_isolation import streaming

    if store is None and count is None:
        yield
        return
    original = streaming._attend_lane
    keep = store or (lambda x: x)

    def attend(state, cache, query, key, value):
        frames = key.shape[1]
        if state.end + frames > cache.capacity:
            streaming._compact(state, cache)
        streaming._reserve(state, state.end + frames, cache.capacity, key, value)
        first = state.end
        cos, sin = cache.tables(first, first + frames, query.dtype)
        state.keys[:, :, first: first + frames] = keep(modeling.apply_rope(key.transpose(1, 2), cos, sin))
        state.values[:, :, first: first + frames] = keep(value.transpose(1, 2))
        state.end = first + frames
        past = min(first, cache.frames)
        if count is not None:
            rows, heads, _, size = state.keys.shape
            count[0] += 2 * rows * heads * (past + frames) * size * state.keys.element_size()
        return torch.nn.functional.scaled_dot_product_attention(
            modeling.apply_rope(query.transpose(1, 2), cos, sin),
            state.keys[:, :, first - past: state.end],
            state.values[:, :, first - past: state.end],
            attn_mask=cache.mask(frames, past))

    streaming._attend_lane = attend
    try:
        yield
    finally:
        streaming._attend_lane = original


def sdr_db(reference: np.ndarray, other: np.ndarray) -> float:
    """The signal-to-difference ratio of `other` against `reference`, in dB: inf where they are equal."""
    r, o = np.asarray(reference, dtype=np.float64), np.asarray(other, dtype=np.float64)
    if r.shape != o.shape:
        raise ValueError(f"{r.shape} against {o.shape}")
    diff = float(np.sum((o - r) ** 2))
    return math.inf if diff == 0 else 10 * math.log10(float(np.sum(r ** 2)) / diff)


def load(device, checkpoint: Path | None = None):
    """The realtime checkpoint: by default the registry's file at its pinned revision, its sha256 checked."""
    from inworld.voice_isolation import isolator as package
    from inworld.voice_isolation import registry

    return package.load_model(str(checkpoint) if checkpoint else registry.resolve(registry.REPO_ID, "streaming"),
                              device)
