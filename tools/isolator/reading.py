# Reads inworld-voice-isolation 1.0.0's model.py and streaming.py: see crates/backend-cuda/src/isolator/NOTICE.
"""Float64 NumPy readings of the Voice Isolator's modules: what each of the
runtime's kernels and blocks computes, in exact arithmetic, from the inputs the package gave it. The readings follow
the package's own modules (model.py, streaming.py) and are checked against them (with_package.py).

Tokens are [band][frame] rows of one lane, as the runtime lays them out: token = band * frames + frame.
"""

import math

import numpy as np
from scipy.special import erfc

WIDTH, HEADS, HEAD, BANDS = 512, 8, 64, 46
INNER, STATE, CONV, DT_RANK = 1024, 16, 4, 32
EPS = 1e-5


def f64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def layer_norm(x, g, b, magnitudes=False) -> np.ndarray:
    """torch.nn.LayerNorm(512): the biased variance of the centred values, eps 1e-5. With `magnitudes`, each
    output's terms: |g c / s| + |b| + |g| mean|x| / s, s the deviation (the mean's sum enters each centred value)."""
    x = f64(x)
    c = x - x.mean(-1, keepdims=True)
    s = np.sqrt((c * c).mean(-1, keepdims=True) + EPS)
    if magnitudes:
        return np.abs(c / s * f64(g)) + np.abs(f64(b)) + np.abs(f64(g)) * np.abs(x).mean(-1, keepdims=True) / s
    return c / s * f64(g) + f64(b)


def linear(x, w, b=None) -> np.ndarray:
    """torch.nn.Linear: x W^T (+ b), W [out][in]."""
    y = f64(x) @ f64(w).T
    return y if b is None else y + f64(b)


def gelu(x) -> np.ndarray:
    """torch.nn.GELU(): 0.5 x (1 + erf(x / sqrt 2)), as 0.5 x erfc(-x / sqrt 2), which does not cancel for negative
    x."""
    x = f64(x)
    return 0.5 * x * erfc(-x / math.sqrt(2))


def silu(x) -> np.ndarray:
    x = f64(x)
    return x / (1 + np.exp(-x))


def softplus(x) -> np.ndarray:
    """torch.nn.functional.softplus: beta 1, linear past 20."""
    x = f64(x)
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def rope(x, positions, magnitudes=False) -> np.ndarray:
    """model.apply_rope with model.rope_tables' angles, exactly: x [..., position, 64], each position's angle
    p * 10000^(-i / 32) for the first half's i; (x1 c - x2 s, x1 s + x2 c). With `magnitudes`, each output's
    terms, its two products' magnitudes summed."""
    x = f64(x)
    half = HEAD // 2
    inv = 10000.0 ** (-np.arange(half) / half)
    ang = f64(positions)[:, None] * inv[None, :]
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    if magnitudes:
        x1, x2, c, s = np.abs(x1), np.abs(x2), np.abs(c), np.abs(s)
        return np.concatenate((x1 * c + x2 * s, x1 * s + x2 * c), axis=-1)
    return np.concatenate((x1 * c - x2 * s, x1 * s + x2 * c), axis=-1)


# The OCP 8-bit floating point spec's E4M3 (bias 7, subnormals, no infinities, S.1111.111 NaN): its 127
# non-negative finite values in code order.
E4M3_MAX = 448.0
E4M3 = np.array([m / 512 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7) for e in range(16) for m in range(8)][:127])


def e4m3_value(c) -> np.ndarray:
    """E4M3 codes' values, float64."""
    c = np.asarray(c, np.uint8)
    v = np.where(c & 0x7f == 0x7f, np.nan, E4M3[np.minimum(c & 0x7f, 126)])
    return np.where(c & 0x80, -v, v)


def e4m3(x) -> np.ndarray:
    """Each of x's float32 values to its nearest E4M3 code, a tie to the even code, past 448 to 448 (CUDA's
    __NV_SATFINITE; torch gives NaN from 480 up, past any head's own largest)."""
    x = np.asarray(x, np.float32)
    a = np.abs(x.astype(np.float64))
    i = np.clip(np.searchsorted(E4M3, a), 1, 126)
    below, above = a - E4M3[i - 1], E4M3[i] - a
    c = np.where(below < above, i - 1, np.where(above < below, i, np.where((i - 1) % 2 == 0, i - 1, i)))
    c = np.where(a >= E4M3_MAX, 126, c).astype(np.uint8)
    return c | (np.signbit(x).astype(np.uint8) << 7)


def bf16_of(x) -> np.ndarray:
    """float32 values rounded to bfloat16, ties to even, as float32."""
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return b.astype(np.uint32).view(np.float32)


def fp8_store(x):
    """Section 3's FP8 history store (variants.py's fp8) as it ran, on the GPU, on x's last axis, each
    a head's key or value at a frame: its largest magnitude over 448 (1 for zeros), each element divided by it in
    float32 and rounded to E4M3. torch on the GPU divides by a number as times its float reciprocal, so the scale is
    the largest magnitude times float32(1 / 448). Returns the codes and the scales, the last axis dropped."""
    f = np.asarray(x, np.float32)
    amax = np.abs(f).max(-1)
    scale = np.where(amax > 0, amax * (np.float32(1) / np.float32(E4M3_MAX)), np.float32(1)).astype(np.float32)
    return e4m3(f / scale[..., None]), scale


def fp8_load(codes, scales) -> np.ndarray:
    """Stored codes read back as the FP8 history variant holds a bf16 key or value: each code's value times its head's
    scale in float32, rounded to bf16."""
    v = e4m3_value(codes).astype(np.float32) * np.asarray(scales, np.float32)[..., None]
    return bf16_of(v)


def heads(t) -> np.ndarray:
    """[..., 512] as [..., head, 64]."""
    t = f64(t)
    return t.reshape(*t.shape[:-1], HEADS, HEAD)


def time_attention(q, keys, values, first, window=1200, magnitudes=False) -> np.ndarray:
    """streaming._attend_lane's attention for one lane: q [row][frame][head][dim] (rotated), keys and values
    [row][head][slot][dim] holding slots 0 to first + frames - 1 (rotated keys); each frame at position first + f
    sees the slots up to itself within the window. Returns [row][frame][head][dim]; with `magnitudes`, each
    output's terms, sum_j p_j |v_j|."""
    q, k, v = f64(q), f64(keys), f64(values)
    if magnitudes:
        v = np.abs(v)
    rows, frames = q.shape[:2]
    out = np.zeros_like(q)
    for f in range(frames):
        pos = first + f
        lo = max(0, pos - window + 1)
        s = np.einsum("rhd,rhjd->rhj", q[:, f], k[:, :, lo: pos + 1]) / math.sqrt(HEAD)
        s = np.exp(s - s.max(-1, keepdims=True))
        p = s / s.sum(-1, keepdims=True)
        out[:, f] = np.einsum("rhj,rhjd->rhd", p, v[:, :, lo: pos + 1])
    return out


def exclusive(o, v) -> np.ndarray:
    """model.exclusive: each output less its component along its own value, the value's square at least 1e-6."""
    o, v = f64(o), f64(v)
    coef = (o * v).sum(-1, keepdims=True) / np.maximum((v * v).sum(-1, keepdims=True), 1e-6)
    return o - coef * v


def band_attention(qkv, frames, magnitudes=False) -> np.ndarray:
    """_BandTransformer's attention across one lane's bands: qkv [token][1536] (q, k, v by head), every band
    seeing every band at each frame. Returns [token][head][dim]; with `magnitudes`, each output's terms,
    sum_j p_j |v_j|."""
    t = f64(qkv).reshape(BANDS, frames, 3, HEADS, HEAD)
    q, k, v = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    if magnitudes:
        v = np.abs(v)
    s = np.einsum("bfhd,cfhd->fhbc", q, k) / math.sqrt(HEAD)
    s = np.exp(s - s.max(-1, keepdims=True))
    p = s / s.sum(-1, keepdims=True)
    return np.einsum("fhbc,cfhd->bfhd", p, v).reshape(BANDS * frames, HEADS, HEAD)


def sequences(frames: int, across: bool, backward: bool) -> list[np.ndarray]:
    """The token indices of each sequence, in order: along a band's frames, or across a frame's bands."""
    if not across:
        return [np.arange(b * frames, (b + 1) * frames) for b in range(BANDS)]
    order = np.arange(BANDS)[::-1] if backward else np.arange(BANDS)
    return [order * frames + f for f in range(frames)]


def conv_silu(xz, w, bias, frames, tail=None, across=False, backward=False):
    """Mamba's causal depthwise convolution of width 4 on in_proj's first half, then SiLU: along time from the
    3 frames before (tail [band][channel][3]), across the bands from zeros. Returns the output [token][channel]
    and, along time, the new tail."""
    u = f64(xz)[:, :INNER]
    w = f64(w).reshape(INNER, CONV)
    out = np.zeros_like(u)
    new_tail = None if across else np.zeros((BANDS, INNER, CONV - 1))
    for s, seq in enumerate(sequences(frames, across, backward)):
        hist = np.zeros((CONV - 1, INNER)) if across else f64(tail[s]).T
        x = np.concatenate((hist, u[seq]), axis=0)
        for i, tok in enumerate(seq):
            out[tok] = (x[i: i + CONV] * w.T).sum(0) + f64(bias)
        if not across:
            new_tail[s] = x[-(CONV - 1):].T
    return silu(out), new_tail


def scan(u, delta, bc, xz, a_log, d, frames, state=None, across=False, backward=False, magnitudes=False):
    """scan.selective_scan_reference: h = exp(delta a) h + delta b u, y = c . h + d u, y times SiLU(z),
    a = -exp(A_log). u and delta [token][channel], bc [token][32] (b then c), z in_proj's second half. Along time
    the state [band][channel][16] is carried; across the bands it starts at zero. Returns y and the new state; with
    `magnitudes`, each output's terms (the scan of |u|, |b|, |c|, |d| and the state's magnitudes, times |SiLU(z)|)
    and the state's."""
    u, delta, bc, z, d = f64(u), f64(delta), f64(bc), f64(xz)[:, INNER:], f64(d)
    gate = silu(z)
    if magnitudes:
        u, bc, d, gate = np.abs(u), np.abs(bc), np.abs(d), np.abs(gate)
        state = None if state is None else np.abs(f64(state))
    a = -np.exp(f64(a_log))
    y = np.zeros_like(u)
    new_state = None if across else np.zeros((BANDS, INNER, STATE))
    for s, seq in enumerate(sequences(frames, across, backward)):
        h = np.zeros((INNER, STATE)) if across else f64(state[s]).copy()
        for tok in seq:
            h = np.exp(delta[tok][:, None] * a) * h + (delta[tok] * u[tok])[:, None] * bc[tok][None, :STATE]
            y[tok] = (h * bc[tok][None, STATE:]).sum(-1) + d * u[tok]
        if not across:
            new_state[s] = h
    return y * gate, new_state


def weights(get, at: str) -> dict:
    """A block's tensors under `at` (e.g. "blocks.2"), from `get(name) -> array`."""
    return _Prefixed(get, at)


class _Prefixed:
    def __init__(self, get, at):
        self.get, self.at = get, at

    def __getitem__(self, name):
        return f64(self.get(f"{self.at}.{name}"))


def attention_block(w, x, keys, values, first, frames, store=None):
    """DualPathAttention at its streaming position on one lane (streaming._attend): x [token][512];
    keys and values the lane's history [band][head][slot][dim] for slots 0 to first - 1, `store` (if any) on each
    of the step's keys and values as it is written. Returns the block's output and the history with the step's slots
    written."""
    x = f64(x)
    tt = "time_transformer"
    n1 = layer_norm(x, w[f"{tt}.norm1.weight"], w[f"{tt}.norm1.bias"])
    qkv = linear(n1, w[f"{tt}.attn.qkv.weight"], w[f"{tt}.attn.qkv.bias"])
    t = qkv.reshape(BANDS, frames, 3, HEADS, HEAD)
    pos = first + np.arange(frames)
    q = rope(t[:, :, 0].transpose(0, 2, 1, 3), pos).transpose(0, 2, 1, 3)
    k_new = rope(t[:, :, 1].transpose(0, 2, 1, 3), pos)
    v_new = t[:, :, 2].transpose(0, 2, 1, 3)
    if store is not None:
        k_new, v_new = f64(store(k_new)), f64(store(v_new))
    keys = np.concatenate((f64(keys)[:, :, :first], k_new), axis=2)
    values = np.concatenate((f64(values)[:, :, :first], v_new), axis=2)
    att = time_attention(q, keys, values, first)
    exc = exclusive(att, t[:, :, 2]).reshape(BANDS * frames, WIDTH)
    x1 = x + linear(exc, w[f"{tt}.attn.proj.weight"], w[f"{tt}.attn.proj.bias"])
    n2 = layer_norm(x1, w[f"{tt}.norm2.weight"], w[f"{tt}.norm2.bias"])
    x2 = x1 + linear(gelu(linear(n2, w[f"{tt}.ffn.0.weight"], w[f"{tt}.ffn.0.bias"])), w[f"{tt}.ffn.3.weight"],
                     w[f"{tt}.ffn.3.bias"])
    bt = "band_transformer"
    b1 = layer_norm(x2, w[f"{bt}.norm1.weight"], w[f"{bt}.norm1.bias"])
    bqkv = linear(b1, w[f"{bt}.self_attn.in_proj_weight"], w[f"{bt}.self_attn.in_proj_bias"])
    batt = band_attention(bqkv, frames).reshape(BANDS * frames, WIDTH)
    x3 = x2 + linear(batt, w[f"{bt}.self_attn.out_proj.weight"], w[f"{bt}.self_attn.out_proj.bias"])
    b2 = layer_norm(x3, w[f"{bt}.norm2.weight"], w[f"{bt}.norm2.bias"])
    x4 = x3 + linear(gelu(linear(b2, w[f"{bt}.linear1.weight"], w[f"{bt}.linear1.bias"])), w[f"{bt}.linear2.weight"],
                     w[f"{bt}.linear2.bias"])
    return x4, keys, values


def mamba(w, at, x, frames, tail=None, state=None, across=False, backward=False):
    """One Mamba (model.Mamba.forward) on one lane: in_proj, the convolution and SiLU, the x and dt products,
    softplus, the scan and out_proj. Returns its output and, along time, the new tail and state."""
    xz = linear(x, w[f"{at}.in_proj.weight"])
    u, new_tail = conv_silu(xz, w[f"{at}.conv1d.weight"], w[f"{at}.conv1d.bias"], frames, tail, across, backward)
    xdbl = linear(u, w[f"{at}.x_proj.weight"])
    delta = softplus(linear(xdbl[:, :DT_RANK], w[f"{at}.dt_proj.weight"]) + w[f"{at}.dt_proj.bias"])
    y, new_state = scan(u, delta, xdbl[:, DT_RANK:], xz, w[f"{at}.A_log"], w[f"{at}.D"], frames, state, across,
                        backward)
    return linear(y, w[f"{at}.out_proj.weight"]), new_tail, new_state


def mamba_block(w, x, tail, state, frames):
    """DualPathMamba at its streaming position on one lane (streaming._scan): the time Mamba from its carried
    tail and state, its output_proj and norm, then both band Mambas, their output_proj and norm. Returns the
    block's output, the new tail and the new state."""
    x = f64(x)
    fwd, new_tail, new_state = mamba(w, "time_mamba.forward_blocks", x, frames, tail, state)
    t = x + layer_norm(linear(fwd + x, w["time_mamba.output_proj.weight"], w["time_mamba.output_proj.bias"]),
                       w["time_mamba.norm.weight"], w["time_mamba.norm.bias"])
    f, _, _ = mamba(w, "freq_mamba.forward_blocks", t, frames, across=True)
    b, _, _ = mamba(w, "freq_mamba.backward_blocks", t, frames, across=True, backward=True)
    cat = np.concatenate((f + t, b + t), axis=-1)
    out = t + layer_norm(linear(cat, w["freq_mamba.output_proj.weight"], w["freq_mamba.output_proj.bias"]),
                         w["freq_mamba.norm.weight"], w["freq_mamba.norm.bias"])
    return out, new_tail, new_state


# ---- One stream's analysis, encoder, decoder and synthesis (streaming.Stream, _PackedBands) ----------------

N_FFT, HOP, BINS = 2048, 480, 1025
CORRECTION_BOUND = 0.5


def hann() -> np.ndarray:
    """torch.hann_window(2048), periodic, in float64."""
    return 0.5 - 0.5 * np.cos(2 * math.pi * np.arange(N_FFT) / N_FFT)


def analysis(frames, window=None) -> np.ndarray:
    """Stream._analyze's rfft of each windowed frame [count][N_FFT]: [count][BINS][2] (real, imaginary)."""
    w = hann() if window is None else f64(window)
    s = np.fft.rfft(f64(frames) * w, axis=-1)
    return np.stack([s.real, s.imag], axis=-1)


def band_edges() -> list[tuple[int, int]]:
    """model.band_edges for the realtime checkpoint (crates/backend-cuda/src/isolator.rs band_edges)."""
    plan = [(100, 1000), (250, 4000), (500, 8000), (1000, 16000), (2000, 24000)]
    hz = 48_000 / N_FFT
    edges, start = [], 0
    for width_hz, upto_hz in plan:
        width, upto = max(1, round(width_hz / hz)), min(round(upto_hz / hz), BINS)
        while start < upto:
            end = min(start + width, upto)
            edges.append((start, end))
            start = end
    if start < BINS:
        edges.append((start, BINS))
    return edges


def encoder_norm(spec, g, b) -> list[np.ndarray]:
    """_PackedBands.encode's per-band layer norm: each band's components [frame][2 x width] of spec
    [frame][BINS][2], normed over its own count (biased variance, eps 1e-5), with its affine g[band], b[band]."""
    comps = f64(spec).reshape(len(spec), -1)
    out = []
    for band, (start, end) in enumerate(band_edges()):
        x = comps[:, 2 * start:2 * end]
        c = x - x.mean(-1, keepdims=True)
        out.append(c / np.sqrt((c * c).mean(-1, keepdims=True) + EPS) * f64(g[band]) + f64(b[band]))
    return out


def decoder_in(x, scale1, shift, g, b) -> np.ndarray:
    """_PackedBands.decode's input: x [token][WIDTH] (one band's), times 1 + scale, plus shift, a layer norm with
    no affine, then the band's affine g, b."""
    y = f64(x) * f64(scale1) + f64(shift)
    c = y - y.mean(-1, keepdims=True)
    return c / np.sqrt((c * c).mean(-1, keepdims=True) + EPS) * f64(g) + f64(b)


def blend_f32(raw_a, raw_b, weight) -> np.ndarray:
    """Stream._windowed's blend in float32, each operation rounded as the package's: a (1 - w) + b w."""
    f = np.float32
    w = np.asarray(weight, f).reshape(-1, *([1] * (np.ndim(raw_a) - 1)))
    return (np.asarray(raw_a, f) * (f(1) - w) + np.asarray(raw_b, f) * w).astype(f)


def correction(spec, raw) -> np.ndarray:
    """model.correction: spectrum S [..][BINS][2] and raw [..][BINS][4] to the change S (2 tanh r0 + 2i tanh r1)
    plus tanh(r2, r3), its norm held to at most 1, times 0.5 |S|; [..][BINS][2]."""
    s, r = f64(spec), f64(raw)
    sc = s[..., 0] + 1j * s[..., 1]
    mask = 2 * np.tanh(r[..., 0]) + 2j * np.tanh(r[..., 1])
    c = np.tanh(r[..., 2:])
    c = c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1)
    d = sc * mask + (c[..., 0] + 1j * c[..., 1]) * CORRECTION_BOUND * np.abs(sc)
    return np.stack([d.real, d.imag], axis=-1)


def synthesis(delta, window=None) -> np.ndarray:
    """irfft(delta, n=N_FFT) times the window: [..][N_FFT] from [..][BINS][2]."""
    w = hann() if window is None else f64(window)
    d = f64(delta)
    return np.fft.irfft(d[..., 0] + 1j * d[..., 1], n=N_FFT, axis=-1) * w


def released(audio, frames: dict[int, np.ndarray], start: int, count: int, window=None) -> np.ndarray:
    """Stream._release of samples start..start + count: the input plus the overlap-added frames (frame t at
    t x HOP - N_FFT / 2) over the squared window's sum, at least 1e-11."""
    w = hann() if window is None else f64(window)
    ola, env = np.zeros(count), np.zeros(count)
    for t, fr in frames.items():
        lo = t * HOP - N_FFT // 2
        for n in range(max(0, start - lo), min(N_FFT, start + count - lo)):
            ola[lo + n - start] += fr[n]
            env[lo + n - start] += w[n] * w[n]
    return f64(audio)[start:start + count] + ola / np.maximum(env, 1e-11)
