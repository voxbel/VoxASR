"""The float64 readings (reading.py) against the package's own modules run in float64, on the CPU: one attention
block and one Mamba block at their streaming position (streaming._attend, streaming._scan) on one lane, random
weights at the checkpoint's widths, a lane just started and one carrying history and state.

Where the package computes in float32 whatever its inputs (its rope tables, model.exclusive, the scan, and
Mamba's step size), the attention block's are replaced by float64 equivalents and match to 1e-9; the Mamba
block's step size stays float32, so it matches to 1e-5.

Needs inworld-voice-isolation 1.0.0, so CI's discover does not pick it up:

    python -I -m unittest discover -s tools/isolator -p with_package.py
"""

import contextlib
import unittest

import numpy as np
import torch
from inworld.voice_isolation import model as modeling
from inworld.voice_isolation import scan as scanning
from inworld.voice_isolation import streaming

import reading

FRAMES = 2


def config() -> modeling.VoiceIsolatorConfig:
    return modeling.VoiceIsolatorConfig(width=512, num_heads=8, causal=True, lookahead_frames=2,
                                        lookahead_frames_choices=(0, 2, 4), attention_window_frames=1200)


def drawn(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    """Every parameter drawn, layer norms near 1, A_log as the package starts it."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("A_log"):
                continue
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g, dtype=torch.float64))
            elif p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) / p[0].numel() ** 0.5)
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=g, dtype=torch.float64))
    return module.double().eval()


def exact_exclusive(output, value):
    coefficient = (output * value).sum(-1, keepdim=True) / (value * value).sum(-1, keepdim=True).clamp_min(1e-6)
    return output - coefficient * value


def exact_scan(u, delta, a, b, c, d, z=None, state=None):
    """scan.selective_scan_reference without its casts to float32."""
    batch, frames, channels = u.shape
    h = u.new_zeros(batch, channels, a.shape[-1]) if state is None else state
    ys = []
    for t in range(frames):
        h = torch.exp(delta[:, t, :, None] * a) * h + delta[:, t, :, None] * b[:, t, None, :] * u[:, t, :, None]
        ys.append((h * c[:, t, None, :]).sum(-1) + d * u[:, t])
    y = torch.stack(ys, 1)
    if z is not None:
        y = y * torch.nn.functional.silu(z)
    return y, h


@contextlib.contextmanager
def exact():
    saved = (modeling.exclusive, scanning.selective_scan)
    modeling.exclusive, scanning.selective_scan = exact_exclusive, exact_scan
    try:
        yield
    finally:
        modeling.exclusive, scanning.selective_scan = saved


def exact_cache(frames: int) -> streaming._AttentionCache:
    cache = streaming._AttentionCache(frames, 1800, 64, 1200, "cpu")
    half = 32
    inv = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
    ang = torch.outer(torch.arange(1800, dtype=torch.float64), inv)
    cache.cos, cache.sin = ang.cos(), ang.sin()
    return cache


def tokens(x: torch.Tensor) -> np.ndarray:
    """[1][band][frame][width] as the runtime's [band * frames + frame][width]."""
    return x[0].reshape(-1, x.shape[-1]).numpy()


class AttentionBlock(unittest.TestCase):
    def setUp(self):
        self.block = drawn(modeling.DualPathAttention(config()), 0)
        self.w = _Named(self.block)
        self.rng = np.random.default_rng(1)

    def step(self, state, cache, x):
        with torch.no_grad(), exact():
            return streaming._attend(self.block, torch.from_numpy(x), [state], cache)

    def test_the_reading_is_the_package_block_on_a_new_lane_and_after_history(self):
        state, cache = streaming._AttentionState(), exact_cache(1200)
        for step in range(6):
            x = self.rng.normal(0, 1, (1, 46, FRAMES, 512))
            first = state.end
            keys = state.keys.numpy() if state.keys is not None else np.zeros((46, 8, 0, 64))
            values = state.values.numpy() if state.values is not None else np.zeros((46, 8, 0, 64))
            want = tokens(self.step(state, cache, x))
            got, k, v = reading.attention_block(self.w, tokens(torch.from_numpy(x)), keys, values, first, FRAMES)
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=f"step {step}")
            np.testing.assert_allclose(k, state.keys[:, :, : state.end].numpy(), rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(v, state.values[:, :, : state.end].numpy(), rtol=1e-9, atol=1e-12)


class MambaBlock(unittest.TestCase):
    def setUp(self):
        self.block = drawn(modeling.DualPathMamba(config()), 2)
        self.w = _Named(self.block)
        self.rng = np.random.default_rng(3)

    def test_the_reading_is_the_package_block_from_zero_state_and_carried_state(self):
        state = streaming._MambaState()
        tail = np.zeros((46, 1024, 3))
        ssm = np.zeros((46, 1024, 16))
        for step in range(4):
            x = self.rng.normal(0, 1, (1, 46, FRAMES, 512))
            with torch.no_grad(), exact():
                want = tokens(streaming._scan(self.block, torch.from_numpy(x), [state]))
            got, tail, ssm = reading.mamba_block(self.w, tokens(torch.from_numpy(x)), tail, ssm, FRAMES)
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5, err_msg=f"step {step}")
            np.testing.assert_allclose(tail, state.carried[0].numpy(), rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(ssm, state.carried[1].numpy(), rtol=1e-5, atol=1e-5)


def small_network(seed: int = 0) -> modeling.VoiceIsolatorNetwork:
    """The package's network at a small random config, the checkpoint's shape but its widths (as the reference
    measurement's tests against the package built it)."""
    cfg = modeling.VoiceIsolatorConfig(width=32, num_heads=2, causal=True, lookahead_frames=2,
                                       lookahead_frames_choices=(0, 2, 4), mode_film=True, attention_window_frames=1200)
    torch.manual_seed(seed)
    m = modeling.VoiceIsolatorNetwork(cfg)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.weight.copy_(1 + 0.1 * torch.randn(mod.weight.shape, generator=g))
                mod.bias.copy_(0.1 * torch.randn(mod.bias.shape, generator=g))
            elif isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d)):
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=g) / mod.weight[0].numel() ** 0.5)
                if mod.bias is not None:
                    mod.bias.copy_(0.05 * torch.randn(mod.bias.shape, generator=g))
            elif isinstance(mod, torch.nn.Embedding):
                mod.weight.copy_(0.1 * torch.randn(mod.weight.shape, generator=g))
        m.band_embedding.copy_(0.1 * torch.randn(m.band_embedding.shape, generator=g))
    return m.eval()


class Fp8Store(unittest.TestCase):
    """reading.py's store against torch's float8_e4m3fn with the FP8 history variant's arithmetic as it ran on the GPU
    (with_card.py checks the variant itself there): the scale amax times float32(1 / 448), each element divided by it.
    Random bf16 heads of every scale, a head of zeros, heads with subnormal elements."""

    def test_the_reading_stores_and_reads_back_as_torch(self):
        g = torch.Generator().manual_seed(20261123)
        x = torch.randn(4000, 64, generator=g) * torch.exp2(torch.randint(-20, 12, (4000, 1), generator=g).float())
        x[0] = 0
        x[1, 1:] *= 2 ** -14
        x = x.to(torch.bfloat16)
        codes, scales = reading.fp8_store(x.float().numpy())
        f = x.float()
        amax = f.abs().amax(-1, keepdim=True)
        scale = torch.where(amax > 0, amax * (torch.tensor(1.0) / torch.tensor(448.0)), torch.ones_like(amax))
        e = (f / scale).to(torch.float8_e4m3fn)
        np.testing.assert_array_equal(scales, scale[:, 0].numpy())
        np.testing.assert_array_equal(codes, e.view(torch.uint8).numpy())
        np.testing.assert_array_equal(reading.fp8_load(codes, scales), (e.float() * scale).to(torch.bfloat16).float())
        self.assertTrue(((codes & 0x78) == 0).any() and ((codes & 7) != 0).any(), "no subnormal codes drawn")


class Capture(unittest.TestCase):
    """capture.run on the small config on the CPU: its replays are the package's (it raises otherwise), at a new
    lane and at a lane with a full 800-frame history, and its records are what the runtime is fed."""

    def test_the_replays_at_a_new_lane_and_a_full_one_are_the_packages(self):
        import capture

        rng = np.random.default_rng(5)
        audio = (0.05 * rng.normal(0, 1, 48_000 * 13) * np.sin(np.linspace(0, 40, 48_000 * 13)) ** 2).astype(np.float32)
        records = capture.run(small_network(), audio, [0, 1198], attention=2, mamba_at=3, device="cpu")
        self.assertEqual(sorted(records), [0, 1198])
        new, full = records[0].arrays, records[1198].arrays
        self.assertEqual(int(new["a.first"][0]), 0)
        self.assertEqual(new["a.hist_k"].shape[2], 0)
        # the lane that started at frame 400 has 798 frames behind it at 1198, so its step reads 800 slots
        self.assertEqual(int(full["a.first"][0]), 798)
        self.assertEqual(full["a.hist_k"].shape, (46, 2, 798, 16))
        self.assertEqual(full["a.x"].shape, (92, 32))
        self.assertEqual(full["m.state"].shape, (46, 64, 16))
        self.assertFalse(np.all(full["m.state"] == 0))
        self.assertTrue(np.all(new["m.state"] == 0))
        for key in ("a.qkv", "a.att", "b.qkv", "b.att", "m.xz", "m.u", "m.y", "f.y", "r.y", "q.cat", "q.out"):
            self.assertIn(key, full)
            self.assertTrue(np.isfinite(full[key]).all(), key)

    def test_under_an_fp8_store_the_replay_is_the_packages_and_its_history_the_stores(self):
        # The stage check gives the runtime these values as codes again: each head read back from its own store
        # must be itself, or the codes the kernels are fed are not the package's. The store is reading.py's, the
        # variant's arithmetic on the GPU, where the capture runs: on the CPU torch's own variant divides where the GPU
        # multiplies by the reciprocal (with_card.py).
        import capture

        def store(x):
            f = x.float().numpy()
            return torch.from_numpy(reading.fp8_load(*reading.fp8_store(f))).to(x.dtype)

        rng = np.random.default_rng(5)
        audio = (0.05 * rng.normal(0, 1, 48_000 * 13) * np.sin(np.linspace(0, 40, 48_000 * 13)) ** 2).astype(np.float32)
        full = capture.run(small_network(), audio, [1198], attention=2, mamba_at=3, device="cpu",
                           store=store)[1198].arrays
        plain = capture.run(small_network(), audio, [1198], attention=2, mamba_at=3, device="cpu")[1198].arrays
        for key in ("a.hist_k", "a.hist_v", "a.k_new", "a.v_new"):
            codes, scales = reading.fp8_store(full[key])
            np.testing.assert_array_equal(reading.fp8_load(codes, scales), full[key], err_msg=key)
            self.assertFalse(np.array_equal(full[key], plain[key]), f"{key}: the variant stored nothing")


class _Named:
    """A module's parameters by name, as float64 arrays."""

    def __init__(self, module):
        self.p = {n: t.detach().numpy() for n, t in module.named_parameters()}

    def __getitem__(self, name):
        return reading.f64(self.p[name])


if __name__ == "__main__":
    unittest.main()


def stream_network(seed: int = 3) -> modeling.VoiceIsolatorNetwork:
    """small_network at its streaming position. Its FiLM touches none of the encoder, the decoder or the
    synthesis."""
    m = small_network(seed)
    m.set_lookahead(2)
    return m


def cut(audio: np.ndarray, first: int, count: int) -> np.ndarray:
    """Frames first..first + count of `audio` as the runtime cuts them: frame t's samples t x 480 - 1024 onward,
    zeros outside the input."""
    out = np.zeros((count, reading.N_FFT))
    for f in range(count):
        lo = (first + f) * reading.HOP - reading.N_FFT // 2
        for n in range(reading.N_FFT):
            if 0 <= lo + n < len(audio):
                out[f, n] = audio[lo + n]
    return out


class Stream(unittest.TestCase):
    """The stream's readings against the package's own code: _PackedBands and model.correction in float64, the
    stream's framing, synthesis and blend in its own float32."""

    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_the_analysis_reading_frames_and_transforms_as_the_stream_does(self):
        m = stream_network()
        audio = self.rng.normal(0, 0.1, 6000).astype(np.float32)
        s = streaming.Stream(m, block_frames=2)
        s._audio, s._audio_base = torch.from_numpy(audio)[None], 0
        for first in (0, 2, 9, 12):
            got = s._analyze(first, 2)[:, 0].numpy()
            want = reading.analysis(cut(audio, first, 2), m.window.float().numpy())
            np.testing.assert_allclose(np.stack([got.real, got.imag], -1), want, atol=2e-5, err_msg=str(first))

    def test_the_encoder_reading_is_the_packed_encode(self):
        # _PackedBands stacks the encoders' weights into new float32 buffers, so the package's encode is float32.
        m = stream_network()
        packed = streaming._PackedBands(m)
        spec = self.rng.normal(0, 1, (3, reading.BINS, 2)).astype(np.float32)
        want = packed.encode(m, torch.from_numpy(spec[..., 0] + 1j * spec[..., 1]).T[None]).detach().numpy()[0]
        g = [e[0].weight.detach().numpy() for e in m.encoders]
        b = [e[0].bias.detach().numpy() for e in m.encoders]
        normed = reading.encoder_norm(spec, g, b)
        look = m.lookahead_embedding(m.lookahead_index).detach().numpy()
        for band, (x, e) in enumerate(zip(normed, m.encoders)):
            got = reading.linear(x, e[1].weight.detach().numpy(), e[1].bias.detach().numpy())
            got = got + m.band_embedding[band].detach().numpy() + look
            np.testing.assert_allclose(got, want[band], atol=2e-5, err_msg=str(band))

    def test_the_decoder_reading_is_the_packed_decode(self):
        m = stream_network().double()
        packed = streaming._PackedBands(m)
        feats = self.rng.normal(0, 1, (1, len(m.edges), 3, m.config.width))
        want = packed.decode(torch.from_numpy(feats)).detach().numpy()[0]
        cond = m.denoise_decoder.condition
        v = cond.weight.detach().numpy() @ np.array([1.0, 0.0]) + cond.bias.detach().numpy()
        scale, shift = np.split(v, 2)
        for band, ((start, end), h) in enumerate(zip(reading.band_edges(), m.denoise_decoder.heads)):
            x = reading.decoder_in(feats[0, band], 1 + scale, shift, h[0].weight.detach().numpy(),
                                   h[0].bias.detach().numpy())
            y = reading.gelu(reading.linear(x, h[1].weight.detach().numpy(), h[1].bias.detach().numpy()))
            y = reading.linear(y, h[3].weight.detach().numpy(), h[3].bias.detach().numpy())
            got = y.reshape(3, end - start, 4).transpose(1, 0, 2)
            # decode returns float32
            np.testing.assert_allclose(got, want[start:end], rtol=1e-6, atol=1e-6, err_msg=str(band))

    def test_the_correction_reading_is_the_models(self):
        m = stream_network().double()
        spec = self.rng.normal(0, 1, (reading.BINS, 3, 2))
        raw = self.rng.normal(0, 2, (reading.BINS, 3, 4))
        sc = torch.from_numpy(spec[..., 0] + 1j * spec[..., 1])[None]
        want = m.correction(torch.from_numpy(raw)[None], sc)[0].numpy()
        got = reading.correction(spec, raw)
        # bounded_correction takes raw.float(): the residual is float32 whatever its input.
        np.testing.assert_allclose(got[..., 0] + 1j * got[..., 1], want, atol=1e-6 * np.abs(want).max())

    def test_the_synthesis_reading_is_the_streams_release(self):
        m = stream_network()
        audio = self.rng.normal(0, 0.1, 960 * 12).astype(np.float32)
        frames = audio.size // reading.HOP + 4
        raw = self.rng.normal(0, 1, (frames, reading.BINS, 4)).astype(np.float32)
        s = streaming.Stream(m, block_frames=2)

        def given(spectra):
            f = s._frames
            return torch.from_numpy(raw[f:f + spectra.shape[0]])[:, None]

        s._run_block = given
        out = np.concatenate([s.push(audio[i:i + 960]) for i in range(0, audio.size, 960)])
        done = s._emitted
        w = m.window.float().numpy()
        spec = reading.analysis(cut(audio, 0, done + 2), w)
        syn = {t: reading.synthesis(reading.correction(spec[t], raw[t + 2]), w) for t in range(done)}
        want = reading.released(audio, syn, 0, out.size, w)
        self.assertGreater(out.size, 5000)
        np.testing.assert_allclose(out, want, atol=1e-5 * np.abs(want).max())

    def test_the_blend_reading_is_the_streams_in_float32_bit_for_bit(self):
        a = self.rng.normal(0, 1, (2, reading.BINS, 4)).astype(np.float32)
        b = self.rng.normal(0, 1, (2, reading.BINS, 4)).astype(np.float32)
        offsets = torch.arange(437, 439)
        w = ((offsets - 400 + 1).float() / 200).clamp(0.0, 1.0).view(-1, 1, 1)
        want = (torch.from_numpy(a) * (1 - w) + torch.from_numpy(b) * w).numpy()
        np.testing.assert_array_equal(reading.blend_f32(a, b, w.flatten().numpy()), want)


class BlockPushes(unittest.TestCase):
    """stream.py's pushes at block_frames = 4 give the package's own stream the blocks our planner takes
    (stream::step_blocks): the matched phase aligned blocks of 4; the shifted one [0, 2), then blocks of 4 shifted by
    2, and two blocks of 2 at each crossfade start and boundary. The small network on the CPU, over 1,300 frames, the
    last block (the audio's end, a short push) aside."""

    def blocks(self, shifted: bool) -> list[tuple[int, int]]:
        import stream as S
        from inworld.voice_isolation import isolator as package

        iso = package.VoiceIsolator(small_network(), device="cpu", precision="bf16", mode="streaming",
                                    lookahead_frames=2, block_frames=4)
        st = iso.stream()
        seen = []
        run_block = st._run_block

        def recorded(spectra):
            seen.append((st._frames, spectra.shape[0]))
            return run_block(spectra)

        st._run_block = recorded
        audio = np.zeros(480 * 1300, np.float32)
        at = 0
        for n in S.pushes(len(audio), 4, shifted):
            st.push(audio[at:at + n])
            at += n
        return seen[:-1]

    def test_the_matched_pushes_give_aligned_blocks_of_four(self):
        seen = self.blocks(False)
        self.assertGreater(len(seen), 300)
        self.assertTrue(all(f % 4 == 0 and c == 4 for f, c in seen), seen[:8])

    def test_the_shifted_pushes_give_blocks_shifted_by_two_and_two_of_two_at_each_cut(self):
        seen = self.blocks(True)
        self.assertEqual(seen[0], (0, 2))
        cut = lambda f: f % 600 in (0, 400)  # noqa: E731
        for f, c in seen[1:]:
            if c == 2:
                self.assertTrue(cut(f) or cut(f + 2), (f, c))
            else:
                self.assertEqual((f % 4, c), (2, 4), (f, c))
        twos = sum(1 for f, c in seen[1:] if c == 2)
        self.assertEqual(twos, 2 * sum(1 for f in range(1, seen[-1][0]) if cut(f)))
