# Replays inworld-voice-isolation 1.0.0's streaming._attend, streaming._scan, model.Mamba.forward and
# model._BandTransformer.forward step by step: see crates/backend-cuda/src/isolator/NOTICE.
"""The package's own tensors at each kernel boundary of one attention block and one Mamba block,
for the runtime's kernels to be fed and read against: the package streams a real mix at its
defaults but 2 frames a step, as the runtime runs, and at chosen steps the two blocks are replayed on a copy of
every lane's state, batched as the package batches them, the first lane's tensors recorded and the replay's output
and state checked equal to the package's, bit for bit, before anything is kept.

A step's records are a blob directory (tools/cuda/blob.py): each tensor in float32 (a bf16 tensor's values are
exact in it), tokens as the runtime lays them out, [band][frame] rows of the lane. With `--history fp8` the package
streams with the FP8 history variant (variants.py's fp8 on each key and value it writes), and the
history and the step's new keys and values are recorded as that variant holds them. With `--block 4` the package
streams at block_frames 4, pushed as stream.py's matched phase is (aligned blocks of 4), and the steps start at frames
that are multiples of 4.

    python -I tools/isolator/capture.py --clip <eot-bench row .ulaw> --out <dir> [--frames 0 1198] \\
        [--attention 2 --mamba 3] [--checkpoint <denoiser_realtime.safetensors>] [--device cuda] [--history fp8] \\
        [--block 4]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cuda"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fixtures"))
# Last, so this directory's modules (stream.py) are found first.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import stream as S  # noqa: E402

RATE = 48_000


def lane_tokens(t, frames: int, bands: int):
    """The first lane's rows of a [lanes * bands][frames][width] tensor, as [band * frames + f][width]."""
    t = t.detach().float()[:bands]
    return t.reshape(-1, t.shape[-1]).cpu().numpy()


def band_tokens(t, frames: int):
    """The first lane's rows of the band path's [lanes * frames][bands][width] tensor, as [band * frames + f][width]."""
    t = t.detach().float()[:frames]
    f, b, w = t.shape
    return t.transpose(0, 1).reshape(b * f, w).cpu().numpy()


def heads_tokens(t, bands: int):
    """The first lane's [rows][heads][frames][dim] attention tensor as [row * frames + f][heads][dim]."""
    t = t.detach().float()[:bands].transpose(1, 2)
    return t.reshape(-1, *t.shape[2:]).cpu().numpy()


class Recorder:
    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}

    def put(self, key: str, a) -> None:
        if key in self.arrays:
            raise KeyError(f"{key} recorded twice")
        self.arrays[key] = np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def attend_lane(state, cache, query, key, value, rec: Recorder | None, bands: int, store=None):
    """streaming._attend_lane with `store` on each key and value it writes (variants.py's
    history), the first lane's tensors recorded."""
    import torch
    from inworld.voice_isolation import model as modeling
    from inworld.voice_isolation import streaming

    frames = key.shape[1]
    first = state.end
    if first + frames > cache.capacity:
        raise RuntimeError("the lane would compact: its history is not the runtime's")
    if rec is not None:
        heads, dim = key.shape[2], key.shape[3]
        empty = np.zeros((bands, heads, 0, dim))
        rec.put("a.hist_k", state.keys[:, :, :first].float().cpu().numpy() if first else empty)
        rec.put("a.hist_v", state.values[:, :, :first].float().cpu().numpy() if first else empty)
        rec.put("a.first", np.array([first]))
    streaming._reserve(state, first + frames, cache.capacity, key, value)
    cos, sin = cache.tables(first, first + frames, query.dtype)
    keep = store or (lambda x: x)
    state.keys[:, :, first: first + frames] = keep(modeling.apply_rope(key.transpose(1, 2), cos, sin))
    state.values[:, :, first: first + frames] = keep(value.transpose(1, 2))
    state.end = first + frames
    past = min(first, cache.frames)
    q = modeling.apply_rope(query.transpose(1, 2), cos, sin)
    output = torch.nn.functional.scaled_dot_product_attention(
        q, state.keys[:, :, first - past: state.end], state.values[:, :, first - past: state.end],
        attn_mask=cache.mask(frames, past))
    if rec is not None:
        rec.put("a.q_rot", heads_tokens(q, bands))
        rec.put("a.k_new", heads_tokens(state.keys[:, :, first: first + frames], bands))
        rec.put("a.v_new", heads_tokens(state.values[:, :, first: first + frames], bands))
        rec.put("a.att", heads_tokens(output, bands))
    return output


def attend(block, features, states, cache, rec: Recorder, store=None):
    """streaming._attend over every lane, as the package batches them, the first lane's tensors recorded under
    "a." and "b.": the package's own calls in its order."""
    import torch
    from inworld.voice_isolation import model as modeling

    time_block = block.time_transformer
    attn = time_block.attn
    batch, bands, frames, width = features.shape
    lanes = len(states)
    rows = features.reshape(batch * bands, frames, width)
    rec.put("a.x", lane_tokens(rows, frames, bands))
    n1 = time_block.norm1(rows)
    rec.put("a.n1", lane_tokens(n1, frames, bands))
    qkv = attn.qkv(n1)
    rec.put("a.qkv", lane_tokens(qkv, frames, bands))
    qkv = qkv.view(batch * bands, frames, 3, attn.num_heads, attn.head_dim)
    query, key, value = qkv.unbind(2)
    if lanes == 1:
        output = attend_lane(states[0], cache, query, key, value, rec, bands, store)
    else:
        parts = list(zip(*(t.chunk(lanes) for t in (query, key, value))))
        output = torch.cat([attend_lane(s, cache, *p, rec if i == 0 else None, bands, store)
                            for i, (s, p) in enumerate(zip(states, parts))])
    if attn.exclusive:
        output = modeling.exclusive(output, value.transpose(1, 2))
    rec.put("a.exc", heads_tokens(output, bands))
    proj = attn.proj(output.transpose(1, 2).reshape(batch * bands, frames, width))
    rec.put("a.proj", lane_tokens(proj, frames, bands))
    rows = rows + proj
    rec.put("a.x1", lane_tokens(rows, frames, bands))
    n2 = time_block.norm2(rows)
    rec.put("a.n2", lane_tokens(n2, frames, bands))
    f0 = time_block.ffn[0](n2)
    rec.put("a.f0", lane_tokens(f0, frames, bands))
    g = time_block.ffn[2](time_block.ffn[1](f0))
    rec.put("a.g", lane_tokens(g, frames, bands))
    f3 = time_block.ffn[3](g)
    rec.put("a.f3", lane_tokens(f3, frames, bands))
    rows = rows + f3
    rec.put("a.x2", lane_tokens(rows, frames, bands))
    x = rows.view(batch, bands, frames, width).permute(0, 2, 1, 3).reshape(batch * frames, bands, width)
    bt = block.band_transformer
    heads = bt.self_attn.num_heads
    b1 = bt.norm1(x)
    rec.put("b.b1", band_tokens(b1, frames))
    bqkv = torch.nn.functional.linear(b1, bt.self_attn.in_proj_weight, bt.self_attn.in_proj_bias)
    rec.put("b.qkv", band_tokens(bqkv, frames))
    bq = bqkv.view(batch * frames, bands, 3, heads, width // heads).permute(2, 0, 3, 1, 4)
    out = torch.nn.functional.scaled_dot_product_attention(*bq.unbind(0))
    if bt.exclusive:
        raise RuntimeError("the band transformer's exclusive projection is not the runtime's")
    out = out.transpose(1, 2).reshape(batch * frames, bands, width)
    rec.put("b.att", band_tokens(out, frames).reshape(-1, heads, width // heads))
    bo = bt.self_attn.out_proj(out)
    rec.put("b.out", band_tokens(bo, frames))
    x = x + bo
    rec.put("b.x3", band_tokens(x, frames))
    b2 = bt.norm2(x)
    rec.put("b.b2", band_tokens(b2, frames))
    l1 = bt.linear1(b2)
    rec.put("b.l1", band_tokens(l1, frames))
    g = torch.nn.functional.gelu(l1)
    rec.put("b.g", band_tokens(g, frames))
    l2 = bt.linear2(g)
    rec.put("b.l2", band_tokens(l2, frames))
    x = x + l2
    rec.put("b.x4", band_tokens(x, frames))
    return x.view(batch, frames, bands, width).permute(0, 2, 1, 3)


def mamba(m, x, carried, rec: Recorder, at: str, frames: int, bands: int, across: bool, flipped: bool = False):
    """model.Mamba.forward over every lane's rows, the first lane's tensors recorded under `at`; across the bands
    x is [lanes * frames][bands][width], already flipped for the backward Mamba (recorded back in band order)."""
    import torch
    from inworld.voice_isolation import scan

    def put(key, t):
        t = t.detach()
        if across:
            if flipped:
                t = t.flip(1)
            rec.put(f"{at}.{key}", band_tokens(t, frames))
        else:
            rec.put(f"{at}.{key}", lane_tokens(t, frames, bands))

    n = x.shape[1]
    xz = m.in_proj(x)
    put("xz", xz)
    u, z = xz.chunk(2, dim=-1)
    history = u.transpose(1, 2)
    if carried is not None:
        rec.put(f"{at}.tail", carried[0][:bands].float().cpu().numpy())
        rec.put(f"{at}.state", carried[1][:bands].float().cpu().numpy())
        history = torch.cat((carried[0].to(history.dtype), history), dim=-1)
    convolved = torch.nn.functional.conv1d(history, m.conv1d.weight.to(history.dtype), m.conv1d.bias.to(history.dtype),
                                           padding=0 if carried is not None else m.conv1d.padding[0],
                                           groups=m.conv1d.groups)[..., :n]
    needed = m.conv1d.kernel_size[0] - 1
    padded = torch.nn.functional.pad(history, (needed, 0))
    tail = padded[..., padded.shape[-1] - needed:]
    u = torch.nn.functional.silu(convolved).transpose(1, 2)
    put("u", u)
    dt, b, c = torch.split(m.x_proj(u), [m.dt_rank, m.d_state, m.d_state], dim=-1)
    put("dt", dt)
    put("bc", torch.cat((b, c), dim=-1))
    dtp = torch.nn.functional.linear(dt, m.dt_proj.weight)
    put("dtp", dtp)
    delta = torch.nn.functional.softplus(dtp.float() + m.dt_proj.bias.float())
    put("delta", delta)
    y, ssm = scan.selective_scan(u, delta, -torch.exp(m.A_log.float()), b, c, m.D, z,
                                 None if carried is None else carried[1])
    yb = y.to(xz.dtype)
    put("y", yb)
    out = m.out_proj(yb)
    put("out", out)
    if not across:
        rec.put(f"{at}.tail_after", tail[:bands].float().cpu().numpy())
        rec.put(f"{at}.state_after", ssm[:bands].float().cpu().numpy())
    return out, (tail, ssm)


def scan_block(block, features, states, rec: Recorder):
    """streaming._scan over every lane, the first lane's tensors recorded under "m." (time), "f." and "r." (the
    band Mambas) and "q." (their output_proj and norm)."""
    import torch

    batch, bands, frames, width = features.shape
    lanes = len(states)
    rows = features.reshape(batch * bands, frames, width)
    rec.put("m.x", lane_tokens(rows, frames, bands))
    tm = block.time_mamba
    inner, d_state = tm.forward_blocks.in_proj.out_features // 2, tm.forward_blocks.d_state
    if states[0].carried is None:
        rec.put("m.tail", np.zeros((bands, inner, 3), np.float32))
        rec.put("m.state", np.zeros((bands, inner, d_state), np.float32))
        carried = None
    elif lanes == 1:
        carried = states[0].carried
    else:
        carried = tuple(torch.cat(parts) for parts in zip(*(s.carried for s in states)))
    forward, carried = mamba(tm.forward_blocks, rows, carried, rec, "m", frames, bands, across=False)
    for s, parts in zip(states, zip(*(part.chunk(lanes) for part in carried))):
        s.carried = parts
    oin = forward + rows
    rec.put("m.oin", lane_tokens(oin, frames, bands))
    op = tm.output_proj(oin)
    rec.put("m.op", lane_tokens(op, frames, bands))
    time = rows + tm.norm(op)
    rec.put("m.t", lane_tokens(time, frames, bands))
    freq = time.view(batch, bands, frames, width).permute(0, 2, 1, 3).reshape(batch * frames, bands, width)
    fm = block.freq_mamba
    f, _ = mamba(fm.forward_blocks, freq, None, rec, "f", frames, bands, across=True)
    r, _ = mamba(fm.backward_blocks, freq.flip(1), None, rec, "r", frames, bands, across=True, flipped=True)
    cat = torch.cat((f + freq, r.flip(1) + freq), dim=-1)
    rec.put("q.cat", band_tokens(cat, frames))
    op = fm.output_proj(cat)
    rec.put("q.op", band_tokens(op, frames))
    out = freq + fm.norm(op)
    rec.put("q.out", band_tokens(out, frames))
    return out.view(batch, frames, bands, width).permute(0, 2, 1, 3)


def run(model, audio: np.ndarray, frames_at: list[int], attention: int, mamba_at: int, device,
        store=None, block: int = 2) -> dict[int, Recorder]:
    """Streams `audio` (48 kHz) through the package at its defaults but `block` frames a step (pushed as
    stream.py's matched phase), `store` on each key and value its attention writes; at each step starting at one of
    `frames_at`, the two blocks replayed on the first lane and recorded."""
    import variants
    import torch
    from inworld.voice_isolation import isolator as package
    from inworld.voice_isolation import streaming

    iso = package.VoiceIsolator(model, device=device, precision="bf16", mode="streaming", lookahead_frames=2,
                                block_frames=block)
    stream = iso.stream()
    original_attend, original_scan = streaming._attend, streaming._scan
    blocks = list(model.blocks)
    records: dict[int, Recorder] = {}

    def wanted(block, index):
        return blocks.index(block) == index and stream._frames in frames_at

    def recorded_attend(block, features, states, cache):
        if not wanted(block, attention):
            return original_attend(block, features, states, cache)
        copied = copy.deepcopy(states)
        out = original_attend(block, features, states, cache)
        rec = records.setdefault(stream._frames, Recorder())
        mine = attend(block, features, copied, cache, rec, store)
        if not torch.equal(mine, out):
            raise AssertionError(f"the attention replay at frame {stream._frames} is not the package's")
        for c, s in zip(copied, states, strict=True):
            if not torch.equal(c.keys[:, :, : c.end], s.keys[:, :, : s.end]):
                raise AssertionError("the replayed history is not the package's")
        return out

    def recorded_scan(block, features, states):
        if not wanted(block, mamba_at):
            return original_scan(block, features, states)
        copied = copy.deepcopy(states)
        out = original_scan(block, features, states)
        rec = records.setdefault(stream._frames, Recorder())
        mine = scan_block(block, features, copied, rec)
        if not torch.equal(mine, out):
            raise AssertionError(f"the Mamba replay at frame {stream._frames} is not the package's")
        for c, s in zip(copied, states, strict=True):
            for a, b in zip(c.carried, s.carried, strict=True):
                if not torch.equal(a, b):
                    raise AssertionError("the replayed Mamba state is not the package's")
        return out

    streaming._attend, streaming._scan = recorded_attend, recorded_scan
    try:
        clip = torch.from_numpy(audio.astype(np.float32))
        at = 0
        with variants.history(store):
            for size in S.pushes(len(clip), block, False):
                stream.push(clip[at: at + size])
                at += size
                if stream._frames > max(frames_at) + block:
                    break
    finally:
        streaming._attend, streaming._scan = original_attend, original_scan
    missing = [f for f in frames_at if f not in records]
    if missing:
        raise RuntimeError(f"no step started at frames {missing}")
    return records


def clip_48k(path: Path) -> np.ndarray:
    """An 8 kHz mu-law line to 16 kHz as VoxASR upsamples a call's, then to 48 kHz by the same resampler."""
    from audio import from_telephone, resample

    return resample(from_telephone(path.read_bytes(), 16_000), 16_000, RATE)


def main() -> None:
    import blob

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, nargs="*", default=[0, 1198])
    ap.add_argument("--attention", type=int, default=2)
    ap.add_argument("--mamba", type=int, default=3)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--history", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--block", type=int, choices=[2, 4], default=2)
    args = ap.parse_args()
    import variants

    model = variants.load(args.device, args.checkpoint)
    store = variants.STORES.get(args.history)
    records = run(model, clip_48k(args.clip), args.frames, args.attention, args.mamba, args.device, store, args.block)
    for frame, rec in records.items():
        blob.save(args.out / f"frame-{frame}", rec.arrays, {"frame": frame, "frames": args.block,
                                                           "attention": args.attention,
                                                           "mamba": args.mamba, "clip": args.clip.name,
                                                           "history": args.history})
        print(json.dumps({"frame": frame, "arrays": len(rec.arrays)}), flush=True)


if __name__ == "__main__":
    main()
