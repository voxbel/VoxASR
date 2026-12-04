"""Build the model package from the NeMo checkpoint: an encoder
and a greedy graph for each lookahead, R = 0, 1, 6 and 13 (80, 160, 560 and
1120 ms), held to NeMo before the package is sealed.

Each encoder is NeMo's own cache-aware export of `ConformerEncoder`, its
window the one NeMo's buffer builds with `pad_and_drop_preencoded`:
8(R+1) feature frames behind 9 pre-encode frames, R+1 encoder frames
out. Only the batch axis is left open; the window and caches are fixed. The greedy search over those R+1 frames is exported here, as the
prototype's export_greedy.py did: up to SYMBOLS joint evaluations per frame
for every stream at once. Per lookahead, before the package is sealed:

- the parity clips, each padded as the engine pads a close, through NeMo
  (streaming.py) and through the package's encoder and greedy graphs in
  ONNX Runtime on the same windows give the same tokens at the same encoder
  frames, with no frame using every symbol slot, and encoder outputs within
  ENCODED_ATOL of NeMo's on every window;
- the greedy graph equals R+1 calls of a one-frame graph on random frames.

Needs NeMo 3.0.0 and onnxruntime; runs on CPU:

    python -I tools/export/package.py --checkpoint .../nemotron-speech-streaming-en-0.6b.nemo \\
        --clips crates/backend-ort/tests/fixtures/librispeech --out .../package

Writes manifest.json, meta.json, tokens.txt, mel_fb.bin, init_state.bin and,
per lookahead, encoder-r<R>.onnx with encoder-r<R>.data, and greedy-r<R>.onnx.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seal  # noqa: E402
import streaming  # noqa: E402

SYMBOLS = 10
# The package's encoder against NeMo's on one window, both fp32 on the CPU.
ENCODED_ATOL = 1e-4


class Greedy(nn.Module):
    """Greedy RNNT search over `frames` encoder frames for a batch of streams."""

    def __init__(self, decoder, joint, blank: int, symbols: int, frames: int):
        super().__init__()
        self.decoder, self.joint, self.blank = decoder, joint, blank
        self.symbols, self.frames = symbols, frames

    def forward(self, enc, g, h, c):
        f = self.joint.project_encoder(enc.transpose(1, 2))  # [B, T, H]
        hs = h.transpose(0, 1).contiguous()  # [layers, B, H]
        cs = c.transpose(0, 1).contiguous()
        blank = torch.full_like(enc[:, 0, 0], self.blank, dtype=torch.long)
        saturated = torch.zeros_like(blank, dtype=torch.bool)
        tokens = []
        for t in range(self.frames):
            active = torch.ones_like(blank, dtype=torch.bool)
            for _ in range(self.symbols):
                logits = self.joint.joint_after_projection(f[:, t:t + 1], self.joint.project_prednet(g.unsqueeze(1)))
                y = logits.reshape(logits.shape[0], -1).argmax(-1)
                emit = active & (y != self.blank)
                y = torch.where(emit, y, blank)
                g_new, (h_new, c_new) = self.decoder.predict(y.unsqueeze(1), state=(hs, cs), add_sos=False)
                g = torch.where(emit.unsqueeze(1), g_new[:, 0], g)
                hs = torch.where(emit.view(1, -1, 1), h_new, hs)
                cs = torch.where(emit.view(1, -1, 1), c_new, cs)
                tokens.append(y)
                active = emit
            saturated = saturated | active
        out = torch.stack(tokens, 1).reshape(-1, self.frames, self.symbols).to(torch.int32)
        return out, g, hs.transpose(0, 1), cs.transpose(0, 1), saturated


def init_state(model):
    """The prediction network on blank from a zero state, as a hypothesis starts."""
    blank = torch.tensor([[model.decoder.blank_idx]])
    with torch.inference_mode():
        g, (h, c) = model.decoder.predict(blank, state=None, add_sos=False, batch_size=1)
    return g[0, 0], h[:, 0], c[:, 0]


def export_greedy(model, path: Path, frames: int) -> None:
    module = Greedy(model.decoder, model.joint, model.decoder.blank_idx, SYMBOLS, frames).eval()
    g0, h0, c0 = init_state(model)
    b = 3
    enc_dim = model.encoder._feat_out
    example = (torch.randn(b, enc_dim, frames), g0.expand(b, -1).clone(), h0.unsqueeze(0).expand(b, -1, -1).clone(),
               c0.unsqueeze(0).expand(b, -1, -1).clone())
    names = ["enc", "g", "h", "c", "tokens", "g_next", "h_next", "c_next", "saturated"]
    with torch.inference_mode():
        torch.onnx.export(module, example, str(path), opset_version=17, dynamo=False,
                          input_names=names[:4], output_names=names[4:], dynamic_axes={n: {0: "batch"} for n in names})


ENCODER_NAMES = ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len",
                 "outputs", "encoded_lengths", "cache_last_channel_next", "cache_last_time_next",
                 "cache_last_channel_next_len"]


def export_encoder(model, out: Path, right: int) -> None:
    """NeMo's cache-aware export at the lookahead `model` streams at, its
    weights in one file beside it. NeMo's export swaps modules in place, so
    `model` is not the one tokens are taken from."""
    import onnx

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        enc = model.encoder
        enc.export_cache_support = True
        try:
            # With the time axes open too, TensorRT 10.16 builds no engine for R=0 at a batch range from 1 past 8.
            enc.export(str(Path(tmp) / "encoder.onnx"), dynamic_axes={n: {0: "batch"} for n in ENCODER_NAMES})
        finally:
            enc.export_cache_support = False
        graph = onnx.load(str(Path(tmp) / "encoder.onnx"))
    onnx.save_model(graph, str(out / f"encoder-r{right}.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=f"encoder-r{right}.data", size_threshold=1024)


def check(ref, out: Path, look: dict, init: np.ndarray, decoder: dict, audio) -> None:
    """The package's graphs at one lookahead against NeMo, as the module
    docs say. Raises on a mismatch."""
    import onnxruntime as ort

    right, framing = look["right"], look["framing"]
    enc = ort.InferenceSession(str(out / look["encoder"]), providers=["CPUExecutionProvider"])
    greedy = ort.InferenceSession(str(out / look["greedy"]), providers=["CPUExecutionProvider"])
    hid, layers, blank = decoder["pred_hidden"], decoder["pred_layers"], decoder["blank"]
    p = ref.preprocessor.featurizer
    total, worst = 0, 0.0
    for id_, clip in audio:
        streaming.set_lookahead(ref, right)
        x, count = streaming.padded(clip, framing, p.hop_length, p.win_length)
        chunks = streaming.windows(ref, x, count)
        nemo_encoded = []
        want = streaming.tokens(ref, chunks, encoded=nemo_encoded)
        ch = np.zeros([1, *decoder["cache_last_channel"]], dtype="float32")
        tm = np.zeros([1, *decoder["cache_last_time"]], dtype="float32")
        ln = np.zeros([1], dtype="int64")
        g = init[:hid][None].copy()
        h = init[hid:hid + layers * hid].reshape(1, layers, hid).copy()
        c = init[hid + layers * hid:].reshape(1, layers, hid).copy()
        got = []
        for k, (chunk, length, _) in enumerate(chunks):
            encoded, _, ch, tm, ln = enc.run(None, {
                "audio_signal": chunk.numpy(), "length": length.numpy(),
                "cache_last_channel": ch, "cache_last_time": tm, "cache_last_channel_len": ln})
            if encoded.shape != nemo_encoded[k].shape:
                raise SystemExit(f"R={right}, {id_}: window {k} encodes to {encoded.shape}, NeMo to {nemo_encoded[k].shape}")
            diff = float(np.abs(encoded - nemo_encoded[k]).max())
            if diff > ENCODED_ATOL:
                raise SystemExit(f"R={right}, {id_}: window {k}'s encoder output is {diff:.2e} from NeMo's")
            worst = max(worst, diff)
            tok, g, h, c, sat = greedy.run(None, {"enc": encoded, "g": g, "h": h, "c": c})
            if sat.any():
                raise SystemExit(f"R={right}, {id_}: window {k} used every symbol slot on a frame")
            for i, t in enumerate(tok[0].ravel()):
                if t != blank:
                    got.append([int(t), k * framing["frames"] + i // SYMBOLS])
        if got != want:
            first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            raise SystemExit(f"R={right}, {id_}: the package's graphs differ from NeMo at token {first}: "
                             f"{got[first:first + 3]} against {want[first:first + 3]}")
        total += len(want)
    if total < 200:
        raise SystemExit(f"R={right}: NeMo decoded only {total} tokens: the check means nothing")
    print(f"R={right}: {total} tokens over {len(audio)} clips identical to NeMo's, no saturated frame, "
          f"encoder outputs within {worst:.1e} of NeMo's", flush=True)


def check_unrolled(one: Path, many: Path, frames: int, init: np.ndarray, decoder: dict) -> None:
    """The `frames`-frame greedy graph against `frames` one-frame calls."""
    import onnxruntime as ort

    s1 = ort.InferenceSession(str(one), providers=["CPUExecutionProvider"])
    sn = ort.InferenceSession(str(many), providers=["CPUExecutionProvider"])
    hid, layers, blank = decoder["pred_hidden"], decoder["pred_layers"], decoder["blank"]
    b = 16
    rng = np.random.default_rng(0)
    g = np.tile(init[:hid], (b, 1))
    h = np.tile(init[hid:hid + layers * hid].reshape(layers, hid), (b, 1, 1))
    c = np.tile(init[hid + layers * hid:].reshape(layers, hid), (b, 1, 1))
    emitted = 0
    for _ in range(max(2, 40 // frames)):
        enc = rng.standard_normal((b, decoder["enc_dim"], frames)).astype("float32") * 3
        want_tokens, wg, wh, wc = [], g, h, c
        for t in range(frames):
            tok, wg, wh, wc, _ = s1.run(None, {"enc": enc[:, :, t:t + 1], "g": wg, "h": wh, "c": wc})
            want_tokens.append(tok[:, 0])
        tokn, g, h, c, _ = sn.run(None, {"enc": enc, "g": g, "h": h, "c": c})
        np.testing.assert_array_equal(tokn, np.stack(want_tokens, 1))
        np.testing.assert_allclose(g, wg, rtol=0, atol=1e-6)
        emitted += int((tokn != blank).sum())
    if emitted <= 10:
        raise SystemExit(f"{frames} frames: random frames emitted nothing, the check is vacuous")
    print(f"greedy check: the {frames}-frame graph is {frames} one-frame calls", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True, help="the parity clips, for the checks")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(16, torch.get_num_threads()))

    ref = streaming.load(args.checkpoint)
    exp = streaming.load(args.checkpoint)
    g0, h0, c0 = init_state(ref)
    init = np.concatenate([g0.numpy().ravel(), h0.numpy().ravel(), c0.numpy().ravel()]).astype("<f4")
    init.tofile(args.out / "init_state.bin")
    p = ref.preprocessor.featurizer
    p.fb[0].numpy().astype("<f4").tofile(args.out / "mel_fb.bin")
    vocab = ref.tokenizer.vocab_size
    blank = ref.decoder.blank_idx
    assert blank == vocab, (blank, vocab)
    pieces = [ref.tokenizer.ids_to_tokens([i])[0] for i in range(vocab)] + ["<blk>"]
    (args.out / "tokens.txt").write_text("".join(f"{piece} {i}\n" for i, piece in enumerate(pieces)))
    ch, tm, _ = ref.encoder.get_initial_cache_state(batch_size=1)
    # NeMo keeps the layer first, the batch second.
    encoder = {"cache_last_channel": [int(ch.shape[0]), int(ch.shape[2]), int(ch.shape[3])],
               "cache_last_time": [int(tm.shape[0]), int(tm.shape[2]), int(tm.shape[3])]}
    decoder = {"blank": blank, "symbols": SYMBOLS, "pred_hidden": int(g0.numel()), "pred_layers": int(h0.shape[0]),
               "enc_dim": int(ref.encoder._feat_out)}
    audio = streaming.clips(args.clips)

    lookaheads = []
    for right, ms in streaming.LOOKAHEADS.items():
        t0 = time.time()
        framing = streaming.set_lookahead(ref, right)
        if streaming.set_lookahead(exp, right) != framing:
            raise SystemExit(f"R={right}: the two copies of the model frame windows differently")
        look = {"lookahead_ms": ms, "right": right, "framing": framing,
                "encoder": f"encoder-r{right}.onnx", "greedy": f"greedy-r{right}.onnx"}
        export_encoder(exp, args.out, right)
        export_greedy(exp, args.out / look["greedy"], framing["frames"])
        t1 = time.time()
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            one = Path(tmp) / "greedy-one-frame.onnx"
            export_greedy(exp, one, 1)
            check_unrolled(one, args.out / look["greedy"], framing["frames"], init, decoder)
        check(ref, args.out, look, init, {**decoder, **encoder}, audio)
        print(f"R={right}: exported in {t1 - t0:.0f} s, checked in {time.time() - t1:.0f} s", flush=True)
        lookaheads.append(look)

    meta = {
        "features": {"n_fft": p.n_fft, "win_length": p.win_length, "hop_length": p.hop_length, "n_mels": int(p.fb.shape[1]),
                     "preemph": float(p.preemph), "log_guard": float(p.log_zero_guard_value)},
        "encoder": encoder,
        "decoder": decoder,
        "punctuation": sorted(ref.tokenizer.supported_punctuation - set("'")),
        "lookaheads": lookaheads,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    seal.seal(args.out)
    print(json.dumps(meta))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
