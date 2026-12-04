"""NeMo's own transcripts of the public set for the word error rate comparison, the side the server
is compared with: NeMo streaming each utterance cache-aware, on the GPU in
fp32 with TF32 off, utterances of like length batched. The English release
runs under NeMo 3.0.0; the multilingual one under the commit
tools/fixtures/requirements-3.5.txt pins, at --language, the set's locale or
`auto`, its prompt applied as NeMo's streaming wrapper applies it.

  --first padded   NeMo's buffer with `pad_and_drop_preencoded`, each
                   utterance padded as the engine pads a close and run for
                   exactly the windows the engine runs
                   (tools/export/streaming.py): the parity reference.
  --first default  NeMo's default first chunk (1 + 8R frames, no
                   pre-encode cache, nothing dropped) over the same padded
                   samples, every window NeMo's buffer gives.

--close-windows N runs a padded close N more windows of zeros past the
engine's close (tools/export/streaming.py's CLOSE_FRAMES), their
tokens kept.

The samples are the server's: an .s16 file as linear16 decodes it, or the
.f32 file `voxasr-wer decode` wrote from the utterance's G.711 bytes.

    python -I tools/wer/nemo.py --checkpoint .../nemotron-speech-streaming-en-0.6b.nemo \\
        --manifest .../manifest.jsonl --audio linear16 --lookahead-ms 160 --first padded \\
        --reference crates/backend-ort/tests/fixtures/librispeech --out .../hypotheses.jsonl

    python -I tools/wer/nemo.py --checkpoint .../nemotron-3.5-asr-streaming-0.6b.nemo \\
        --manifest .../fleurs/de_de/manifest.jsonl --audio linear16 --lookahead-ms 320 --first padded \\
        --language de-DE --reference crates/backend-cuda/tests/fixtures/fleurs --out .../hypotheses.jsonl

Before the set, the parity clips run padded and batched and must give the
tokens the references of `--reference-device` hold (reference-<ms>ms.json on
the CPU, reference-<ms>ms-cuda.json made on this card by tools/fixtures/reference.py
`--device cuda`): for the multilingual release, each clip
at its own language and every clip at `auto`, one batch per language. Writes one JSON line per utterance, its
id and text.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export"))
import streaming  # noqa: E402


def transcribe(model, xs: list[np.ndarray], counts: list[int], padded: bool) -> list[list[int]]:
    """Token ids for a batch of samples. Padded: stream i's ids after its
    first counts[i] windows. Default: after every window."""
    buf = streaming.buffer(model, padded)
    for x in xs:
        buf.append_audio(x)
    n = len(xs)
    cache = model.encoder.get_initial_cache_state(batch_size=n)
    drop = model.encoder.streaming_cfg.drop_extra_pre_encoded
    done: list[list[int] | None] = [[] if padded and c == 0 else None for c in counts]
    hyps = None
    with torch.inference_mode():
        for step, (chunk, length) in enumerate(buf):
            enc, enc_len, *cache = model.encoder.cache_aware_stream_step(
                processed_signal=chunk, processed_signal_length=length,
                cache_last_channel=cache[0], cache_last_time=cache[1], cache_last_channel_len=cache[2],
                keep_all_outputs=buf.is_buffer_empty(),
                drop_extra_pre_encoded=drop if padded or step > 0 else 0)
            enc = streaming.projected(model, enc)
            hyps = model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=enc, encoded_lengths=enc_len, return_hypotheses=True, partial_hypotheses=hyps)
            if padded:
                for i in range(n):
                    if done[i] is None and counts[i] == step + 1:
                        done[i] = streaming.ids(hyps[i])
                if all(d is not None for d in done):
                    break
    if not padded:
        return [streaming.ids(h) for h in hyps]
    if any(d is None for d in done):
        raise SystemExit("NeMo's buffer ended before a stream's last window")
    return done


def padded_samples(model, x: np.ndarray, framing: dict, extra: int = 0) -> tuple[np.ndarray, int]:
    """The samples a close runs on and its windows, `extra` windows of
    zeros past the engine's."""
    p = model.preprocessor.featurizer
    x, count = streaming.padded(x, framing, p.hop_length, p.win_length)
    if extra:
        count += extra
        f = streaming.Framing(**framing)
        n = f.samples_for(count - 1, p.hop_length, p.win_length)
        x = np.concatenate([x, np.zeros(max(0, n - len(x)), dtype="float32")])
    return x, count


# A language tag piece, `<de-DE>`: never text, as the server writes a final.
TAG = re.compile(r"<[a-z]{2,3}-[A-Z]{2}>")


def untagged(text: str) -> str:
    """NeMo's text with its language tags dropped and its spaces closed up."""
    return " ".join(TAG.sub(" ", text).split())


def language(given: str | None, prompted: bool) -> str | None:
    """The run's prompt: a locale or `auto` for a release with the prompt,
    which needs one; None for one without."""
    if not prompted:
        if given is not None:
            raise SystemExit(f"--language {given}: the release has no language prompt")
        return None
    if given is None:
        raise SystemExit("the release has a language prompt: give --language, the set's locale or auto")
    return given


def parity_runs(index: list[dict], prompted: bool) -> list[tuple[str | None, list[str]]]:
    """The parity check's batches: (prompt, clip ids). Without the prompt one
    batch; with it, each clip at its own language, a batch per language, then
    every clip at `auto`, as reference.py ran them."""
    ids = [c["id"] for c in index]
    if not prompted:
        return [(None, ids)]
    by = {}
    for c in index:
        by.setdefault(c["language"], []).append(c["id"])
    return [*by.items(), ("auto", ids)]


def reference_file(ms: int, device: str) -> str:
    """The references a parity check on `device`'s reference holds to."""
    return f"reference-{ms}ms.json" if device == "cpu" else f"reference-{ms}ms-{device}.json"


def same_card(reference: dict, device: str, card: str) -> None:
    """The card's references must have been made on this card."""
    if device == "cpu":
        return
    made = reference.get("device", {}).get("card")
    if made != card:
        raise SystemExit(f"the {device} references were made on {made}, not {card}")


def wanted(reference: dict, id_: str, prompt: str | None) -> list[int]:
    """A clip's reference token ids, at `prompt` for the multilingual release."""
    tokens = reference["clips"][id_]
    if prompt is not None:
        tokens = tokens[prompt]
    return [t[0] for t in tokens]


def check(model, framing: dict, ms: int, fixtures: Path, device: str, prompt: str | None) -> None:
    """The parity clips, padded and batched, against NeMo's reference. The
    run's own prompt is set again after."""
    index = json.loads((fixtures / "clips.json").read_text())
    clips = dict(streaming.clips(fixtures))
    reference = json.loads((fixtures / reference_file(ms, device)).read_text())
    same_card(reference, device, torch.cuda.get_device_name())
    if reference["framing"] != framing:
        raise SystemExit(f"{ms} ms: the reference was computed at {reference['framing']}, not {framing}")
    prompted = streaming.prompted(model)
    for at, ids in parity_runs(index, prompted):
        if prompted:
            model.set_inference_prompt(at)
            if int(model._inference_prompt_index) != reference["prompts"][at]:
                raise SystemExit(f"{at}: prompt {model._inference_prompt_index}, the reference's {reference['prompts'][at]}")
        xs, counts = zip(*(padded_samples(model, clips[i], framing) for i in ids))
        got = transcribe(model, list(xs), list(counts), padded=True)
        for id_, toks in zip(ids, got):
            if toks != wanted(reference, id_, at):
                raise SystemExit(f"{ms} ms, {id_} at {at}: NeMo on the GPU, batched, differs from the reference")
    if prompted:
        model.set_inference_prompt(prompt)
    print(f"{ms} ms: the parity clips give the reference's tokens", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--audio", choices=["linear16", "mulaw"], required=True)
    ap.add_argument("--decoded", type=Path, help="the .f32 files voxasr-wer decode wrote, for mulaw")
    ap.add_argument("--lookahead-ms", type=int, required=True)
    ap.add_argument("--first", choices=["padded", "default"], required=True)
    ap.add_argument("--reference", type=Path, required=True, help="the parity clips and their references")
    ap.add_argument("--close-windows", type=int, default=0, help="windows of zeros past a padded close's")
    ap.add_argument("--reference-device", choices=("cpu", "cuda"), default="cpu",
                    help="the parity check's references: the CPU's, or this card's")
    ap.add_argument("--language", help="the multilingual release's prompt: the set's locale, or auto")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, help="only the manifest's first LIMIT utterances")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.audio == "mulaw" and args.decoded is None:
        raise SystemExit("--audio mulaw needs --decoded")
    if args.close_windows and args.first != "padded":
        raise SystemExit("--close-windows is for --first padded")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _, model = streaming.load_named(args.checkpoint, (streaming.MODEL, streaming.MODEL_3_5))
    model = model.to("cuda")
    prompt = language(args.language, streaming.prompted(model))
    right = next((r for r, ms in streaming.lookaheads(model).items() if ms == args.lookahead_ms), None)
    if right is None:
        raise SystemExit(f"--lookahead-ms {args.lookahead_ms}: the checkpoint streams at {sorted(streaming.lookaheads(model).values())}")
    framing = streaming.set_lookahead(model, right)
    if prompt is not None:
        model.set_inference_prompt(prompt)
    check(model, framing, args.lookahead_ms, args.reference, args.reference_device, prompt)

    root = args.manifest.parent
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
    t0 = time.time()
    items = []
    for u in rows:
        if args.audio == "linear16":
            x = np.fromfile(root / u["s16"], dtype="<i2").astype("float32") / 32768.0
        else:
            x = np.fromfile(args.decoded / f"{u['id']}.f32", dtype="<f4")
        items.append((u["id"], *padded_samples(model, x, framing, args.close_windows)))
    items.sort(key=lambda it: len(it[1]))
    texts = {}
    for b in range(0, len(items), args.batch):
        batch = items[b:b + args.batch]
        ids = transcribe(model, [x for _, x, _ in batch], [c for _, _, c in batch], args.first == "padded")
        for (id_, _, _), t in zip(batch, ids):
            texts[id_] = untagged(model.tokenizer.ids_to_text(t)) if t else ""
    args.out.write_text("".join(json.dumps({"id": id_, "text": texts[id_]}, ensure_ascii=False) + "\n" for id_ in sorted(texts)),
                        encoding="utf-8")
    audio = sum(u["samples"] for u in rows) / 16000
    seconds = time.time() - t0
    print(json.dumps({"utterances": len(texts), "seconds": seconds, "audio_seconds": audio,
                      "real_time_factor": audio / seconds}), flush=True)


if __name__ == "__main__":
    main()
