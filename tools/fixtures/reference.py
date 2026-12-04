"""NeMo's tokens on the parity clips at every lookahead the checkpoint
streams: the references the GPU tests hold the engine to.

Per clip and lookahead (tools/export/streaming.py): the clip padded with
zeros as the engine pads a close (streaming.py's CLOSE_FRAMES), NeMo's buffer with
`pad_and_drop_preencoded` on the CPU, `cache_aware_stream_step`,
the language prompt where the release has one, and NeMo's greedy search one
encoder frame at a time. One clip at a time.

The English release, under NeMo 3.0.0 or the commit
tools/fixtures/requirements-3.5.txt pins:

    python -I tools/fixtures/reference.py --checkpoint .../nemotron-speech-streaming-en-0.6b.nemo \\
        --clips crates/backend-ort/tests/fixtures/librispeech

The model card's "NeMo 26.06" is NVIDIA's framework container; NeMo main at
the pinned commit is what runs here.

The multilingual release, under that commit only, once with each clip's
language and once with `auto`; `--precision fp16 --device cuda` runs NeMo's
own fp16 on the card, the prompt's projection in float32 as NeMo's streaming
wrapper runs it:

    python -I tools/fixtures/reference.py --checkpoint .../nemotron-3.5-asr-streaming-0.6b.nemo \\
        --clips crates/backend-cuda/tests/fixtures/fleurs --language clips

`--device cuda` alone runs fp32 on the card, TF32 off, for tools/wer/nemo.py's
parity check on that card: fp32 on the CPU and on the GPU break near-ties
differently.

Writes reference-<ms>ms.json beside the clips, one per lookahead,
reference-<ms>ms-cuda.json for fp32 on the card, reference-<ms>ms-fp16.json
in fp16, the card's name and driver in both of the card's: the model, the
lookahead's framing and,
per clip, every token with the encoder frame it was emitted at; per clip and
language for the multilingual release, with the prompt index NeMo resolved
each language to, joined to the languages already written.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

PRECISIONS = ("fp32", "fp16")


def languages(language: str | None, prompted: bool, index: list[dict]) -> dict[str, list[str | None]]:
    """Each clip's runs: its language prompt, None without one. `clips`
    takes each clip's `language` in clips.json."""
    if not prompted:
        if language is not None:
            raise SystemExit(f"--language {language}: the release has no language prompt")
        return {c["id"]: [None] for c in index}
    if language is None:
        raise SystemExit("the release has a language prompt: give --language, a locale, auto or clips")
    if language != "clips":
        return {c["id"]: [language] for c in index}
    out = {}
    for c in index:
        if "language" not in c:
            raise SystemExit(f"--language clips: clips.json gives {c['id']} no language")
        out[c["id"]] = [c["language"]]
    return out


def file_name(ms: int, precision: str, device: str) -> str:
    if precision != "fp32":
        return f"reference-{ms}ms-{precision}.json"
    return f"reference-{ms}ms.json" if device == "cpu" else f"reference-{ms}ms-{device}.json"


def card() -> dict:
    """The card's name and driver, as nvidia-smi gives them."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout.splitlines()[0]
    name, driver = (f.strip() for f in out.split(","))
    return {"card": name, "driver": driver}


def joined(old: dict | None, new: dict, prompted: bool) -> dict:
    """The file to write: `new` alone without the prompt, else `new`'s
    languages over each clip's others in `old`, which must be of the same
    model, lookahead, framing, precision and device."""
    if old is None or not prompted:
        return new
    for key in ("model", "lookahead_ms", "framing", "precision", "device"):
        if old.get(key) != new.get(key):
            raise SystemExit(f"the references written have another {key}: {old.get(key)!r}, not {new.get(key)!r}")
    clips = {id_: dict(runs) for id_, runs in old["clips"].items()}
    for id_, runs in new["clips"].items():
        clips.setdefault(id_, {}).update(runs)
    return {**new, "clips": clips, "prompts": {**old.get("prompts", {}), **new.get("prompts", {})}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--language", help="a locale, auto, or clips (each clip's own); the multilingual release only")
    ap.add_argument("--precision", choices=PRECISIONS, default="fp32")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    if args.precision == "fp16" and args.device != "cuda":
        raise SystemExit("--precision fp16 runs on the card: give --device cuda")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export"))
    import streaming
    import torch

    torch.set_num_threads(min(16, torch.get_num_threads()))
    if args.device == "cuda":
        # NeMo's fp32 is the reference: no TF32 in its products.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    name, model = streaming.load_named(args.checkpoint, (streaming.MODEL, streaming.MODEL_3_5))
    prompted = streaming.prompted(model)
    runs = languages(args.language, prompted, json.loads((args.clips / "clips.json").read_text()))
    audio = streaming.clips(args.clips)
    device = card() if args.device == "cuda" else None
    model.to(args.device)
    for right, ms in streaming.lookaheads(model).items():
        framing = streaming.set_lookahead(model, right)
        clips, prompts = {}, {}
        for id_, clip in audio:
            for language in runs[id_]:
                got = streaming.reference(model, right, clip, language, args.device, args.precision == "fp16")
                if prompted:
                    clips.setdefault(id_, {})[language] = got
                    # The index NeMo resolved from the .nemo's own dictionary, for the GPU test to hold the engine's to.
                    prompts[language] = int(model._inference_prompt_index)
                else:
                    clips[id_] = got
                print(f"{ms} ms: {id_} {language or ''} {len(got)} tokens", flush=True)
        new = {"model": name, "lookahead_ms": ms, "framing": framing, "clips": clips}
        if prompted:
            new["prompts"] = prompts
        if args.precision != "fp32":
            new["precision"] = args.precision
        if device is not None:
            new["device"] = device
        path = args.clips / file_name(ms, args.precision, args.device)
        old = json.loads(path.read_text()) if path.exists() else None
        path.write_text(json.dumps(joined(old, new, prompted), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
