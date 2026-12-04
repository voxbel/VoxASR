# FLEURS clips

Two utterances from each of six FLEURS test splits, the input of the
multilingual release's parity tests (`crates/backend-cuda/tests/gpu`). Each
is 16 kHz 16-bit little-endian PCM; `clips.json` names the configuration,
the FLEURS id and file, the language prompt the clip runs at, and FLEURS's
raw transcription. `tools/fixtures/fleurs.py` picks and writes them.

FLEURS, released by Google (Conneau et al., "FLEURS: Few-shot Learning
Evaluation of Universal Representations of Speech", 2022), licensed under
the Creative Commons Attribution 4.0 International License
(https://creativecommons.org/licenses/by/4.0/). Source:
https://huggingface.co/datasets/google/fleurs at revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd. The
clips are unchanged but for their format.

`reference-<ms>ms.json` are NeMo's tokens on the clips in fp32 on the CPU,
`reference-<ms>ms-fp16.json` in fp16 on the card, and
`reference-<ms>ms-cuda.json` in fp32 on the card named in the file, which
`tools/wer/nemo.py --reference-device cuda` checks against on that card. Each
is written by `tools/fixtures/reference.py`.
