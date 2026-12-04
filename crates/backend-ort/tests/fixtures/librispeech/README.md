# LibriSpeech clips

Four utterances from LibriSpeech test-clean, the input of the backend's
parity tests (`crates/backend-ort/tests/gpu.rs`). Each is 16 kHz 16-bit
little-endian PCM; `clips.json` names the utterance, its speaker and its
transcript. `tools/fixtures/librispeech.py` picks and writes them.

LibriSpeech ASR corpus (c) 2014 Vassil Panayotov, Guoguo Chen, Daniel
Povey and Sanjeev Khudanpur, from LibriVox audiobooks, licensed under the
Creative Commons Attribution 4.0 International License
(https://creativecommons.org/licenses/by/4.0/). Source:
https://www.openslr.org/12. The clips are unchanged but for their format.
