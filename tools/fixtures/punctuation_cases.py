"""Cases for crates/engine/src/text.rs's punctuation clean-up, worked by Python's own regex engine.

NeMo 3.0.0 cleans each segment with two substitutions built from the
model's punctuation set (nemo/collections/asr/inference/utils/pipeline_utils.py,
get_leading_punctuation_regex_pattern and get_repeated_punctuation_regex_pattern,
applied in streaming/text/text_processing.py). The patterns are copied
here unchanged, and the Rust port is held to what `re` makes of them:

    python3 tools/fixtures/punctuation_cases.py > crates/engine/tests/fixtures/punctuation_cases.json
"""

import json
import random
import re

PUNCTUATION = [".", ",", "?", "!"]


def leading(puncts):
    return r"\s+(" + "|".join(re.escape(p) for p in puncts) + ")"


def repeated(puncts):
    return r"([" + "".join(re.escape(p) for p in puncts) + r"]){2,}"


def clean(text, puncts):
    text = re.sub(leading(puncts), r"\1", text)
    return re.sub(repeated(puncts), r"\1", text)


def main():
    rng = random.Random(16047)
    alphabet = ["a", "b", " ", " ", "\t", ".", ",", "?", "!", "'", "-", " "]
    cases = []
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 14)))
        cases.append({"text": text, "clean": clean(text, PUNCTUATION)})
    print(json.dumps({"punctuation": PUNCTUATION, "cases": cases}, ensure_ascii=False))


if __name__ == "__main__":
    main()
