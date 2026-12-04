"""The runtime file's roundings on edge values, the fixture crates/model's
weight conversion is held to:
- tools/export/runtime.py's own `half` (float32 to fp16) and `fp8` (a weight
  over its channel's scale as E4M3), imported unchanged;
- `modelopt_half`, the fp16 rule ModelOpt 0.47.0 gives the FP8 graphs'
  initializers (modelopt/onnx/autocast/precisionconverter.py,
  `_convert_initializer_data`);
- `scale`, an FP8 product's channel scale from its largest magnitude: ORT
  1.24.4's symmetric INT8 scale (onnxruntime/quantization/quant_utils.py,
  `compute_scale_zp`), to fp16 by ModelOpt's rule, then ModelOpt's
  `_int8_scale_to_fp8_scale` (modelopt/onnx/quantization/fp8.py) in fp16.
Neither package is installed here: both rules are written below from what
those functions do.

`half`'s cases cover the subnormal floor, ties to even, the carry into the
exponent and the overflow to infinity. `fp8`'s cover the clip at +-448,
ties, E4M3's subnormals and its smallest step. A seeded sweep follows each.

    python3 -I tools/fixtures/rounding.py > crates/model/tests/fixtures/rounding.json

Writes {"half": [[f32 bits, fp16 bits]], "modelopt_half": [[f32 bits, fp16 bits]],
"fp8": [[f32 weight bits, fp16 scale bits, E4M3 byte]], "scale": [[f32 bits, fp16 bits]]}.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "export"))
import runtime  # noqa: E402


def f32(values) -> np.ndarray:
    return np.array(values, dtype=np.float64).astype(np.float32)


def half_cases(rng) -> list:
    tiny = 2.0**-24
    edges = [0.0, -0.0, tiny, -tiny, tiny / 2, -tiny / 2, tiny / 4, tiny * 0.75, tiny * 1.5, tiny * 2.5,
             2.0**-14, 2.0**-14 * (1 - 2.0**-11), 1.0, -1.0, 1 + 2.0**-11, 1 + 3 * 2.0**-11, 1 + 2.0**-11 + 2.0**-20,
             2 - 2.0**-12, 65504.0, 65519.0, 65520.0, -65520.0, 70000.0, 1e-30, -1e-30, 3.14159265]
    sweep = np.concatenate([rng.standard_normal(400) * 10.0 ** rng.integers(-9, 5, 400),
                            rng.uniform(-2.0**-23, 2.0**-23, 100)])
    a = f32(edges + list(sweep))
    with np.errstate(over="ignore"):
        h = runtime.half(a)
    return [[int(x), int(y)] for x, y in zip(a.view(np.uint32), h.view(np.uint16))]


def fp8_cases(rng) -> list:
    scales = np.array([1.0, 0.5, 2.0**-9, 0.0137, 3.0], dtype=np.float16)
    q = [0.0, -0.0, 448.0, -448.0, 449.0, 464.0, 500.0, -1e4, 1.0625, 1.1875, 1.0, 2.0**-9, 2.0**-10, 3 * 2.0**-10,
         2.0**-6, 2.0**-6 * 1.0625, 240.0, 248.0, 256.0, 0.3]
    weights, rows = [], []
    for s in scales:
        for v in q:
            weights.append(np.float32(v) * np.float32(s))
            rows.append(s)
    for _ in range(300):
        s = np.float16(abs(rng.standard_normal()) * 10.0 ** rng.integers(-4, 1))
        if s == 0:
            continue
        weights.append(np.float32(rng.standard_normal() * 300) * np.float32(s))
        rows.append(s)
    w = np.array(weights, dtype=np.float32).reshape(-1, 1)
    s = np.array(rows, dtype=np.float16)
    b = runtime.fp8(w, s).view(np.uint8).ravel()
    return [[int(x), int(y), int(z)] for x, y, z in zip(w.ravel().view(np.uint32), s.view(np.uint16), b)]


def modelopt_half(a: np.ndarray) -> np.ndarray:
    """fp16 as ModelOpt rounds an initializer: clipped to fp16's largest
    finite value, a nonzero magnitude below 2^-24 made +2^-24, then numpy's
    cast to nearest even."""
    top = np.float32(65504.0)
    a = np.minimum(np.maximum(a, -top), top)
    floor = np.float32(2.0**-24)
    return np.where((a != 0) & (np.abs(a) < floor), floor, a).astype(np.float16)


def scale(absmax: np.ndarray) -> np.ndarray:
    """An FP8 product's fp16 channel scales from each channel's largest
    magnitude: ORT's symmetric INT8 scale, twice the magnitude over 254 in
    float64, as float32, 1 where that is below float32's smallest normal; to
    fp16 by ModelOpt's rule; then times 448 and over 127 in numpy's fp16."""
    s = absmax.astype(np.float64) * 2 / 254
    s = np.where(s < np.finfo(np.float32).tiny, 1.0, s).astype(np.float32)
    return (modelopt_half(s) * np.float16(448.0)) / np.float16(127.0)


def modelopt_half_cases(rng) -> list:
    tiny = 2.0**-24
    a = f32([0.0, -0.0, tiny, -tiny, tiny / 2, -tiny / 2, -tiny / 4, tiny * 0.99, -tiny * 0.99, tiny * 1.5,
             65504.0, 65519.0, 65520.0, -70000.0, 1e30, 1 + 2.0**-11, 1 + 3 * 2.0**-11]
            + list(rng.uniform(-2.0**-23, 2.0**-23, 100)) + list(rng.standard_normal(100) * 10.0 ** rng.integers(-9, 5, 100)))
    return [[int(x), int(y)] for x, y in zip(a.view(np.uint32), modelopt_half(a).view(np.uint16))]


def scale_cases(rng) -> list:
    a = f32([0.81, 0.565, 1.0, 2.0**-20, 1e-30, 1e-37, 0.0, 3.0, 300.0, 127.0]
            + list(np.abs(rng.standard_normal(200)) * 10.0 ** rng.integers(-6, 3, 200)))
    return [[int(x), int(y)] for x, y in zip(a.view(np.uint32), scale(a).view(np.uint16))]


def main() -> None:
    rng = np.random.default_rng(20261125)
    print(json.dumps({"half": half_cases(rng), "modelopt_half": modelopt_half_cases(rng),
                      "fp8": fp8_cases(rng), "scale": scale_cases(rng)}))


if __name__ == "__main__":
    main()
