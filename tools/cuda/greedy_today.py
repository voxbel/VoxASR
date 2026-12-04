"""The package's greedy graph on capture.py's --greedy-feed, on ONNX Runtime's CPU
provider or on TensorRT as the ONNX Runtime backend ran it (fp32, which TensorRT runs
on TF32 products; an engine for exactly the feed's rows). Writes the
graph's outputs as `tokens`, `g`, `h`, `c` and `saturated`.

    python -I tools/greedy_today.py --graph greedy-r1.onnx --feed GREEDY.npz --out OUT.npz [--trt ENGINES]
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", type=Path, required=True)
    ap.add_argument("--feed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trt", type=Path)
    a = ap.parse_args()
    d = np.load(a.feed)
    feed = {k: np.ascontiguousarray(d[k], dtype=np.float32) for k in ("enc", "g", "h", "c")}
    if a.trt is None:
        providers = ["CPUExecutionProvider"]
    else:
        dims = ",".join(f"{k}:{'x'.join(map(str, v.shape))}" for k, v in feed.items())
        providers = [("TensorrtExecutionProvider", {"device_id": 0, "trt_fp16_enable": False,
                                                    "trt_engine_cache_enable": True,
                                                    "trt_engine_cache_path": str(a.trt),
                                                    "trt_profile_min_shapes": dims, "trt_profile_opt_shapes": dims,
                                                    "trt_profile_max_shapes": dims})]
    s = ort.InferenceSession(str(a.graph), providers=providers)
    if a.trt is not None and s.get_providers()[0] != "TensorrtExecutionProvider":
        raise SystemExit(f"TensorRT did not load: {s.get_providers()}")
    tokens, g, h, c, saturated = s.run(["tokens", "g_next", "h_next", "c_next", "saturated"], feed)
    np.savez(a.out, tokens=tokens, g=g, h=h, c=c, saturated=saturated)
    print(f"{a.out}: tokens {list(tokens.shape)}, {int((tokens != tokens.max()).sum())} emitted where the blank "
          f"is the largest id; saturated rows {int(saturated.sum())}")


if __name__ == "__main__":
    main()
