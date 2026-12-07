#!/usr/bin/env bash
# ONNX Runtime 1.31.1's GPU build for the tests that read against it: the wheel fetched and checked against its
# SHA-256, and its libraries, without its TensorRT provider, laid out in DIR/onnxruntime-gpu-1.31.1/lib with its
# licence and notices beside lib. Nothing else in DIR is touched. Prints the ORT_DYLIB_PATH to give the tests. Its
# CUDA provider loads CUDA 13's cuBLAS and cuDNN 9 from the loader path. A wheel already in DIR is checked and kept.
#
#     tools/ort/fetch.sh DIR
set -euo pipefail

WHEEL=https://files.pythonhosted.org/packages/22/97/9531b4d9e566cf2a0f04b4b5c26a3bc0ef2e2e0b6bc943a02c0eead98cf7/onnxruntime_gpu-1.31.1-cp312-cp312-manylinux_2_28_x86_64.whl
SHA256=05d548956197b9d01f59b625de740e0d6be3593f874e241a12dc0362650ecdf7

dir=${1:?usage: fetch.sh DIR}
mkdir -p "$dir"
whl=$dir/onnxruntime_gpu-1.31.1.whl
if [ ! -f "$whl" ]; then
  curl -fsSL -o "$whl.part" "$WHEEL"
  mv "$whl.part" "$whl"
fi
if ! echo "$SHA256  $whl" | sha256sum -c --quiet -; then
  echo "$whl: not the SHA-256 pinned here, $SHA256" >&2
  exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 -I - "$whl" "$work" <<'PY'
import fnmatch, sys, zipfile
whl, out = sys.argv[1:]
with zipfile.ZipFile(whl) as z:
    for name in z.namelist():
        lib = fnmatch.fnmatch(name, "onnxruntime/capi/*.so*") and not name.endswith("_providers_tensorrt.so")
        if lib or name in ("onnxruntime/LICENSE", "onnxruntime/ThirdPartyNotices.txt"):
            z.extract(name, out)
PY
laid=$dir/onnxruntime-gpu-1.31.1
mkdir "$work/laid" "$work/laid/lib"
cp -a "$work"/onnxruntime/capi/*.so* "$work/laid/lib/"
cp "$work/onnxruntime/LICENSE" "$work/onnxruntime/ThirdPartyNotices.txt" "$work/laid/"
rm -rf "${laid:?}"
cp -a "$work/laid" "$laid"
echo "ORT_DYLIB_PATH=$(cd "$laid/lib" && pwd)/libonnxruntime.so.1.31.1"
