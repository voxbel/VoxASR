#!/usr/bin/env bash
# Runs a command with the ONNX Runtime GPU wheel in venv $1 able to load
# its TensorRT and CUDA providers: its own libraries, TensorRT's and the
# nvidia-* wheels' on the loader path.
#
#   tools/with-ort.sh "$VOXASR_BOX_CACHE/venv-ort" "$VOXASR_BOX_CACHE/venv-ort/bin/python" -I tools/reference.py ...
set -euo pipefail
venv=$1
shift
sp=$("$venv/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
LD_LIBRARY_PATH="$sp/onnxruntime/capi:$(find "$sp/nvidia" "$sp/tensorrt_libs" -name 'lib*.so*' -printf '%h\n' | sort -u | paste -sd:)"
export LD_LIBRARY_PATH
exec "$@"
