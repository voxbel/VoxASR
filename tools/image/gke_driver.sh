#!/usr/bin/env bash
# Starts IMAGE with the NVIDIA driver laid out as GKE mounts it, without a
# GPU: a stub libcuda.so.1 under /usr/local/nvidia/lib64 and nowhere else.
# The stub's cuInit answers CUDA_ERROR_NO_DEVICE, so a server that finds the
# library stops on that, and one that does not stops on "no CUDA driver
# library". Exit 0 for the first, 1 otherwise.
#
#     tools/image/gke_driver.sh IMAGE
set -euo pipefail
image=$1
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir "$dir/lib64"
cat > "$dir/stub.c" <<'C'
/* The calls cudarc makes before its first error: cuInit, then the error's
   name and text. 100 is CUDA_ERROR_NO_DEVICE. */
int cuInit(unsigned int flags) { (void)flags; return 100; }
int cuGetErrorName(int e, const char **s) { (void)e; *s = "CUDA_ERROR_NO_DEVICE"; return 0; }
int cuGetErrorString(int e, const char **s) { (void)e; *s = "the stub driver has no device"; return 0; }
C
cc -shared -fPIC -nostdlib -o "$dir/lib64/libcuda.so.1" "$dir/stub.c"
# The image runs as an unprivileged user.
chmod 755 "$dir" "$dir/lib64"
out=$(docker run --rm --network none -v "$dir/lib64:/usr/local/nvidia/lib64:ro" "$image" \
  --model /nonexistent 2>&1 || true)
echo "$out" | tail -5
if grep -q 'no CUDA driver library' <<< "$out"; then
  echo "FAIL: $image does not find libcuda.so.1 in /usr/local/nvidia/lib64"
  exit 1
fi
if ! grep -q 'CUDA_ERROR_NO_DEVICE' <<< "$out"; then
  echo "FAIL: $image did not reach the stub's cuInit"
  exit 1
fi
echo "PASS: $image loads the driver from /usr/local/nvidia/lib64"
