#!/usr/bin/env bash
# Checks a built image:
# - its third-party licence files are there, the CUDA EULA among them, whose Attachment A names each NVIDIA file in it;
# - FP8 calibration's audio is where VOXASR_CALIBRATION_AUDIO points: exactly the utterances
#   and recordings crates/server/src/datasets/librispeech.sha256 and fleurs.sha256 list, each with
#   its SHA-256;
# - no TensorRT library is in it (libnvinfer*, libnvonnxparser*, ONNX Runtime's TensorRT provider), nor TensorRT's
#   licence;
# - no ONNX Runtime library or licence is in it: the turn models run on the server's own kernels;
# - no CUDA forward-compatibility driver is in it: no libcuda of its own, no compat directory, package or loader entry;
# - NVIDIA's files in it are the CUDA libraries copied from the toolkit image (cuBLASLt, NVRTC, NVRTC's builtins) and
#   the headers, and no other: no cuDNN or other NVIDIA library, no package of NVIDIA's, no container licence or
#   entrypoint of its;
# - the container toolkit's requirement (NVIDIA_REQUIRE_CUDA) is the server's floor, CUDA 13.0;
# - its entrypoint is the server itself: no banner, and the arguments reach it;
# - with no card in the container, the start is refused, naming why and what to do, before it reads the package;
# - NVRTC builds every kernel against its CUDA headers, and with --minimal each header is needed.
# With --gpu, on a host with a card:
# - the server runs the cuda backend on it, logs the card, and is PID 1;
# - the server reads this host's own driver: the CUDA version its start log gives is the one nvidia-smi gives;
# - crates/turn's GPU tests that need no ONNX Runtime (each stage, batch and position) pass inside the image, the
#   turn models' kernels on its own NVRTC and cuBLASLt, once this host's glibc, which built them, is no newer than the
#   image's; the tests that read against ONNX Runtime need the `ort` feature and run outside it;
# - with --package, a start asking for more state rows than the card holds is refused on the cuda backend, and a start
#   whose scorer or voice detector is another file than its release is refused, naming the file and the SHA-256 the
#   release has; a start on the package is ready, and the libraries it has mapped are the copied CUDA ones, the
#   host's driver and Ubuntu's own; with --minimal too, a start without each copied CUDA library fails.
#
#     tools/image/check.sh <image> [--minimal] [--gpu [--package <dir>]]
#     tools/image/check.sh --rows-verdict <log> <exit status>
#
# Copies /opt/voxasr/cuda-include and the image's own NVRTC out of a stopped container, then runs crates/backend-cuda's
# every_kernel_builds_against_the_cuda_include against them from this tree. --minimal runs that again without each
# header in turn and fails if any run passes, and with --package, starts the server without each copied CUDA library in turn and fails if
# any is ready. --gpu builds crates/turn's GPU test binary from this tree without `ort`
# and runs it in the image, the tree mounted read-only at its own path. --rows-verdict gives the --package run's verdict on any start's
# log and exit status, so a start outside the image is judged by the same lines.
set -euo pipefail

usage="usage: check.sh <image> [--minimal] [--gpu [--package <dir>]] | check.sh --rows-verdict <log> <exit status>"

# Whether a start that exited `rc` and logged to `log` was refused on the cuda backend for its state rows.
refused_on_card() {
  [ "$2" != 0 ] && [ "$2" != 124 ] && grep -q 'backend="cuda"' "$1" && grep -q 'state rows' "$1"
}
if [ "${1:-}" = --rows-verdict ]; then
  if refused_on_card "${2:?$usage}" "${3:?$usage}"; then
    echo "refused on the cuda backend: $(grep -m1 -o '[0-9]* state rows[^:]*' "$2")"
    exit 0
  fi
  echo "not refused on the cuda backend (exit $3)"
  exit 1
fi

image=${1:?$usage}
shift
minimal=0 gpu=0 package=
while [ $# -gt 0 ]; do
  case $1 in
    --minimal) minimal=1 ;;
    --gpu) gpu=1 ;;
    --package) package=${2:?$usage}; shift ;;
    *) echo "$usage" >&2; exit 2 ;;
  esac
  shift
done
if [ -n "$package" ] && [ "$gpu" = 0 ]; then echo "$usage" >&2; exit 2; fi
src=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
container=$(docker create "$image")
running=
trap 'docker rm -f -v "$container" $running > /dev/null 2>&1; rm -rf "$work"' EXIT

# The licence files: the CUDA EULA and tools/image/licenses, each present and not empty.
eula=/opt/voxasr/licenses/cuda.EULA
licences=("$eula")
for f in "$src"/tools/image/licenses/*; do licences+=("/opt/voxasr/licenses/${f##*/}"); done
missing=0
for f in "${licences[@]}"; do
  if docker cp -q "$container:$f" "$work/licence" 2> /dev/null && [ -s "$work/licence" ]; then
    rm -f "$work/licence"
  else
    echo "missing: $f"
    missing=1
  fi
done
if [ "$missing" != 0 ]; then exit 1; fi
echo "licences: ${#licences[@]} present"

# NVIDIA's files the image carries, each one Attachment A of the CUDA EULA names.
cuda_lib=/usr/local/cuda/lib64
cuda_libs=(libcublasLt.so.13.8.0.4 libnvrtc.so.13.4.92 libnvrtc-builtins.so.13.4.92)
cuda_links=(libcublasLt.so.13 libnvrtc.so.13 libnvrtc-builtins.so.13.4)
docker cp -q "$container:$eula" "$work/eula"
sed -n '/^[0-9.]* *Attachment A$/,/^[0-9.]* *Attachment B$/p' "$work/eula" > "$work/attachment-a"
for name in libcublasLt.so libnvrtc.so libnvrtc-builtins.so cuda_fp16.h cuda_bf16.h cuda_fp8.h cuda_fp8.hpp; do
  if ! grep -qF "$name" "$work/attachment-a"; then
    echo "the CUDA EULA's Attachment A does not name $name"
    exit 1
  fi
done
echo "cuda eula: its Attachment A names each NVIDIA file the image carries"

# Calibration's audio: the lists' files and no other, each with its SHA-256, where the server looks.
list=$work/audio.sha256
cat "$src"/crates/server/src/datasets/{librispeech,fleurs}.sha256 > "$list"
audio=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$image" | sed -n 's/^VOXASR_CALIBRATION_AUDIO=//p')
if [ "$audio" != /opt/voxasr/calibration-audio ]; then
  echo "VOXASR_CALIBRATION_AUDIO is '$audio', not /opt/voxasr/calibration-audio"
  exit 1
fi
docker run --rm --entrypoint sh "$image" -c "cd $audio && find . -type f -printf '%P\n'" | LC_ALL=C sort > "$work/audio.got"
awk '{ print $2 }' "$list" | LC_ALL=C sort > "$work/audio.want"
if ! cmp -s "$work/audio.want" "$work/audio.got"; then
  diff "$work/audio.want" "$work/audio.got" | head -20
  echo "calibration audio: not the lists' files"
  exit 1
fi
docker run --rm -i --entrypoint sh "$image" -c "cd $audio && sha256sum -c --quiet -" < "$list"
echo "calibration audio: $(wc -l < "$list") files, each with its SHA-256"

# TensorRT: none of its libraries, ONNX Runtime's TensorRT provider or its licence, anywhere in the image.
paths=$(docker run --rm --user 0 --entrypoint sh "$image" -c 'find / -xdev \( -type f -o -type l \) -printf "%p\n" 2> /dev/null; true')
listing=$(sed 's#.*/##' <<< "$paths")
found=$(grep -E '^(libnvinfer|libnvonnxparser|libonnxruntime_providers_tensorrt)|^tensorrt\.LICENSE' <<< "$listing" || true)
if [ -n "$found" ]; then echo "TensorRT in the image:"; echo "$found"; exit 1; fi
echo "tensorrt: none"

# ONNX Runtime: none of its libraries or licence files, anywhere in the image.
found=$(grep -iE '^libonnxruntime|^onnxruntime' <<< "$listing" || true)
if [ -n "$found" ]; then echo "ONNX Runtime in the image:"; echo "$found"; exit 1; fi
echo "onnx runtime: none"

# NVIDIA's libraries: under /usr/local/cuda, or of an NVIDIA library's name anywhere, the copied ones and no other.
{
  for f in "${cuda_libs[@]}" "${cuda_links[@]}"; do echo "$cuda_lib/$f"; done
} | LC_ALL=C sort > "$work/nvidia.want"
grep -E '^/usr/local/cuda|/lib(cu|nv|npp|nccl)[^/]*\.so[^/]*$|cudnn' <<< "$paths" | LC_ALL=C sort > "$work/nvidia.got" || true
if ! cmp -s "$work/nvidia.want" "$work/nvidia.got"; then
  diff "$work/nvidia.want" "$work/nvidia.got" | head -20
  echo "NVIDIA's libraries in the image: not the copied CUDA ones alone"
  exit 1
fi
found=$( {
  docker run --rm --entrypoint dpkg-query "$image" -W -f '${Package}\n' | grep -E '^(cuda|libcu|libnv|libnccl|nvidia)' || true
  grep -E '^/NGC-DL-CONTAINER-LICENSE$|^/opt/nvidia/' <<< "$paths" || true
} )
if [ -n "$found" ]; then echo "NVIDIA's packages, container licence or entrypoint in the image:"; echo "$found"; exit 1; fi
entrypoint=$(docker inspect -f '{{json .Config.Entrypoint}}' "$image")
if [ "$entrypoint" != '["voxasr","serve"]' ]; then echo "the entrypoint is $entrypoint, not voxasr serve"; exit 1; fi
echo "nvidia: ${cuda_libs[*]} in $cuda_lib, no other library, package, container licence or entrypoint"

# CUDA's forward-compatibility driver: it runs only on data-centre and select server cards, and the container
# toolkit's hook loads it by the host driver's version alone, so elsewhere cuInit fails. The host's own libcuda is
# mounted at run time.
compat=$( {
  grep -E '^libcuda(debugger)?\.so' <<< "$listing" || true
  docker run --rm --entrypoint sh "$image" -c 'ls -d /usr/local/cuda*/compat 2> /dev/null
    grep -ls compat /etc/ld.so.conf /etc/ld.so.conf.d/* 2> /dev/null
    dpkg -l "cuda-compat*" 2> /dev/null | grep "^ii"; true'
} )
if [ -n "$compat" ]; then echo "CUDA's forward-compatibility driver in the image:"; echo "$compat"; exit 1; fi
echo "cuda compat: none"

# The base's requirement, cuda>=13.4 or a driver range per card brand, has no brand clause for GeForce: there the
# toolkit refuses a driver at CUDA 13.0 before the server starts.
require=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$image" | sed -n 's/^NVIDIA_REQUIRE_CUDA=//p')
if [ "$require" != "cuda>=13.0" ]; then echo "NVIDIA_REQUIRE_CUDA is '${require:0:60}...', not cuda>=13.0"; exit 1; fi
echo "toolkit requirement: $require"

# The entrypoint: the arguments reach the server, and nothing but the server writes.
started=$(timeout 120 docker run --rm "$image" --help 2>&1 || true)
own=$(timeout 120 docker run --rm --entrypoint voxasr "$image" serve --help 2>&1 || true)
if ! grep -q 'Usage: voxasr serve' <<< "$started" || [ "$started" != "$own" ]; then
  diff <(echo "$own") <(echo "$started") | head -10
  echo "a start with --help did not give voxasr serve --help's output alone"
  exit 1
fi
echo "entrypoint: voxasr serve, arguments through"
# The start log's line naming the backend `running` picked, waiting up to 60 s for it.
backend_line() {
  local line=
  for _ in $(seq 1 60); do
    line=$(docker logs "$1" 2>&1 | grep -m1 'the backend' || true)
    if [ -n "$line" ]; then break; fi
    sleep 1
  done
  echo "$line"
}

# Waits up to 900 s for container `1`, its port 8000 published, to be ready or to stop: "ready", "exited <status>" or
# "timeout".
until_ready() {
  local port
  for _ in $(seq 1 900); do
    if [ "$(docker inspect -f '{{.State.Running}}' "$1")" != true ]; then
      echo "exited $(docker inspect -f '{{.State.ExitCode}}' "$1")"
      return
    fi
    port=$(docker port "$1" 8000/tcp | head -1)
    if [ -n "$port" ] && curl -fsS -o /dev/null "http://$port/ready" 2> /dev/null; then
      echo ready
      return
    fi
    sleep 1
  done
  echo timeout
}

# No card in the container (NVIDIA_VISIBLE_DEVICES=void where docker's runtime is NVIDIA's): the start is refused,
# naming why, before the package: a fetch from TEST-NET-1, which never answers, would run past the timeout.
rc=0
refused=$(timeout 120 docker run --rm -e NVIDIA_VISIBLE_DEVICES=void "$image" --model https://192.0.2.1/m 2>&1) || rc=$?
line=$(grep -m1 'no card the cuda backend runs on' <<< "$refused" || true)
if [ "$rc" = 0 ] || [ "$rc" = 124 ] || [[ $line != *ERROR* ]] || [[ $line != *"--gpus all"* ]] ||
  [[ $line != *"NVIDIA Container Toolkit"* ]]; then
  echo "with no card, the start was not refused naming why and what to do (exit $rc): '$line'"
  tail -5 <<< "$refused"
  exit 1
fi
echo "no card: refused, exit $rc, ${line#*ERROR }"

docker cp -q "$container:/opt/voxasr/cuda-include" "$work/include"
mkdir "$work/lib"
for f in libnvrtc.so.13 libnvrtc-builtins.so.13.4; do
  docker cp -q -L "$container:/usr/local/cuda/lib64/$f" "$work/lib/$f"
done
# cudarc tries libnvrtc.so before libnvrtc.so.13, and a host's own CUDA answers to that name.
ln -s libnvrtc.so.13 "$work/lib/libnvrtc.so"

builds() {
  VOXASR_CUDA_INCLUDE=$1 LD_LIBRARY_PATH=$work/lib timeout 1800 cargo nextest run \
    --manifest-path "$src/Cargo.toml" -p voxasr-backend-cuda --features gpu --profile gpu \
    -E 'test(=every_kernel_builds_against_the_cuda_include)' > "$work/log" 2>&1
}
if ! builds "$work/include"; then
  tail -30 "$work/log"
  echo "the kernels do not build against $image's headers"
  exit 1
fi
echo "kernels: every one builds against the image's headers"

if [ "$gpu" = 1 ]; then
  # A server left fetching a package from TEST-NET-1, which never answers: on the card, and PID 1.
  running=$(docker run -d --gpus all "$image" --model https://192.0.2.1/m)
  line=$(backend_line "$running")
  case $line in
    *INFO*'backend="cuda"'*'compute capability'*) ;;
    *) echo "on the card, the server did not log the cuda backend: '$line'"; docker logs "$running" 2>&1 | tail -5; exit 1 ;;
  esac
  echo "on the card: ${line#*the backend}"
  host_cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
  read_cuda=$(sed -n 's/.*its driver at CUDA \([0-9.]*\).*/\1/p' <<< "$line")
  if [ -z "$host_cuda" ] || [ "$read_cuda" != "$host_cuda" ]; then
    echo "the server read its driver at CUDA '$read_cuda', and this host's driver is at CUDA '$host_cuda'"
    exit 1
  fi
  echo "driver: this host's own, at CUDA $host_cuda"
  pid1=$(docker exec "$running" sh -c 'tr "\0" " " < /proc/1/cmdline' 2> /dev/null || true)
  case $pid1 in
    "voxasr serve --model https://192.0.2.1/m "*) ;;
    *) echo "PID 1 is not the server: '$pid1'"; exit 1 ;;
  esac
  echo "entrypoint: the server PID 1"
  docker rm -f -v "$running" > /dev/null
  running=

  turn=$(cargo test --manifest-path "$src/Cargo.toml" -p voxasr-turn --features gpu --test gpu --no-run \
    --message-format json 2> "$work/turn-build.log" \
    | python3 -I -c 'import json, sys
for l in sys.stdin:
    m = json.loads(l)
    if m.get("reason") == "compiler-artifact" and m["target"]["name"] == "gpu" and m.get("executable"):
        print(m["executable"])')
  if [ -z "$turn" ]; then tail -20 "$work/turn-build.log"; echo "crates/turn's GPU tests did not build"; exit 1; fi
  host_glibc=$(ldd --version | awk 'NR == 1 {print $NF}')
  image_glibc=$(docker run --rm --entrypoint ldd "$image" --version | awk 'NR == 1 {print $NF}')
  echo "glibc: this host's $host_glibc, the image's $image_glibc"
  if [ "$(printf '%s\n%s\n' "$host_glibc" "$image_glibc" | sort -V | tail -1)" != "$image_glibc" ]; then
    echo "this host's glibc is newer than the image's: its test binary may not run there"
    exit 1
  fi
  if ! timeout 900 docker run --rm --gpus all -v "$src:$src:ro" -v "$turn:/opt/check/turn-gpu:ro" \
    -e VOXASR_SILERO_VAD=/opt/voxasr/turn/silero_vad.onnx --entrypoint /opt/check/turn-gpu "$image" \
    --test-threads 1 > "$work/turn.log" 2>&1 || ! grep -qE '^test result: ok\. [1-9]' "$work/turn.log"; then
    tail -30 "$work/turn.log"
    echo "the turn models' GPU tests fail in the image"
    exit 1
  fi
  echo "turn models in the image: $(grep -E '^test result' "$work/turn.log")"

  if [ -n "$package" ]; then
    rc=0
    timeout 900 docker run --rm --gpus all -v "$package:/model:ro" "$image" --model /model --max-streams 100000 \
      > "$work/rows.log" 2>&1 || rc=$?
    if ! refused_on_card "$work/rows.log" "$rc"; then
      tail -20 "$work/rows.log"
      echo "a start on the card with too many rows was not refused on the cuda backend (exit $rc)"
      exit 1
    fi
    echo "too many rows on the card: refused, $(grep -m1 -o '[0-9]* state rows[^:]*' "$work/rows.log")"

    # Each turn model given the other's file: refused on the card, naming the file and the hash it wants.
    turn_dir=/opt/voxasr/turn
    for refusal in \
      "--turn-scorer smart-turn --smart-turn $turn_dir/silero_vad.onnx|silero_vad.onnx|$(sed -n 's/^ARG SMART_TURN_SHA256=//p' "$src/Dockerfile")" \
      "--turn-vad $turn_dir/smart-turn-v3.2-gpu.onnx|smart-turn-v3.2-gpu.onnx|$(sed -n 's/^ARG SILERO_VAD_SHA256=//p' "$src/Dockerfile")"; do
      IFS='|' read -r flags file want <<< "$refusal"
      rc=0
      # shellcheck disable=SC2086
      timeout 900 docker run --rm --gpus all -v "$package:/model:ro" "$image" --model /model $flags \
        > "$work/turn-refused.log" 2>&1 || rc=$?
      line=$(grep -m1 ERROR "$work/turn-refused.log" || true)
      if [ "$rc" = 0 ] || [ "$rc" = 124 ] || [ -z "$want" ] || [[ $line != *"$file"* ]] || [[ $line != *"$want"* ]]; then
        tail -20 "$work/turn-refused.log"
        echo "a start with $flags was not refused naming $file and $want (exit $rc)"
        exit 1
      fi
      echo "turn model of another file ($flags): refused, ${line#*ERROR }"
    done

    # A start on the package with the turn scorer: ready, and each library it has mapped is a copied CUDA one, a file
    # the host's driver mounts or an Ubuntu package's.
    running=$(docker run -d --gpus all -p 127.0.0.1::8000 -v "$package:/model:ro" "$image" --model /model \
      --turn-scorer smart-turn)
    state=$(until_ready "$running")
    if [ "$state" != ready ]; then
      docker logs "$running" 2>&1 | tail -20
      echo "a start on the package was not ready: $state"
      exit 1
    fi
    docker exec -i "$running" sh -s > "$work/maps" << 'EOF'
awk '$6 ~ /^\// {print $6}' /proc/1/maps | sort -u | while read -r f; do
  case $f in /dev/* | /usr/local/bin/voxasr) continue ;; esac
  if [ "${f%/*}" = /usr/local/cuda/lib64 ]; then
    echo "cuda ${f##*/}"
  elif awk -v f="$f" '$5 == f {m = 1} END {exit !m}' /proc/1/mountinfo; then
    echo "host ${f##*/}"
  elif dpkg -S "$f" > /dev/null 2>&1 || dpkg -S "${f#/usr}" > /dev/null 2>&1; then
    echo "ubuntu ${f##*/}"
  else
    echo "other $f"
  fi
done
EOF
    docker container rm -f -v "$running" > /dev/null
    running=
    mapped_cuda=$(sed -n 's/^cuda //p' "$work/maps" | LC_ALL=C sort | xargs)
    want_cuda=$(printf '%s\n' "${cuda_libs[@]}" | LC_ALL=C sort | xargs)
    if [ "$mapped_cuda" != "$want_cuda" ] || grep -q '^other ' "$work/maps" || ! grep -q '^host libcuda\.so' "$work/maps"; then
      cat "$work/maps"
      echo "the libraries a ready server maps are not the copied CUDA ones, the host's driver and Ubuntu's"
      exit 1
    fi
    echo "mapped, ready: $mapped_cuda; the host's $(sed -n 's/^host //p' "$work/maps" | xargs);" \
      "Ubuntu's $(grep -c '^ubuntu ' "$work/maps") files"
  fi
fi

if [ "$minimal" = 1 ]; then
  status=0
  while IFS= read -r header; do
    rm -rf "$work/less"
    cp -a "$work/include" "$work/less"
    rm -f "$work/less/$header"
    if builds "$work/less"; then
      echo "not needed: $header"
      status=1
    else
      echo "needed: $header"
    fi
  done < <(cd "$work/include" && find . -type f | sed 's#^\./##' | sort)
  if [ -n "$package" ]; then
    # Each library in turn read as an empty file.
    for lib in "${cuda_libs[@]}"; do
      running=$(docker run -d --gpus all -p 127.0.0.1::8000 -v "$package:/model:ro" \
        -v "/dev/null:$cuda_lib/$lib:ro" "$image" --model /model)
      state=$(until_ready "$running")
      docker container rm -f -v "$running" > /dev/null
      running=
      case $state in
        "exited 0" | ready | timeout) echo "not needed: $lib ($state)"; status=1 ;;
        *) echo "needed: $lib ($state)" ;;
      esac
    done
  fi
  exit "$status"
fi
