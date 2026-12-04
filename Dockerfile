# The voxasr server on CUDA 13 with ONNX Runtime 1.31.1. No speech
# model inside: mount a package or pass an https URL. Smart Turn v3.2 is
# inside, for --turn-scorer smart-turn.
#
#     docker build -t voxasr:<version> --build-arg VERSION=<version> .
#     docker run --gpus all -p 8000:8000 -v voxasr-cache:/cache voxasr:<version> --model <package>

# The release binary, with the server's default features and any cargo
# FEATURES given.
FROM rust:1.91-trixie@sha256:867f1d1162913c401378a8504fb17fe2032c760dc316448766f150a130204aad AS build
ARG FEATURES=
WORKDIR /src
COPY . .
# The target cache outlives each build, and a tree from git archive (the
# copies to a GPU machine) dates every file at its commit: an older commit than the
# cache's last build looks built, and cargo would keep that build's binary.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    find crates -type f -exec touch {} + \
    && cargo build --release --locked -p voxasr-server --features "$FEATURES" \
    && cp target/release/voxasr /voxasr

# The LibriSpeech utterances and FLEURS recordings FP8 calibration reads,
# fetched from OpenSLR and Hugging Face by the
# server's own code, each archive and file checked against the SHA-256 it
# gives. The cache keeps them between builds.
FROM build AS calibration-audio
RUN --mount=type=cache,target=/calibration-cache \
    /voxasr calibration-audio /calibration-cache \
    && mkdir /calibration-audio \
    && cd /calibration-cache \
    && find . \( -name '*.flac' -o -name '*.wav' \) -exec cp --parents {} /calibration-audio \;

# ONNX Runtime's GPU build out of the wheel the parity tests ran, checked by
# SHA-256, with its licence and notices; its TensorRT provider stays out.
FROM debian:trixie-slim@sha256:f6b08b09a05725f9431502d3b5714f5c4576e82c1a84fa1debe0c24a7e0c3ec4 AS libs
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*
ARG ORT_WHEEL=https://files.pythonhosted.org/packages/22/97/9531b4d9e566cf2a0f04b4b5c26a3bc0ef2e2e0b6bc943a02c0eead98cf7/onnxruntime_gpu-1.31.1-cp312-cp312-manylinux_2_28_x86_64.whl
ARG ORT_SHA256=05d548956197b9d01f59b625de740e0d6be3593f874e241a12dc0362650ecdf7
ARG SMART_TURN_URL=https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-gpu.onnx
ARG SMART_TURN_SHA256=ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be
ARG SILERO_VAD_URL=https://raw.githubusercontent.com/snakers4/silero-vad/5cd7945676eb32225748052e2e6a0580e4686a08/src/silero_vad/data/silero_vad.onnx
ARG SILERO_VAD_SHA256=1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3
WORKDIR /wheels
RUN curl -fsSL -o ort.whl "$ORT_WHEEL" \
    && echo "$ORT_SHA256  ort.whl" | sha256sum -c - \
    && mkdir -p /opt/voxasr/lib /opt/voxasr/licenses \
    && unzip -q ort.whl 'onnxruntime/capi/*.so*' onnxruntime/LICENSE onnxruntime/ThirdPartyNotices.txt \
         -x 'onnxruntime/capi/libonnxruntime_providers_tensorrt.so' -d ort \
    && cp -a ort/onnxruntime/capi/*.so* /opt/voxasr/lib/ \
    && cp ort/onnxruntime/LICENSE /opt/voxasr/licenses/onnxruntime.LICENSE \
    && cp ort/onnxruntime/ThirdPartyNotices.txt /opt/voxasr/licenses/onnxruntime.ThirdPartyNotices.txt \
    && mkdir -p /opt/voxasr/turn \
    && curl -fsSL -o /opt/voxasr/turn/smart-turn-v3.2-gpu.onnx "$SMART_TURN_URL" \
    && echo "$SMART_TURN_SHA256  /opt/voxasr/turn/smart-turn-v3.2-gpu.onnx" | sha256sum -c - \
    && curl -fsSL -o /opt/voxasr/turn/silero_vad.onnx "$SILERO_VAD_URL" \
    && echo "$SILERO_VAD_SHA256  /opt/voxasr/turn/silero_vad.onnx" | sha256sum -c - \
    && rm -rf /wheels

# The CUDA headers NVRTC compiles the cuda backend's kernels with
# (--cuda-include), which the runtime image lacks: the four the kernels need,
# each a floating-point type header the CUDA EULA's Attachment A lets us
# distribute. tools/image/check.sh --minimal shows each is needed.
FROM nvidia/cuda:13.4.3-devel-ubuntu24.04@sha256:5626a7d0ecafe3e7c115a452f6b05f20f214f8509346196a7835b205dc5b7fd9 AS headers
RUN mkdir /headers \
    && cd /usr/local/cuda/include \
    && cp cuda_fp16.h cuda_bf16.h cuda_fp8.h cuda_fp8.hpp /headers/

FROM nvidia/cuda:13.4.3-cudnn-runtime-ubuntu24.04@sha256:534ea2e94fd17f053b4422d094f50a43a7e75a03240c4b89cbe9ad42085ec1c3
ARG VERSION=dev
ARG REVISION=
LABEL org.opencontainers.image.title="voxasr" \
      org.opencontainers.image.version="$VERSION" \
      org.opencontainers.image.revision="$REVISION" \
      org.opencontainers.image.source="https://github.com/voxbel/VoxASR"
RUN useradd --uid 10001 --create-home voxasr \
    && mkdir /cache \
    && chown voxasr:voxasr /cache
# The base's forward-compatibility driver runs only on data-centre and select server cards, and the container toolkit
# loads it by the host driver's version alone: elsewhere cuInit fails. The server runs on the host's own driver at CUDA
# 13.0 or newer, its kernels cubins, the image's CUDA 13 libraries by minor-version compatibility.
RUN dpkg --purge cuda-compat-13-4
COPY --from=libs /opt/voxasr/lib /opt/voxasr/lib
COPY --from=libs /opt/voxasr/turn /opt/voxasr/turn
# Smart Turn's (BSD-2-Clause), Whisper's (MIT), whose encoder Smart Turn is built on, Silero
# VAD's (MIT), LibriSpeech's and FLEURS's attributions (CC BY 4.0); then ONNX Runtime's (MIT, with its
# third-party notices), from its wheel.
COPY tools/image/licenses /opt/voxasr/licenses
COPY --from=libs /opt/voxasr/licenses /opt/voxasr/licenses
COPY --from=headers /headers /opt/voxasr/cuda-include
COPY --from=build /voxasr /usr/local/bin/voxasr
COPY --from=calibration-audio /calibration-audio /opt/voxasr/calibration-audio
# The container toolkit's requirement: the server's floor, not the base's cuda>=13.4, whose per-brand driver ranges
# leave GeForce out.
ENV NVIDIA_REQUIRE_CUDA="cuda>=13.0"
# GKE mounts the NVIDIA driver (libcuda) under /usr/local/nvidia, not a system
# directory: the base image's path to it stays (tools/image/gke_driver.sh).
ENV LD_LIBRARY_PATH=/opt/voxasr/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    ORT_DYLIB_PATH=/opt/voxasr/lib/libonnxruntime.so.1.31.1 \
    VOXASR_CUDA_INCLUDE=/opt/voxasr/cuda-include \
    VOXASR_SMART_TURN=/opt/voxasr/turn/smart-turn-v3.2-gpu.onnx \
    VOXASR_TURN_VAD=/opt/voxasr/turn/silero_vad.onnx \
    VOXASR_CALIBRATION_AUDIO=/opt/voxasr/calibration-audio \
    VOXASR_CACHE=/cache \
    VOXASR_PORT=8000
VOLUME /cache
USER voxasr
EXPOSE 8000 50051
# NVIDIA's entrypoint prints the base image's banner and licence notice, then
# execs the server, which stays PID 1 and so receives SIGTERM.
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "voxasr", "serve"]
