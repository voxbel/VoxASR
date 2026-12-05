# The voxasr server on CUDA 13. No speech model inside: mount a package or
# pass an https URL. Smart Turn v3.2 is inside, for --turn-scorer
# smart-turn, and Silero VAD v6.2.3, for --turn-vad.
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

# The turn models' released files, each checked by SHA-256.
FROM debian:trixie-slim@sha256:f6b08b09a05725f9431502d3b5714f5c4576e82c1a84fa1debe0c24a7e0c3ec4 AS turn
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
ARG SMART_TURN_URL=https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-gpu.onnx
ARG SMART_TURN_SHA256=ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be
ARG SILERO_VAD_URL=https://raw.githubusercontent.com/snakers4/silero-vad/5cd7945676eb32225748052e2e6a0580e4686a08/src/silero_vad/data/silero_vad.onnx
ARG SILERO_VAD_SHA256=1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3
RUN mkdir -p /opt/voxasr/turn \
    && curl -fsSL -o /opt/voxasr/turn/smart-turn-v3.2-gpu.onnx "$SMART_TURN_URL" \
    && echo "$SMART_TURN_SHA256  /opt/voxasr/turn/smart-turn-v3.2-gpu.onnx" | sha256sum -c - \
    && curl -fsSL -o /opt/voxasr/turn/silero_vad.onnx "$SILERO_VAD_URL" \
    && echo "$SILERO_VAD_SHA256  /opt/voxasr/turn/silero_vad.onnx" | sha256sum -c -

# NVIDIA's files the image carries, each unmodified from this pinned toolkit image under the CUDA EULA's Attachment A,
# which lets them go with an application and never on their own: the four floating-point type headers NVRTC compiles
# the cuda backend's kernels with (--cuda-include), cuBLASLt, NVRTC and NVRTC's builtins. tools/image/check.sh
# --minimal shows each is needed.
FROM nvidia/cuda:13.4.3-devel-ubuntu24.04@sha256:5626a7d0ecafe3e7c115a452f6b05f20f214f8509346196a7835b205dc5b7fd9 AS headers
RUN mkdir /headers \
    && cd /usr/local/cuda/include \
    && cp cuda_fp16.h cuda_bf16.h cuda_fp8.h cuda_fp8.hpp /headers/

# The Ubuntu 24.04 release NVIDIA's CUDA 13.4.3 images are built on.
FROM ubuntu:noble-20260917@sha256:534baea6a22c03a63003dbc8dbe78fe34bc0d7e595d9a9dc9834884ff530eb55
ARG VERSION=dev
ARG REVISION=
LABEL org.opencontainers.image.title="voxasr" \
      org.opencontainers.image.version="$VERSION" \
      org.opencontainers.image.revision="$REVISION" \
      org.opencontainers.image.source="https://github.com/voxbel/VoxASR"
# The system's roots, for the server's HTTPS fetches.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home voxasr \
    && mkdir /cache \
    && chown voxasr:voxasr /cache
COPY --from=headers /usr/local/cuda/lib64/libcublasLt.so.13.8.0.4 \
     /usr/local/cuda/lib64/libnvrtc.so.13.4.92 \
     /usr/local/cuda/lib64/libnvrtc-builtins.so.13.4.92 /usr/local/cuda/lib64/
RUN cd /usr/local/cuda/lib64 \
    && ln -s libcublasLt.so.13.8.0.4 libcublasLt.so.13 \
    && ln -s libnvrtc.so.13.4.92 libnvrtc.so.13 \
    && ln -s libnvrtc-builtins.so.13.4.92 libnvrtc-builtins.so.13.4
COPY --from=turn /opt/voxasr/turn /opt/voxasr/turn
# Smart Turn's (BSD-2-Clause), Whisper's (MIT), whose encoder Smart Turn is built on, Silero
# VAD's (MIT), LibriSpeech's and FLEURS's attributions (CC BY 4.0).
COPY tools/image/licenses /opt/voxasr/licenses
COPY --from=headers /usr/share/doc/libcublas-13-4/copyright /opt/voxasr/licenses/cuda.EULA
COPY --from=headers /headers /opt/voxasr/cuda-include
COPY --from=build /voxasr /usr/local/bin/voxasr
COPY --from=calibration-audio /calibration-audio /opt/voxasr/calibration-audio
# For the container toolkit: every card, the driver's compute and utility libraries, and a driver at CUDA 13.0 or
# newer, the server's floor.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    NVIDIA_REQUIRE_CUDA="cuda>=13.0"
# GKE mounts the NVIDIA driver (libcuda) under /usr/local/nvidia, not a system
# directory (tools/image/gke_driver.sh).
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    VOXASR_CUDA_INCLUDE=/opt/voxasr/cuda-include \
    VOXASR_SMART_TURN=/opt/voxasr/turn/smart-turn-v3.2-gpu.onnx \
    VOXASR_TURN_VAD=/opt/voxasr/turn/silero_vad.onnx \
    VOXASR_CALIBRATION_AUDIO=/opt/voxasr/calibration-audio \
    VOXASR_CACHE=/cache \
    VOXASR_PORT=8000
VOLUME /cache
USER voxasr
EXPOSE 8000 50051
# The server is PID 1, and so receives SIGTERM.
ENTRYPOINT ["voxasr", "serve"]
