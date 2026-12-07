# Contributing

How VoxASR is built, and what checks each part, is in [docs/architecture.md](docs/architecture.md).

## Build

The Rust that `rust-version` in Cargo.toml names builds the workspace: `cargo build --workspace`. The image builds with `docker build -t voxasr .`.

## The checks a change passes

CI runs these on every pull request; run them before you push:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
taplo format --check
cargo shear
cargo deny check
cargo nextest run --workspace --all-features --locked
```

`cargo nextest` also runs the tree's guards, tests whose names start with `guard_`: every relative Markdown link resolves, and no private address enters a tracked file, among others.

The client conformance tests drive the real Deepgram, OpenAI, LiveKit and Pipecat clients against a server on the fake backend:

```sh
cargo build -p voxasr-server --features fake --locked
python3 -m venv .venv && .venv/bin/pip install -r tools/conformance/requirements.txt
VOXASR_BIN=target/debug/voxasr .venv/bin/python -m pytest tools/conformance
```

The Python tools have their own tests: `python3 -I -m unittest discover -s tools/<tool> -p "test_*.py"`.

## GPU tests

Each crate's `tests/gpu.rs` needs a card and a model package. The tests that read against ONNX Runtime need its GPU build, which `tools/ort/fetch.sh` fetches, checks and lays out; crates/turn's also need its `ort` feature, and its other GPU tests need no ONNX Runtime:

```sh
tools/ort/fetch.sh <dir>    # prints the ORT_DYLIB_PATH to give
VOXASR_PACKAGE=<package> ORT_DYLIB_PATH=<dir>/onnxruntime-gpu-1.31.1/lib/libonnxruntime.so.1.31.1 \
  cargo nextest run --workspace --all-features --profile gpu
```

Some read more from the environment; each `tests/gpu.rs` names what it reads. `tools/image/check.sh` checks a built image.

## Changes

- A bug fix comes with a test that fails before the fix and passes after it.
- A change to a measured figure says, in [docs/benchmarks.md](docs/benchmarks.md), what was run, on which card, under which conditions and when, with the command that reproduces it from this tree. No file cites a commit.
- A vendored file keeps its own licence, and NOTICE names it and where its licence lives.
- No model weights or exported graphs in the repository; the README says where models come from and under which licence.
- Paths and endpoints a user would change are settings, not constants.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/); `.commitlintrc.yml` sets the header's length and lists the scopes.
- [docs/architecture.md](docs/architecture.md) holds the architecture. A change that alters it says so in its pull request, and changes the page with it.

## Releases

Every crate takes its version from `[workspace.package]` in the root Cargo.toml, the one `voxasr --version` prints. A release bumps it in a pull request; once it merges, tag its commit on main `vX.Y.Z` with that version and push the tag. The Image workflow (`.github/workflows/image.yml`) builds and checks the image, then publishes `voxbel/voxasr` as `X.Y.Z` and `X.Y`, and as `latest` when X.Y.Z is the highest version tagged so far, and makes the tag's GitHub Release. A tag off main, or one that is not the workspace's version, publishes nothing.

## Licence

VoxASR is licensed under the Apache License 2.0. A contribution is licensed under the same terms, as the licence's section 5 says.
