# Sourced by tools/cuda's scripts on a GPU machine: voxasr-cuda-check built
# from this tree, the crate's kernels, and where the kernels' parameters
# come from.
#
# Settings, each from the environment, the GPU machine's layout by default:
#   VOXASR_BOX_CACHE    the GPU machine's cache, which holds every path below
#                       (default: set on its own line below)
#   CUDA_HOME           the CUDA toolkit ($VOXASR_BOX_CACHE/cuda-13.4.3)
#   VOXASR_CUBIN_CACHE  the compiled kernels ($VOXASR_BOX_CACHE/cubins)
#   CARGO_TARGET_DIR    cargo's target ($VOXASR_BOX_CACHE/target/<this tree's
#                       directory name>)
#   VOXASR_PACKAGE      the package whose runtime file the kernels read (none:
#                       a trial's own directory), at lookahead RIGHT (1)
# Derived from VOXASR_BOX_CACHE alone: $nemo, NeMo's venv's python
# (venv-nemo/bin/python), and $ort, ONNX Runtime's (venv-ort/bin/python).
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
src=$(cd "$tools/../.." && pwd)
kernels=$src/crates/backend-cuda/kernels
if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi
export VOXASR_BOX_CACHE=${VOXASR_BOX_CACHE:-/srv/voxasr/cache}
export CUDA_HOME=${CUDA_HOME:-$VOXASR_BOX_CACHE/cuda-13.4.3}
export LD_LIBRARY_PATH=$CUDA_HOME/lib
export VOXASR_CUBIN_CACHE=${VOXASR_CUBIN_CACHE:-$VOXASR_BOX_CACHE/cubins}
nemo=$VOXASR_BOX_CACHE/venv-nemo/bin/python
ort=$VOXASR_BOX_CACHE/venv-ort/bin/python
# A target per source tree: git archive dates a copy's files at its commit,
# so a shared target can run another tree's binary as fresh.
target=${CARGO_TARGET_DIR:-$VOXASR_BOX_CACHE/target/$(basename "$src")}
bin=$target/release/voxasr-cuda-check
build() {
  (cd "$src" && CARGO_TARGET_DIR=$target cargo build -q --release --locked -p voxasr-backend-cuda --features gpu \
    --bin voxasr-cuda-check)
}
# The kernels' parameters, as voxasr-cuda-check's arguments: the runtime file
# of $VOXASR_PACKAGE at lookahead $RIGHT (1 by default) when it is set, the
# trial's directory $2 otherwise. $1 is the layer, or greedy.
params_of() {
  if [ -z "${VOXASR_PACKAGE:-}" ]; then
    echo "--params $2"
  elif [ "$1" = greedy ]; then
    echo "--package $VOXASR_PACKAGE --right ${RIGHT:-1}"
  else
    echo "--package $VOXASR_PACKAGE --right ${RIGHT:-1} --layer $1"
  fi
}
