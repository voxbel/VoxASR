# The model package's build: what it installs, and the directory a build of a source tree goes in. Sourced with
# $src (the source tree) and $cache set.

# NeMo and PyTorch export the package, ModelOpt quantises its FP8 encoders.
export NEMO_PINS='nemo_toolkit[asr]==3.0.0 torch==2.10.0 onnx==1.22.0 onnxruntime==1.24.4'
export MODELOPT_PINS='nvidia-modelopt[onnx]==0.47.0'

# The package the source tree builds, keyed by the export tools, the
# calibration audio's preparation and G.711 decode (tools/wer/prepare.py,
# crates/audio) and the pins: a package another version of any of them
# built is never taken for this one. The export's tests (test_*.py) build
# nothing, so an edit to one builds no package; CI's export job runs them.
package_dir() {
  local key f
  key=$({
    for f in "$src"/tools/export/*.py; do
      case ${f##*/} in test_*) ;; *) cat "$f" ;; esac
    done
    cat "$src/tools/wer/prepare.py"
    find "$src/crates/audio" -type f -print0 | LC_ALL=C sort -z | xargs -0 cat
    echo "$NEMO_PINS $MODELOPT_PINS"
  } | sha256sum | cut -c1-12)
  echo "$cache/packages/nemotron-$key"
}
