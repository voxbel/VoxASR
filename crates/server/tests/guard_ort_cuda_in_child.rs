//! ONNX Runtime's CUDA provider is registered only in a child process, through
//! `crates/turn/tests/gpu/ort_cuda.rs`. The ort crate releases ONNX Runtime's environment from `.fini_array`, which
//! runs after the exit handlers ONNX Runtime registered when it was loaded; with the CUDA provider registered, the
//! release reads memory those handlers freed, and the process can abort at exit. No tracked Rust source asks for the
//! provider anywhere else, apart from the turn crate's session builder, which makes it on request.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The child's side, the one source that may ask for the provider.
const HELPER: &str = "crates/turn/tests/gpu/ort_cuda.rs";
/// The session builder, which registers the provider for a `Device` that names it.
const BUILDER: &str = "crates/turn/src/lib.rs";

/// The ways a source asks for the provider, built so this file does not hold them.
fn needles() -> [String; 2] {
    [
        format!("{}::{} {{", "Device", "Cuda"),
        format!("{}::{}", "ep", "CUDA"),
    ]
}

/// The lines of the file at `path` that ask for the provider, numbered from 1.
fn askers(path: &str, text: &str) -> Vec<usize> {
    if path == HELPER || path == BUILDER || !path.ends_with(".rs") {
        return Vec::new();
    }
    let needles = needles();
    text.lines()
        .enumerate()
        .filter(|(_, l)| needles.iter().any(|n| l.contains(n.as_str())))
        .map(|(i, _)| i + 1)
        .collect()
}

fn tracked(root: &Path) -> Vec<String> {
    // A checkout owned by another user (CI's container runs as root) is refused without safe.directory.
    let out = Command::new("git")
        .arg("-c")
        .arg(format!("safe.directory={}", root.display()))
        .arg("-C")
        .arg(root)
        .args(["ls-files", "-z"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git ls-files: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| std::str::from_utf8(p).unwrap().to_string())
        .collect()
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

#[test]
fn only_the_helper_and_the_builder_may_ask_for_the_provider() {
    let [device, ep] = needles();
    let text = format!(
        "a\nlet d = {device} device_id: 0 }};\n// {ep}::default()\nb\n    x({ep}::default());\n"
    );
    assert_eq!(askers("crates/x/tests/gpu.rs", &text), [2, 3, 5]);
    assert_eq!(askers("crates/x/src/lib.rs", &text), [2, 3, 5]);
    assert!(askers(HELPER, &text).is_empty());
    assert!(askers(BUILDER, &text).is_empty());
    assert!(askers("docs/x.md", &text).is_empty());
    assert!(
        askers(
            "crates/x/src/lib.rs",
            "Device::Cpu { threads: 4 }\nDevice::Cuda(Cuda {\nCudaContext::new(0)"
        )
        .is_empty()
    );
}

#[test]
fn no_source_asks_for_the_provider_but_the_helper() {
    let root = repo_root();
    let found: Vec<String> = tracked(&root)
        .iter()
        .filter_map(|p| {
            let text = std::fs::read_to_string(root.join(p)).ok()?;
            let lines = askers(p, &text);
            (!lines.is_empty()).then(|| format!("{p}: lines {lines:?}"))
        })
        .collect();
    assert!(
        found.is_empty(),
        "ONNX Runtime's CUDA provider asked for outside {HELPER}, in a process that exits normally: {found:?}"
    );
}
