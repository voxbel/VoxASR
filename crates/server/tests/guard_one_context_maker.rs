//! Every CUDA context is made by `voxasr_backend_cuda::context::blocking`, which sets the primary context's waits to
//! block before it makes one: no tracked Rust source calls cudarc's context constructor anywhere else, so a new site
//! cannot make a context whose waits spin.

use std::path::{Path, PathBuf};
use std::process::Command;

const MAKER: &str = "crates/backend-cuda/src/context.rs";

/// The constructor's call, built so this file does not name it.
fn needle() -> String {
    format!("{}::{}(", "CudaContext", "new")
}

/// The lines of the file at `path` that call the constructor, numbered from 1.
fn makers(path: &str, text: &str) -> Vec<usize> {
    if path == MAKER || !path.ends_with(".rs") {
        return Vec::new();
    }
    let needle = needle();
    text.lines()
        .enumerate()
        .filter(|(_, l)| l.contains(&needle))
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
fn only_the_context_maker_may_call_the_constructor() {
    let call = format!("let ctx = cudarc::driver::{}0).unwrap();\n", needle());
    let text = format!("a\n{call}// {call}b\n    {call}");
    assert_eq!(makers("crates/x/src/lib.rs", &text), [2, 3, 5]);
    assert_eq!(makers("crates/x/tests/gpu.rs", &text), [2, 3, 5]);
    assert!(makers(MAKER, &text).is_empty());
    assert!(makers("docs/x.md", &text).is_empty());
    assert!(
        makers(
            "crates/x/src/lib.rs",
            "CudaContext::new_stream(\nCudaContext::newer("
        )
        .is_empty()
    );
}

#[test]
fn no_source_makes_a_context_but_the_maker() {
    let root = repo_root();
    let found: Vec<String> = tracked(&root)
        .iter()
        .filter_map(|p| {
            let text = std::fs::read_to_string(root.join(p)).ok()?;
            let lines = makers(p, &text);
            (!lines.is_empty()).then(|| format!("{p}: lines {lines:?}"))
        })
        .collect();
    assert!(
        found.is_empty(),
        "a CUDA context made outside {MAKER}, whose waits would spin: {found:?}"
    );
}
