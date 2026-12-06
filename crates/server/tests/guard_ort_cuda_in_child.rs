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

/// The identifiers a source names to ask for the provider: ort's provider type, under any path, import or alias,
/// and the turn crate's `Device::Cuda` field, which every way of making that variant names.
const IDENTIFIERS: [&str; 2] = ["CUDA", "device_id"];

/// `line` without its string literals and its `//` comment.
fn code(line: &str) -> String {
    let (mut out, mut quoted, mut escaped) = (String::new(), false, false);
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            match (escaped, c) {
                (false, '\\') => escaped = true,
                (false, '"') => quoted = false,
                _ => escaped = false,
            }
            continue;
        }
        match c {
            '"' => quoted = true,
            '/' if chars.peek() == Some(&'/') => break,
            _ => out.push(c),
        }
    }
    out
}

/// Whether `line`'s code names one of `IDENTIFIERS` as a whole identifier.
fn asks(line: &str) -> bool {
    code(line)
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|word| IDENTIFIERS.contains(&word))
}

/// The lines of the file at `path` that ask for the provider, numbered from 1.
fn askers(path: &str, text: &str) -> Vec<usize> {
    if path == HELPER || path == BUILDER || !path.ends_with(".rs") {
        return Vec::new();
    }
    text.lines()
        .enumerate()
        .filter(|(_, l)| asks(l))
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
    let asking = [
        "let d = voxasr_turn::Device::Cuda { device_id: 0 };",
        "        device_id: card() as i32,",
        "use voxasr_turn::Device as D; let d = D::Cuda { device_id: 0 };",
        "use voxasr_turn::Device::Cuda; let d = Cuda { device_id: 0 };",
        "let ep = ort::ep::cuda::CUDA::default();",
        "use ort::ep::{CUDA};",
        "use ort::ep::cuda::CUDA as Gpu;",
        "x(ort::ep::CUDA::default()); // the provider",
    ];
    for line in asking {
        assert_eq!(askers("crates/x/tests/gpu.rs", line), [1], "{line}");
        assert_eq!(askers("crates/x/src/lib.rs", line), [1], "{line}");
        assert!(askers(HELPER, line).is_empty(), "{line}");
        assert!(askers(BUILDER, line).is_empty(), "{line}");
        assert!(askers("docs/x.md", line).is_empty(), "{line}");
    }
    let clear = [
        "let d = Device::Cpu { threads: 4 };",
        "Device::Cuda(Cuda {",
        "let ctx = CudaContext::new(0);",
        "// ONNX Runtime's CUDA provider, by device_id",
        "panic!(\"the CUDA provider on device_id {d}\");",
        "let home = CUDA_HOME; let d = device_ids;",
        "use voxasr_backend_cuda::context;",
    ];
    for line in clear {
        assert!(askers("crates/x/src/lib.rs", line).is_empty(), "{line}");
    }
    assert_eq!(
        askers("crates/x/src/lib.rs", "a\nuse ort::ep::{CUDA};\nb\n"),
        [2]
    );
    // A variant made over several lines is caught at its field.
    assert_eq!(
        askers(
            "crates/x/tests/gpu.rs",
            "let d = Device::Cuda {\n    device_id: 0,\n};\n"
        ),
        [2]
    );
}

#[test]
fn guard_no_source_asks_for_the_provider_but_the_helper() {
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
