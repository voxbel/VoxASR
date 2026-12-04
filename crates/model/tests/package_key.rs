//! tools/export/package.sh's `package_dir`, which names the package a tree
//! builds by what goes into it: an edit to a test of the export tools builds
//! none.

use std::path::Path;
use std::process::Command;

/// `package_dir` for the tree at `src`, its key alone.
fn key(src: &Path) -> String {
    key_after(src, ":")
}

/// `package_dir`'s key for the tree at `src` once `then`, a shell command,
/// has run after package.sh is sourced.
fn key_after(src: &Path, then: &str) -> String {
    let common = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/export/package.sh");
    let out = Command::new("bash")
        .args([
            "-c",
            r#"src=$1 cache=/nonexistent; . "$2"; eval "$3"; package_dir"#,
            "bash",
        ])
        .arg(src)
        .arg(&common)
        .arg(then)
        .output()
        .expect("bash runs");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let dir = String::from_utf8(out.stdout).unwrap();
    dir.trim()
        .rsplit_once("nemotron-")
        .expect("a package directory")
        .1
        .to_owned()
}

fn write(root: &Path, file: &str, text: &str) {
    let path = root.join(file);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

#[test]
fn guard_the_package_key_follows_the_export_and_not_its_tests() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path();
    write(root, "tools/export/s16.py", "surgery = 1\n");
    write(root, "tools/export/fp8.py", "quantise = 1\n");
    write(root, "tools/export/test_s16.py", "check = 1\n");
    write(root, "tools/wer/prepare.py", "prepare = 1\n");
    write(root, "crates/audio/src/lib.rs", "// g711\n");
    let mut seen = vec![key(root)];

    write(root, "tools/export/test_s16.py", "check = 2\n");
    assert_eq!(key(root), seen[0], "a test's edit changed the key");

    for (file, text, what) in [
        ("tools/export/s16.py", "surgery = 2\n", "s16.py"),
        ("tools/export/fp8.py", "quantise = 2\n", "fp8.py"),
        ("tools/wer/prepare.py", "prepare = 2\n", "prepare.py"),
        (
            "crates/audio/src/lib.rs",
            "// g711, decoded otherwise\n",
            "the audio crate",
        ),
    ] {
        write(root, file, text);
        let next = key(root);
        assert!(!seen.contains(&next), "an edit to {what} left the key");
        seen.push(next);
    }

    for (then, what) in [
        (r#"NEMO_PINS="$NEMO_PINS x==1""#, "NEMO_PINS"),
        (r#"MODELOPT_PINS="$MODELOPT_PINS x==1""#, "MODELOPT_PINS"),
    ] {
        let next = key_after(root, then);
        assert!(!seen.contains(&next), "a change to {what} left the key");
        seen.push(next);
    }
}
