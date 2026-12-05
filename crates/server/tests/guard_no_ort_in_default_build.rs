//! The server's default build runs the turn models on VoxASR's own kernels and holds no ONNX Runtime: the
//! `ort` crate is in its dependency tree only with `fake`, whose turn models beside the fake backend run on
//! ONNX Runtime's CPU provider.

use std::path::Path;
use std::process::Command;

/// The packages in the server's normal dependency tree, built with `features`.
fn packages(features: &[&str]) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut cmd = Command::new(cargo);
    cmd.current_dir(&root).args([
        "tree",
        "--locked",
        "--offline",
        "-p",
        "voxasr-server",
        "-e",
        "normal",
        "--prefix",
        "none",
        "-f",
        "{p}",
    ]);
    if !features.is_empty() {
        cmd.args(["--features", &features.join(",")]);
    }
    let out = cmd.output().expect("cargo tree");
    assert!(
        out.status.success(),
        "cargo tree {features:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let names: Vec<String> = text
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .map(str::to_owned)
        .collect();
    assert!(
        names.iter().any(|n| n == "voxasr-turn"),
        "cargo tree {features:?} lists no voxasr-turn: {text}"
    );
    names
}

#[test]
fn guard_the_default_build_has_no_onnx_runtime_and_fake_has_it() {
    let default = packages(&[]);
    assert!(
        !default.iter().any(|n| n == "ort"),
        "the server's default build depends on the ort crate"
    );
    let fake = packages(&["fake"]);
    assert!(
        fake.iter().any(|n| n == "ort"),
        "the server's fake build has no ort crate, which its turn models beside the fake backend need"
    );
}
