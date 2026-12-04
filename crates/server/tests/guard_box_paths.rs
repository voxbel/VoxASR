//! A GPU machine's paths are settings: no tracked file under tools/ names `/srv/` but tools/cuda/common.sh's one
//! default line for VOXASR_BOX_CACHE, from which every box path the tools use derives.

use std::path::{Path, PathBuf};
use std::process::Command;

const COMMON: &str = "tools/cuda/common.sh";
const DEFAULT: &str = "export VOXASR_BOX_CACHE=${VOXASR_BOX_CACHE:-/srv/voxasr/cache}";

/// Whether `line` names a path from `/srv/`: `/srv/` at a path's start, not inside one (`/var/srv/`).
fn names_srv(line: &str) -> bool {
    line.match_indices("/srv/").any(|(at, _)| {
        line[..at]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_ascii_alphanumeric() || "._".contains(c)))
    })
}

/// The lines of the file at `path` that name a box path, numbered from 1.
fn box_paths(path: &str, text: &str) -> Vec<usize> {
    if !path.starts_with("tools/") {
        return Vec::new();
    }
    text.lines()
        .enumerate()
        .filter(|(_, l)| names_srv(l) && !(path == COMMON && l.trim() == DEFAULT))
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
fn only_common_shs_default_line_may_name_a_box_path() {
    let text = format!(
        "a\npy=/srv/voxasr/cache/venv-ort/bin/python\n{DEFAULT}\n  {DEFAULT}  \n# see /srv/x\nVOXASR_BOX_CACHE=/srv/other\n"
    );
    assert_eq!(box_paths("tools/cuda/x.sh", &text), [2, 3, 4, 5, 6]);
    assert_eq!(box_paths(COMMON, &text), [2, 5, 6]);
    assert!(box_paths("crates/x/src/lib.rs", &text).is_empty());
    assert!(box_paths("tools/cuda/x.sh", "/srvx/a /var/srv/").is_empty());
}

#[test]
fn guard_no_box_paths_under_tools() {
    let root = repo_root();
    let mut problems = Vec::new();
    for path in tracked(&root) {
        let text = std::fs::read_to_string(root.join(&path)).unwrap_or_default();
        for line in box_paths(&path, &text) {
            problems.push(format!("{path}:{line}"));
        }
    }
    assert!(
        problems.is_empty(),
        "box paths under tools/ outside {COMMON}'s VOXASR_BOX_CACHE default:\n{}",
        problems.join("\n")
    );
}
