//! Every relative link in a tracked Markdown file resolves to a tracked file or directory: `[text](target)`,
//! `![alt](target)` and `[label]: target`, with any `#fragment` dropped. Links with a scheme (`https:`, `mailto:`)
//! and bare fragments are not checked.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The relative link targets in `text`, with the line of each, fragments dropped.
fn links(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let mut targets = Vec::new();
        let mut rest = line;
        while let Some(at) = rest.find("](") {
            let after = &rest[at + 2..];
            let Some(end) = after.find(')') else { break };
            targets.push(&after[..end]);
            rest = &after[end..];
        }
        let trimmed = line.trim_start();
        if trimmed.starts_with('[')
            && let Some(close) = trimmed.find("]: ")
        {
            targets.push(trimmed[close + 3..].trim());
        }
        for t in targets {
            let t = t.split_whitespace().next().unwrap_or("");
            let t = t.split('#').next().unwrap_or("");
            if !t.is_empty() && !t.contains(':') {
                out.push((i + 1, t.to_string()));
            }
        }
    }
    out
}

/// `target` from the Markdown file at `from`, as a path from the repository's root; None above the root.
fn resolve(from: &str, target: &str) -> Option<String> {
    let mut parts: Vec<&str> = if let Some(abs) = target.strip_prefix('/') {
        return resolve("", abs);
    } else {
        from.split('/').collect()
    };
    parts.pop();
    for p in target.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            p => parts.push(p),
        }
    }
    Some(parts.join("/"))
}

/// What is wrong with the links of the Markdown file at `path` holding `text`, against the tracked `paths`.
fn check(path: &str, text: &str, paths: &BTreeSet<String>) -> Vec<String> {
    links(text)
        .into_iter()
        .filter(|(_, t)| {
            resolve(path, t).is_none_or(|p| {
                !paths.contains(&p) && !paths.iter().any(|f| f.starts_with(&format!("{p}/")))
            })
        })
        .map(|(line, t)| format!("{path}:{line}: {t} is not a tracked path"))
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
fn links_of_each_form_are_found_and_schemes_and_fragments_are_not() {
    let text = "see [a](research/a.md#top) and ![b](img/b.svg \"title\"), [c](https://x.org/y.md)\n\
                [d](#local) [e](mailto:a@b.c)\n\
                [ref]: ../README.md\n";
    assert_eq!(
        links(text),
        [(1, "research/a.md"), (1, "img/b.svg"), (3, "../README.md")]
            .map(|(l, t)| (l, t.to_string()))
    );
}

#[test]
fn a_link_resolves_from_its_files_directory() {
    assert_eq!(
        resolve("docs/notes.md", "research/a.md").as_deref(),
        Some("docs/research/a.md")
    );
    assert_eq!(
        resolve("docs/research/a.md", "../guide.md").as_deref(),
        Some("docs/guide.md")
    );
    assert_eq!(
        resolve("README.md", "docs/guide.md").as_deref(),
        Some("docs/guide.md")
    );
    assert_eq!(resolve("docs/a.md", "./b.md").as_deref(), Some("docs/b.md"));
    assert_eq!(
        resolve("docs/a.md", "/tools/x.py").as_deref(),
        Some("tools/x.py")
    );
    assert_eq!(resolve("README.md", "../outside.md"), None);
}

#[test]
fn a_link_to_a_missing_path_is_refused_and_to_a_file_or_directory_is_not() {
    let paths: BTreeSet<String> = ["docs/guide.md", "docs/research/a.md", "tools/x/y.py"]
        .map(String::from)
        .into();
    let text = "[a](guide.md) [b](research/a.md) [c](../tools/x) [d](research/gone.md) [e](../../up.md) [f](../tools/x/y)\n";
    assert_eq!(
        check("docs/notes.md", text, &paths),
        [
            "docs/notes.md:1: research/gone.md is not a tracked path",
            "docs/notes.md:1: ../../up.md is not a tracked path",
            "docs/notes.md:1: ../tools/x/y is not a tracked path"
        ]
    );
}

#[test]
fn guard_markdown_links_resolve_to_tracked_paths() {
    let root = repo_root();
    let files = tracked(&root);
    let paths: BTreeSet<String> = files.iter().cloned().collect();
    let mut problems = Vec::new();
    for path in files.iter().filter(|p| p.ends_with(".md")) {
        let text = std::fs::read_to_string(root.join(path)).unwrap_or_default();
        problems.extend(check(path, &text, &paths));
    }
    assert!(
        problems.is_empty(),
        "relative links to paths that are not tracked:\n{}",
        problems.join("\n")
    );
}
