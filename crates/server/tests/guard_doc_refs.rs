//! Code cites no doc of ours: no file under crates/ or tools/, the root Cargo.toml or the Dockerfile names a
//! tracked Markdown file under docs/, README.md or CONTRIBUTING.md, by path, name, section or link. A rule is
//! stated where the code holds it, and docs point at code, never the other way.
//!
//! A mention is a path token ending in a doc's file name whose directory, past any `./` and `../`, is the
//! doc's own or none, unless it is a bare file name that is the whole of a string literal (a file the code
//! handles, such as a model repository's `"README.md"`); or a doc's stem, an optional `'s` or comma, then
//! `section` or `sections` and a number, each apart by a space or `_`, on one line or wrapped onto the next.
//! Another directory's README, a spec's section and the word "architecture" are not ours.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The guards that read the docs as their input.
const READERS: [&str; 4] = [
    "crates/server/tests/common/doc_commands.rs",
    "crates/server/tests/guard_doc_commands.rs",
    "crates/server/tests/guard_markdown_links.rs",
    "crates/server/tests/guard_doc_refs.rs",
];

/// A doc of ours: its directory (`docs/` or none) and file name.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Doc {
    dir: String,
    name: String,
}

impl Doc {
    fn stem(&self) -> &str {
        self.name.strip_suffix(".md").unwrap_or(&self.name)
    }
}

/// The docs among the tracked `paths`: every Markdown file under docs/, and the root README.md and
/// CONTRIBUTING.md.
fn docs(paths: &[String]) -> Vec<Doc> {
    paths
        .iter()
        .filter_map(|p| {
            let (dir, name) = p.rsplit_once('/').map_or(("", p.as_str()), |(d, n)| (d, n));
            let ours = if dir.is_empty() {
                name == "README.md" || name == "CONTRIBUTING.md"
            } else {
                (dir == "docs" || dir.starts_with("docs/")) && name.ends_with(".md")
            };
            ours.then(|| Doc {
                dir: if dir.is_empty() {
                    String::new()
                } else {
                    format!("{dir}/")
                },
                name: name.to_string(),
            })
        })
        .collect()
}

/// Whether the file at `path` is held to the rule.
fn held(path: &str) -> bool {
    (path.starts_with("crates/")
        || path.starts_with("tools/")
        || path == "Cargo.toml"
        || path == "Dockerfile")
        && !READERS.contains(&path)
}

fn path_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || "._-/".contains(c)
}

/// Whether `line` names `doc` by path, name or link, or, with `next` the line after it, cites a section of it
/// whose stem starts in `line`.
fn cites(line: &str, next: &str, doc: &Doc) -> bool {
    let lower = line.to_ascii_lowercase();
    let name = doc.name.to_ascii_lowercase();
    for (at, _) in lower.match_indices(&name) {
        let end = at + name.len();
        if lower[end..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            continue;
        }
        let start = lower[..at]
            .char_indices()
            .rev()
            .take_while(|&(_, c)| path_char(c))
            .last()
            .map_or(at, |(i, _)| i);
        let written = &lower[start..at];
        let mut dir = written;
        while let Some(rest) = dir.strip_prefix("../").or_else(|| dir.strip_prefix("./")) {
            dir = rest;
        }
        if !(dir.is_empty() || dir == doc.dir.to_ascii_lowercase()) {
            continue;
        }
        let quoted = |i: Option<char>| i.is_some_and(|c| c == '"' || c == '\'');
        if written.is_empty()
            && quoted(lower[..start].chars().next_back())
            && quoted(lower[end..].chars().next())
        {
            continue;
        }
        return true;
    }
    let joined = format!("{lower} {}", uncommented(&next.to_ascii_lowercase()));
    let stem = doc.stem().to_ascii_lowercase();
    joined
        .match_indices(&stem)
        .filter(|&(at, _)| at < lower.len())
        .any(|(at, _)| {
            !joined[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric())
                && cites_section(&joined[at + stem.len()..])
        })
}

/// Whether `rest`, what follows a doc's stem, is a section citation: an optional `'s` or comma, a space or `_`,
/// `section` or `sections`, a space or `_`, and a number.
fn cites_section(rest: &str) -> bool {
    let rest = rest
        .strip_prefix("'s")
        .or_else(|| rest.strip_prefix(','))
        .unwrap_or(rest);
    let Some(rest) = rest.strip_prefix(' ').or_else(|| rest.strip_prefix('_')) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix("section") else {
        return false;
    };
    let rest = rest.strip_prefix('s').unwrap_or(rest);
    rest.strip_prefix(' ')
        .or_else(|| rest.strip_prefix('_'))
        .is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()))
}

/// `line` with its indent and comment markers (`//`, `///`, `//!`, `#`, `*`) dropped.
fn uncommented(line: &str) -> &str {
    line.trim_start()
        .trim_start_matches(|c| "/!#*".contains(c))
        .trim_start()
}

/// The lines of `text` that cite a doc in `docs`, numbered from 1, with the doc's path.
fn citations(text: &str, docs: &[Doc]) -> Vec<(usize, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let next = lines.get(i + 1).copied().unwrap_or("");
        for doc in docs {
            if cites(line, next, doc) {
                out.push((i + 1, format!("{}{}", doc.dir, doc.name)));
            }
        }
    }
    out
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

fn ours() -> Vec<Doc> {
    docs(
        &[
            "README.md",
            "CONTRIBUTING.md",
            "docs/architecture.md",
            "docs/protocols.md",
            "src/lib.rs",
        ]
        .map(String::from),
    )
}

#[test]
fn the_docs_are_the_markdown_under_docs_and_the_root_readme_and_contributing() {
    let paths = [
        "README.md",
        "CONTRIBUTING.md",
        "NOTICE",
        "docs/architecture.md",
        "docs/new.md",
        "docs/img/a.png",
        "docs/sub/b.md",
        "crates/x/README.md",
        "tests/fixtures/README.md",
    ]
    .map(String::from);
    let names: Vec<String> = docs(&paths)
        .iter()
        .map(|d| format!("{}{}", d.dir, d.name))
        .collect();
    assert_eq!(
        names,
        [
            "README.md",
            "CONTRIBUTING.md",
            "docs/architecture.md",
            "docs/new.md",
            "docs/sub/b.md"
        ]
    );
}

#[test]
fn a_doc_named_by_path_name_link_or_section_is_cited() {
    let docs = ours();
    let lines = [
        "//! The tick (docs/architecture.md section 4).",
        "/// See architecture.md.",
        "// protocols.md's rule",
        "# (docs/protocols.md",
        "/// [the doc](../../docs/architecture.md#the-tick)",
        "/// as ./docs/architecture.md has it",
        "//! A box's paths are settings (CONTRIBUTING.md, Changes).",
        "    \"refused: see README.md\",",
        "/// architecture section 8 holds it",
        "fn architecture_section_8_holds() {}",
        "/// (ARCHITECTURE.MD)",
        "const DOC: &str = \"docs/architecture.md\";",
        "const ABOUT: &str = include_str!(\"../../README.md\");",
        "/// architecture sections 4 and 6",
        "/// architecture's section 8",
        "/// architecture, section 8",
        "// in the architecture\n// section 8 table",
        "# per the protocols\n# sections 2 and 3",
    ];
    let missed: Vec<&str> = lines
        .into_iter()
        .filter(|l| citations(l, &docs).is_empty())
        .collect();
    assert!(missed.is_empty(), "not reported: {missed:#?}");
}

#[test]
fn a_mention_that_names_no_doc_of_ours_is_not_cited() {
    let docs = ours();
    let lines = [
        "        (\"README.md\".into(), File::plain(b\"# not fetched\\n\")),",
        "    (args.out / \"README.md\").write_text(README)",
        "// Riva's gRPC from the vendored protos (proto/riva/proto/README.md).",
        "CC BY 4.0; see tests/fixtures/README.md. They are not included",
        "/// A close is RFC 6455 section 5.5.3's.",
        "/// this release's architecture, not FP8",
        "/// the architecture: section 4 of the release",
        "/// docs/architecture.mdx",
        "/// myarchitecture.md",
        "    assert!(!asked.iter().any(|r| r.path.contains(\"README\")));",
        "/// myarchitecture section 4",
        "/// architecture section x",
        "/// architecture.md_x",
        "// the architecture\n// section of the release",
    ];
    let reported: Vec<&str> = lines
        .into_iter()
        .filter(|l| !citations(l, &docs).is_empty())
        .collect();
    assert!(reported.is_empty(), "reported: {reported:#?}");
}

#[test]
fn a_doc_added_under_docs_is_caught_by_name() {
    let paths = ["docs/architecture.md", "docs/operations.md"].map(String::from);
    assert_eq!(
        citations(
            "x\n// the drain (docs/operations.md section 2)\n",
            &docs(&paths)
        ),
        [(2, "docs/operations.md".to_string())]
    );
}

#[test]
fn the_held_files_are_code_tools_the_manifest_and_the_dockerfile_but_not_the_doc_readers() {
    for p in [
        "crates/engine/src/lib.rs",
        "tools/wer/nemo.py",
        "Cargo.toml",
        "Dockerfile",
        "crates/turn/Cargo.toml",
    ] {
        assert!(held(p), "{p}");
    }
    for p in READERS.iter().copied().chain([
        "README.md",
        "docs/architecture.md",
        "NOTICE",
        ".github/workflows/ci.yml",
    ]) {
        assert!(!held(p), "{p}");
    }
}

#[test]
fn guard_code_cites_no_doc() {
    let root = repo_root();
    let paths = tracked(&root);
    let docs = docs(&paths);
    assert!(
        docs.iter().any(|d| d.name == "README.md"),
        "no README.md among {docs:?}"
    );
    let mut problems = Vec::new();
    for path in paths.iter().filter(|p| held(p)) {
        let Ok(text) = std::fs::read_to_string(root.join(path)) else {
            continue;
        };
        for (line, doc) in citations(&text, &docs) {
            problems.push(format!("{path}:{line} cites {doc}"));
        }
    }
    assert!(
        problems.is_empty(),
        "code cites no doc: state the rule where the code holds it, or name the code item that does\n{}",
        problems.join("\n")
    );
}
