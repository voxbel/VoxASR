//! Every workspace member takes its version from `[workspace.package]`, so `voxasr --version`, each crate and a
//! release tag (tools/image/release.sh) give one version. The members are the root manifest's `[workspace] members`.

use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The lines of `toml`'s `[name]` table, up to the next table.
fn table<'a>(toml: &'a str, name: &str) -> Vec<&'a str> {
    let head = format!("[{name}]");
    toml.lines()
        .skip_while(|l| l.trim() != head)
        .skip(1)
        .take_while(|l| !l.trim_start().starts_with('['))
        .collect()
}

/// The root manifest's `[workspace] members`, one quoted path a line.
fn members(root_toml: &str) -> Vec<String> {
    let lines: Vec<&str> = root_toml
        .lines()
        .skip_while(|l| l.trim() != "[workspace]")
        .skip_while(|l| !l.trim_start().starts_with("members"))
        .collect();
    let mut out = Vec::new();
    for l in lines.iter().skip(1) {
        if l.trim() == "]" {
            return out;
        }
        out.push(l.trim().trim_end_matches(',').trim_matches('"').to_owned());
    }
    panic!("no end to [workspace] members");
}

/// Whether a member's `[package]` takes the workspace's version and sets none of its own.
fn inherits(package: &[&str]) -> bool {
    let key = |l: &&&str| l.split('=').next().map(str::trim) == Some("version");
    package
        .iter()
        .any(|l| l.replace(' ', "") == "version.workspace=true")
        && !package.iter().any(|l| key(&l))
}

#[test]
fn guard_every_member_takes_the_workspace_version() {
    let root_toml = std::fs::read_to_string(root().join("Cargo.toml")).unwrap();
    let version = table(&root_toml, "workspace.package")
        .into_iter()
        .find(|l| l.split('=').next().map(str::trim) == Some("version"));
    assert!(version.is_some(), "[workspace.package] sets no version");
    let members = members(&root_toml);
    assert!(members.contains(&"crates/server".to_owned()), "{members:?}");
    let own: Vec<&String> = members
        .iter()
        .filter(|m| {
            let toml = std::fs::read_to_string(root().join(m).join("Cargo.toml")).unwrap();
            !inherits(&table(&toml, "package"))
        })
        .collect();
    assert!(
        own.is_empty(),
        "members that set their own version, not version.workspace = true: {own:?}"
    );
}

#[test]
fn a_member_with_a_version_of_its_own_is_found() {
    assert!(inherits(&["name = \"a\"", "version.workspace = true"]));
    assert!(!inherits(&["name = \"a\"", "version = \"0.2.0\""]));
    assert!(!inherits(&[
        "version.workspace = true",
        "version = \"0.2.0\""
    ]));
    assert!(!inherits(&["name = \"a\""]));
    let root = "[workspace]\nmembers = [\n  \"crates/a\",\n  \"crates/b\",\n]\nresolver = \"3\"\n";
    assert_eq!(members(root), ["crates/a", "crates/b"]);
}
