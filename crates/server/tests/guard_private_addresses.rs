//! No private IPv4 address in a tracked text file: an address in 10.0.0.0/8, 172.16.0.0/12 or 192.168.0.0/16 names an
//! internal host. A file is split into words of `[A-Za-z0-9._@-]`, separators trimmed from either end, and a word of
//! four dotted octets in one of those ranges is an address, so `10.1.2.3.4` and `host-10.1.2.3` are not. This file's
//! addresses are its own test cases, made up.

use std::path::{Path, PathBuf};
use std::process::Command;

const SELF: &str = "crates/server/tests/guard_private_addresses.rs";

/// An address in 10.0.0.0/8, 172.16.0.0/12 or 192.168.0.0/16.
fn private_ipv4(word: &str) -> bool {
    let parts: Vec<&str> = word.split('.').collect();
    if parts.len() != 4 {
        return false;
    }
    let mut octets = [0u16; 4];
    for (o, p) in octets.iter_mut().zip(&parts) {
        if p.is_empty() || p.len() > 3 || !p.bytes().all(|c| c.is_ascii_digit()) {
            return false;
        }
        *o = p.parse().unwrap();
        if *o > 255 {
            return false;
        }
    }
    octets[0] == 10
        || (octets[0] == 192 && octets[1] == 168)
        || (octets[0] == 172 && (16..=31).contains(&octets[1]))
}

/// The private addresses in `text`.
fn addresses(text: &str) -> usize {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '@' | '-')))
        .map(|w| w.trim_matches(|c| matches!(c, '.' | '_' | '@' | '-')))
        .filter(|w| private_ipv4(w))
        .count()
}

/// The lines of `text` holding a private address, by number.
fn lines(text: &str) -> Vec<usize> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| addresses(l) > 0)
        .map(|(i, _)| i + 1)
        .collect()
}

fn tracked_text(root: &Path) -> Vec<(String, String)> {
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
    let mut files = Vec::new();
    for path in out.stdout.split(|&b| b == 0).filter(|p| !p.is_empty()) {
        let path = std::str::from_utf8(path).unwrap().to_string();
        let Ok(bytes) = std::fs::read(root.join(&path)) else {
            continue;
        };
        if !bytes.contains(&0) {
            files.push((path, String::from_utf8_lossy(&bytes).into_owned()));
        }
    }
    files
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

#[test]
fn private_addresses_count_and_public_ones_do_not() {
    for (text, want) in [
        ("10.20.30.40", 1),
        ("the box at 10.0.0.7.", 1),
        ("http://192.168.0.9:80/", 1),
        ("172.20.1.1/24 172.16.0.1 172.31.255.255", 3),
        (
            "8.8.8.8 172.32.0.1 172.15.0.1 192.169.1.1 10.1.2 10.1.2.3.4 10.256.1.1 host-10.1.2.3 v10.1.2.3",
            0,
        ),
    ] {
        assert_eq!(addresses(text), want, "{text:?}");
    }
}

#[test]
fn a_report_gives_the_lines_holding_an_address() {
    assert_eq!(
        lines("intro\nssh 10.1.2.3 now\nplain 8.8.8.8\nat 192.168.1.1\n"),
        [2, 4]
    );
}

#[test]
fn guard_no_private_addresses_in_tracked_files() {
    let root = repo_root();
    let files = tracked_text(&root);
    assert!(
        files.iter().any(|(p, _)| p == SELF),
        "{SELF} is not scanned"
    );
    let problems: Vec<String> = files
        .iter()
        .filter(|(p, _)| p != SELF)
        .filter_map(|(p, text)| {
            let l = lines(text);
            (!l.is_empty()).then(|| {
                let l: Vec<String> = l.iter().map(|n| n.to_string()).collect();
                format!("{p}: on lines {}", l.join(", "))
            })
        })
        .collect();
    assert!(
        problems.is_empty(),
        "private addresses in tracked files:\n{}",
        problems.join("\n")
    );
}
